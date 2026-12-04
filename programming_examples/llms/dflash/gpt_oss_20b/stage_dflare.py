# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Speculative decoding of GPT-OSS-20B with the NPU 8-row verify pass as the
target and a DFlash or DFlare drafter run in torch on the iGPU.

This stages the loop before the drafter moves to the NPU: the target's
prefill is the verify pass over the prompt 8 tokens at a time, which also
gives the drafter its context taps. Reports tokens per round and the time of
the target and the drafter per round; with --oracle, compares the first
prompt's output with greedy decoding through the same verify pass one token
per pass.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import model_b8 as M  # noqa: E402
import drafter_torch as DT  # noqa: E402
from verify_b8 import VerifyB8  # noqa: E402

g = M.g
TOK = M.TOK
DRAFTERS = {
    "dflare": "AngelSlim/Gpt-oss-20b-dflare",
    "dflash": "z-lab/gpt-oss-20b-DFlash",
}
STOP = (200002, 199999, 200012)
PROMPTS = HERE.parent / "common/benchmark/prompts.json"


class Head:
    """The target's embedding and LM head on the iGPU, bf16, for the drafter."""

    def __init__(self, w):
        self.w = w
        self.head = w.lm_head().to(torch.bfloat16).cuda()

    def embed(self, ids):
        return self.w.embed(ids.cpu()).to(torch.bfloat16).cuda()

    def __call__(self, h):
        return h @ self.head.T


class Loop:
    def __init__(self, vb, drafter, head):
        self.vb, self.dr, self.head = vb, drafter, head
        self.taps = tuple(drafter.taps)

    def _context(self, taps, rows, positions):
        self.dr.add_context(
            [
                torch.as_tensor(taps[l][rows], dtype=torch.bfloat16).cuda()
                for l in self.taps
            ],
            torch.as_tensor(positions).cuda(),
        )

    def prefill(self, ids):
        """The prompt through the verify pass; returns the first new token."""
        self.dr.reset()
        n = len(ids)
        for P in range(0, n, TOK):
            chunk = list(ids[P : P + TOK])
            real = len(chunk)
            chunk += [chunk[-1]] * (
                TOK - real
            )  # rows past the prompt are rewritten later
            logits, taps = self.vb.forward(chunk, P, taps=self.taps)
            self._context(taps, slice(0, real), np.arange(P, P + real))
        return int(np.argmax(logits[real - 1]))

    @torch.inference_mode()
    def generate(self, ids, max_new):
        t0 = time.perf_counter()
        first = self.prefill(ids)
        t_prefill = time.perf_counter() - t0
        tokens, lengths = [first], []
        start = len(ids)
        t_draft = t_verify = 0.0
        while len(tokens) < max_new and tokens[-1] not in STOP:
            t0 = time.perf_counter()
            block = torch.full((1, TOK), self.dr.mask_id, device="cuda")
            block[0, 0] = tokens[-1]
            pos = torch.arange(start, start + TOK, device="cuda")
            block[0, 1:] = self.dr.draft(
                self.head.embed(block[0])[None], pos, self.head
            )
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            ids8 = block[0].tolist()
            logits, taps = self.vb.forward(ids8, start, taps=self.taps)
            t2 = time.perf_counter()
            post = logits.argmax(-1)
            accept = int(np.cumprod(np.array(ids8[1:]) == post[:-1]).sum())
            self._context(
                taps, slice(0, accept + 1), np.arange(start, start + accept + 1)
            )
            new = ids8[1 : accept + 1] + [int(post[accept])]
            start += accept + 1
            lengths.append(accept + 1)
            for t in new:
                tokens.append(t)
                if t in STOP or len(tokens) >= max_new:
                    break
            t_draft += t1 - t0
            t_verify += t2 - t1
        return tokens, lengths, dict(prefill=t_prefill, draft=t_draft, verify=t_verify)

    def oracle(self, ids, n):
        """Greedy decoding through the verify pass, one real token per pass:
        (tokens, top-2 logit gap at each step)."""
        first = self.prefill(ids)
        tokens, gaps, P = [first], [], len(ids)
        while len(tokens) < n and tokens[-1] not in STOP:
            logits, _ = self.vb.forward([tokens[-1]] * TOK, P)
            s = np.sort(logits[0])[::-1]
            gaps.append(float(s[0] - s[1]))
            tokens.append(int(np.argmax(logits[0])))
            P += 1
        return tokens, gaps


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arch", choices=tuple(DRAFTERS), default="dflare")
    ap.add_argument("--per-dataset", type=int, default=1)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--oracle", type=int, default=0, help="tokens of the oracle check")
    ap.add_argument("--root", default=str(M.BUILD / "verify_b8"))
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        "openai/gpt-oss-20b", revision=DT.REVISIONS["openai/gpt-oss-20b"]
    )
    w = g.GptOssQ4nx()
    vb = VerifyB8(w, a.root)
    drafter = DT.Drafter(DRAFTERS[a.arch], a.arch, "cuda")
    loop = Loop(vb, drafter, Head(w))
    cohort = json.loads(PROMPTS.read_text())
    cases = [c for c in cohort["cases"] if c["selection_rank"] < a.per_dataset]
    out = Path(a.output)
    rows = []
    for i, c in enumerate(cases):
        ids = tok.apply_chat_template(c["messages"], add_generation_prompt=True)
        if len(ids) + a.max_new + TOK > vb.cap:
            continue
        tokens, lengths, t = loop.generate(ids, a.max_new)
        row = dict(
            id=c["id"],
            dataset=c["dataset"],
            arch=a.arch,
            prompt=len(ids),
            emitted=len(tokens),
            rounds=len(lengths),
            lengths=lengths,
            **t
        )
        row["tau"] = sum(lengths) / max(1, len(lengths))
        # no rounds when the first token stops or max_new is 1
        spent = t["draft"] + t["verify"]
        row["decode_tok_s"] = (len(tokens) - 1) / spent if spent else None
        row["verify_ms_per_round"] = 1e3 * t["verify"] / max(1, len(lengths))
        row["draft_ms_per_round"] = 1e3 * t["draft"] / max(1, len(lengths))
        if a.oracle and i == 0:
            ref, gaps = loop.oracle(ids, a.oracle)
            n = min(len(ref), len(tokens))
            diff = next((k for k in range(n) if ref[k] != tokens[k]), None)
            row["oracle"] = dict(
                checked=n,
                first_divergence=diff,
                gap_at_divergence=None if diff is None or diff == 0 else gaps[diff - 1],
            )
        rows.append(row)
        print(
            json.dumps(
                {
                    k: (round(v, 3) if isinstance(v, float) else v)
                    for k, v in row.items()
                    if k != "lengths"
                }
            ),
            flush=True,
        )
        out.write_text(json.dumps(rows, indent=1) + "\n")
    em = sum(r["emitted"] - 1 for r in rows)
    tv = sum(r["draft"] + r["verify"] for r in rows)
    nr = sum(r["rounds"] for r in rows)
    per_round = lambda k: 1e3 * sum(r[k] for r in rows) / nr if nr else None
    summary = dict(
        arch=a.arch,
        prompts=len(rows),
        rounds=nr,
        tau=sum(sum(r["lengths"]) for r in rows) / nr if nr else None,
        decode_tok_s=em / tv if tv else None,
        verify_ms_per_round=per_round("verify"),
        draft_ms_per_round=per_round("draft"),
    )
    print("SUMMARY", json.dumps(summary))
    out.write_text(json.dumps(dict(summary=summary, rows=rows), indent=1) + "\n")


if __name__ == "__main__":
    main()

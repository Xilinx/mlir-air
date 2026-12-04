# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""stage_dflare24.py with the drafter on the NPU: the fused 24-wave verify
(layers24.Fused24) as the target, drafter_npu's drafter (--impl ops: per
layer dispatches; fused: one dispatch) sharing the target's LM head program
and weights; the context prepass on the CPU. Same arguments and output as
stage_dflare.py, plus --impl (fused | ops) and --head (h32: the one-dispatch
32-core head, default | target: the verify's 7-dispatch head program); --root is the fused verify's build directory
(GPT_OSS_FUSED_ROOT), its weights cache GPT_OSS_FUSED_WCACHE.

The draft time per round is the drafter's whole round (embedding, the
dispatches, host steps, the head). The context prepass of the accepted rows
runs after the verify, outside both clocks (as in stage_dflare), and is
reported separately (prepass_ms_per_round). DRAFTER: the drafter's own
clocks, totals over the run (prefill prepass included) per draft.
"""

import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import layers24 as L  # noqa: E402
import stage_dflare as S  # noqa: E402
import drafter_npu as DN  # noqa: E402

IMPL = "fused"
HEAD = "h32"  # --head target: share the verify's 7-dispatch head program
STATE = {}


def _verify(w, root):
    if root == str(L.M.BUILD / "verify_b8"):  # stage_dflare's default
        root = os.environ.get("GPT_OSS_FUSED_ROOT", str(L.M.BUILD / "layers24"))
    vb = L.Fused24(
        w,
        root,
        wcache=os.environ.get("GPT_OSS_FUSED_WCACHE", str(L.M.CACHE / "layers24")),
        head_root=DN.HEAD_ROOT,
    )
    STATE.update(w=w, vb=vb)
    return vb


class _DT:
    REVISIONS = S.DT.REVISIONS

    @staticmethod
    def Drafter(repo, arch, device):
        w, vb = STATE["w"], STATE["vb"]
        head = DN.Head(w, owner=vb) if HEAD == "target" else None
        dr = DN.make(IMPL, arch, w, head=head, dev=vb.dev)
        STATE["dr"] = dr
        return dr


class NPULoop(S.Loop):
    def __init__(self, vb, drafter, head):
        self.vb, self.dr = vb, drafter
        self.taps = tuple(drafter.taps)
        self.t_ctx = 0.0

    def _context(self, taps, rows, positions):
        t0 = time.perf_counter()
        self.dr.add_context([np.asarray(taps[l][rows]) for l in self.taps], positions)
        self.t_ctx += time.perf_counter() - t0

    def generate(self, ids, max_new):
        t0 = time.perf_counter()
        first = self.prefill(ids)
        t_prefill = time.perf_counter() - t0
        self.t_ctx = 0.0
        tokens, lengths = [first], []
        start = len(ids)
        t_draft = t_verify = 0.0
        while len(tokens) < max_new and tokens[-1] not in S.STOP:
            t0 = time.perf_counter()
            drafted, _ = self.dr.draft(tokens[-1], start)
            t1 = time.perf_counter()
            ids8 = [tokens[-1]] + [int(v) for v in drafted]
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
                if t in S.STOP or len(tokens) >= max_new:
                    break
            t_draft += t1 - t0
            t_verify += t2 - t1
        return (
            tokens,
            lengths,
            dict(
                prefill=t_prefill,
                draft=t_draft,
                verify=t_verify,
                prepass=self.t_ctx,
                prepass_ms_per_round=1e3 * self.t_ctx / max(1, len(lengths)),
            ),
        )


def main():
    global IMPL, HEAD
    for flag in ("--impl", "--head"):
        if flag in sys.argv:
            i = sys.argv.index(flag)
            globals()[flag[2:].upper()] = sys.argv[i + 1]
            del sys.argv[i : i + 2]
    S.VerifyB8 = _verify
    S.DT = _DT
    S.Head = lambda w: None
    S.Loop = NPULoop
    S.main()
    dr = STATE.get("dr")
    if dr is not None and dr.n:
        print(
            "DRAFTER "
            + " ".join(f"{k}={1e3 * v / dr.n:.2f}ms" for k, v in dr.t.items())
            + f" per draft ({dr.n} drafts, impl {IMPL}, head {HEAD})"
        )


if __name__ == "__main__":
    main()

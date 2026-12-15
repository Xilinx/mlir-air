# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Qwen4-35B-A3B on NPU2, end to end, checked against the CPU reference.

The prompt is prefilled (--prefill npu: on the fused prefill device in
--fused-dir / FUSED_PREFILL_DIR, prefill.py; reference: the CPU reference's;
decode: through the decode a token at a time), handed to the decode, and the
first token comes from the decode's LM head on the prefill's last row; then
GEN tokens are generated greedily. Unless --no-ref, every token is checked
against reference.py's greedy one (the decode follows the reference's
tokens, so the checks stay aligned); with --verify every layer's output (its
four streams) too. --waves N runs the first 4 N layers. --bench N times N
decode steps at context --bench-l (Q4Decoder.bench).
"""

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

import filelock
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import qwen4_35b_a3b_q4nx_decode as Q  # noqa: E402
import qwen4_35b_a3b_q4nx_weights as W  # noqa: E402
import hc_host as H  # noqa: E402
from reference import Reference, t  # noqa: E402


def cos(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


# A greedy token other than the reference's is a near-tie, not a failure,
# when the reference leads with its own by at most this many logits: about
# the median lead at which the reference itself, with its GEMM inputs rounded
# to bf16, picks the other token (README, Tests).
NEAR_TIE = 0.2


def same_token(nxt, rnxt, rlog, what):
    """Whether the NPU's greedy token nxt passes against the reference's
    rnxt (rlog its logits): equal, or a near-tie; prints any difference."""
    if nxt == rnxt:
        return True
    lead = float(rlog[rnxt] - rlog[nxt])
    tie = lead <= NEAR_TIE
    print(
        f"  {what}: npu {nxt} vs reference {rnxt}, the reference's logit lead "
        f"{lead:.4f}" + (" (a near-tie)" if tie else "")
    )
    return tie


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--waves", type=int, default=W.N_LAYERS // Q.PER_WAVE)
    ap.add_argument("--maxl", type=int, default=64, help="context the build holds")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument(
        "--prompt-len", type=int, default=0, help="repeat the prompt to N tokens"
    )
    ap.add_argument("--gen", type=int, default=8, help="tokens to generate")
    ap.add_argument("--compile-only", action="store_true")
    ap.add_argument("--no-ref", action="store_true", help="skip the CPU reference")
    ap.add_argument(
        "--verify", action="store_true", help="every layer against the reference"
    )
    ap.add_argument("--min-cos", type=float, default=0.99)
    ap.add_argument(
        "--layer-cos", action="store_true", help="print every layer's cosine"
    )
    ap.add_argument(
        "--prefill",
        choices=["decode", "reference", "npu"],
        default="npu",
        help="the prompt on the fused prefill device (npu), the CPU reference's prefill, or through the "
        "decode a token at a time",
    )
    ap.add_argument(
        "--fused-dir",
        type=Path,
        default=os.environ.get("FUSED_PREFILL_DIR") or None,
        help="the fused prefill build (fused_build.py)",
    )
    ap.add_argument(
        "--warm", action="store_true", help="prefill once untimed before timing"
    )
    ap.add_argument("--bench", type=int, default=0, help="then time n decode steps")
    ap.add_argument("--bench-l", type=int, default=0, help="at this context length")
    a = ap.parse_args()
    t0 = time.time()
    arts = Q.compile_all(a.waves, a.maxl)
    print(f"Compilation passed. ({time.time() - t0:.0f} s)")
    if a.compile_only:
        return 0
    # the device is held from the first context to the last dispatch
    with filelock.FileLock(os.path.join(tempfile.gettempdir(), "npu.lock")):
        return run(a, arts)


def run(a, arts):
    if a.prefill == "npu" and a.fused_dir is None:
        sys.exit(
            "--prefill npu needs --fused-dir or FUSED_PREFILL_DIR (fused_build.py)"
        )
    if a.no_ref and (a.verify or a.prefill == "reference"):
        sys.exit("--verify and --prefill reference need the reference")
    w = W.Qwen4Q4nx()
    tok = w.tokenizer()
    layers = list(range(Q.PER_WAVE * a.waves))
    att = [l for l in layers if W.is_attention(l)]
    gdn = [l for l in layers if not W.is_attention(l)]
    ids = tok.encode(a.prompt).ids
    if a.prompt_len:
        ids = (ids * (a.prompt_len // len(ids) + 1))[: a.prompt_len]
    assert len(ids) + a.gen <= a.maxl, "maxl too small"
    t0 = time.time()
    dec = Q.Q4Decoder(arts, w, layers, a.waves, a.maxl)
    print(f"weights loaded ({time.time() - t0:.0f} s)")
    dec.reset()
    ref = None if a.no_ref else Reference(w, layers=layers)

    def ref_logits(res):
        x = H.head_mix(w, res[-1].numpy().reshape(W.HC, W.D)).astype(np.float32)
        return (t(np.ascontiguousarray(x)) @ t(w.lm_head).T).numpy()

    worst, ok = 1.0, True
    seq, out, times = list(ids), [], []
    start, t_prefill = 0, 0.0
    if a.prefill != "decode":
        if a.prefill == "npu":
            from prefill import Qwen4Prefill

            src = Qwen4Prefill(str(a.fused_dir), w, layers)
            if a.warm:
                with torch.no_grad():
                    src.forward(ids, lm=False)
                src.reset()
        else:
            src = ref
        t0 = time.perf_counter()
        with torch.no_grad():
            res = src.forward(ids, lm=False)
        n = len(ids)
        dec.seed(*src.handoff())
        # the first token from the decode's LM head on the prefill's last row
        logits = dec.lm(H.head_mix(w, res[-1].numpy().reshape(W.HC, W.D)))
        t_prefill = time.perf_counter() - t0
        print(f"{a.prefill} prefill of {n} tokens: {t_prefill:.3f}s")
        nxt = int(np.argmax(logits))
        out.append(nxt)
        if ref is not None:
            if src is not ref:
                with torch.no_grad():
                    rres = ref.forward(ids, lm=False)
                kvc = [
                    min(cos(src.kv[l][h], ref.kv[l][h]) for h in range(2)) for l in att
                ]
                stc = [cos(src.state[l], ref.state[l]) for l in gdn]
                print(
                    f"  vs the reference: KV cos min {min(kvc):.5f}, GDN state cos min {min(stc):.5f}"
                )
            else:
                rres = res
            rlog = ref_logits(rres)
            rnxt = int(np.argmax(rlog))
            print(
                f"  first token {nxt} (reference {rnxt}), logits cos {cos(logits, rlog):.6f}"
            )
            ok &= same_token(nxt, rnxt, rlog, "first token")
            nxt = rnxt
        seq.append(nxt)
        start = n
    for i in range(start, len(ids) + a.gen - 1):
        cur, L = seq[i], i + 1
        t1 = time.perf_counter()
        logits = dec.step(cur, L)
        times.append(time.perf_counter() - t1)
        nxt = int(np.argmax(logits))
        if ref is not None:
            collect = {}
            with torch.no_grad():
                res = ref.forward([cur], collect=collect, lm=False)
            rlog = ref_logits(res)
            rnxt = int(np.argmax(rlog))
            if a.verify:
                got = dec.layers_out()
                cs = [cos(got[l // 4, l % 4], collect[l]["out"][-1]) for l in layers]
                worst = min(worst, *cs)
                print(
                    f"pos {i} tok {cur}: layers cos min {min(cs):.6f} (layer {int(np.argmin(cs))}),"
                    f" logits cos {cos(logits, rlog):.6f}, {times[-1] * 1e3:.0f} ms"
                )
                if a.layer_cos:
                    print("  " + " ".join(f"{c:.4f}" for c in cs))
        if i >= len(ids) - 1:
            out.append(nxt)
            if ref is not None:
                ok &= same_token(nxt, rnxt, rlog, f"token {len(out)}")
                nxt = rnxt  # follow the reference, so the checks stay aligned
            seq.append(nxt)
    print(f"{a.prompt!r} -> {tok.decode(out)!r}")
    n_prompt = max(0, len(ids) - start)
    print(f"Inference: prompt_len={len(ids)}, n_tokens={len(out)}")
    print(f"Time to first token (TTFT): {t_prefill + sum(times[:n_prompt]):.3f}s")
    if len(times) > n_prompt:
        gen = np.array(times[n_prompt:]) * 1e3
        print(
            f"Decode: median {np.median(gen):.2f} ms ({1e3 / np.median(gen):.2f} tok/s)"
        )
    if a.bench:
        dec.bench(seq[-1], a.bench_l or len(seq), a.bench)
    if ref is None:
        return 0
    if a.verify:
        ok = ok and worst >= a.min_cos
        print(f"tokens: worst layer cos {worst:.6f}")
    print("PASS!" if ok else "failed.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

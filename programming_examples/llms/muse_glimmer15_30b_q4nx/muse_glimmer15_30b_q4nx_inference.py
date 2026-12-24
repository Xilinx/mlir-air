# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Muse Glimmer 1.5 30B on NPU2, end to end: the prompt through the fused
# prefill (--fused-dir / FUSED_PREFILL_DIR, prefill.py) or through the decode a
# token at a time, its K and V handed to the decode, the first token from the
# decode's LM head on the prompt's last row, then the decode
# (muse_glimmer15_30b_q4nx_decode.py). Prints the TTFT and the decode tok/s,
# and checks the greedy tokens against the reference's (--expect).
import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

import filelock
import numpy as np
from ml_dtypes import bfloat16

# first: importing the decode module sets up sys.path
from muse_glimmer15_30b_q4nx_decode import PER_WAVE, compile_all, load

import muse_glimmer15_30b_q4nx_weights as W

# the float32 reference's greedy continuation of the default prompt
# (reference.py): ' Paris. The capital of France is Paris'
EXPECT = "13796,26,589,7963,323,11698,373,13796"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compile-only", action="store_true")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument(
        "--prompt-len", type=int, default=0, help="repeat the prompt to N tokens"
    )
    ap.add_argument(
        "--fused-dir",
        type=Path,
        default=os.environ.get("FUSED_PREFILL_DIR") or None,
        help="prefill on this fused prefill build (fused_build.py)",
    )
    ap.add_argument(
        "--warm", action="store_true", help="prefill once untimed before timing"
    )
    ap.add_argument("--gen", type=int, default=8, help="tokens to generate")
    ap.add_argument("--maxl", type=int, default=1024, help="context the build holds")
    ap.add_argument(
        "--expect",
        default=None,
        help="the reference's greedy ids to check (default: those of the default"
        " prompt)",
    )
    ap.add_argument("--bench", type=int, default=0, help="then time n tokens")
    a = ap.parse_args()
    waves = W.N_LAYERS // PER_WAVE
    if a.compile_only:
        compile_all(waves, a.maxl)
        print("Compilation passed.")
        return 0
    from reference import rmsnorm, t

    w = W.MuseQ4nx()
    tok = w.tokenizer()
    ids = tok.encode(a.prompt).ids
    if a.prompt_len:
        ids = (ids * (a.prompt_len // len(ids) + 1))[: a.prompt_len]
    expect = a.expect
    if expect is None and not a.prompt_len and a.prompt == ap.get_default("prompt"):
        expect = EXPECT
    want = [int(v) for v in expect.split(",")] if expect else None
    assert len(ids) + a.gen <= a.maxl, (len(ids), a.gen, a.maxl)
    fused = a.fused_dir is not None
    if fused:
        import prefill as P

        # the GEMMs in gemm/, the attention device in attn/
        if not any((a.fused_dir / "gemm").glob("gemm_m*.xclbin")):
            sys.exit(f"{a.fused_dir}: no prefill build (gemm/gemm_m*.xclbin, attn/)")
        fused = len(ids) <= P.MAX_LEN
    arts = compile_all(waves, a.maxl)

    def embed(i):
        """A token's normed embedding, the decode's input."""
        e = rmsnorm(t(np.asarray(w.embed([i]), np.float32)))[0]
        return e.numpy().astype(bfloat16)

    # the device is held from the first context to the last dispatch
    with filelock.FileLock(os.path.join(tempfile.gettempdir(), "npu.lock")):
        t0 = time.time()
        npu = load(w, a.maxl, waves, arts)
        pf = P.MusePrefill(a.fused_dir, w) if fused else None
        print(f"weights loaded in {time.time() - t0:.0f}s")
        toks, times, t_prefill, first = list(ids), [], 0.0, 0
        if fused:
            if a.warm:
                pf.prefill(ids)
            t0 = time.perf_counter()
            x = pf.prefill(ids)
            npu.seed(pf)
            got = npu.first(x[-1].astype(bfloat16), len(ids))
            t_prefill = time.perf_counter() - t0
            first = len(ids)
            print(f"prefill of {first} tokens: {t_prefill:.3f}s")
            if a.gen > 0:
                toks.append(int(np.argmax(got)))
        # without the prefill the prompt goes through the decode a token at a time
        for i in range(first, len(ids) + a.gen - 1):
            t0 = time.perf_counter()
            got = npu.step(embed(toks[i]), i + 1)
            times.append(time.perf_counter() - t0)
            if i + 1 >= len(ids):
                toks.append(int(np.argmax(got)))
        out = toks[len(ids) :]
        print(repr(a.prompt), "->", repr(tok.decode(out)), " ids", out)
        n_prompt = max(0, len(ids) - first)
        print(f"Inference: prompt_len={len(ids)}, n_tokens={len(out)}")
        print(f"Time to first token (TTFT): {t_prefill + sum(times[:n_prompt]):.3f}s")
        if len(times) > n_prompt:
            gen = np.array(times[n_prompt:]) * 1e3
            print(
                f"Decode: median {np.median(gen):.2f} ms"
                f" ({1e3 / np.median(gen):.2f} tok/s)"
            )
        if a.bench:
            npu.bench(embed(toks[-1]), len(toks), a.bench)
        del npu
        if pf is not None:
            del pf
    ok = True
    if want is not None:
        # the reference's ids cover the first len(want) tokens
        n = min(len(out), len(want))
        ok = out[:n] == want[:n]
        print(f"reference ids {want[:n]}: {'match' if ok else 'DIFFER'}")
        print("PASS!" if ok else "failed.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

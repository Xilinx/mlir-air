# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# The host's side of a decode attention layer (kernels/attn_host.c, as
# Q4Decoder.attend calls it) for a token at position L - 1: attn_decode over
# bf16 keys and values against float64 numpy, densely (every key up to the
# token); past the indexer's dense range also idx_select's top IDX_TOPK pools
# against numpy's (scores with ties, which go to the lower pool) and
# attn_decode over that selection, with and without the output gate.
import argparse
import ctypes
import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import hc_host as H  # noqa: E402
import qwen4_35b_a3b_q4nx_weights as W  # noqa: E402

DQ, DK = W.NQ * W.DH, W.NKV * W.DH


def ref_attention(q, k, v, g):
    qh = q.astype(np.float64).reshape(W.NKV, W.NQ // W.NKV, W.DH)
    kh = k.astype(np.float64).reshape(-1, W.NKV, W.DH)
    vh = v.astype(np.float64).reshape(-1, W.NKV, W.DH)
    s = np.einsum("hgd,jhd->hgj", qh, kh) / np.sqrt(W.DH)
    p = np.exp(s - s.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    o = np.einsum("hgj,jhd->hgd", p, vh).reshape(-1)
    return o if g is None else o / (1 + np.exp(-g.astype(np.float64)))


def ref_select(score, L):
    """Reference.selection's keys for the token at position L - 1."""
    nv = L // W.IDX_POOL
    order = sorted(range(nv), key=lambda b: (-score[b], b))[: W.IDX_TOPK]
    keys = [b * W.IDX_POOL + j for b in sorted(order) for j in range(W.IDX_POOL)]
    return np.array(keys + list(range(nv * W.IDX_POOL, L)), np.int32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=4103)
    a = ap.parse_args()
    L = a.L
    lib = H.host_lib()
    p_, i_ = ctypes.c_void_p, ctypes.c_int
    lib.attn_decode.argtypes = [p_, p_, p_, p_, i_, p_, i_, p_, i_]
    lib.idx_select.argtypes = [p_] + [i_] * 5 + [p_, p_, i_]
    rng = np.random.default_rng(0)
    ok = True

    # the selection: scores rounded to a coarse grid, so many tie
    nv = L // W.IDX_POOL
    sparse = nv > W.IDX_TOPK
    off = np.zeros(2, np.int32)
    sel = np.zeros(W.IDX_TOPK * W.IDX_POOL + W.IDX_POOL, np.int32)
    if sparse:
        score = np.round(rng.random(nv) * 64).astype(np.float32) / 64
        lib.idx_select(
            score.ctypes.data,
            nv,
            L - 1,
            1,
            W.IDX_POOL,
            W.IDX_TOPK,
            off.ctypes.data,
            sel.ctypes.data,
            H.HOST_THREADS,
        )
        want = ref_select(score, L)
        same = off[1] == len(want) and np.array_equal(np.sort(sel[: off[1]]), want)
        print(
            f"idx_select: {off[1]} keys, {'same' if same else 'DIFFERENT'} as numpy's"
        )
        ok &= bool(same)

    k = rng.standard_normal((L, DK)).astype(bfloat16)
    v = rng.standard_normal((L, DK)).astype(bfloat16)
    q = rng.standard_normal(DQ).astype(np.float32)
    g = rng.standard_normal(DQ).astype(np.float32)
    o = np.zeros(DQ, np.float32)
    cases = [("dense", None, None)]
    if sparse:
        cases += [
            ("selected", sel[: off[1]].copy(), None),
            ("selected, gated", sel[: off[1]].copy(), g),
        ]
    for name, keys, gate in cases:
        n = L if keys is None else len(keys)
        lib.attn_decode(
            q.ctypes.data,
            None if gate is None else gate.ctypes.data,
            k.view(np.uint16).ctypes.data,
            v.view(np.uint16).ctypes.data,
            DK,
            None if keys is None else keys.ctypes.data,
            n,
            o.ctypes.data,
            H.HOST_THREADS,
        )
        rows = slice(None) if keys is None else keys
        r = ref_attention(q, k[rows], v[rows], gate)
        err = np.abs(o - r).max() / np.abs(r).max()
        print(f"attn_decode {name}: {n} keys, max error / max {err:.2e}")
        ok &= bool(err < 1e-5)
    print("PASS!" if ok else "failed.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

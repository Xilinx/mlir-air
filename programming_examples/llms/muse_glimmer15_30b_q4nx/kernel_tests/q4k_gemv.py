# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Muse Glimmer's Q4_K projections from the bundle through Qwen3.8's
# two-token GEMV kernels (kernels/q4k_mvm2.cc, its kernel_tests/q4k_mvm2.py
# module and runner), on one column of four cores: every projection shape the
# decode runs, K = 6656 (q, gate, k, v, MLP gate / up), 4096 (o) and 19968
# (down), each token against its float64 product.
import argparse
import sys

import numpy as np
from ml_dtypes import bfloat16

import common
import muse_glimmer15_30b_q4nx_weights as W

# (its module imports its own weights module: Qwen3.8's directory too)
sys.path.insert(0, str(common.LLMS / "qwen38_27b_q4nx"))
sys.path.insert(0, str(common.LLMS / "qwen38_27b_q4nx" / "kernel_tests"))
from q4k_mvm2 import ATOL, BLOCK, CB, R, RB, run  # noqa: E402

# (tensor, rows tested, column blocks tested): the first rows of each shape,
# k / v whole. One core holds both tokens' x here, at most 64 KB of L1: down's
# K (19968) does not fit, and the decode's array splits it across cores
# (Phase.col_x); here its first 39 column blocks (9984) check the arithmetic.
TENSORS = [
    ("self_attn.q_proj.weight", 1024, None),
    ("self_attn.gate_proj.weight", 1024, None),
    ("self_attn.k_proj.weight", 256, None),
    ("self_attn.v_proj.weight", 256, None),
    ("self_attn.o_proj.weight", 1024, None),
    ("mlp.gate_proj.weight", 1024, None),
    ("mlp.up_proj.weight", 1024, None),
    ("mlp.down_proj.weight", 512, 39),
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    common.compile_kernel("q4k_mvm2")
    w = W.MuseQ4nx()
    rng = np.random.default_rng(a.seed)
    ok = True
    for tensor, rows, cbs in TENSORS:
        name = w.name(a.layer, tensor)
        _, ncb_all, _ = w.shape(name)
        ncb = cbs or ncb_all
        nrg = rows // RB // R
        raw = np.asarray(w.raw(name)).reshape(-1, ncb_all, BLOCK)[: nrg * R, :ncb]
        blocks = raw.reshape(nrg, R, ncb, BLOCK).transpose(0, 2, 1, 3).copy()
        K = ncb * CB
        x = rng.standard_normal(2 * K).astype(bfloat16)
        wf = w.dequant_rows(name, 0, nrg * R * RB, ncb_all * CB)[:, :K]
        wf = wf.astype(np.float64)
        out, _ = run(True, blocks, x, nrg, ncb, 0)
        for tk in range(2):
            want = wf @ x[tk * K : (tk + 1) * K].astype(np.float64)
            got = out[:, :, tk, :].reshape(-1).astype(np.float64)
            ok &= common.check(f"{tensor} [{rows} x {K}] token {tk}", got, want, ATOL)
    print("PASS!" if ok else "failed.")
    raise SystemExit(0 if ok else 1)

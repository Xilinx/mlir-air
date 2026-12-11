# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Weights for the fused prefill device's Q4_K GEMM from an affine Q4 grid:
(q uint8 [N, K], scale, min float32 [N, K / 32], each bf16 exactly), in the
prefill's layout of Q4_K blocks (shared/fused_prefill/kernels/hostops.c
q4k_prefill), w = scale q + min. A Q8_0 matrix goes in as q35_weights.q8_as_q4
gives it, two Q4 matrices stacked along K, against [x | x]."""

import numpy as np
from ml_dtypes import bfloat16


def affine_prefill(q, scale, mn):
    """[N / 128 * K / 256, 4, 5120] uint8, row group by row group, its column
    blocks in order: what hostops.q4k_prefill makes of the Q4_K blocks of the
    same values. N a multiple of 128, K of 256."""
    N, K = q.shape
    nrg, ncb = N // 128, K // 256
    # rows: rg, block bi (32), half p (16), o (8), r; columns: cb, k half h,
    # group g (32), kq (8), pair cp, the pair's two
    t = np.asarray(q, np.uint8).reshape(nrg, 4, 2, 2, 8, ncb, 2, 4, 4, 4, 2)
    t = t.transpose(0, 5, 1, 6, 2, 7, 8, 3, 4, 9, 10)  # rg cb bi h p g kq o r cp two
    nib = (t[..., 0] | (t[..., 1] << 4)).reshape(nrg, ncb, 4, 2, 2048)
    cst = []
    for a in (scale, mn):
        v = np.asarray(a, np.float32).astype(bfloat16).view(np.uint16)
        # rows rg bi p i; groups cb h gl -> rg cb bi h gl p i
        v = v.reshape(nrg, 4, 2, 16, ncb, 2, 4).transpose(0, 4, 1, 5, 6, 2, 3)
        cst.append(v)
    # [.., gl, p, scale | min, i]: 256 bf16, 512 bytes
    c = (
        np.ascontiguousarray(np.stack(cst, -2))
        .reshape(nrg, ncb, 4, 2, 256)
        .view(np.uint8)
    )
    pkt = np.concatenate([nib, c], -1)  # [rg, cb, bi, h, 2560]
    # packet (bi, h) at (bi // 2) 10240 + h 5120 + (bi % 2) 2560
    pkt = pkt.reshape(nrg, ncb, 2, 2, 2, 2560).transpose(0, 1, 2, 4, 3, 5)
    return np.ascontiguousarray(pkt).reshape(nrg * ncb, 4, 5120)


def q8_prefill(q8, sc8, ds=1.0):
    """A Q8 matrix (q int8 [N, K], scale [N, K / 32]) times ds (a power of 2)
    as affine_prefill packets of depth 2 K, against [x | x]."""
    from air_examples.llms.qwen35_0_8b_q4nx.q35_weights import q8_as_q4

    q, s, m = q8_as_q4(q8, np.asarray(sc8, np.float32) * ds)
    return affine_prefill(q, s, m)

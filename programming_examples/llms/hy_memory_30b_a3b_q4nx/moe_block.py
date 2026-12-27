# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# The Hy-Memory MoE block's shapes and weight layout, on the Qwen3.6 tile map
# (Qwen3-Coder's, plus the shared expert Qwen3.6 has, here ungated):
#
#   columns 0, 1, 6, 7  the Q4_K GEMV array: the shared expert as a dense
#                 projection over all four columns, then two turns of four
#                 routed experts, the expert of rank i on array column i
#   column 2      the array's assemble memtile
#   (5, 3)        the router GEMV into float32 logits; the layer's bias block
#                 (its first router transfer) puts the bias next to them
#   (5, 4)        router: sigmoid, the top 8 of 128 by sigmoid + bias, the
#                 experts' weight transfers (router_sig.py)
#   (5, 5)        GLU: the shared and routed GLUs, the score-weighted sum of
#                 the experts' down rows plus the shared expert's
#   (2, 2)        RMS: the shared expert's down rows, on to the GLU core
#
# An expert's up and gate rows are interleaved in 128-row slices, [row
# group][col block][4 row blocks][block]. A dense layer's FFN (6912 = 9 x 768)
# runs as the same block: chunks 0-7 in the first 8 expert slots, picked with
# weight 1 (the bias block's flag), chunk 8 as the shared expert.
import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import hy_memory_30b_a3b_q4nx_weights as W  # noqa: E402

R, RB, CB, BB = 4, 32, 256, W.Q4K_BYTES
D, I, E, K = W.D, W.I_EXP, W.N_EXPERTS, W.TOP_K
NCB_X, NCB_H = D // CB, I // CB  # col blocks of x and of a GLU output
SLICES = I // (R * RB)  # an expert's 128-row slices of up (or gate)
RG_GU, RG_DN = 2 * SLICES, D // (R * RB)
TURNS, NCOL = K // 4, 4
NRB_R = E // RB  # router row blocks
# the shared expert's rounds of 512 rows: gate/up, down
RG_SGU, RG_SDN = 2 * I // 512, D // 512
COLUMNS, ASM, MOE_COL = [0, 1, 6, 7], 2, 5
LOGITS, ROUTER, GLU_AT = (MOE_COL, 3), (MOE_COL, 4), (MOE_COL, 5)
# the router core's float32 logits buffer: logits | bias | flag (and padding)
N_LG = 2 * E + 16
BLOCK = CB * RB  # a router weight block, bf16


def interleave(up, gate, n):
    """n experts' up / gate row blocks [n * I / 32, NCB, BB] -> [n, RG_GU row
    groups (up slice s, then gate slice s), NCB, 4, BB]."""
    u = up.reshape(n, SLICES, R, NCB_X, BB).transpose(0, 1, 3, 2, 4)
    g = gate.reshape(n, SLICES, R, NCB_X, BB).transpose(0, 1, 3, 2, 4)
    return np.stack([u, g], 2).reshape(n, RG_GU, NCB_X, R, BB)


def down(dn, n):
    """n experts' down row blocks [n * D / 32, NCB_H, BB] -> [n, RG_DN, NCB_H,
    4, BB]."""
    return dn.reshape(n, RG_DN, R, NCB_H, BB).transpose(0, 1, 3, 2, 4)


def per_column(t):
    """A dense projection's row groups [rg, ...] -> [column, rg / 4, ...]:
    column i takes row groups i, i + 4, ..."""
    return np.ascontiguousarray(t.reshape(-1, NCOL, *t.shape[1:]).swapaxes(0, 1))


def router_blocks(router):
    """router [E, D] -> bf16 [NRB_R, NCB_X, 256 x 32 column-major]."""
    wr = router.reshape(NRB_R, RB, NCB_X, CB).transpose(0, 2, 3, 1)
    return np.ascontiguousarray(wr.astype(bfloat16)).reshape(NRB_R, NCB_X, BLOCK)


def bias_block(bias=None):
    """A layer's bias block, the router's first transfer: [bias | flag | 0
    ...] as float32 in BLOCK bf16 slots. No bias: a dense layer (flag 1)."""
    f = np.zeros(BLOCK // 2, np.float32)
    if bias is None:
        f[E] = 1.0
    else:
        f[:E] = bias
    return f.view(bfloat16)


def weights(w, layer):
    """(experts' gate/up [E, RG_GU, NCB_X, R, BB], down [E, RG_DN, NCB_H, R,
    BB], shared gate/up [NCOL, RG_SGU, NCB_X, R, BB], shared down [NCOL,
    RG_SDN, NCB_H, R, BB], bias block, router blocks) of a layer."""
    gate, up, dn, (sg, su, sd) = w.ffn_blocks(layer)
    wgu = np.ascontiguousarray(interleave(up, gate, E))
    wdn = np.ascontiguousarray(down(dn, E))
    sgu = per_column(interleave(su, sg, 1)[0])
    sdn = per_column(down(sd, 1)[0])
    if W.is_dense(layer):
        bb, wr = bias_block(), np.zeros((NRB_R, NCB_X, BLOCK), bfloat16)
    else:
        router, bias = w.router(layer)
        bb, wr = bias_block(bias), router_blocks(router)
    return wgu, wdn, sgu, sdn, bb, wr


def bench(art, inputs, n):
    """Qwen3.6's: wall time of n dispatches, the weights already on the device."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "q36_moe_block", HERE.parent / "qwen36_35b_a3b_q4nx" / "moe_block.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.bench(art, inputs, n)

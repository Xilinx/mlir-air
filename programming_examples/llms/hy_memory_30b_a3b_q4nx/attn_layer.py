# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# A Hy-Memory decode layer's shapes and per-layer weights, on the Qwen3.6
# tile map with four attention units (Qwen3-Coder-30B-A3B's attention: the
# same heads and head_dim):
#
#   columns 0, 1, 6, 7  the Q4_K GEMV array: k and v, then q, to the RoPE core;
#                 o to the RMS core; then the MoE block (moe_block.py)
#   (2, 2)        RMS: the layer's norms and residual adds
#   (2, 3)        RoPE: q / k RMSNorm and RoPE; this token's k and v go to the
#                 DDR cache at its position, q in the units' layout to the kv
#                 cores
#   memtiles 3, 4 the cache of KV heads 0-1 and 2-3 back in 16-key blocks
#   columns 3, 4  four attention units, one KV head and its 8 query heads each
#   column 5      the router GEMV, the router, GLU
import sys
import types
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "kernel_tests"))
# llms/ is imported as the air_examples package, not through sys.path
sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(HERE.parents[1])
]

import common  # noqa: E402
import moe_block as MB  # noqa: E402
import hy_memory_30b_a3b_q4nx_weights as W  # noqa: E402

R, RB, CB, BB = MB.R, MB.RB, MB.CB, MB.BB
D, I, E, TURNS, NCOL = MB.D, MB.I, MB.E, MB.TURNS, MB.NCOL
NCB_X, NCB_H, RG_GU, RG_DN, NRB_R = MB.NCB_X, MB.NCB_H, MB.RG_GU, MB.RG_DN, MB.NRB_R
RG_SGU, RG_SDN = MB.RG_SGU, MB.RG_SDN
SLICES, COLUMNS, ASM = MB.SLICES, MB.COLUMNS, MB.ASM
RMS_AT, ROPE_AT = (2, 2), (2, 3)
DH, NQ, NKV = W.DH, W.NQ, W.NKV
DQ, DK = NQ * DH, NKV * DH
QKV = DQ + 2 * DK
NCU, QH = NKV, NQ // NKV  # attention units, query heads per unit
BLK = 16 * DH  # a unit's K or V block: 16 keys of its KV head
S_BLK = ((QH * 16 + 16 + 63) // 64) * 64
# each unit's qk core, its kv core one row up; units 2c, 2c + 1 on column
# CU_COLS[c], fed by that column's memtile
CU_COLS = [3, 4]
CU_LOC = [(col, row) for col in CU_COLS for row in (2, 4)]
UPM = NCU // len(CU_COLS)  # units per memtile
HPM = UPM * DH  # a memtile's KV heads' width
O_COL = 3  # the memtile that gathers the units' outputs
ROPE, RMS, GLU = range(3)  # the array's consumers
# rounds of 512 rows: k and v, q, o
RG_KV, RG_Q, RG_O = 2 * DK // 512, DQ // 512, D // 512
NCB_O = DQ // CB
# a layer's dense weights per column, in the array's phase order: k and v, q,
# o, the shared expert's gate/up and down
G_DENSE = (RG_KV + RG_Q + RG_SGU) * NCB_X + RG_O * NCB_O + RG_SDN * NCB_H
# per layer, bf16: the norm weights to the RMS core; the bias block and the
# router blocks to the router GEMV (one transfer, the bias block first)
MISC = {}
_at = 0
for _n, _sz in (
    ("w1", D),
    ("w2", D),
    ("rbias", MB.BLOCK),
    ("router", NRB_R * NCB_X * MB.BLOCK),
):
    MISC[_n] = (_at, _at + _sz)
    _at += _sz
MISC_LEN = _at


def by_column(t, ncb):
    """A projection's row blocks [rows / 32, ncb, BB] -> [column, row groups /
    4, ncb, 4, BB]: column i takes row groups i, i + 4, ..."""
    t = t.reshape(-1, NCOL, R, ncb, BB).transpose(1, 0, 3, 2, 4)
    return np.ascontiguousarray(t)


def weights(w, layer):
    """(WD [NCOL, G_DENSE, R, BB], M, WGU, WDN, q_norm, k_norm) of a layer."""
    raw = lambda n: np.asarray(w.raw(W.name(layer, n)))  # noqa: E731
    sa = "self_attn."
    kvb = np.concatenate([raw(sa + "k_proj.weight"), raw(sa + "v_proj.weight")])
    wgu, wdn, sgu, sdn, bb, wr = MB.weights(w, layer)
    parts = [
        by_column(kvb, NCB_X),
        by_column(raw(sa + "q_proj.weight"), NCB_X),
        by_column(raw(sa + "o_proj.weight"), NCB_O),
        sgu,
        sdn,
    ]
    wd = np.concatenate([t.reshape(NCOL, -1, R, BB) for t in parts], axis=1)
    assert wd.shape[1] == G_DENSE, (wd.shape, G_DENSE)
    misc = np.zeros(MISC_LEN, bfloat16)
    n1, n2 = w.norms(layer)
    for n, v in (("w1", n1), ("w2", n2), ("rbias", bb), ("router", wr.ravel())):
        v = v if v.dtype == bfloat16 else np.asarray(v).astype(bfloat16)
        misc[MISC[n][0] : MISC[n][1]] = v.ravel()
    qn, kn = (w.vec(layer, f"self_attn.{n}.weight") for n in ("q_norm", "k_norm"))
    return wd, misc, wgu, wdn, qn, kn


def rope_weights(pos, qn, kn):
    """[cos DH / 2 | sin DH / 2 | q_norm DH | k_norm DH] at position pos."""
    inv = 1.0 / (W.THETA ** (np.arange(0, DH, 2) / DH))
    f = pos * inv
    rw = np.zeros(3 * DH, np.float32)
    rw[: DH // 2], rw[DH // 2 : DH] = np.cos(f), np.sin(f)
    rw[DH : 2 * DH], rw[2 * DH :] = qn, kn
    return rw.astype(bfloat16)


def compile_kernels():
    for k in ("q4k_mvm", "moe_glu", "router_hy"):
        common.compile_kernel(k)
    for k in ("rope_rounds", "attn_qk"):
        common.compile_kernel(k, engine=True)
    # skip the rescale of a block that moves no running max
    common.compile_kernel("attn_kv_q36", ["-DATTN_LAZY_RESCALE=1"], engine=True)

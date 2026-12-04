# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# GPT-OSS-20B for blocks of 8 token rows: the geometry the verify pass is built
# for, the operand formats the host gives it, emulations of the cores' block
# arithmetic, and float64 references of one layer over 8 rows.
import math
import os
import sys
import types
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
# compiled programs; packed weight caches (GPT_OSS_DFLASH_CACHE overrides)
BUILD = HERE / "build"
CACHE = Path(
    os.environ.get(
        "GPT_OSS_DFLASH_CACHE", Path.home() / ".cache/mlir-air/dflash/gpt_oss_20b"
    )
).expanduser()
LLMS = HERE.parents[1]
GPT_OSS = LLMS / "gpt_oss_20b_q4nx"
sys.path.insert(0, str(GPT_OSS))
# llms/ is imported as the air_examples package, not through sys.path
sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(LLMS.parent)
]

import gpt_oss_20b_q4nx_weights as g  # noqa: E402

TOK = 8
D, D_PAD, DH = g.D, g.D_PAD, g.DH
NQ, NKV = g.N_Q_HEADS, g.N_KV_HEADS
DQ, DK = NQ * DH, NKV * DH  # 4096, 512
GQA = NQ // NKV
RB, CB, BB = g.ROW_BLOCK, g.COL_BLOCK, g.BLOCK_BYTES  # 32 x 128 blocks, 2560 B
R = 4  # row blocks per row group: one per core of a column
NCB = D_PAD // CB  # 23 column blocks of a D-wide input
NCB_O = DQ // CB  # 32, o_proj's input
NRG_Q, NRG_K, NRG_V = DQ // (R * RB), DK // (R * RB), DK // (R * RB)  # 32, 4, 4
NRG_QKV = NRG_Q + NRG_K + NRG_V  # 40
NRG_O = 24  # o_proj's 2880 rows padded to 3072
NRG_GU, NRG_DN = 46, 23  # gate/up interleaved by row group, then down
E, K = g.N_EXPERTS, g.TOP_K
LAYERS = g.N_LAYERS
WINDOW = g.SLIDING_WINDOW
EXPERT_LAYER_BYTES = g.EXPERT_BYTES  # 16,250,880
DENSE_LAYER_BYTES = (NRG_QKV * NCB + NRG_O * NCB_O) * R * BB  # 17,285,120
CHUNK = (CB // 8) * TOK * 9  # one column block of 8 rows as bfp16 tiles: 1152 B
CHUNK2 = 2 * CHUNK  # the same in two limbs, hi then lo
BFP_SHIFT = 6  # a mantissa is value * 2^(BFP_SHIFT - exponent)
# The residual cores add the columns' partials as int32 multiples of a grid
# (kernels/layers24_res.cc, residual_sum); a term too large for it makes h NaN.
SUM_OVERFLOW = "a residual sum term was too large for its grid: h is NaN"


def is_sliding(layer):
    return g.LAYER_TYPES[layer] == "sliding"


# ------------------------------------------------------------ bfp16 operands


def bfp_encode(x):
    """x [..., 8k] (rounded to bf16 first) -> (exponent bytes [..., k] uint8,
    mantissas [..., k, 8] int8), the cores' bfp16ebs8 format: per 8 values the
    biased exponent of the largest, mantissas value * 2^(6 - e) rounded to even,
    the exponent raised by one when a mantissa would reach 128."""
    b = np.asarray(x, np.float32).astype(bfloat16)
    v = b.astype(np.float32).reshape(*b.shape[:-1], -1, 8)
    bits = b.view(np.uint16).reshape(v.shape)
    e = ((bits >> 7) & 0xFF).max(-1).astype(np.int32)
    small = e < 8  # zeros and values too small to keep
    e = np.where(small, 127, e)
    sc = np.ldexp(np.float32(1), (BFP_SHIFT + 127 - e))[..., None].astype(np.float32)
    m = np.rint(v * sc)
    over = np.abs(m).max(-1) > 127
    e = np.where(over, e + 1, e)
    sc = np.where(over[..., None], sc * np.float32(0.5), sc)
    m = np.rint(v * sc)
    e = np.where(small, 0, e)
    m = np.where(small[..., None], 0, m)
    return e.astype(np.uint8), m.astype(np.int8)


def bfp_decode(e, m):
    """The values bfp_encode's groups stand for, float32 [..., 8k]."""
    sc = np.ldexp(np.float32(1), e.astype(np.int32) - 127 - BFP_SHIFT)
    v = m.astype(np.float32) * sc[..., None].astype(np.float32)
    return v.reshape(*v.shape[:-2], -1)


def bfp_round(x):
    """x as the cores see it after conversion to bfp16, float32."""
    return bfp_decode(*bfp_encode(x))


def to_tiles(x):
    """x [8 tokens, K] -> bfp16 tiles [K / 8][8 tokens][9 bytes] (exponent,
    then 8 mantissas), the A operand of the 8-row block kernels. K is padded to
    a multiple of 128 with zeros."""
    x = np.asarray(x, np.float32)
    k = -(-x.shape[1] // CB) * CB
    x = np.pad(x, ((0, 0), (0, k - x.shape[1])))
    e, m = bfp_encode(x)  # [8, k/8], [8, k/8, 8]
    t = np.concatenate([e[..., None].view(np.int8), m], -1)  # [8, k/8, 9]
    return np.ascontiguousarray(t.transpose(1, 0, 2)).view(np.uint8).reshape(-1)


def two_limbs(x):
    """x as two bfp16 limbs: (hi, lo) float32 with x ~ hi + lo."""
    x = np.asarray(x, np.float32)
    hi = bfp_round(x)
    return hi, bfp_round(x - hi)


def to_tiles2(x):
    """x [8 tokens, K] -> per 128-column block, its hi tiles then its lo
    tiles: [K / 128][2][1152] bytes, the 8-row kernels' x."""
    x = np.asarray(x, np.float32)
    k = -(-x.shape[1] // CB) * CB
    x = np.pad(x, ((0, 0), (0, k - x.shape[1])))
    hi = bfp_round(x)
    th = to_tiles(hi).reshape(-1, CHUNK)
    tl = to_tiles(x - hi).reshape(-1, CHUNK)
    return np.ascontiguousarray(np.stack([th, tl], 1)).reshape(-1)


def from_tiles2(t, k):
    """Inverse of to_tiles2: hi + lo, float32 [8, k]."""
    t = np.asarray(t, np.uint8).reshape(-1, 2, CHUNK)
    return from_tiles(t[:, 0].reshape(-1), k) + from_tiles(t[:, 1].reshape(-1), k)


def from_tiles(t, k):
    """Inverse of to_tiles: float32 [8, k]."""
    t = np.asarray(t, np.uint8).reshape(-1, TOK, 9)[: k // 8]
    v = bfp_decode(t[..., 0], t[..., 1:].view(np.int8))  # [k/8, 8, 8] -> [k/8, 64]
    return v.reshape(k // 8, TOK, 8).transpose(1, 0, 2).reshape(TOK, k)


# ---------------------------------------------- block codecs and emulations


def q41_fields(blocks):
    """Q4_1 blocks [..., 2560] -> (q [..., 32 rows, 128 cols] uint8,
    scale [..., 32 rows, 4 groups], min [..., 32, 4]) float32."""
    blocks = np.asarray(blocks, np.uint8)
    lead = blocks.shape[:-1]
    sc = blocks[..., 0:256].copy().view(bfloat16).astype(np.float32)
    mn = blocks[..., 256:512].copy().view(bfloat16).astype(np.float32)
    sc = sc.reshape(*lead, 4, RB).swapaxes(-1, -2)
    mn = mn.reshape(*lead, 4, RB).swapaxes(-1, -2)
    qb = blocks[..., 512:].reshape(*lead, 2, CB, 8)  # stripe, col, byte k
    q = np.stack((qb & 0xF, qb >> 4), -1).reshape(*lead, 2, CB, 16)
    q = np.moveaxis(q, -1, -2).reshape(*lead, RB, CB)  # row 16 s + 2 k + nibble
    return q, sc, mn


def mxfp4_fields(blocks):
    """MXFP4 blocks [..., 2560] -> (v2 [..., 32, 128] int8 = 2 x the e2m1
    value, exact; scale [..., 32, 4] float32 = 2^(e-128); bias [..., 32]
    float32 from bytes 128..191, meaningful in column block 0)."""
    blocks = np.asarray(blocks, np.uint8)
    lead = blocks.shape[:-1]
    e = blocks[..., 0:128].reshape(*lead, 4, RB).swapaxes(-1, -2).astype(np.int32)
    scale = np.ldexp(np.float32(1), e - 128).astype(np.float32)
    bias = blocks[..., 128:192].copy().view(bfloat16).astype(np.float32)
    qb = blocks[..., 512:].reshape(*lead, 2, 64, 2, 8)  # stripe, bytecol, parity, k
    q = np.stack((qb & 0xF, qb >> 4), -1).reshape(*lead, 2, 64, 2, 16)
    q = np.moveaxis(q, -1, -3)  # stripe, row-in-stripe, bytecol, parity
    q = q.reshape(*lead, RB, CB)
    two = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], np.int8)
    return two[q], scale, bias


def _limbs(p):
    """p float32 -> its bf16 high and low limbs, as the cores fold a product
    sum into a bf16 scale with two bf16 multiplies."""
    hi = p.astype(bfloat16).astype(np.float32)
    lo = (p - hi).astype(bfloat16).astype(np.float32)
    return hi, lo


def emulate_q41(blocks, x):
    """y [8, rows] of Q4_1 blocks [nrb, ncb, 2560] applied to x [8, ncb*128]
    with the 8-row block kernel's arithmetic: x in two bfp16 limbs, exact nibble
    products summed per 32-column group in float32, each group sum folded into
    the bf16 scale as two limbs, plus min x the group's sum of x."""
    q, sc, mn = q41_fields(blocks)  # [nrb, ncb, 32, 128], [nrb, ncb, 32, 4]
    nrb, ncb = q.shape[:2]
    xb = sum(two_limbs(x)).reshape(TOK, ncb, 4, 32)
    qg = q.reshape(nrb, ncb, RB, 4, 32).astype(np.float32)
    p = np.einsum("tcgk,rcigk->trcig", xb, qg, dtype=np.float32)  # [8, nrb, ncb, 32, 4]
    hi, lo = _limbs(p)
    xs = xb.sum(-1)  # [8, ncb, 4]
    y = (hi * sc + lo * sc).sum((2, 4)) + np.einsum(
        "tcg,rcig->tri", xs, mn, dtype=np.float32
    )
    return y.reshape(TOK, nrb * RB)


def emulate_mxfp4(blocks, x):
    """y [8, rows] of MXFP4 blocks [nrb, ncb, 2560] applied to x, with the
    8-row kernel's arithmetic: x in two bfp16 limbs, exact products of 2 x the e2m1
    values, group sums times 2^(e-128) (exact), plus the row biases."""
    v2, sc, bias = mxfp4_fields(blocks)
    nrb, ncb = v2.shape[:2]
    xb = sum(two_limbs(x)).reshape(TOK, ncb, 4, 32)
    vg = v2.reshape(nrb, ncb, RB, 4, 32).astype(np.float32)
    p = np.einsum("tcgk,rcigk->trcig", xb, vg, dtype=np.float32)
    y = (p * sc).sum((2, 4)) + bias[:, 0][None]
    return y.reshape(TOK, nrb * RB)


# ------------------------------------------- the residual cores' exact sums

SUM_SPLIT = 9  # the coarse grid of a term is 2^SUM_SPLIT G
SUM_TERM = (1 << 20) - 256  # a term's coarse part in grids: |n| < ~2^29


def _f32_bits(x):
    return np.ascontiguousarray(x, np.float32).view(np.int32).astype(np.int64)


def _bits_f32(b):
    return np.asarray(b, np.int64).astype(np.int32).view(np.float32)


def sum_grid(h):
    """layers24_res.cc res_grid: G's exponent field per dim of h [rows, D]
    (2^-16 of each 8 dims' largest value, no finer than 2^-24 of the row's)."""
    h = np.abs(np.asarray(h, np.float32))
    e_of = lambda a: (_f32_bits(a) >> 23) & 0xFF
    floor = e_of(h.max(-1)) - 24
    e = e_of(h.reshape(len(h), -1, 8).max(-1)) - 16
    e = np.clip(np.maximum(e, floor[:, None]), 1, 220)
    return np.repeat(e, 8, -1)


def to_sum_grid(v, ge):
    """layers24_res.cc to_grid: v as int64 multiples of 2^(ge - 127) using
    float32 adds as the core does; None where a term is out of range."""
    v = np.asarray(v, np.float32)
    mb = ((ge + 23) << 23) | 0x400000
    m2b = mb + (SUM_SPLIT << 23)
    th = v + _bits_f32(m2b)
    vh = th - _bits_f32(m2b)
    tl = (v - vh) + _bits_f32(mb)
    nh = _f32_bits(th) - m2b
    n = (nh << SUM_SPLIT) + (_f32_bits(tl) - mb)
    bad = ((_f32_bits(th) ^ m2b) >> 23 != 0) | (np.abs(nh) >= SUM_TERM)
    return np.where(bad, np.iinfo(np.int64).min, n)


def from_sum_grid(n, ge):
    """layers24_res.cc from_grid: back to float32, NaN for an out-of-range term."""
    mb = ((ge + 23) << 23) | 0x400000
    m2b = mb + (SUM_SPLIT << 23)
    bad = n == np.iinfo(np.int64).min
    n = np.where(bad, 0, n)
    nh = n >> SUM_SPLIT
    nl = n - (nh << SUM_SPLIT)
    v = (_bits_f32(nh + m2b) - _bits_f32(m2b)) + (_bits_f32(nl + mb) - _bits_f32(mb))
    return np.where(bad, np.float32(np.nan), v)


def residual_sum(h, partials):
    """h [rows, D] float32 plus the columns' partials as the residual cores
    add them: exact integer sums on h's grids, so any order gives the same
    float32 result."""
    ge = sum_grid(h)
    n = to_sum_grid(h, ge)
    bad = n == np.iinfo(np.int64).min
    for p in partials:
        t = to_sum_grid(p, ge)
        bad |= t == np.iinfo(np.int64).min
        n = n + np.where(bad, 0, t)
    assert np.all(np.abs(n) < 2**31), "a sum left int32"
    return from_sum_grid(np.where(bad, np.iinfo(np.int64).min, n), ge)


# ------------------------------------------------------- routing and plans


def route(x, wr, br):
    """Per row: top-4 of the router logits and the softmax over those 4,
    float64 (indices [8, 4], weights [8, 4])."""
    lg = np.asarray(x, np.float64) @ np.asarray(wr, np.float64).T + np.asarray(br)
    top = np.argsort(-lg, -1, kind="stable")[:, :K]
    v = np.take_along_axis(lg, top, -1)
    p = np.exp(v - v.max(-1, keepdims=True))
    return top, p / p.sum(-1, keepdims=True)


def plan(top, weights, nlive=TOK):
    """The union of the live rows' experts in first-use order, as turns of 4
    slots: (expert per slot, -1 for an empty slot; scores [slot, 8], 0 where a
    row did not pick the slot's expert or is not live)."""
    order = list(dict.fromkeys(int(e) for e in np.asarray(top)[:nlive].ravel()))
    slots = -(-max(len(order), 1) // 4) * 4
    ex = np.full(slots, -1, np.int32)
    ex[: len(order)] = order
    sc = np.zeros((slots, TOK), np.float64)
    at = {e: i for i, e in enumerate(order)}
    for r in range(nlive):
        for e, wgt in zip(top[r], weights[r]):
            sc[at[int(e)], r] = wgt
    return ex, sc


ROUTER_BLOCKS = D // 64  # 45 blocks of 64 columns
PLAN_IDS, PLAN_SCORES = 8, 40  # int32 word offsets in a plan
PLAN_BYTES = (PLAN_SCORES + E * TOK) * 4


def router_blocks(wr):
    """The router [E, D] as the planner takes it: per 64 columns
    [8 column tiles][4 expert tiles][8 columns][8 experts], bf16."""
    t = (
        np.asarray(wr, np.float32)
        .astype(bfloat16)
        .reshape(E // 8, 8, ROUTER_BLOCKS, 8, 8)
    )
    return np.ascontiguousarray(t.transpose(2, 3, 0, 4, 1))


def x_pieces(x):
    """x [8, D] as the planner takes it: per 64 columns [8 column tiles]
    [8 rows][8], bf16."""
    t = np.asarray(x, np.float32).astype(bfloat16).reshape(TOK, ROUTER_BLOCKS, 8, 8)
    return np.ascontiguousarray(t.transpose(1, 2, 0, 3))


def read_plan(raw):
    """A device plan -> (turns, union size, ids [32] (-1 empty), scores
    [32, 8])."""
    w = np.frombuffer(np.asarray(raw, np.uint8).tobytes(), np.int32)
    f = np.frombuffer(np.asarray(raw, np.uint8).tobytes(), np.float32)
    ids = w[PLAN_IDS : PLAN_IDS + E].copy()
    sc = f[PLAN_SCORES : PLAN_SCORES + E * TOK].reshape(E, TOK).copy()
    return int(w[0]), int(w[1]), ids, sc


def union_bytes(u):
    """Weight bytes of one 24-layer verify with u experts per layer, and of
    one B1 token, without the LM head."""
    dense = LAYERS * DENSE_LAYER_BYTES
    return (
        LAYERS * (u * EXPERT_LAYER_BYTES) + dense,
        LAYERS * (K * EXPERT_LAYER_BYTES) + dense,
    )


# ------------------------------------------------------ float64 references


def rmsnorm(x, w):
    x = np.asarray(x, np.float64)
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + g.RMS_EPS) * np.asarray(w)


def rope_rows(pos):
    """cos, sin [8, DH/2] (YaRN, scaled) at positions pos .. pos + 7, float64."""
    inv, scale = g.yarn_inv_freq()
    f = (pos + np.arange(TOK))[:, None] * inv.double().numpy()[None]
    return np.cos(f) * scale, np.sin(f) * scale


def _rope(x, cos, sin):
    a, b = x[..., : DH // 2], x[..., DH // 2 :]
    return np.concatenate([a * cos - b * sin, b * cos + a * sin], -1)


def qkv_reference(a, x, pos):
    """q [8, NQ, DH], k and v [8, NKV, DH] of x [8, D] at pos .. pos + 7, k and
    q after bias and RoPE, float64."""
    f = lambda n: np.asarray(a[n], np.float64)  # noqa: E731
    xf = np.asarray(x, np.float64)
    cos, sin = rope_rows(pos)
    q = (xf @ f("wq").T + f("bq")).reshape(TOK, NQ, DH)
    k = (xf @ f("wk").T + f("bk")).reshape(TOK, NKV, DH)
    v = (xf @ f("wv").T + f("bv")).reshape(TOK, NKV, DH)
    return _rope(q, cos[:, None], sin[:, None]), _rope(k, cos[:, None], sin[:, None]), v


def attend(q, k, v, sinks, pos, sliding):
    """Attention of q [8, NQ, DH] at pos .. pos + 7 over keys/values
    [L, NKV, DH] (positions 0 .. L-1, L >= pos + 8) with the heads' sinks:
    float64 [8, NQ * DH] before o_proj."""
    L = k.shape[0]
    qpos = pos + np.arange(TOK)[:, None]
    kpos = np.arange(L)[None]
    keep = kpos <= qpos
    if sliding:
        keep &= kpos > qpos - WINDOW
    s = np.einsum("thd,khd->htk", q, np.repeat(k, GQA, 1)) / math.sqrt(DH)
    s = np.where(keep[None], s, -np.inf)
    sk = np.asarray(sinks, np.float64)[:, None, None]
    m = np.maximum(s.max(-1, keepdims=True), sk)
    p = np.exp(s - m)
    p /= p.sum(-1, keepdims=True) + np.exp(sk - m)
    o = np.einsum("htk,khd->thd", p, np.repeat(v, GQA, 1))
    return o.reshape(TOK, NQ * DH)


def attention_reference(a, layer, x, cache, pos):
    """o_proj(attention) + bo of x [8, D] at pos .. pos + 7 after cache (k, v
    [pos, NKV, DH], post RoPE), and the 8 rows' new (k, v), float64."""
    q, k, v = qkv_reference(a, x, pos)
    kc = np.concatenate([np.asarray(cache[0], np.float64)[:pos], k])
    vc = np.concatenate([np.asarray(cache[1], np.float64)[:pos], v])
    o = attend(q, kc, vc, a["sinks"], pos, is_sliding(layer))
    return o @ np.asarray(a["wo"], np.float64).T + np.asarray(a["bo"]), (k, v)


def swiglu(gate, up):
    gate = np.minimum(gate, g.SWIGLU_LIMIT)
    up = np.clip(up, -g.SWIGLU_LIMIT, g.SWIGLU_LIMIT)
    return (up + 1) * gate / (1 + np.exp(-g.SWIGLU_ALPHA * gate))


def moe_reference(w, layer, x, ex, sc):
    """sum over the plan's experts of score x expert(x), float64 [8, D]."""
    xf = np.asarray(x, np.float64)
    y = np.zeros((TOK, D))
    for e, s in zip(ex, sc):
        if e < 0:
            continue
        gt, up, dn, gb, ub, db = (
            np.asarray(t, np.float64) for t in w.expert(layer, int(e))
        )
        h = swiglu(xf @ gt.T + gb, xf @ up.T + ub)
        y += s[:, None] * (h @ dn.T + db)
    return y


def layer_reference(w, layer, h, cache, pos, nlive=TOK):
    """One layer over 8 rows h [8, D] at pos .. pos + 7, float64: (h out, the
    rows' (k, v), the router's top-4 per row)."""
    n1, n2 = w.norms(layer)
    o, kv = attention_reference(w.attn(layer), layer, rmsnorm(h, n1), cache, pos)
    h = np.asarray(h, np.float64) + o
    x2 = rmsnorm(h, n2)
    wr, br = w.router(layer)
    top, wts = route(x2, wr, br)
    ex, sc = plan(top, wts, nlive)
    return h + moe_reference(w, layer, x2, ex, sc), kv, top


def compare(got, want):
    """(cosine, relative L2 error) of got against want."""
    a = np.asarray(got, np.float64).ravel()
    b = np.asarray(want, np.float64).ravel()
    return a @ b / np.linalg.norm(a) / np.linalg.norm(b), np.linalg.norm(
        a - b
    ) / np.linalg.norm(b)

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""attn_gen.py: GPT-OSS attention for 8 token rows on one core, as generated AIE2P assembler functions: attn_b8.o

  att_q(qr, rw, qb)                              q tiles: bias, RoPE, then 1/8
  att_init(sinks, m, y)                          m from the sinks, y zero
  att_blk(qb, kvb, kf, vf, m, s, y, b, pos, win) key block b against the tokens at pos + t
  att_fin(y, m, sinks, ot)                       y / (denominator + e^(sink - m)) as o_proj's x

and the attention programs' cores around them: attn16.o / attn16pre.o (the verify pass's per-layer program),
layers24_attn.o (its one-dispatch program), draft_attn.o / draft_pre.o (the drafters', non-causal, q / k norms).

One KV head and its 8 query heads, tokens at P .. P + 7, the heads' sinks and on sliding layers a 128-key window.
  q rows: bf16 [8 tokens][8 heads][64], without bias.
  rw: cos [8 tokens][32] | sin [8][32] | q bias [8 heads][64], bf16 (YaRN's cos and sin, scale included).
  bfp16 operands are two limbs, x ~ hi + lo (lo the bfp16 of x - hi).
  q tiles: bfp16 [token][8 dim tiles][2 limbs] of [8 heads][8 dims], scaled by 1/8.
  KV block: K bf16 [8 dim tiles][16 keys][8] (after bias and RoPE), then V bf16 [2 key halves][8 dim tiles][8][8].
  m: bf16 [token][16], lanes 0-7 each head's running max, from its sink.
  y: f32 per token [9][8 heads][8]: dim tiles, then the denominators.
  kf, vf (att_blk's scratch): K, V as bfp16 tiles [8 dim tiles][2 key halves][2 limbs], in the order read.

The numpy models are the kernels' arithmetic with the device's rounding: the accumulators' fp32 add and the MACs
round both addends to the grid 24 bits below an exponent of the operands before adding (hw_add, hw_mac, mma),
which differs from IEEE in the last place.

usage: python3 attn_gen.py [--sim] [--object DIR]
"""

import argparse
import os
import sys

import numpy as np

from air.generators.fa import itin, sm_gen
from air.generators.fa.sm_gen import (
    Op,
    bf16_bytes,
    bfp16_blocks,
    bfp16_decode,
    bytes_bf16,
    movxm,
    schedule,
    vbcst16,
    vshuffle,
)

import plan_gen as P
import q41_gen as Q
from q41_gen import _e2, hw_add

KEY = "at"

TOK, QH, DH, DT = 8, 8, 64, 8
f32 = np.float32


def hw_mac(acc, a, b, sign=1.0):
    """bf16 elementwise acc + sign a b: acc rounded to the grid 24 bits below max(e(acc), e(a) + e(b) - 3)"""
    acc = np.asarray(acc, np.float64)
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    E = np.maximum(_e2(acc), _e2(a) + _e2(b) - 3)
    g = np.ldexp(1.0, np.where(E < -2000, 0, E) - 24)
    return (np.rint(acc / g) * g + np.rint(sign * a * b / g) * g).astype(f32)


def hw_mul(a, b):
    return (np.asarray(a, np.float64) * np.asarray(b, np.float64)).astype(f32)


def bf(a):
    """round to bf16 (RNE), kept as f32"""
    return bytes_bf16(bf16_bytes(np.asarray(a, f32)))


def tile_bytes(e, m):
    return np.concatenate(
        [
            np.concatenate([e[i : i + 1], m[8 * i : 8 * i + 8].view(np.uint8)])
            for i in range(8)
        ]
    )


def to_bfp(a):
    """64 f32 -> (bytes of the bfp16 tile, its value as f64)"""
    e, m = bfp16_blocks(np.asarray(a, f32))
    return tile_bytes(e, m), bfp16_decode(e, m)


NEG_I = -np.eye(8)


def split(a):
    """an accumulator (64 f32) as two bfp16 limbs: hi, then lo = bfp16 of mma(a, hi, -I) = a - hi"""
    hb, hv = to_bfp(a)
    he = hb.reshape(8, 9)[:, 0].astype(np.int64)
    lo = mma(
        np.asarray(a, f32).reshape(8, 8), hv.reshape(8, 8), NEG_I, he, np.full(8, 133)
    )
    lb, lv = to_bfp(lo.reshape(-1))
    return hb, lb, hv, lv


def att_q(qr, rw):
    """qr [8 tok][8 heads][64] bf16, rw -> qb bytes [tok][8 dim tiles][2 limbs][72]"""
    qr = bytes_bf16(np.asarray(qr).view(np.uint8)).reshape(TOK, QH, DH)
    rw = bytes_bf16(np.asarray(rw).view(np.uint8))
    cos, sin, bq = (
        rw[: TOK * 32].reshape(TOK, 32),
        rw[TOK * 32 : 2 * TOK * 32].reshape(TOK, 32),
        rw[2 * TOK * 32 :].reshape(QH, DH),
    )
    out = []
    for t in range(TOK):
        q = np.zeros((QH, DH), f32)
        for h in range(QH):
            a = bf(hw_mac(hw_mul(qr[t, h, :32], 1.0), bq[h, :32], 1.0))
            c = bf(hw_mac(hw_mul(qr[t, h, 32:], 1.0), bq[h, 32:], 1.0))
            lo = hw_mac(hw_mul(a, cos[t]), c, sin[t], -1.0)
            hi = hw_mac(hw_mul(c, cos[t]), a, sin[t])
            q[h, :32] = bf(hw_mul(bf(lo), 0.125))
            q[h, 32:] = bf(hw_mul(bf(hi), 0.125))
        for d in range(DT):
            hb, lb, _, _ = split(q[:, 8 * d : 8 * d + 8].reshape(-1))
            out += [hb, lb]
    return np.concatenate(out)


STALE = 8.0
LOWEST = float.fromhex("-0x1.FEp127")
LOG2E_HI, LOG2E_LO = f32(1.4453125), f32(-0.00262451171875)
RB = f32(12582912.0)


def mma(acc, a, b, ea=None, eb=None):
    """acc [8][8] f32 + a [8][8] . b [8][8]^T as the bfp16 MAC adds them: the exact product sum and acc each
    rounded (to nearest even) to the grid 24 bits below max(acc's exponent, eA + eB - 253), then the sum to f32.
    ea, eb: the tiles' exponent bytes (rows of a, rows of b); from the values when not given.
    """
    a64, b64 = np.asarray(a, np.float64), np.asarray(b, np.float64)
    dot = a64 @ b64.T
    acc = np.asarray(acc, np.float64)
    e_acc = np.where(acc == 0, -(10**6), np.frexp(acc)[1])
    E = np.maximum(
        e_acc,
        np.asarray(ea, np.int64)[:, None] + np.asarray(eb, np.int64)[None, :] - 253,
    )
    grid = np.ldexp(1.0, E - 24)
    s = np.rint(acc / grid) * grid + np.rint(dot / grid) * grid
    return s.astype(f32)


def exp_bf16(x):
    """b8_common.h's exp_bf16 on bf16 values (f32 array), with the MAC's rounding"""
    x = np.asarray(x, f32)
    one = np.ones_like(x)
    biased = hw_mul(x, LOG2E_HI)
    biased = hw_mac(biased, x, LOG2E_LO)
    biased = hw_mac(biased, one, RB)
    n = biased.view(np.int32).astype(np.int16)
    mr = hw_mac(biased, one, -RB)
    mr = hw_mac(mr, x, LOG2E_HI, -1.0)
    mr = hw_mac(mr, x, LOG2E_LO, -1.0)
    r = bf(mr)
    r2 = bf(hw_mul(r, r))
    r3 = bf(hw_mul(r2, r))
    p = hw_mul(r, f32(-0.69140625))
    p = hw_mac(p, one, 1.0)
    p = hw_mac(p, r2, f32(0.2421875))
    p = hw_mac(p, r3, f32(0.054931640625), -1.0)
    bits = (
        bf16_bytes(bf(p)).view(np.int16).astype(np.int32) + (n.astype(np.int32) << 7)
    ).astype(np.int16)
    return bytes_bf16(bits.view(np.uint8))


def rows8(v8):
    """lane r * 8 + c is v[r]"""
    return np.repeat(np.asarray(v8, f32), 8)


def tile_val(b):
    t = np.asarray(b, np.uint8).reshape(8, 9)
    return bfp16_decode(t[:, 0], t[:, 1:].reshape(-1).view(np.int8)).reshape(8, 8)


class T:
    """a bfp16 tile: values [8][8] and exponent bytes [8]"""

    def __init__(self, b):
        b = np.asarray(b, np.uint8)
        self.v, self.e = tile_val(b), b.reshape(8, 9)[:, 0].astype(np.int64)


def mmaT(acc, a, b):
    return mma(acc, a.v, b.v, a.e, b.e)


ONES = None


def att_init(sk):
    s = bytes_bf16(np.asarray(sk).view(np.uint8))
    m = np.tile(np.concatenate([s[:8], s[:8]]), TOK).astype(f32)
    return m, np.zeros(TOK * (DT + 1) * 64, f32)


def half_bits(lo, hi, half):
    a = max(lo - 8 * half, 0)
    b = min(hi - 8 * half, 7)
    if a > b:
        return np.zeros(8, bool)
    k = np.arange(8)
    return (k >= a) & (k <= b)


ONES_TILE = np.concatenate([[133] + [1] * 8 for _ in range(8)]).astype(np.uint8)


def split_t(a):
    hb, lb, _, _ = split(a)
    return T(hb), T(lb)


def att_blk(qb, kv, m, y, block, pos, win, causal=True):
    """one block; qb bytes, kv [2048] bf16 bits, m [8][16] f32 (bf16 values), y f32 -> (m, y). Not causal: every
    token sees keys up to pos + 7"""
    m, y = m.copy().reshape(TOK, 16), y.copy().reshape(TOK, DT + 1, 64)
    kvv = bytes_bf16(np.asarray(kv).view(np.uint8))
    kbase = 16 * block
    hi7 = pos + TOK - 1 - kbase
    lo0 = pos - (win - 1) - kbase if win else -16
    if hi7 < 0 or lo0 > 15:
        return m.reshape(-1), y.reshape(-1)
    kb, vb = kvv[: 16 * DH], kvv[16 * DH :]
    K = {
        (d, h): split_t(kb[d * 128 + h * 64 :][:64])
        for d in range(DT)
        for h in range(2)
    }
    V = {}
    for d in range(DT):
        for h in range(2):
            v = vb[(h * DT + d) * 64 :][:64].reshape(8, 8).copy()  # [key][dim]
            v[np.arange(8) + 8 * h > hi7] = 0
            V[d, h] = split_t(v.T.reshape(-1))
    ones = T(ONES_TILE)
    for t in range(TOK):
        hi = pos + (t if causal else TOK - 1) - kbase
        lo = hi - (win - 1) if win else -16
        if hi < 0 or lo > 15:
            continue
        masked = not (lo <= 0 and hi >= 15)
        qt = qb[t * 2 * DT * 72 :][: 2 * DT * 72]
        Q = [
            (T(qt[(2 * d) * 72 :][:72]), T(qt[(2 * d + 1) * 72 :][:72]))
            for d in range(DT)
        ]
        acc = {k: np.zeros((8, 8), f32) for k in ("l0", "l1", "r0", "r1")}
        for d in range(DT):
            A, Al = Q[d]
            for side, h in (("l", 0), ("r", 1)):
                Bh, Bl = K[d, h]
                k = side + str(d % 2)
                for a, b in ((A, Bh), (A, Bl), (Al, Bh), (Al, Bl)):
                    acc[k] = mmaT(acc[k], a, b)
        l = hw_add(acc["l0"], acc["l1"]).reshape(-1)
        r = hw_add(acc["r0"], acc["r1"]).reshape(-1)
        ml, mr = half_bits(lo, hi, 0), half_bits(lo, hi, 1)
        lb, rb = bf(l).reshape(8, 8), bf(r).reshape(8, 8)
        if masked:
            lb = np.where(ml[None, :], lb, f32(LOWEST))
            rb = np.where(mr[None, :], rb, f32(LOWEST))
        rowmax = np.maximum(lb, rb).max(axis=1).astype(f32)
        old = m[t, :8].copy()
        grow = bf(hw_add(rowmax, -old))
        up = grow > STALE
        vmax = np.where(up, rowmax, old).astype(f32)
        m[t, :8] = vmax
        moved = bool(up.any())
        corr = bf(hw_add(old, -vmax))
        vm = rows8(vmax)
        P = []
        for accv, mk in ((l, ml), (r, mr)):
            da = hw_mac(accv, vm, 1.0, -1.0)
            e = exp_bf16(np.clip(bf(da), f32(-87.0), f32(88.0)))
            if masked:
                e = np.where(np.tile(mk, 8), e, f32(0))
            P.append(split_t(e.astype(f32)))
        if moved:
            c = rows8(exp_bf16(np.clip(corr, f32(-87.0), f32(88.0))))
            for d in range(DT + 1):
                a = y[t, d]
                hv = bf(a)
                lv = bf(hw_mac(a, hv, 1.0, -1.0))
                y[t, d] = hw_mac(hw_mul(hv, c), lv, c)
        (p0h, p0l), (p1h, p1l) = P
        for d in range(DT):
            a = y[t, d].reshape(8, 8)
            (v0h, v0l), (v1h, v1l) = V[d, 0], V[d, 1]
            for pa, vt in (
                (p0h, v0h),
                (p0h, v0l),
                (p0l, v0h),
                (p1h, v1h),
                (p1h, v1l),
                (p1l, v1h),
            ):
                a = mmaT(a, pa, vt)
            y[t, d] = a.reshape(-1)
        a = y[t, DT].reshape(8, 8)
        for pa in (p0h, p0l, p1h, p1l):
            a = mmaT(a, pa, ones)
        y[t, DT] = a.reshape(-1)
    return m.reshape(-1), y.reshape(-1)


def att_fin(y, m, sk):
    y = y.reshape(TOK, DT + 1, 64)
    m = m.reshape(TOK, 16)
    s = bytes_bf16(np.asarray(sk).view(np.uint8))
    ih, il = np.zeros((QH, TOK), f32), np.zeros((QH, TOK), f32)
    for t in range(TOK):
        d = np.maximum(bf(hw_add(s[:8], -m[t, :8])), f32(-87.0))
        e = exp_bf16(d)
        for h in range(QH):
            v = f32(1.0) / hw_add(np.array([y[t, DT, h * 8]]), np.array([e[h]]))[0]
            ih[h, t] = bf(np.array([v]))[0]
            il[h, t] = bf(hw_add(np.array([v]), np.array([-ih[h, t]])))[0]
    out = np.zeros(2 * QH * DT * 72, np.uint8)
    for h in range(QH):
        base = (h // 2) * 2 * 16 * 72 + (h % 2) * DT * 72
        vh, vl = rows8(ih[h]), rows8(il[h])
        for d in range(DT):
            g = y[:, d, h * 8 : h * 8 + 8].reshape(-1)
            hv = bf(g)
            lv = bf(hw_mac(g, hv, 1.0, -1.0))
            n = hw_mul(hv, vh)
            n = hw_mac(n, lv, vh)
            n = hw_mac(n, hv, vl)
            hb, lb, _, _ = split(n)
            out[base + d * 72 :][:72] = hb
            out[base + 16 * 72 + d * 72 :][:72] = lb
    return out


# ---------------------------------------------------------------- simulation with the device's rounding


import mx_gen as X

# the configuration value each operation family runs with
CFGS = {
    ("macyy", "mscyy", "mulyy", "macxx", "mscxx", "mulxx"): (60, 828),
    ("fadd",): (60,),
    ("macbfp", "mulbfp"): (780,),
}


class AttnSim(P.PlanSim, X.MxSim):
    def compute(self, op, v):
        k = op.sem[0]
        for fam, ok in CFGS.items():
            if k in fam and "acc" in v:
                assert int(v["acc"]) in ok, "%s with configuration %d" % (
                    op.text,
                    int(v["acc"]),
                )
        d = lambda n: op.it["ops"][n]  # noqa: E731
        f = lambda b: np.frombuffer(
            np.ascontiguousarray(b).tobytes(), np.float32
        )  # noqa: E731
        bfv = lambda b: bytes_bf16(np.asarray(b, np.uint8))  # noqa: E731
        if k in ("macyy", "mscyy"):
            r = hw_mac(
                f(v["acc1"]), bfv(v["s1"]), bfv(v["s2"]), 1.0 if k == "macyy" else -1.0
            )
            return [(op.sem[1], r.view(np.uint8), d("dst"))]
        if k in ("macxx", "mscxx"):
            acc = np.array(v["acc1"], np.uint8)
            r = hw_mac(
                f(acc[:128]),
                bfv(v["s1"][:64]),
                bfv(v["s2"][:64]),
                1.0 if k == "macxx" else -1.0,
            )
            acc[:128] = r.view(np.uint8)
            return [(op.sem[1], acc, d("dst"))]
        if k == "vsel16":
            a, b = (
                np.asarray(v[n][:64], np.uint8).view(np.uint16) for n in ("s1", "s2")
            )
            m = (int(v["sel"]) >> np.arange(32)) & 1
            return [
                (
                    op.sem[1],
                    np.where(m == 1, b, a).astype(np.uint16).view(np.uint8),
                    d("d"),
                )
            ]
        if k == "ldwi":
            p = int(v["ptr"]) + op.sem[3]
            return [
                (
                    op.sem[1],
                    int(self.mem[p : p + 4].view(np.int32)[0]) & 0xFFFFFFFF,
                    d("dst"),
                )
            ]
        if k == "ld128":
            p = int(v["ptr"]) + op.sem[3]
            return [
                (
                    op.sem[1],
                    np.concatenate([self.mem[p : p + 16], np.zeros(16, np.uint8)]),
                    d("dst"),
                )
            ]
        if k == "st128m":
            p = int(v["ptr"])
            self.mem[p : p + 16] = np.asarray(v["src"][:16], np.uint8)
            return [(op.sem[2], p + int(v["mod"]), d("ptr_out"))]
        if k == "ldxj":
            p = int(v["ptr"]) + int(v["dj"])
            return [(op.sem[1], self.mem[p : p + 64].copy(), d("dst"))]
        if k == "invsqrt":
            x = np.array([int(v["s0"]) & 0xFFFFFFFF], np.uint32).view(f32)
            return [(op.sem[1], int(invsqrt_model(x).view(np.uint32)[0]), d("d0"))]
        if k == "ext32":
            lanes = np.asarray(v["s1"][:64], np.uint8).view(np.uint32)
            return [(op.sem[1], int(lanes[op.sem[2]]), d("dst"))]
        if k == "clr":
            return [(op.sem[1], np.zeros(256, np.uint8), d("dst"))]
        if k == "st128":
            p = int(v["ptr"]) + op.sem[3]
            self.mem[p : p + 16] = np.asarray(v["src"][:16], np.uint8)
            return []
        if k == "mulxx":
            acc = np.zeros(256, np.uint8)
            acc[:128] = (
                (bfv(v["s1"][:64]) * bfv(v["s2"][:64])).astype(f32).view(np.uint8)
            )
            return [(op.sem[1], acc, d("dst"))]
        if k in ("macbfp", "mulbfp"):
            A, B = np.asarray(v["s1"], np.uint8), np.asarray(v["s2"], np.uint8)
            av = bfp16_decode(A[64:72], A[:64].view(np.int8)).reshape(8, 8)
            bv = bfp16_decode(B[64:72], B[:64].view(np.int8)).reshape(8, 8)
            acc = f(v["acc1"]).reshape(8, 8) if k == "macbfp" else np.zeros((8, 8), f32)
            r = mma(acc, av, bv, A[64:72].astype(np.int64), B[64:72].astype(np.int64))
            return [(op.sem[1], r.reshape(-1).view(np.uint8), d("dst"))]
        if k == "ldwm":
            p = int(v["ptr"])
            w = int(self.mem[p : p + 4].view(np.uint32)[0])
            return [
                (op.sem[1], w, d("dst")),
                (op.sem[2], p + int(v["mod"]), d("ptr_out")),
            ]
        if k == "eb128r":
            i = int(v["idx"]) & 3
            return [
                (
                    op.sem[1],
                    np.tile(np.asarray(v["s1"][16 * i : 16 * i + 16], np.uint8), 4),
                    d("dst"),
                )
            ]
        return super().compute(op, v)


# ---------------------------------------------------------------- att_init


def ld_w_i(w, p, imm):
    return Op(
        "VLDA_dmw_lda_w_idx_imm",
        f"vlda {w}, [{p}, #{imm}]",
        [(p, "ptr")],
        [(w, "dst")],
        ("ldw32i", w, p, imm),
    )


itin.TABLE.setdefault(
    "VLDA_dmw_lda_w_idx_imm",
    (
        "II_VLDA_dmw_lda_w_idx_imm",
        "lda",
        {"dst": 7, "ptr": 1, "imm": 1},
        {},
        [("AGUA__AGI_I", 0), ("DM_ADA", 1), ("QEY_WA_L0_PORT", 6)],
        5,
    ),
)


def init_items(entry=()):
    """p0 = sinks, p1 = m, p2 = y: m[t] = the 8 sinks twice; y = 0. entry: ops first"""
    pre = [
        *entry,
        movxm("r2", 12, True),
        movxm("r3", 0, True),
        ld_w_i("wl0", "p0", 0),
        vshuffle("x1", "x0", "x0", "r2"),  # [s s 0 0] in 128-bit pieces
        *[P.st_w_i("wl1", "p1", 32 * t) for t in range(TOK)],
        P.vbcst32("x2", "r3"),
        *P.loop_setup("ai", TOK * (DT + 1) * 64 * 4 // 512, KEY),
    ]
    body = [sm_gen.vst_x("x2", "p2") for _ in range(8)]
    return [*schedule(pre), P.Loop(schedule(body), "ai")]


def sim_init(seed=0):
    rng = np.random.default_rng(seed)
    sk = np.concatenate(
        [
            bf16_bytes(rng.standard_normal(8).astype(f32)).view(np.uint16),
            np.zeros(8, np.uint16),
        ]
    )
    mem = np.full(1 << 16, 0xAB, np.uint8)
    S, M, Y = 0x1000, 0x2000, 0x3000
    mem[S : S + 32] = sk.view(np.uint8)
    bundles = []
    for it in init_items():
        bundles += (
            it.body * (TOK * (DT + 1) * 64 * 4 // 512)
            if isinstance(it, Q.Loop)
            else [it]
        )
    AttnSim(mem, dict(p0=S, p1=M, p2=Y)).run2(bundles)
    m, y = att_init(sk)
    bad_m = np.flatnonzero(mem[M : M + 256] != bf16_bytes(m))
    bad_y = np.flatnonzero(mem[Y : Y + 4 * y.size] != y.view(np.uint8))
    return np.concatenate([bad_m, bad_y + 256])


# ---------------------------------------------------------------- 1 / x with the divide step


itin.TABLE.setdefault(
    "DIVS",
    (
        "II_DIVS",
        "alu",
        {"d0": 1, "sd_out": 1, "sd": 1, "s0": 1, "s1": 1},
        {},
        [("L_RM_PORT", 0), ("L_WM_PORT", 0)],
        None,
    ),
)


def divs(rem, b):
    """one step of restoring division: (rem:r31) <<= 1, then r31's low bit = rem >= b and rem -= b when set;
    r31 holds the dividend's bits and gathers the quotient"""
    return Op(
        "DIVS",
        f"divs {rem}, r31, {rem}, {b}",
        [("r31", "sd"), (rem, "s0"), (b, "s1")],
        [(rem, "d0"), ("r31", "sd_out")],
        ("divs", rem, b),
    )


def fdiv1_divs_ops(K, out, x, t):
    """out = the rounded 1 / x, x a positive normal float: 24 divide steps of 2^47 / mantissa. t: 3 temps."""
    m, r, u = t
    q = "r31"
    ops = [
        P.a2("and", m, x, K(0x7FFFFF)),
        P.a2("or", m, m, K(0x800000)),
        P.a2("or", r, K(0x800000), K(0x800000)),
        P.a2("and", q, K(0), K(0)),
    ]
    ops += [divs(r, m) for _ in range(24)]
    ops += [
        P.a2("add", u, r, r),
        P.a2("ltu", P.SEL, m, u),
        P.a2("eq", u, u, m),
        P.a2("and", r, q, K(1)),
        P.a2("and", u, u, r),
        P.a2("or", u, u, P.SEL),
        P.a2("add", q, q, u),
        P.a2("lshl", u, q, K(-24)),
        P.a2("sub", r, K(0), u),
        P.a2("lshl", q, q, r),
        P.a2("lshl", m, x, K(-23)),
        P.a2("sub", out, K(253), m),
        P.a2("add", out, out, u),
        P.a2("sub", m, K(254), m),
        P.a2("lshl", out, out, K(23)),
        P.a2("and", q, q, K(0x7FFFFF)),
        P.a2("or", out, out, q),
        P.a2("lshl", m, m, K(23)),
        P.a2("and", u, x, K(0x7FFFFF)),
        P.a1("eqz", P.SEL, u),
        P.sel(out, m, out),
    ]
    return ops


# ---------------------------------------------------------------- exp_bf16 on 64 lanes

CFG_BF = "r0"  # 828: 64 bf16 x bf16 elementwise into f32
EXP_K = {  # bf16 bits, as b8_common.h's exp_bf16
    "l2h": 0x3FB9,
    "l2l": 0xBB2C,
    "rb": 0x4B40,
    "nrb": 0xCB40,
    "p1": 0xBF31,
    "p2": 0x3E78,
    "p3": 0x3D61,
}


def exp_consts(at):
    """the constants as 64-byte broadcasts on the stack from sp offset at (downwards); returns their offsets"""
    offs = {k: at - 64 * i for i, k in enumerate(EXP_K)}
    ops = []
    for i, (k, v) in enumerate(EXP_K.items()):
        r, x = "r%d" % (2 + i % 4), "x%d" % (2 + i % 4)
        ops += [movxm(r, v), vbcst16(x, r), Q.st_sp(x, offs[k])]
    return offs, ops


def ldk(offs, k, y="y1"):
    a, b = sm_gen.yx(y)
    return [Q.ld_sp(a, offs[k]), Q.ld_sp(b, offs[k])]


def vmov_x(x, bm):
    return Op(
        "VMOV_alu_mv_mv_x_eXe_eBM",
        f"vmov {x}, {bm}",
        [(bm, "src")],
        [(x, "dst")],
        ("mov", x, bm),
    )


itin.TABLE.setdefault(
    "VMOV_alu_mv_mv_x_eXe_eBM",
    (
        "II_VMOV_alu_mv_mv_x_eXe_eBMLL",
        "mv",
        {"dst": 2, "src": 1},
        {"dst": "MV_Bypass", "src": "NoBypass"},
        [],
        None,
    ),
)


def shift_ops(t0, t1):
    """s0 = 7, s1 = 0: exp_ops' upshift; t0, t1 scalar temps"""
    return [
        movxm(t0, 7, True),
        movxm(t1, 0, True),
        P.mov_p("s0", t0),
        P.mov_p("s1", t1),
    ]


def exp_ops(offs, x, ones, k, n, r, r2, dmA, dmB, modes):
    """64 lanes: y register r = e^x (x a y of bf16); k, n, r2 temp ys, dmA / dmB temp accumulators.
    modes: registers holding vshuffle 2 (T16_32x2_lo); needs shift_ops first"""
    yy = lambda d, a, b: sm_gen.vmul_yy(d, a, b, CFG_BF)  # noqa: E731
    mac = lambda d, acc, a, b: sm_gen.vmac_yy(d, acc, a, b, CFG_BF)  # noqa: E731
    msc = lambda d, acc, a, b: Q.vmsc_yy(d, acc, a, b, CFG_BF)  # noqa: E731
    lo, hi = "cml" + dmA[2:], "cmh" + dmA[2:]

    def conv(y, dm):
        a, b = sm_gen.yx(y)
        return [
            sm_gen.vconv_tox(a, "cml" + dm[2:]),
            sm_gen.vconv_tox(b, "cmh" + dm[2:]),
        ]

    na, nb = sm_gen.yx(n)
    bm = Q.bm4(dmA)
    ops = ldk(offs, "l2h", k) + [yy(dmA, x, k)]
    ops += ldk(offs, "l2l", k) + [mac(dmA, dmA, x, k)]
    ops += ldk(offs, "rb", k) + [mac(dmA, dmA, ones, k)]
    ops += ldk(offs, "nrb", k) + [mac(dmB, dmA, ones, k)]
    ops += ldk(offs, "l2h", k) + [msc(dmB, dmB, x, k)]
    ops += ldk(offs, "l2l", k) + [msc(dmB, dmB, x, k)]
    # n: the low halves of biased's f32 bits, then n << 7 through an upshift and back
    ops += [vmov_x(na, bm[0]), vmov_x(nb, bm[1]), vshuffle(na, na, nb, modes)]
    ka, kb = sm_gen.yx(k)
    ops += [vmov_x(ka, bm[2]), vmov_x(kb, bm[3]), vshuffle(nb, ka, kb, modes)]
    ops += [X.vups(lo, na), X.vups(hi, nb), X.vsrs(na, lo), X.vsrs(nb, hi)]
    ops += conv(r, dmB)
    ops += [yy(dmB, r, r)] + conv(r2, dmB)
    ops += ldk(offs, "p1", k) + [yy(dmA, r, k), mac(dmA, dmA, ones, ones)]
    ops += ldk(offs, "p2", k) + [mac(dmA, dmA, r2, k)]
    ops += [yy(dmB, r2, r)] + conv(r2, dmB)
    ops += ldk(offs, "p3", k) + [msc(dmA, dmA, r2, k)]
    ra, rb = sm_gen.yx(r)
    ops += conv(r, dmA) + [X.v16("add", ra, ra, na), X.v16("add", rb, rb, nb)]
    return ops


def sim_exp(seed=0):
    """exp_ops against exp_bf16 on 64 random bf16 in [-87, 88]"""
    rng = np.random.default_rng(seed)
    x = bf(rng.uniform(-87, 88, 64).astype(f32))
    offs, cst = exp_consts(-64)
    ops = (
        cst
        + shift_ops("r12", "r13")
        + [movxm(CFG_BF, 828), movxm("r6", 0x3F80), movxm("r7", 2, True)]
    )
    ops += [
        vbcst16("x10", "r6"),
        vbcst16("x11", "r6"),
        Q.ld_sp("x0", -1024),
        Q.ld_sp("x1", -960),
    ]
    ops += exp_ops(offs, "y0", "y5", "y1", "y2", "y3", "y4", "dm1", "dm2", "r7")
    ops += [Q.st_sp("x6", -1024), Q.st_sp("x7", -960)]
    mem = np.zeros(1 << 16, np.uint8)
    SP = 0x8000
    mem[SP - 1024 : SP - 896] = bf16_bytes(x)
    AttnSim(mem, dict(sp=SP)).run2(schedule(ops))
    got = mem[SP - 1024 : SP - 896].view(np.uint16)
    return np.flatnonzero(got != bf16_bytes(exp_bf16(x)).view(np.uint16))


# ---------------------------------------------------------------- att_fin

for _k, _v in {
    "LDA_dms_lda_pstm_nrm": (
        "II_LDA_dms_lda_pstm_nrm",
        "lda",
        {"dst": 7, "ptr_out": 1, "ptr": 1, "mod": 1},
        {},
        [
            ("AGUA__AGI_I", 0),
            ("AGUA__AGU_C1", 0),
            ("AGUA__AG_P", 0),
            ("M_RA_PORT", 0),
            ("DM_ADA", 1),
        ]
        + [
            (port, 6)
            for port in (
                "DC_WM_PORT",
                "DJ_WM_PORT",
                "DN_WM_PORT",
                "M_WM_PORT",
                "P_WM_PORT",
                "QEY_WA_L0_PORT",
                "R_WA_PORT",
            )
        ],
        5,
    ),
    "VEXTBCST_128_vec_extract_broadcast_r": (
        "II_VEXTBCST_128_vec_extract_broadcast_r",
        "mv",
        {"dst": 2, "s1": 1, "idx": 1},
        {"dst": "MV_Bypass", "s1": "MV_Bypass", "idx": "NoBypass"},
        [("L_RM_PORT", 0)],
        None,
    ),
    "VLDA_dmx_lda_x_idx_imm": (
        "II_VLDA_dmx_lda_x_idx_imm",
        "lda",
        {"dst": 7, "ptr": 1, "imm": 1},
        {},
        [("AGUA__AGI_I", 0), ("DM_ADA", 1), ("QEY_WA_L0_PORT", 6)],
        5,
    ),
}.items():
    itin.TABLE.setdefault(_k, _v)

YT = (DT + 1) * 64  # a token's y, f32
FIN = {  # stack: sp offsets of the scratch arrays
    "den": -768,
    "s": -1024,
    "v": -1280,
    "iht": -1408,
    "ilt": -1536,
    "mi": -1600,
}
FIN_FRAME = 1664 + 64  # the scratch, then the saved registers below it


def lda_m(r, p, m):
    return Op(
        "LDA_dms_lda_pstm_nrm",
        f"lda {r}, [{p}], {m}",
        [(p, "ptr"), (m, "mod")],
        [(r, "dst"), (p, "ptr_out")],
        ("ldwm", r, p),
    )


def vextbcst128_r(d, s1, idx):
    return Op(
        "VEXTBCST_128_vec_extract_broadcast_r",
        f"vextbcst.128 {d}, {s1}, {idx}",
        [(s1, "s1"), (idx, "idx")],
        [(d, "dst")],
        ("eb128r", d, s1),
    )


def mem_after(stores, loads, name):
    """the loads read memory the stores write: a pseudo register orders them (the scheduler tracks registers
    only), written when a store's data reaches memory"""
    for o in stores:
        o.writes = o.writes + [(name, "mem_w")]
        o.it = dict(o.it, ops=dict(o.it["ops"], mem_w=(o.it["mem"] or 1) + 1))
    for o in loads:
        o.reads = o.reads + [(name, "mem_r")]
        o.it = dict(o.it, ops=dict(o.it["ops"], mem_r=1))
    return stores, loads


def fin_a_ops(offs):
    """d = max(sink - m, -87), e = e^d, s = denominator + e, for (token, head) in 64 lanes [token][head];
    s to the stack. p0 = y, p1 = m, p2 = sinks."""
    yy = lambda d, a, b: sm_gen.vmul_yy(d, a, b, CFG_BF)  # noqa: E731
    ops = [
        movxm(CFG_BF, 828),
        movxm("r1", 60, True),
        movxm("r6", 0x3F80),
        movxm("r7", 2, True),
        movxm("r9", 12, True),
        movxm("r10", 8, True),
        movxm("r11", 0xC2AE),
        *shift_ops("r12", "r13"),
        vbcst16("x10", "r6"),
        vbcst16("x11", "r6"),
        # the sinks for every token: [s s 0 0], then [s s s s] in 128-bit pieces
        ld_w_i("wl0", "p2", 0),
        vshuffle("x1", "x0", "x0", "r9"),
        vshuffle("x2", "x1", "x1", "r9"),
        vshuffle("x3", "x1", "x1", "r9"),
        # m's first 8 of each token's 16
        Q.vlda_xp("x4", "p1"),
        Q.vlda_xp("x5", "p1"),
        Q.vlda_xp("x6", "p1"),
        Q.vlda_xp("x7", "p1"),
        vshuffle("x8", "x4", "x5", "r10"),
        vshuffle("x9", "x6", "x7", "r10"),
        yy("dm1", "y1", "y5"),
        yy("dm2", "y4", "y5"),
        P.vfadd("sub", "dm3", "dm1", "dm2", "r1"),
        sm_gen.vconv_tox("x0", "cml3"),
        sm_gen.vconv_tox("x1", "cmh3"),
        vbcst16("x2", "r11"),
        sm_gen.vmax("x0", "x0", "x2"),
        sm_gen.vmax("x1", "x1", "x2"),
    ]
    ops += exp_ops(offs, "y0", "y5", "y1", "y2", "y3", "y4", "dm1", "dm2", "r7")
    ops += [yy("dm4", "y3", "y5")]
    # the denominators, lane h * 8 of each token's last y tile
    ops += [
        P.mov_p("p4", "p0"),
        movxm("m0", 2048),
        P.padd_m("p4", "m0"),
        movxm("m1", 32),
        movxm("m2", YT * 4 - 7 * 32),
        *P.ptr_ops("p5", FIN["den"], "m3"),
    ]
    stores = []
    for i in range(TOK * QH):
        r = "r%d" % (20 + i % 6)
        stores.append(P.st_p(r, "p5"))
        ops += [lda_m(r, "p4", "m1" if i % 8 < 7 else "m2"), stores[-1]]
    loads = [P.ld_bm_sp(bm, FIN["den"] + 64 * q) for q, bm in enumerate(Q.bm4("dm1"))]
    mem_after(stores, loads, "mem_den")
    ops += loads
    ops += [P.vfadd("add", "dm2", "dm1", "dm4", "r1")]
    ops += [P.st_bm_sp(bm, FIN["s"] + 64 * q) for q, bm in enumerate(Q.bm4("dm2"))]
    return ops


def fin_b():
    """1 / s for the 64 lanes: (setup, one lane)"""
    K = P.Pool(["r%d" % i for i in range(2, 16)])
    body = [P.lda_p("r21", "p6")]
    body += fdiv1_divs_ops(K, "r20", "r21", ["r22", "r23", "r24"])
    body += [P.st_p("r20", "p7")]
    setup = P.ptr_ops("p6", FIN["s"]) + P.ptr_ops("p7", FIN["v"], "m1")
    return K.setup() + setup, body


def fin_c_ops():
    """ih = bf16(v), il = bf16(v - ih), as [head][token]; the -I tile's mantissas"""
    yy = lambda d, a, b: sm_gen.vmul_yy(d, a, b, CFG_BF)  # noqa: E731
    ops = [
        movxm(CFG_BF, 828),
        movxm("r1", 60, True),
        movxm("r2", 52, True),
        movxm("r3", 53, True),
        *[P.ld_bm_sp(bm, FIN["v"] + 64 * q) for q, bm in enumerate(Q.bm4("dm1"))],
        sm_gen.vconv_tox("x0", "cml1"),
        sm_gen.vconv_tox("x1", "cmh1"),
        yy("dm2", "y0", "y5"),
        P.vfadd("sub", "dm3", "dm1", "dm2", "r1"),
        sm_gen.vconv_tox("x2", "cml3"),
        sm_gen.vconv_tox("x3", "cmh3"),
        vshuffle("x4", "x0", "x1", "r2"),
        vshuffle("x5", "x0", "x1", "r3"),
        vshuffle("x6", "x2", "x3", "r2"),
        vshuffle("x7", "x2", "x3", "r3"),
        Q.st_sp("x4", FIN["iht"]),
        Q.st_sp("x5", FIN["iht"] + 64),
        Q.st_sp("x6", FIN["ilt"]),
        Q.st_sp("x7", FIN["ilt"] + 64),
        # -I: -1 on the diagonal (lanes 9 i)
        movxm("r4", 0, True),
        movxm("r5", 255, True),
        Q.vbcst8("x8", "r4"),
        Q.vbcst8("x9", "r5"),
        movxm("r16", 0x08040201),
        movxm("r17", 0x80402010),
        X.vsel8("x8", "x8", "x9", "r17:r16"),
        Q.st_sp("x8", FIN["mi"]),
    ]
    return ops


ZT = FIN["mi"] - 64  # a zero tile's mantissas, below the -I tile's


def fin_d():
    """o_proj's x, a (head pair, limb) a trip: the pair's 16 tiles [head][dim tile] of [8 tokens][8 dims] into one
    stream. A tile: g = y's 8 dims of the head for the 8 tokens, n = (g hi + g lo) ih + g hi il, hi its bfp16 and
    the pushed tile n - hi T: T a zero tile on the hi trips (n itself), -I on the lo trips (n - hi).
    (setup, one trip); r12 the trip, p6 the next stream, p0 = y."""
    yy = lambda d, a, b: sm_gen.vmul_yy(d, a, b, CFG_BF)  # noqa: E731
    mac = lambda d, acc, a, b: sm_gen.vmac_yy(d, acc, a, b, CFG_BF)  # noqa: E731
    msc = lambda d, acc, a, b: Q.vmsc_yy(d, acc, a, b, CFG_BF)  # noqa: E731
    a2, a1 = P.a2, P.a1
    body = [
        P.mov_p("p2", "p6"),
        P.padd_m("p6", "m4"),
        movxm("r26", 0, True),
        # pair = trip >> 1: y + 64 pair, the ih / il block of heads 4 (pair >> 1) .., pieces 2 (pair & 1) ..
        a2("lshl", "r20", "r12", "r13"),
        a2("lshl", "r21", "r20", "r14"),
        P.movs("m5", "r21"),
        P.mov_p("p3", "p0"),
        P.padd_m("p3", "m5"),
        a2("lshl", "r22", "r20", "r13"),
        a2("lshl", "r22", "r22", "r14"),
        P.movs("m5", "r22"),
        *P.ptr_ops("p4", FIN["iht"], "m3"),
        P.padd_m("p4", "m5"),
        a2("and", "r23", "r20", "r15"),
        a2("add", "r23", "r23", "r23"),
        P.addi("r24", "r23", 1),
        # T: the zero tile on even trips, -I on odd
        a2("and", "r25", "r12", "r15"),
        a2("lshl", "r28", "r25", "r19"),
        P.movs("m5", "r28"),
        *P.ptr_ops("p7", ZT, "m3"),
        P.padd_m("p7", "m5"),
        Q.vlda_xp("x5", "p7"),
        a2("mul", "r29", "r25", "r18"),
        Q.Op(
            "MOV_alu_mv_mv_mv_e_mv_r_to_el",
            "mov el5, r29",
            [("r29", "src"), ("e5", "old")],
            [("e5", "dst")],
            ("eseth", 5, "l"),
        ),
        Q.Op(
            "MOV_alu_mv_mv_mv_e_mv_r_to_eh",
            "mov eh5, r29",
            [("r29", "src"), ("e5", "old")],
            [("e5", "dst")],
            ("eseth", 5, "h"),
        ),
        P.addi("r12", "r12", 1),
    ]
    for op in body[-3:-1]:
        op.it = dict(op.it, ops=dict(op.it["ops"], old=1))
    for hh, idx in ((0, "r23"), (1, "r24")):
        body += [
            (
                Q.vlda_xi("x2", "p4", 0)
                if hasattr(Q, "vlda_xi")
                else _vlda_xi("x2", "p4", 0)
            )
        ]
        body += [vextbcst128_r("x0", "x2", idx), vextbcst128_r("x1", "x2", idx)]
        body += [vshuffle("x8", "x0", "x1", "r2"), vshuffle("x9", "x0", "x1", "r3")]
        body += [_vlda_xi("x2", "p4", -128)]
        body += [vextbcst128_r("x0", "x2", idx), vextbcst128_r("x1", "x2", idx)]
        body += [vshuffle("x6", "x0", "x1", "r2"), vshuffle("x7", "x0", "x1", "r3")]
        body += [P.mov_p("p5", "p3")] + ([P.padd_m("p5", "m1")] if hh else [])
        for d in range(DT):
            for half, (q0, q1) in enumerate((("bmll1", "bmlh1"), ("bmhl1", "bmhh1"))):
                for j, w in enumerate(("wl0", "wh0", "wl1", "wh1")):
                    t = 4 * half + j
                    body += [P.ld_w_m(w, "p5", "m6" if t < 7 else "m7")]
                body += [sm_gen.vmov_bm(q0, "x0"), sm_gen.vmov_bm(q1, "x1")]
            body += [sm_gen.vconv_tox("x2", "cml1"), sm_gen.vconv_tox("x3", "cmh1")]
            body += [msc("dm2", "dm1", "y1", "y5")]
            body += [sm_gen.vconv_tox("x0", "cml2"), sm_gen.vconv_tox("x1", "cmh2")]
            body += [
                yy("dm3", "y1", "y4"),
                mac("dm3", "dm3", "y0", "y4"),
                mac("dm3", "dm3", "y1", "y3"),
            ]
            body += [
                sm_gen.vconv_bfp("ex4", "dm3"),
                sm_gen.vmac_bfp("dm4", "dm3", "ex4", "ex5", "r11"),
            ]
            body += [P.push_conv("dm4"), P.flush_conv()]
    setup = [
        movxm(CFG_BF, 828),
        movxm("r11", 780),
        movxm("r2", 52, True),
        movxm("r3", 53, True),
        movxm("r12", 0, True),
        movxm("r13", -1, True),
        movxm("r14", 6, True),
        movxm("r15", 1, True),
        movxm("r18", 0x85858585),
        movxm("r19", 6, True),
        P.mov_p("p6", "p3"),
        movxm("m4", 1152),
        movxm("m1", 32),
        movxm("m6", YT * 4),
        movxm("m7", 256 - 7 * YT * 4),
        movxm("r6", 0x3F80),
        vbcst16("x10", "r6"),
        vbcst16("x11", "r6"),
        movxm("r7", 0, True),
        Q.vbcst8("x4", "r7"),
        Q.st_sp("x4", ZT),
    ]
    return setup, body


def _vlda_xi(x, p, imm):
    return Op(
        "VLDA_dmx_lda_x_idx_imm",
        f"vlda {x}, [{p}, #{imm}]",
        [(p, "ptr")],
        [(x, "dst")],
        ("ldxi", x, p, imm),
    )


def fin_items(entry=()):
    offs, cst = exp_consts(-64)
    b_setup, b = fin_b()
    d_setup, d = fin_d()
    return [
        *schedule(list(entry) + cst + fin_a_ops(offs)),
        *schedule(b_setup + P.loop_setup("fb", TOK * QH, KEY)),
        P.Loop(schedule(b), "fb"),
        *schedule(fin_c_ops() + d_setup + P.loop_setup("fd", 8, KEY)),
        P.Loop(schedule(d), "fd"),
    ]


def fin_bundles():
    out = []
    for it in fin_items():
        if isinstance(it, Q.Loop):
            out += it.body * {"fb": TOK * QH, "fd": 8}[it.tag]
        elif not isinstance(it, str):
            out.append(it)
    return out


def fin_inputs(seed=0):
    """y as a block pass leaves it, m within reach of the sinks"""
    rng = np.random.default_rng(seed)
    y = (rng.standard_normal((TOK, DT + 1, 64)) * 3).astype(f32)
    den = np.abs(rng.standard_normal((TOK, QH)) * 4 + 1).astype(f32)
    y[:, DT] = np.repeat(den, 8, axis=1)
    sk = np.concatenate(
        [
            bf16_bytes(rng.normal(0, 2, 8).astype(f32)).view(np.uint16),
            np.zeros(8, np.uint16),
        ]
    )
    m = np.tile(
        np.concatenate([bf(rng.normal(0, 3, 8).astype(f32)), np.zeros(8, f32)]), TOK
    ).astype(f32)
    return y.reshape(-1), m, sk


def sim_fin(seed=0):
    y, m, sk = fin_inputs(seed)
    mem = np.zeros(1 << 17, np.uint8)
    Y, M, S, O, SP = 0x1000, 0x6000, 0x6200, 0x7000, 0xE000
    mem[Y : Y + y.size * 4] = y.view(np.uint8)
    mem[M : M + 256] = bf16_bytes(m)
    mem[S : S + 32] = sk.view(np.uint8)
    AttnSim(mem, dict(p0=Y, p1=M, p2=S, p3=O, sp=SP)).run2(fin_bundles())
    want = att_fin(y, m, sk)
    return np.flatnonzero(mem[O : O + want.size] != want)


# ---------------------------------------------------------------- att_q

CFG_Q = "r0"  # 828: 32 lanes of x operands into f32
for _k, _v in {
    "VMUL_f_vmul_bf_vmul_bf_core_X_X": (
        "II_VMUL_f_vmul_bf_vmul_bf_core_X_X",
        "vec",
        {"dst": 6, "s1": 1, "s2": 1, "acc": 1, "srFPFlags": 7, "crFPMask": 7},
        {},
        [],
        None,
    ),
    "VMSC_f_vmac_bf_vmul_bf_core_X_X": (
        "II_VMSC_f_vmac_bf_vmul_bf_core_X_X",
        "vec",
        {
            "dst": 6,
            "acc1": 4,
            "s1": 1,
            "s2": 1,
            "acc": 1,
            "srFPFlags": 7,
            "crFPMask": 7,
        },
        {
            "dst": "NoBypass",
            "acc1": "VEC_Bypass",
            "s1": "NoBypass",
            "s2": "NoBypass",
            "acc": "NoBypass",
        },
        [],
        None,
    ),
    "VLDB_dmw_ldb_idx_imm": (
        "II_VLDB_dmw_ldb_idx_imm",
        "ldb",
        {"dst": 7, "ptr": 1, "imm": 1},
        {},
        [("QEY_WB_L0_PORT", 6)],
        5,
    ),
}.items():
    itin.TABLE.setdefault(_k, _v)


def xx(kind, d, s1, s2, acc=None):
    """32-lane bf16 mul / mac / msc into d's low half"""
    name = {
        "mul": "VMUL_f_vmul_bf_vmul_bf_core_X_X",
        "mac": "VMAC_f_vmac_bf_vmul_bf_core_X_X",
        "msc": "VMSC_f_vmac_bf_vmul_bf_core_X_X",
    }[kind]
    if kind == "mul":
        return Op(
            name,
            f"vmul.f {d}, {s1}, {s2}, {CFG_Q}",
            [(s1, "s1"), (s2, "s2"), (CFG_Q, "acc")],
            [(d, "dst")],
            ("mulxx", d, s1, s2),
        )
    return Op(
        name,
        f"v{kind}.f {d}, {acc}, {s1}, {s2}, {CFG_Q}",
        [(acc, "acc1"), (s1, "s1"), (s2, "s2"), (CFG_Q, "acc")],
        [(d, "dst")],
        (kind + "xx", d, acc, s1, s2),
    )


def ldb_w_i(w, p, imm):
    return Op(
        "VLDB_dmw_ldb_idx_imm",
        f"vldb {w}, [{p}, #{imm}]",
        [(p, "ptr")],
        [(w, "dst")],
        ("ldw32i", w, p, imm),
    )


CFG_B = "r5"  # 780: bfp16 MAC


def split_push(ex, dm, dlo):
    """dm's f32 tile as two bfp16 limbs into the push stream (hi = bfp16(dm), lo = bfp16(dm - hi))"""
    return [
        sm_gen.vconv_bfp(ex, dm),
        sm_gen.vmac_bfp(dlo, dm, ex, "ex4", CFG_B),
        sm_gen.push(ex),
        sm_gen.flush(),
        P.push_conv(dlo),
        P.flush_conv(),
    ]


Q_SPILL = -64  # h' spills, 8 x below it
Q_FRAME = 512 + 64


class Ring:
    """registers handed out oldest-freed first, so a rewrite lands as late as possible"""

    def __init__(self, regs):
        self.free = list(regs)

    def get(self):
        return self.free.pop(0)

    def put(self, *regs):
        self.free += regs


def q_body():
    """one token: q rows + bias, RoPE, 1/8, then the 8 dim tiles' two limbs into the stream. x n holds 16 dims of a
    head pair, [h | h + 1]; a shuffle of two such registers picks a tile's 128-bit pieces. h' waits on the stack
    while the stream takes the l' tiles."""
    X_ = Ring(["x1", "x3", "x5", "x6", "x7", "x8", "x9"])
    D = Ring(["dm0", "dm1", "dm2", "dm3", "dm4"])
    ops, nld = [], [0]

    def ld(w, p, imm):
        nld[0] += 1
        return (ld_w_i if nld[0] % 2 else ldb_w_i)(w, p, imm)

    def pair(p, off):
        x = X_.get()
        return x, [ld("wl" + x[1:], p, off), ld("wh" + x[1:], p, off + 128)]

    def rnd(dm):
        x = X_.get()
        D.put(dm)
        return x, [sm_gen.vconv_tox(x, "cml" + dm[2:])]

    def tiles(src):
        out = []
        for mode in ("r8", "r9"):
            dt = D.get()
            for half, (a, b) in (("l", src[:2]), ("h", src[2:])):
                x = X_.get()
                out += [
                    vshuffle(x, a, b, mode),
                    sm_gen.vconv_toacc("cm%s%s" % (half, dt[2:]), x),
                ]
                X_.put(x)
            ex, du = X_.get(), D.get()
            out += split_push("ex" + ex[1:], dt, du)
            X_.put(ex)
            D.put(dt, du)
        X_.put(*src)
        return out

    spills = {}
    for k in range(2):
        ops += [
            ld("wl10", "p4", 32 * k),
            ld("wh10", "p4", 32 * k),
            ld("wl11", "p5", 32 * k),
            ld("wh11", "p5", 32 * k),
        ]
        lp = []
        for hp in range(4):
            pq, pb = ("p0", "p6") if hp < 2 else ("p3", "p7")
            off = (2 * (hp % 2) - 2) * 128
            vals = []
            for kk in (k, k + 2):
                q, lq = pair(pq, off + 32 * kk)
                b, lb = pair(pb, off + 32 * kk)
                dm = D.get()
                ops += lq + lb + [xx("mul", dm, q, "x0"), xx("mac", dm, b, "x0", dm)]
                X_.put(q, b)
                v, o = rnd(dm)
                ops += o
                vals.append(v)
            a, c = vals
            dl, dh = D.get(), D.get()
            ops += [
                xx("mul", dl, a, "x10"),
                xx("msc", dl, c, "x11", dl),
                xx("mul", dh, c, "x10"),
                xx("mac", dh, a, "x11", dh),
            ]
            X_.put(a, c)
            l, o1 = rnd(dl)
            h, o2 = rnd(dh)
            ops += o1 + o2
            d1, d2 = D.get(), D.get()
            ops += [xx("mul", d1, l, "x2"), xx("mul", d2, h, "x2")]
            X_.put(l, h)
            l2, o1 = rnd(d1)
            h2, o2 = rnd(d2)
            ops += o1 + o2
            st = Q.st_sp(h2, Q_SPILL - 64 * (4 * k + hp))
            spills[(k, hp)] = st
            ops += [st]
            X_.put(h2)
            lp.append(l2)
        ops += tiles(lp)
    for k in range(2):
        hs = []
        for hp in range(4):
            x = X_.get()
            ldo = Q.ld_sp(x, Q_SPILL - 64 * (4 * k + hp))
            mem_after([spills[(k, hp)]], [ldo], "mem_q%d%d" % (k, hp))
            ops += [ldo]
            hs.append(x)
        ops += tiles(hs)
    ops += [
        P.padd_m("p0", "m1"),
        P.padd_m("p3", "m1"),
        P.padd_m("p4", "m2"),
        P.padd_m("p5", "m2"),
    ]
    return ops


def q_items(entry=()):
    """p0 = q rows, p1 = rw, p2 = q tiles. entry: ops first"""
    pre = [
        *entry,
        movxm(CFG_Q, 828),
        movxm("r1", 0x3F80),
        movxm("r2", 0x3E00),
        vbcst16("x0", "r1"),
        vbcst16("x2", "r2"),
        movxm("r6", 0, True),
        movxm("r7", 255, True),
        Q.vbcst8("x8", "r6"),
        Q.vbcst8("x9", "r7"),
        movxm("r16", 0x08040201),
        movxm("r17", 0x80402010),
        X.vsel8("x4", "x8", "x9", "r17:r16"),
        movxm("r18", 0x85858585),
        X.eset_half(4, "l", "r18"),
        X.eset_half(4, "h", "r18"),
        movxm(CFG_B, 780),
        movxm("r8", 8, True),
        movxm("r9", 9, True),
        movxm("r26", 0, True),
        movxm("m0", 256),
        P.padd_m("p0", "m0"),
        P.mov_p("p3", "p0"),
        movxm("m0", 512),
        P.padd_m("p3", "m0"),
        P.mov_p("p4", "p1"),
        P.mov_p("p5", "p1"),
        P.padd_m("p5", "m0"),
        P.mov_p("p6", "p1"),
        movxm("m0", 1280),
        P.padd_m("p6", "m0"),
        P.mov_p("p7", "p1"),
        movxm("m0", 1792),
        P.padd_m("p7", "m0"),
        movxm("m1", 1024),
        movxm("m2", 64),
        *P.loop_setup("aq", TOK, KEY),
    ]
    return [*schedule(pre), P.Loop(schedule(q_body()), "aq")]


def sim_q(seed=0):
    rng = np.random.default_rng(seed)
    qr = bf(rng.normal(0, 2, TOK * QH * DH).astype(f32))
    rw = bf(
        np.concatenate(
            [rng.uniform(-1, 1, 2 * TOK * 32), rng.normal(0, 0.5, QH * DH)]
        ).astype(f32)
    )
    mem = np.zeros(1 << 16, np.uint8)
    QR, RW, QB, SP = 0x1000, 0x3000, 0x4000, 0xE000
    mem[QR : QR + qr.size * 2] = bf16_bytes(qr)
    mem[RW : RW + rw.size * 2] = bf16_bytes(rw)
    out = []
    for it in q_items():
        if isinstance(it, Q.Loop):
            out += it.body * TOK
        elif not isinstance(it, str):
            out.append(it)
    AttnSim(mem, dict(p0=QR, p1=RW, p2=QB, sp=SP)).run2(out)
    want = att_q(bf16_bytes(qr), bf16_bytes(rw))
    return np.flatnonzero(mem[QB : QB + want.size] != want)


# ---------------------------------------------------------------- att_blk

itin.TABLE.setdefault(
    "VCLR", ("II_VCLR", "vec", {"dst": 6}, {"dst": "VEC_Bypass"}, [], None)
)
itin.TABLE.setdefault(
    "VST_128_dmv_sts_w_idx_imm",
    (
        "II_VST_128_dmv_sts_w_idx_imm",
        "st",
        {"src": 1, "ptr": 1, "imm": 1},
        {},
        [("QEY_RS_L0_PORT", 0), ("DM_ADS", 1)],
        5,
    ),
)


def vclr(dm):
    return Op("VCLR", f"vclr {dm}", [], [(dm, "dst")], ("clr", dm))


def st128(w, p, imm=0):
    """w's low 128 bits to [p + imm]"""
    return Op(
        "VST_128_dmv_sts_w_idx_imm",
        f"vst.128 {w}, [{p}, #{imm}]",
        [(w, "src"), (p, "ptr")],
        [],
        ("st128", w, p, imm),
    )


CFG_F = "r1"  # 60: f32 accumulator add / sub
# shuffle modes: the 8 x 8 transpose of 16-bit lanes (low / high half), 128-bit pieces [0 1 0 1], [2 3 2 3],
# [0 2 0 2], [1 3 1 3]; exp_ops' mode
M_TL, M_TH, M_P01, M_P23, M_P02, M_P13, M_EXP = "r2", "r3", "r8", "r9", "r4", "r6", "r7"
BLK_NI = -512  # the -I tile's mantissas; the exp constants from -64 down
BLK_FRAME = 640
QT = 2 * DT * 72
YT_B = YT * 4  # a token's y, bytes
# bfp16 tiles never go to ex4 (-I) or ex5 (ones): their exponents are set once
TILE_X = ["x0", "x1", "x2", "x3", "x6", "x7", "x8", "x9", "x10", "x11"]


def bcst(x, t, v):
    """x = 32 lanes of the bf16 bits v, through scalar t"""
    return [movxm(t, v, -32768 <= v < 32768), vbcst16(x, t)]


def lane_mask(dst, n, t):
    """dst = the 32-lane x mask of lanes below 8 n (n clamped to 0..4); t: 3 scalar temps"""
    c, s, k = t
    return [
        movxm(k, 0, True),
        P.a2("lt", "r27", n, k),
        P.sel(c, k, n),
        movxm(k, 4, True),
        P.a2("lt", "r27", k, c),
        P.sel(c, k, c),
        movxm(k, 3, True),
        P.a2("lshl", s, c, k),
        movxm(k, 1, True),
        P.a2("lshl", s, k, s),
        P.a2("sub", dst, s, k),
        movxm(k, 4, True),
        P.a2("eq", "r27", c, k),
        movxm(k, -1, True),
        P.sel(dst, k, dst),
    ]


def blk_prep_ops(causal=True):
    """r0 = block, r1 = pos, r2 = win; p0 qb, p1 kvb, p2 kf, p3 vf, p4 m, p6 y. r20 = no live token; r23 the
    live tokens, r15 the first's pos + t - 16 block (its last live key), r21 = win - 1, r22 = win; p7 / p4 / p6
    its q tiles / m / y; r30 / r31 = kf / vf. Not causal: all 8 tokens, each with last live key D + 7
    """
    ops = [
        movxm("r10", -16, True),
        P.a2("mul", "r11", "r0", "r10"),
        P.a2("add", "r11", "r11", "r1"),  # D = pos - 16 block
    ]
    if not causal:
        ops += [
            movxm("r13", 0, True),
            movxm("r23", TOK, True),
            P.addi("r15", "r11", TOK - 1),
            P.a2("lt", "r20", "r15", "r13"),
        ]
    else:
        ops += live_range_ops()
    return ops + [
        P.addi("r21", "r2", -1),
        P.a2("or", "r22", "r2", "r2"),
        # V's live keys: D + 8 of the first half, D of the second
        P.addi("r19", "r11", 8),
        P.a2("or", "r18", "r11", "r11"),
        movxm("r12", QT, True),
        P.a2("mul", "r14", "r13", "r12"),
        P.movs("m0", "r14"),
        P.mov_p("p7", "p0"),
        P.padd_m("p7", "m0"),
        movxm("r12", 32, True),
        P.a2("mul", "r14", "r13", "r12"),
        P.movs("m0", "r14"),
        P.padd_m("p4", "m0"),
        movxm("r12", YT_B, True),
        P.a2("mul", "r14", "r13", "r12"),
        P.movs("m0", "r14"),
        P.padd_m("p6", "m0"),
        P.mov_p("r30", "p2"),
        P.mov_p("r31", "p3"),
    ]


def live_range_ops():
    """the causal tokens: t0 (r13), their count (r23), none live (r20), t0's last live key (r15); D in r11"""
    return [
        movxm("r12", 0, True),
        P.a2("sub", "r13", "r12", "r11"),
        P.a2("lt", "r27", "r13", "r12"),
        P.sel("r13", "r12", "r13"),  # t0 = max(0, -D)
        P.addi("r14", "r2", 14),
        P.a2("sub", "r14", "r14", "r11"),
        movxm("r12", 7, True),
        P.a2("lt", "r27", "r12", "r14"),
        P.sel("r14", "r12", "r14"),
        P.a2("or", "r27", "r2", "r2"),
        P.sel("r14", "r14", "r12"),  # t1 = win ? min(7, 14 + win - D) : 7
        P.a2("sub", "r23", "r14", "r13"),
        P.addi("r23", "r23", 1),
        movxm("r12", 1, True),
        P.a2("lt", "r20", "r23", "r12"),
        P.a2("add", "r15", "r11", "r13"),
    ]


def blk_tiles_ops(offs, cst):
    """the constants; K and V as two-limb tiles into kf / vf (V's keys past the last live one zeroed, transposed)"""
    ops = [
        *cst,  # through r2 .. r5
        movxm("r0", 828),
        movxm(CFG_F, 60, True),
        movxm(CFG_B, 780),
        movxm(M_TL, 52, True),
        movxm(M_TH, 53, True),
        movxm(M_P01, 10, True),
        movxm(M_P23, 11, True),
        movxm(M_P02, 8, True),
        movxm(M_P13, 9, True),
        movxm(M_EXP, 2, True),
        *shift_ops("r10", "r11"),
        # -I and the ones tile: e4 / e5 stay; x4 comes back from the stack, x5 from a broadcast
        movxm("r10", 0, True),
        movxm("r11", 255, True),
        Q.vbcst8("x8", "r10"),
        Q.vbcst8("x9", "r11"),
        movxm("r16", 0x08040201),
        movxm("r17", 0x80402010),
        X.vsel8("x4", "x8", "x9", "r17:r16"),
        Q.st_sp("x4", BLK_NI),
        movxm("r12", 0x85858585),
        X.eset_half(4, "l", "r12"),
        X.eset_half(4, "h", "r12"),
        X.eset_half(5, "l", "r12"),
        X.eset_half(5, "h", "r12"),
    ]
    # V's keep masks, lanes below 8 n of each x: n = D + 8 - 4 j (half 0), D - 4 j (half 1)
    masks = ["r24", "r25", "r28", "r29"]
    for i, (base, j) in enumerate((("r19", 0), ("r19", 1), ("r18", 0), ("r18", 1))):
        n = "r26"
        ops += [P.addi(n, base, -4 * j)] + lane_mask(masks[i], n, ["r10", "r11", "r12"])
    X_ = Ring(TILE_X)
    D_ = Ring(["dm0", "dm1", "dm2", "dm3"])
    # K: tile (d, h) is bytes 128 (2 d + h) of the block
    ops += [P.mov_p("p5", "p1"), movxm("r26", 0, True)]
    for i in range(2 * DT):
        dm, dlo, ex = D_.get(), D_.get(), "ex" + X_.get()[1:]
        ops += [
            sm_gen.vlda_conv("cml" + dm[2:], "p5"),
            sm_gen.vlda_conv("cmh" + dm[2:], "p5"),
        ]
        ops += split_push(ex, dm, dlo)
        D_.put(dm, dlo)
        X_.put("x" + ex[2:])
    # V: tile (d, h) from [8 keys][8 dims] at 2048 + 128 (8 h + d), keys masked, then [dims][keys]
    ops += [
        P.mov_p("p2", "p3"),
        movxm("r26", 0, True),
        P.mov_p("p5", "p1"),
        P.mov_p("p3", "p1"),
    ]
    ops += [
        movxm("m0", 2048),
        P.padd_m("p5", "m0"),
        movxm("m0", 3072),
        P.padd_m("p3", "m0"),
    ]
    for d in range(DT):
        for h, pv in ((0, "p5"), (1, "p3")):
            zero = X_.get()
            lo, hi, tl, th = X_.get(), X_.get(), X_.get(), X_.get()
            ops += [movxm("r10", 0, True), vbcst16(zero, "r10")]
            ops += [sm_gen.vlda_x(lo, pv), sm_gen.vlda_x(hi, pv)]
            ops += [
                vsel16(lo, zero, lo, masks[2 * h]),
                vsel16(hi, zero, hi, masks[2 * h + 1]),
            ]
            ops += [vshuffle(tl, lo, hi, M_TL), vshuffle(th, lo, hi, M_TH)]
            dm, dlo, ex = D_.get(), D_.get(), "ex" + X_.get()[1:]
            ops += [
                sm_gen.vconv_toacc("cml" + dm[2:], tl),
                sm_gen.vconv_toacc("cmh" + dm[2:], th),
            ]
            ops += split_push(ex, dm, dlo)
            X_.put(zero, lo, hi, tl, th, "x" + ex[2:])
            D_.put(dm, dlo)
    return ops


def vsel16(d, s1, s2, m):
    """d = lane i of s2 where bit i of m is set, else of s1 (32 lanes of 16 bits)"""
    op = sm_gen.vsel16(d, s1, s2, m)
    op.sem = ("vsel16",) + op.sem[1:]
    return op


def tok_masks_ops():
    """r18 / r19 = the token's live keys of key half 0 / 1, [4 heads][8 keys] masks: keys max(lo, 0) ..
    min(hi, 15), hi = r15, lo = win ? hi - (win - 1) : -16"""
    lo, H, L, b, k = "r10", "r11", "r12", "r13", "r14"
    return [
        P.a2("sub", lo, "r15", "r21"),
        movxm(k, -16, True),
        P.a2("or", "r27", "r22", "r22"),
        P.sel(lo, lo, k),
        movxm(k, 0, True),
        P.a2("lt", "r27", lo, k),
        P.sel(L, k, lo),
        P.addi(H, "r15", 1),
        movxm(k, 16, True),
        P.a2("lt", "r27", k, H),
        P.sel(H, k, H),
        movxm(k, 1, True),
        P.a2("lshl", H, k, H),
        P.a2("lshl", L, k, L),
        P.a2("sub", b, H, L),  # bits 0..15: the live keys
        movxm(k, 255, True),
        P.a2("and", "r18", b, k),
        movxm(H, -8, True),
        P.a2("lshl", b, b, H),
        P.a2("and", "r19", b, k),
        movxm(k, 0x01010101),
        P.a2("mul", "r18", "r18", k),
        P.a2("mul", "r19", "r19", k),
    ]


def blk_a1_ops():
    """scores, the new maxima (m stored) and r20 = any moved; leaves l / r f32 in dm0 / dm2, old / new max
    [8 heads] x 4 in x9 / x8"""
    ops = tok_masks_ops()
    ops += [
        vclr("dm4"),
        P.mov_p("p0", "p7"),
        movxm("r24", 0, True),
        P.mov_p("p1", "r30"),
        movxm("r25", 0, True),
    ]
    X_ = Ring(TILE_X)
    accs = {("l", 0): "dm0", ("l", 1): "dm1", ("r", 0): "dm2", ("r", 1): "dm3"}
    for d in range(DT):
        if d % 4 == 0:
            ops += [Q.fill("a")]
        if d % 2 == 0:
            ops += [Q.fill("b")]
        A, Al = X_.get(), X_.get()
        ops += [Q.pop("ex" + A[1:], "a"), Q.pop("ex" + Al[1:], "a")]
        K_ = [X_.get() for _ in range(4)]
        ops += [Q.pop("ex" + k[1:], "b") for k in K_]
        for side, (bh, bl) in (("l", K_[:2]), ("r", K_[2:])):
            acc = accs[side, d % 2]
            for a, b in ((A, bh), (A, bl), (Al, bh), (Al, bl)):
                src = "dm4" if d < 2 and (a, b) == (A, bh) else acc
                ops += [sm_gen.vmac_bfp(acc, src, "ex" + a[1:], "ex" + b[1:], CFG_B)]
        X_.put(A, Al, *K_)
    ops += [
        P.vfadd("add", "dm0", "dm0", "dm1", CFG_F),
        P.vfadd("add", "dm2", "dm2", "dm3", CFG_F),
    ]
    ops += [
        sm_gen.vconv_tox("x0", "cml0"),
        sm_gen.vconv_tox("x1", "cmh0"),
        sm_gen.vconv_tox("x2", "cml2"),
        sm_gen.vconv_tox("x3", "cmh2"),
        *bcst("x6", "r10", 0xFF7F),  # the lowest finite bf16
        vsel16("x0", "x6", "x0", "r18"),
        vsel16("x1", "x6", "x1", "r18"),
        vsel16("x2", "x6", "x2", "r19"),
        vsel16("x3", "x6", "x3", "r19"),
        # per-head max: [head][key] -> [key][head], then over the keys' 128-bit pieces
        sm_gen.vmax("x7", "x0", "x2"),
        sm_gen.vmax("x8", "x1", "x3"),
        vshuffle("x9", "x7", "x8", M_TL),
        vshuffle("x10", "x7", "x8", M_TH),
        sm_gen.vmax("x7", "x9", "x10"),
        vshuffle("x8", "x7", "x7", M_P01),
        vshuffle("x9", "x7", "x7", M_P23),
        sm_gen.vmax("x7", "x8", "x9"),
        vshuffle("x8", "x7", "x7", M_P02),
        vshuffle("x9", "x7", "x7", M_P13),
        sm_gen.vmax("x7", "x8", "x9"),  # rowmax, [8 heads] x 4
        ld_w_i("wl8", "p4", 0),
        P.vextbcst128("x9", "x8", 0),  # old
        sm_gen.vconv_toacc("cml1", "x7"),
        sm_gen.vconv_toacc("cml3", "x9"),
        P.vfadd("sub", "dm4", "dm1", "dm3", CFG_F),
        sm_gen.vconv_tox("x8", "cml4"),  # grow
        *bcst("x10", "r10", 0x4100),
        sm_gen.vlt_bf16("r28", "x10", "x8"),
        vsel16("x8", "x9", "x7", "r28"),  # the new max
        st128("wl8", "p4"),
        movxm("r10", 255, True),
        P.a2("and", "r20", "r28", "r10"),
    ]
    return ops


def blk_b_ops(offs):
    """y *= e^(old - new) per head, y as two bf16 limbs; l / r (dm0 / dm2) and x8 kept"""
    ops = [
        sm_gen.vconv_toacc("cml1", "x9"),
        sm_gen.vconv_toacc("cml3", "x8"),
        P.vfadd("sub", "dm4", "dm1", "dm3", CFG_F),
        sm_gen.vconv_tox("x0", "cml4"),
        sm_gen.vconv_tox("x1", "cml4"),
        *bcst("x2", "r10", 0xC2AE),
        *bcst("x3", "r11", 0x42B0),
        sm_gen.vmax("x0", "x0", "x2"),
        sm_gen.vmax("x1", "x1", "x2"),
        X.vmin_bf16("x0", "x0", "x3"),
        X.vmin_bf16("x1", "x1", "x3"),
        *bcst("x10", "r12", 0x3F80),
        vbcst16("x11", "r12"),
    ]
    ops += exp_ops(offs, "y0", "y5", "y1", "y2", "y0", "y3", "dm1", "dm3", M_EXP)
    # lane h 8 + k: head h's correction
    ops += [vshuffle("x2", "x0", "x1", M_TL), vshuffle("x3", "x0", "x1", M_TH)]
    ops += [P.mov_p("p5", "p6"), P.mov_p("p2", "p6"), movxm("m0", 512)]
    Y_ = Ring(["y0", "y2", "y3"])
    D_ = Ring(["dm1", "dm3", "dm4"])
    yy = lambda d, a, b: sm_gen.vmul_yy(d, a, b, CFG_BF)  # noqa: E731
    mac = lambda d, acc, a, b: sm_gen.vmac_yy(d, acc, a, b, CFG_BF)  # noqa: E731
    msc = lambda d, acc, a, b: Q.vmsc_yy(d, acc, a, b, CFG_BF)  # noqa: E731
    for d in range(DT + 1):
        at = 256 * (d % 2)
        dy, dl, dn = D_.get(), D_.get(), D_.get()
        hv, lv = Y_.get(), Y_.get()
        ops += [Q.ld_bm(bm, "p5", at + 64 * q) for q, bm in enumerate(Q.bm4(dy))]
        ha, hb = sm_gen.yx(hv)
        la, lb = sm_gen.yx(lv)
        ops += [
            sm_gen.vconv_tox(ha, "cml" + dy[2:]),
            sm_gen.vconv_tox(hb, "cmh" + dy[2:]),
        ]
        ops += [msc(dl, dy, hv, "y5")]
        ops += [
            sm_gen.vconv_tox(la, "cml" + dl[2:]),
            sm_gen.vconv_tox(lb, "cmh" + dl[2:]),
        ]
        ops += [yy(dn, hv, "y1"), mac(dn, dn, lv, "y1")]
        ops += [Q.st_bm(bm, "p2", at + 64 * q) for q, bm in enumerate(Q.bm4(dn))]
        if d % 2:
            ops += [P.padd_m("p5", "m0"), P.padd_m("p2", "m0")]
        Y_.put(hv, lv)
        D_.put(dy, dl, dn)
    return ops


def blk_p_ops(offs, dm_da, mask, ph, pl):
    """P's key half from its d = acc - max (f32 in dm_da): e^clamp(d), dead keys 0, as two bfp16 limbs ph / pl"""
    ops = [
        sm_gen.vconv_tox("x0", "cml" + dm_da[2:]),
        sm_gen.vconv_tox("x1", "cmh" + dm_da[2:]),
        *bcst("x2", "r10", 0xC2AE),
        *bcst("x3", "r11", 0x42B0),
        sm_gen.vmax("x0", "x0", "x2"),
        sm_gen.vmax("x1", "x1", "x2"),
        X.vmin_bf16("x0", "x0", "x3"),
        X.vmin_bf16("x1", "x1", "x3"),
    ]
    ops += exp_ops(offs, "y0", "y5", "y1", "y2", "y0", "y3", "dm0", "dm2", M_EXP)
    ops += [
        *bcst("x2", "r12", 0),
        vsel16("x0", "x2", "x0", mask),
        vsel16("x1", "x2", "x1", mask),
        sm_gen.vconv_toacc("cml" + dm_da[2:], "x0"),
        sm_gen.vconv_toacc("cmh" + dm_da[2:], "x1"),
        Q.ld_sp("x4", BLK_NI),
        sm_gen.vconv_bfp(ph, dm_da),
        sm_gen.vmac_bfp("dm4", dm_da, ph, "ex4", CFG_B),
        sm_gen.vconv_bfp(pl, "dm4"),
    ]
    return ops


def blk_a2_ops(offs):
    """P from l / r and the new max (x8): P0 in ex8 / ex9, P1 in ex6 / ex7"""
    msc = lambda d, acc, a, b: Q.vmsc_yy(d, acc, a, b, CFG_BF)  # noqa: E731
    ops = [
        *bcst("x10", "r12", 0x3F80),
        vbcst16("x11", "r12"),
        vshuffle("x0", "x8", "x8", M_TL),
        vshuffle("x1", "x8", "x8", M_TH),  # lane h 8 + k: head h's max
        msc("dm1", "dm0", "y0", "y5"),
        msc("dm3", "dm2", "y0", "y5"),
    ]
    ops += blk_p_ops(offs, "dm1", "r18", "ex8", "ex9")
    ops += blk_p_ops(offs, "dm3", "r19", "ex6", "ex7")
    return ops


def blk_c_ops(causal=True):
    """y += P V, the denominators += P's row sums; then the next token"""
    P0h, P0l, P1h, P1l = "ex8", "ex9", "ex6", "ex7"
    ops = [
        movxm("r10", 1, True),
        Q.vbcst8("x5", "r10"),  # ex5: the ones tile
        P.mov_p("p1", "r31"),
        movxm("r25", 0, True),
        P.mov_p("p5", "p6"),
        P.mov_p("p2", "p6"),
        movxm("m0", 512),
    ]
    V_ = Ring(["x0", "x1", "x2", "x3", "x10", "x11"])
    D_ = Ring(["dm0", "dm1", "dm2", "dm3", "dm4"])
    for j in range(DT // 2):
        pair = [D_.get(), D_.get()]
        for i, dm in enumerate(pair):
            ops += [
                Q.ld_bm(bm, "p5", 256 * i + 64 * q) for q, bm in enumerate(Q.bm4(dm))
            ]
        ops += [P.padd_m("p5", "m0")]
        for i, dm in enumerate(pair):
            if i == 0:
                ops += [Q.fill("b")]
            v = [V_.get() for _ in range(4)]
            ops += [Q.pop("ex" + x[1:], "b") for x in v]
            Bl, Bll, Br, Brl = ("ex" + x[1:] for x in v)
            for a, b in (
                (P0h, Bl),
                (P0h, Bll),
                (P0l, Bl),
                (P1h, Br),
                (P1h, Brl),
                (P1l, Br),
            ):
                ops += [sm_gen.vmac_bfp(dm, dm, a, b, CFG_B)]
            V_.put(*v)
        for i, dm in enumerate(pair):
            ops += [
                Q.st_bm(bm, "p2", 256 * i + 64 * q) for q, bm in enumerate(Q.bm4(dm))
            ]
        ops += [P.padd_m("p2", "m0")]
        D_.put(*pair)
    dm = D_.get()
    ops += [Q.ld_bm(bm, "p5", 64 * q) for q, bm in enumerate(Q.bm4(dm))]
    for a in (P0h, P0l, P1h, P1l):
        ops += [sm_gen.vmac_bfp(dm, dm, a, "ex5", CFG_B)]
    ops += [Q.st_bm(bm, "p2", 64 * q) for q, bm in enumerate(Q.bm4(dm))]
    ops += [
        P.addi("r15", "r15", int(causal)),
        P.addi("r23", "r23", -1),
        movxm("m1", QT),
        P.padd_m("p7", "m1"),
        movxm("m1", 32),
        P.padd_m("p4", "m1"),
        movxm("m1", YT_B),
        P.padd_m("p6", "m1"),
    ]
    return ops


def blk_items(entry=(), causal=True):
    """entry: ops first (block, pos, win into r0 .. r2)"""
    offs, cst = exp_consts(-64)
    br = lambda c, lbl: ["%s, #.L%s_%s" % (c, KEY, lbl)] + ["nop"] * 5  # noqa: E731
    lab = lambda lbl: [".p2align 4", ".L%s_%s:" % (KEY, lbl)]  # noqa: E731
    return [
        *schedule(list(entry) + blk_prep_ops(causal)),
        *br("jnz r20", "blk_end"),
        *schedule(blk_tiles_ops(offs, cst)),
        *lab("tok"),
        *schedule(blk_a1_ops()),
        *br("jz r20", "still"),
        *schedule(blk_b_ops(offs)),
        *lab("still"),
        *schedule(blk_a2_ops(offs) + blk_c_ops(causal)),
        *br("jnz r23", "tok"),
        *lab("blk_end"),
    ]


def run_items(sim, items):
    """runs function() items on sim: branches taken as the registers say, a loop lc times, a call (and a tail
    jump) by sim.call; a transfer after its 5 delay slots. True if it ran to the end, False at a ret or a tail
    jump"""
    labels = {
        it[:-1]: i
        for i, it in enumerate(items)
        if isinstance(it, str) and it.endswith(":")
    }

    def slots(i):
        """the 5 bundles after item i, the ones with ops to run, and the item after them"""
        run, j, n = [], i + 1, 0
        while n < 5 and j < len(items):
            b = items[j]
            if isinstance(b, list):
                run.append(b)
                n += 1
            elif isinstance(b, str) and not b.endswith(":") and not b.startswith("."):
                n += 1  # a nop in text
            j += 1
        return run, j

    i, seg = 0, []
    while i < len(items):
        it = items[i]
        if isinstance(it, list):
            seg.append(it)
            i += 1
            continue
        if seg:
            sim.run2(seg)
            seg = []
        if isinstance(it, Q.Loop):
            sim.run2(it.body * int(sim.get("lc")))
            i += 1
            continue
        if it.startswith(("jz ", "jnz ")):
            c, rest = it.split(" ", 1)
            reg, to = rest.split(", #")
            if (int(sim.get(reg)) & 0xFFFFFFFF == 0) != (c == "jz"):
                i += 1
                continue  # not taken: the delay slots run as they come
        elif it.startswith("j #"):
            to = it[3:]
        elif it != "ret lr" and "jl #" not in it:
            i += 1
            continue
        run, after = slots(i)
        sim.run2(run)
        if it == "ret lr":
            return False
        if "jl #" in it:
            sim.call(it.split("jl #")[1].split()[0])
            i = after
        elif to in labels:
            i = labels[to]
        else:  # a tail jump
            sim.call(to)
            return False
    if seg:
        sim.run2(seg)
    return True


def sim_blk(qb, kv, m, y, sk, block, pos, win, st=False, causal=True):
    """att_blk on the simulator (st: att16_blk, the scalars from its state, which must count the block):
    (m, y) after"""
    mem = np.zeros(1 << 17, np.uint8)
    QB, KV, KF, VF, M, Y, ST, SP = (
        0x1000,
        0x4000,
        0x6000,
        0x7000,
        0x8000,
        0x9000,
        0xF000,
        0x1E000,
    )
    mem[QB : QB + len(qb)] = np.asarray(qb, np.uint8)
    mem[KV : KV + 4096] = np.asarray(kv).view(np.uint8)
    mem[M : M + 256] = bf16_bytes(m)
    mem[Y : Y + y.size * 4] = np.asarray(y, f32).view(np.uint8)
    regs = dict(p0=QB, p1=KV, p2=KF, p3=VF, p4=M, p6=Y, sp=SP, r0=block, r1=pos, r2=win)
    if st:
        mem[ST : ST + 16] = np.array([pos, win, block, 0], np.int32).view(np.uint8)
        regs = dict(regs, p7=ST, r0=0, r1=0, r2=0)
    run_items(AttnSim(mem, regs), blk_items(a16_blk_entry() if st else (), causal))
    if st:
        assert int(mem[ST + S_BLK : ST + S_BLK + 4].view(np.int32)[0]) == block + 1
    return bytes_bf16(mem[M : M + 256]), mem[Y : Y + y.size * 4].view(f32).copy()


def check_blk(seed=0, pos=40, win=0, blocks=None, st=False, causal=True):
    """sim_blk against att_blk over a case's blocks; the mismatching bytes of m and y"""
    rng = np.random.default_rng(seed)
    qr = bf(rng.normal(0, 2, TOK * QH * DH).astype(f32))
    rw = bf(
        np.concatenate(
            [rng.uniform(-1, 1, 2 * TOK * 32), rng.normal(0, 0.5, QH * DH)]
        ).astype(f32)
    )
    qb = att_q(bf16_bytes(qr), bf16_bytes(rw))
    sk = bf16_bytes(
        np.concatenate([bf(rng.normal(0, 2, 8).astype(f32)), np.zeros(8, f32)])
    ).view(np.uint16)
    L = pos + TOK
    nb = (L + 15) // 16 + 1
    kc = bf(rng.normal(0, 1.5, (16 * nb, DH)).astype(f32))
    vc = bf(rng.normal(0, 1, (16 * nb, DH)).astype(f32))
    kc[L:] = 1e4
    vc[L:] = 1e4
    kb = kc.reshape(nb, 16, DT, 8).transpose(0, 2, 1, 3).reshape(nb, -1)
    vb = vc.reshape(nb, 2, 8, DT, 8).transpose(0, 1, 3, 2, 4).reshape(nb, -1)
    kv = bf16_bytes(np.concatenate([kb, vb], 1)).view(np.uint16).reshape(nb, -1)
    m, y = att_init(sk)
    sm, sy = m.copy(), y.copy()
    bad = []
    for b in blocks if blocks is not None else range(nb):
        m, y = att_blk(qb, kv[b], m, y, b, pos, win, causal)
        sm, sy = sim_blk(qb, kv[b], sm, sy, sk, b, pos, win, st, causal)
        bad.append(
            (
                b,
                int((bf16_bytes(sm) != bf16_bytes(m)).sum()),
                int((sy.view(np.uint32) != y.view(np.uint32)).sum()),
            )
        )
    return bad


# ---------------------------------------------------------------- attn16 / attn16pre: the cores around att_*

for _k, _v in {
    "VLDA_128_dmv_lda_w_idx_imm": (
        "II_VLDA_128_dmv_lda_w_idx_imm",
        "lda",
        {"dst": 7, "ptr": 1, "imm": 1},
        {},
        [("AGUA__AGI_I", 0), ("DM_ADA", 1), ("QEY_WA_L0_PORT", 6)],
        5,
    ),
    "VLDB_128_idx_imm": (
        "II_VLDB_128_idx_imm",
        "ldb",
        {"dst": 7, "ptr": 1, "imm": 1},
        {},
        [("QEY_WB_L0_PORT", 6)],
        5,
    ),
    "VST_128_dmv_sts_w_pstm_nrm": (
        "II_VST_128_dmv_sts_w_pstm_nrm",
        "st",
        {"ptr_out": 1, "src": 1, "ptr": 1, "mod": 1},
        {},
        [("QEY_RS_L0_PORT", 0), ("DM_ADS", 1)],
        5,
    ),
    "VLDA_dmx_lda_x_idx": (
        "II_VLDA_dmx_lda_x_idx",
        "lda",
        {"dst": 7, "ptr": 1, "dj": 1},
        {},
        [("AGUA__AGI_I", 0), ("DM_ADA", 1), ("QEY_WA_L0_PORT", 6)],
        5,
    ),
}.items():
    itin.TABLE.setdefault(_k, _v)


def lda_i(r, p, imm):
    return Op(
        "LDA_dms_lda_idx_imm",
        f"lda {r}, [{p}, #{imm}]",
        [(p, "ptr")],
        [(r, "dst")],
        ("ldwi", r, p, imm),
    )


def ld128(w, p, imm, unit):
    """16 bytes into w's low half (unit a or b)"""
    return Op(
        "VLDA_128_dmv_lda_w_idx_imm" if unit == "a" else "VLDB_128_idx_imm",
        f"vld{unit}.128 {w}, [{p}, #{imm}]",
        [(p, "ptr")],
        [(w, "dst")],
        ("ld128", w, p, imm),
    )


def st128_m(w, p, m):
    return Op(
        "VST_128_dmv_sts_w_pstm_nrm",
        f"vst.128 {w}, [{p}], {m}",
        [(w, "src"), (p, "ptr"), (m, "mod")],
        [(p, "ptr_out")],
        ("st128m", w, p),
    )


def vlda_xj(x, p, dj):
    return Op(
        "VLDA_dmx_lda_x_idx",
        f"vlda {x}, [{p}, {dj}]",
        [(p, "ptr"), (dj, "dj")],
        [(x, "dst")],
        ("ldxj", x, p),
    )


def lc_from(r):
    return Op(
        "ADD_NC_mv_add_ri",
        f"add.nc lc, {r}, #0",
        [(r, "s0")],
        [("lc", "dst")],
        ("movp", "lc"),
    )


def runtime_loop(tag, r):
    """ls / le, and lc = r"""
    return P.loop_setup(tag, 1, KEY)[:2] + [lc_from(r)]


def ptr_plus(p, base, r, m):
    """p = base + r (bytes)"""
    return [P.movs(m, r), P.mov_p(p, base), P.padd_m(p, m)]


def k(r, v):
    """r = v"""
    return movxm(r, v, -32768 <= v < 32768)


def br(cond, lbl):
    """a branch (cond "j": always) and its 5 delay slots"""
    to = "#.L%s_%s" % (KEY, lbl)
    return ["j " + to if cond == "j" else "%s, %s" % (cond, to)] + ["nop"] * 5


def lab(lbl):
    return [".p2align 4", ".L%s_%s:" % (KEY, lbl)]


# st (int32): pos, win, the next block, whether it is a tail block
S_P, S_WIN, S_BLK, S_TAIL = 0, 4, 8, 12
KN_SINKS = 2048  # bytes into kn: the sinks after the new K, V rows


def a16_setup_items():
    """att16_setup(st, pos, win, b0)"""
    return schedule(
        [P.st_i("r0", "p0", S_P), P.st_i("r1", "p0", S_WIN), P.st_i("r2", "p0", S_BLK)]
    )


def a16_mark_items():
    """att16_mark(st): st[S_TAIL] = the next block holds some of keys P .. P + 7"""
    return schedule(
        [
            lda_i("r3", "p0", S_P),
            lda_i("r4", "p0", S_BLK),
            k("r5", -4),
            P.a2("ashl", "r3", "r3", "r5"),
            P.a2("ge", "r6", "r4", "r3"),
            P.st_i("r6", "p0", S_TAIL),
        ]
    )


def a16_tail_items():
    """att16_tail(kvb, st, kn, w): the new rows of the tokens whose key lands in this block into it, then the
    block to w"""
    setup = [
        lda_i("r4", "p1", S_P),
        lda_i("r5", "p1", S_BLK),
        k("r6", 4),
        P.a2("lshl", "r5", "r5", "r6"),
        P.a2("sub", "r7", "r4", "r5"),  # D: token t's row j = D + t
        k("r6", 0),
        P.a2("sub", "r17", "r6", "r7"),
        P.a2("lt", "r27", "r17", "r6"),
        P.sel("r17", "r6", "r17"),  # t0 = max(0, -D)
        k("r18", 15),
        P.a2("sub", "r18", "r18", "r7"),
        k("r6", 7),
        P.a2("lt", "r27", "r6", "r18"),
        P.sel("r18", "r6", "r18"),  # t1 = min(7, 15 - D)
        P.a2("sub", "r20", "r18", "r17"),
        P.addi("r20", "r20", 1),
        k("r6", 1),
        P.a2("lt", "r21", "r20", "r6"),
        P.a2("add", "r22", "r7", "r17"),  # j of t0
        k("r6", 7),
        P.a2("lshl", "r23", "r17", "r6"),
        *ptr_plus("p4", "p2", "r23", "m0"),  # its K row
        P.mov_p("p5", "p4"),
        k("m1", 1024),
        P.padd_m("p5", "m1"),  # its V row
        k("m2", 256),
        k("m3", 128),
        k("r25", 4),
        k("r29", -3),
        k("r30", 10),
        k("r31", 7),
        k("r16", 2048),
        *runtime_loop("tr", "r20"),
    ]
    # a token: K row piece d to [d][j], V's to [j / 8][d][j % 8]
    body = [
        P.a2("lshl", "r24", "r22", "r25"),
        *ptr_plus("p6", "p0", "r24", "m4"),
        P.a2("lshl", "r26", "r22", "r29"),
        P.a2("lshl", "r26", "r26", "r30"),
        P.a2("and", "r28", "r22", "r31"),
        P.a2("lshl", "r28", "r28", "r25"),
        P.a2("add", "r26", "r26", "r28"),
        P.a2("add", "r26", "r26", "r16"),
        *ptr_plus("p7", "p0", "r26", "m5"),
    ]
    for d in range(DT):
        body += [
            ld128("wl%d" % d, "p4", 16 * d, "ab"[d % 2]),
            ld128("wh%d" % d, "p5", 16 * d, "ba"[d % 2]),
        ]
    body += [st128_m("wl%d" % d, "p6", "m2") for d in range(DT)]
    body += [st128_m("wh%d" % d, "p7", "m3") for d in range(DT)]
    body += [P.padd_m("p4", "m3"), P.padd_m("p5", "m3"), P.addi("r22", "r22", 1)]
    copy = [P.mov_p("p6", "p0"), P.mov_p("p7", "p3"), *P.loop_setup("tc", 8, KEY)]
    cbody = [sm_gen.vlda_x("x%d" % i, "p6") for i in range(8)]
    cbody += [sm_gen.vst_x("x%d" % i, "p7") for i in range(8)]
    return [
        *schedule(setup),
        *br("jnz r21", "tail_copy"),
        P.Loop(schedule(body), "tr"),
        *lab("tail_copy"),
        *schedule(copy),
        P.Loop(schedule(cbody), "tc"),
    ]


def a16_blk_entry():
    """att16_blk(qb, kvb, kf, vf, m, s, y, st), st in p7: block, pos, win into r0 .. r2; the block counter on"""
    return [
        lda_i("r0", "p7", S_BLK),
        lda_i("r1", "p7", S_P),
        lda_i("r2", "p7", S_WIN),
        P.addi("r20", "r0", 1),
        P.st_i("r20", "p7", S_BLK),
    ]


def pre_init_items():
    """pre_init(cnt)"""
    return schedule([k("r3", 0)] + [P.st_i("r3", "p0", 4 * i) for i in range(3)])


# pre core state st (bf16 elements): per head j the RoPE rows and q bias at RW + 1024 j, the low limbs of the
# RoPE rows at LO, the K / V biases' limbs and the sinks at B + 288 j
PRE_RW, PRE_LO, PRE_B = 0, 2048, 2560
C_PIECE, C_HEAD, C_UNIT = 0, 4, 8


def pre_blob_items(bstr=288):
    """pre_blob(u, st, cnt, p): unit q of the blobs, [pair][head j][RWS | LB] in 2 KB quarters; the core keeps
    pair p's"""
    setup = [
        lda_i("r3", "p2", C_UNIT),
        P.addi("r4", "r3", 1),
        P.st_i("r4", "p2", C_UNIT),
        k("r5", -2),
        P.a2("lshl", "r6", "r3", "r5"),
        P.a2("ne", "r7", "r6", "r0"),  # not this pair's
        k("r5", 3),
        P.a2("and", "r16", "r3", "r5"),
        k("r5", -1),
        P.a2("lshl", "r16", "r16", "r5"),  # j
        k("r5", 1),
        P.a2("and", "r20", "r3", "r5"),  # the second quarter
        k("r5", 11),
        P.a2("lshl", "r21", "r16", "r5"),
        k("r5", 10),
        P.a2("lshl", "r22", "r20", "r5"),
        P.a2("add", "r21", "r21", "r22"),
        *ptr_plus("p4", "p1", "r21", "m0"),  # RW + 1024 j (+ 512)
        k("r5", 2 * bstr),
        P.a2("mul", "r23", "r16", "r5"),
        k("r5", 2 * PRE_B),
        P.a2("add", "r23", "r23", "r5"),
        k("r24", 2 * PRE_LO),
        P.a2("or", "r27", "r20", "r20"),
        P.sel("r23", "r23", "r24"),
        *ptr_plus("p5", "p1", "r23", "m1"),  # B + 288 j, or LO
    ]
    cp = lambda dst, n: [  # noqa: E731
        op
        for i in range(n)
        for op in (
            sm_gen.vlda_x("x%d" % (i % 8), "p0"),
            sm_gen.vst_x("x%d" % (i % 8), dst),
        )
    ]
    return [
        *schedule(setup),
        *br("jnz r7", "blob_end"),
        *schedule(cp("p4", 16) + cp("p5", 2 * bstr // 64)),
        *br("jnz r20", "blob_end"),
        *schedule(cp("p5", 16 - 2 * bstr // 64)),
        *lab("blob_end"),
    ]


def pre_feed_items():
    """pre_feed(fb, qr, kv, cnt): piece i of the pair's QKV rows, f32 [8 tokens][32]: q pieces to bf16 rows,
    k / v pieces as they are"""
    setup = [
        lda_i("r4", "p3", C_PIECE),
        P.addi("r5", "r4", 1),
        P.st_i("r5", "p3", C_PIECE),
        k("r6", 32),
        P.a2("lt", "r7", "r4", "r6"),
        k("m0", 1024),
        k("m1", 256),
    ]
    q = [
        k("r6", -4),
        P.a2("lshl", "r17", "r4", "r6"),
        k("r6", 13),
        P.a2("lshl", "r17", "r17", "r6"),
        k("r6", 15),
        P.a2("and", "r18", "r4", "r6"),
        k("r6", 6),
        P.a2("lshl", "r18", "r18", "r6"),
        P.a2("add", "r17", "r17", "r18"),
        *ptr_plus("p4", "p1", "r17", "m2"),
    ]
    for t in range(TOK):
        dm = "dm%d" % (t % 4)
        x = "x%d" % (t % 8)
        q += [
            sm_gen.vlda_bm("bmll" + dm[2:], "p0"),
            sm_gen.vlda_bm("bmlh" + dm[2:], "p0"),
        ]
        q += [
            sm_gen.vconv_tox(x, "cml" + dm[2:]),
            sm_gen.vst_xi(x, "p4", 0),
            P.padd_m("p4", "m0"),
        ]
    kv = [
        P.addi("r17", "r4", -32),
        k("r6", 3),
        P.a2("and", "r17", "r17", "r6"),
        k("r6", -1),
        P.a2("lshl", "r18", "r17", "r6"),
        k("r6", 12),
        P.a2("lshl", "r18", "r18", "r6"),
        k("r6", 1),
        P.a2("and", "r19", "r17", "r6"),
        k("r6", 7),
        P.a2("lshl", "r19", "r19", "r6"),
        P.a2("add", "r18", "r18", "r19"),
        k("r6", 36),
        P.a2("ge", "r20", "r4", "r6"),
        k("r6", 11),
        P.a2("lshl", "r20", "r20", "r6"),
        P.a2("add", "r18", "r18", "r20"),
        *ptr_plus("p5", "p2", "r18", "m2"),
    ]
    for t in range(TOK):
        a, b = "x%d" % (2 * t % 8), "x%d" % (2 * t % 8 + 1)
        kv += [sm_gen.vlda_x(a, "p0"), sm_gen.vlda_x(b, "p0")]
        kv += [
            sm_gen.vst_xi(a, "p5", 0),
            sm_gen.vst_xi(b, "p5", 64),
            P.padd_m("p5", "m1"),
        ]
    return [
        *schedule(setup),
        *br("jz r7", "feed_kv"),
        *schedule(q),
        *br("j", "feed_end"),
        *lab("feed_kv"),
        *schedule(kv),
        *lab("feed_end"),
    ]


def pre_head_items():
    """pre_head(qr, kv, st, qb, kn, cnt): head j = cnt's head count: k + bk, RoPE at P + t, v + bv as bf16
    rows into kn, then its sinks; then att_q"""
    ones = "x11"
    setup = [
        lda_i("r31", "p5", C_HEAD),
        P.addi("r4", "r31", 1),
        P.st_i("r4", "p5", C_HEAD),
        P.mov_p("r28", "p0"),
        P.mov_p("r29", "p3"),
        P.mov_p("r30", "p2"),
        movxm(CFG_Q, 828),
        *bcst(ones, "r5", 0x3F80),
        k("r5", 12),
        P.a2("lshl", "r6", "r31", "r5"),
        P.movs("m0", "r6"),
        P.padd_m("p1", "m0"),  # its k rows
        P.mov_p("p5", "p1"),
        k("m1", 2048),
        P.padd_m("p5", "m1"),  # its v rows
        k("r5", 576),
        P.a2("mul", "r6", "r31", "r5"),
        k("r5", 2 * PRE_B),
        P.a2("add", "r6", "r6", "r5"),
        *ptr_plus("p3", "p2", "r6", "m2"),  # its biases' limbs, then sinks
        k("r5", 11),
        P.a2("lshl", "r6", "r31", "r5"),
        *ptr_plus("p6", "p2", "r6", "m3"),  # cos hi; sin hi 512 B on
        P.mov_p("p7", "p2"),
        k("m4", 2 * PRE_LO),
        P.padd_m("p7", "m4"),  # cos lo; sin lo 512 B on
        P.mov_p("p0", "p4"),
        k("m5", 1024),
        P.padd_m("p0", "m5"),  # new V rows
        k("dj0", 512),
        k("m6", 128),
        *P.loop_setup("kr", TOK, KEY),
    ]
    X_ = Ring(["x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10"])
    D_ = Ring(["dm0", "dm1", "dm2", "dm3", "dm4"])
    body = []

    def biased(p, at, nb):
        """the next 32 f32 of p plus the bias pair (limbs at bias + nb[0], nb[1] bytes), as an accumulator"""
        dm = D_.get()
        ops = [sm_gen.vlda_bm("bmll" + dm[2:], p), sm_gen.vlda_bm("bmlh" + dm[2:], p)]
        for off in nb:
            b = X_.get()
            ops += [sm_gen.vldb_xi(b, "p3", off), xx("mac", dm, b, ones, dm)]
            X_.put(b)
        return dm, ops

    def split(dm):
        h, lo = X_.get(), X_.get()
        ops = [
            sm_gen.vconv_tox(h, "cml" + dm[2:]),
            xx("msc", dm, h, ones, dm),
            sm_gen.vconv_tox(lo, "cml" + dm[2:]),
        ]
        D_.put(dm)
        return h, lo, ops

    dA, o = biased("p1", 0, (0, 128))
    body += o
    ah, al, o = split(dA)
    body += o
    dB, o = biased("p1", 0, (64, 192))
    body += o
    bh, bl, o = split(dB)
    body += o
    c, cc, n, nn = X_.get(), X_.get(), X_.get(), X_.get()
    body += [
        vlda_xj(n, "p6", "dj0"),
        sm_gen.vlda_x(c, "p6"),
        vlda_xj(nn, "p7", "dj0"),
        sm_gen.vlda_x(cc, "p7"),
    ]
    for out, chain in (
        (
            0,
            [
                ("mul", ah, c),
                ("mac", ah, cc),
                ("mac", al, c),
                ("msc", bh, n),
                ("msc", bh, nn),
                ("msc", bl, n),
            ],
        ),
        (
            64,
            [
                ("mul", bh, c),
                ("mac", bh, cc),
                ("mac", bl, c),
                ("mac", ah, n),
                ("mac", ah, nn),
                ("mac", al, n),
            ],
        ),
    ):
        dm = D_.get()
        for kind, a, b in chain:
            body += [xx(kind, dm, a, b, None if kind == "mul" else dm)]
        x = X_.get()
        body += [sm_gen.vconv_tox(x, "cml" + dm[2:]), sm_gen.vst_xi(x, "p4", out)]
        X_.put(x)
        D_.put(dm)
    X_.put(ah, al, bh, bl, c, cc, n, nn)
    for h in range(2):
        dm, o = biased("p5", 0, (256 + 64 * h, 384 + 64 * h))
        x = X_.get()
        body += o + [
            sm_gen.vconv_tox(x, "cml" + dm[2:]),
            sm_gen.vst_xi(x, "p0", 64 * h),
        ]
        X_.put(x)
        D_.put(dm)
    body += [P.padd_m("p4", "m6"), P.padd_m("p0", "m6")]
    # then the sinks, and att_q on head j's rows with its RoPE rows and q bias
    entry = [
        k("m0", 512),
        P.padd_m("p3", "m0"),
        sm_gen.vldb_xi("x0", "p3", 0),
        k("m1", 1024),
        P.padd_m("p4", "m1"),
        sm_gen.vst_xi("x0", "p4", 0),
        k("r5", 13),
        P.a2("lshl", "r6", "r31", "r5"),
        *ptr_plus("p0", "r28", "r6", "m2"),
        k("r5", 11),
        P.a2("lshl", "r6", "r31", "r5"),
        *ptr_plus("p1", "r30", "r6", "m3"),
        P.mov_p("p2", "r29"),
    ]
    return [*schedule(setup), P.Loop(schedule(body), "kr"), *q_items(entry)]


# models of the glue


def pre_head_model(qr, kv, st, j):
    """qr bf16 bits [2][4096], kv f32 [2][1024], st bf16 bits; -> (kn bf16 bits [1056], qb bytes)"""
    v = bytes_bf16(np.asarray(st, np.uint16).view(np.uint8))
    bias = v[PRE_B + 288 * j :][:288]
    ch, cl = v[PRE_RW + 1024 * j :][:256], v[PRE_LO:][:256]
    sh, sl = v[PRE_RW + 1024 * j + 256 :][:256], v[PRE_LO + 256 :][:256]
    kr, vr = kv[j, :512].reshape(TOK, 64), kv[j, 512:].reshape(TOK, 64)

    def biased(x, bh, bl):
        return hw_mac(hw_mac(np.asarray(x, f32), bh, 1.0), bl, 1.0)

    def split(a):
        h = bf(a)
        return h, bf(hw_mac(a, h, 1.0, -1.0))

    kn = np.zeros(1056, f32)
    for t in range(TOK):
        ah, al = split(biased(kr[t, :32], bias[:32], bias[64:96]))
        bh, bl = split(biased(kr[t, 32:], bias[32:64], bias[96:128]))
        c, cc, n, nn = (r[32 * t :][:32] for r in (ch, cl, sh, sl))
        lo = hw_mul(ah, c)
        for a, b, s in (
            (ah, cc, 1),
            (al, c, 1),
            (bh, n, -1),
            (bh, nn, -1),
            (bl, n, -1),
        ):
            lo = hw_mac(lo, a, b, s)
        hi = hw_mul(bh, c)
        for a, b in ((bh, cc), (bl, c), (ah, n), (ah, nn), (al, n)):
            hi = hw_mac(hi, a, b)
        kn[64 * t :][:32], kn[64 * t + 32 :][:32] = bf(lo), bf(hi)
        for h in range(2):
            kn[512 + 64 * t + 32 * h :][:32] = bf(
                biased(
                    vr[t, 32 * h :][:32],
                    bias[128 + 32 * h :][:32],
                    bias[192 + 32 * h :][:32],
                )
            )
    kn[1024:] = bias[256:]
    rw = bf16_bytes(v[PRE_RW + 1024 * j :][:1024])
    return bf16_bytes(kn).view(np.uint16), att_q(
        np.asarray(qr[j], np.uint16).view(np.uint8), rw
    )


def sim_pre_head(seed=0, j=1):
    rng = np.random.default_rng(seed)
    qr = (
        bf16_bytes(bf(rng.normal(0, 2, 2 * 4096).astype(f32)))
        .view(np.uint16)
        .reshape(2, 4096)
    )
    kv = rng.normal(0, 2, (2, 1024)).astype(f32)
    st = bf16_bytes(bf(rng.normal(0, 0.5, 3200).astype(f32))).view(np.uint16)
    mem = np.zeros(1 << 17, np.uint8)
    QR, KV, ST, QB, KN, CN, SP = 0x1000, 0x6000, 0x8000, 0xA000, 0xD000, 0xE000, 0x1E000
    mem[QR : QR + qr.nbytes] = qr.view(np.uint8).ravel()
    mem[KV : KV + kv.nbytes] = kv.view(np.uint8).ravel()
    mem[ST : ST + st.nbytes] = st.view(np.uint8)
    mem[CN + C_HEAD : CN + C_HEAD + 4] = np.array([j], np.int32).view(np.uint8)
    run_items(
        AttnSim(mem, dict(p0=QR, p1=KV, p2=ST, p3=QB, p4=KN, p5=CN, sp=SP)),
        pre_head_items(),
    )
    kn, qb = pre_head_model(qr, kv, st, j)
    bad_kn = np.flatnonzero(mem[KN : KN + 2112].view(np.uint16) != kn)
    bad_qb = np.flatnonzero(mem[QB : QB + qb.size] != qb)
    cnt = int(mem[CN + C_HEAD : CN + C_HEAD + 4].view(np.int32)[0])
    return bad_kn, bad_qb, cnt == j + 1


def sim_pre_feed(seed=0):
    """all 40 pieces through pre_feed against their placement and rounding"""
    rng = np.random.default_rng(seed)
    mem = np.zeros(1 << 17, np.uint8)
    FB, QR, KV, CN = 0x1000, 0x2000, 0x8000, 0xC000
    want_q, want_kv = np.zeros(2 * 4096, f32), np.zeros(2 * 1024, f32)
    items = pre_feed_items()
    for i in range(40):
        fb = rng.normal(0, 3, 256).astype(f32)
        mem[FB : FB + 1024] = fb.view(np.uint8)
        run_items(AttnSim(mem, dict(p0=FB, p1=QR, p2=KV, p3=CN)), items)
        if i < 32:
            base = (i // 16) * 4096 + (i % 16) * 32
            for t in range(TOK):
                want_q[base + 512 * t :][:32] = bf(fb[32 * t :][:32])
        else:
            rb = (i - 32) % 4
            base = (rb // 2) * 1024 + (512 if i >= 36 else 0) + (rb % 2) * 32
            for t in range(TOK):
                want_kv[base + 64 * t :][:32] = fb[32 * t :][:32]
    bad_q = np.flatnonzero(
        mem[QR : QR + 16384].view(np.uint16) != bf16_bytes(want_q).view(np.uint16)
    )
    bad_kv = np.flatnonzero(
        mem[KV : KV + 8192].view(np.uint32) != want_kv.view(np.uint32)
    )
    return bad_q, bad_kv


def sim_pre_blob(seed=0, pair=2, bstr=288):
    """the 16 units of 4 pairs through pre_blob; the kept state against the expected copies"""
    rng = np.random.default_rng(seed)
    mem = np.zeros(1 << 17, np.uint8)
    U, ST, CN = 0x1000, 0x2000, 0x8000
    want = np.zeros(PRE_B + 2 * bstr, np.uint16)
    items = pre_blob_items(bstr)
    for q in range(16):
        u = rng.integers(0, 1 << 16, 1024, dtype=np.uint16)
        mem[U : U + 2048] = u.view(np.uint8)
        run_items(AttnSim(mem, dict(p0=U, p1=ST, p2=CN, r0=pair)), items)
        if q // 4 == pair:
            j = (q % 4) // 2
            if q % 2 == 0:
                want[PRE_RW + 1024 * j :][:512] = u[:512]
                want[PRE_LO:][:512] = u[512:]
            else:
                want[PRE_RW + 1024 * j + 512 :][:512] = u[:512]
                want[PRE_B + bstr * j :][:bstr] = u[512 : 512 + bstr]
    return np.flatnonzero(mem[ST : ST + 2 * want.size].view(np.uint16) != want)


def sim_a16_tail(seed=0, pos=37, blk=2):
    """att16_tail against the row placement"""
    rng = np.random.default_rng(seed)
    mem = np.zeros(1 << 17, np.uint8)
    KVB, ST, KN, W = 0x1000, 0x3000, 0x4000, 0x6000
    kvb = rng.integers(0, 1 << 16, 2048, dtype=np.uint16)
    kn = rng.integers(0, 1 << 16, 1056, dtype=np.uint16)
    mem[KVB : KVB + 4096] = kvb.view(np.uint8)
    mem[KN : KN + 2112] = kn.view(np.uint8)
    mem[ST : ST + 16] = np.array([pos, 0, blk, 0], np.int32).view(np.uint8)
    run_items(AttnSim(mem, dict(p0=KVB, p1=ST, p2=KN, p3=W)), a16_tail_items())
    want = kvb.copy()
    for t in range(TOK):
        j = pos + t - 16 * blk
        if 0 <= j <= 15:
            for d in range(DT):
                want[d * 128 + j * 8 :][:8] = kn[64 * t + 8 * d :][:8]
                want[1024 + (j // 8) * 512 + d * 64 + (j % 8) * 8 :][:8] = kn[
                    512 + 64 * t + 8 * d :
                ][:8]
    got, w = mem[KVB : KVB + 4096].view(np.uint16), mem[W : W + 4096].view(np.uint16)
    return np.flatnonzero(got != want), np.flatnonzero(w != want)


def sim_a16_small():
    """att16_setup, att16_mark, pre_init"""
    bad = []
    for pos, b0 in ((37, 0), (37, 2), (37, 3), (0, 0), (100, 6), (100, 7)):
        mem = np.zeros(1 << 12, np.uint8)
        run_items(
            AttnSim(mem, dict(p0=0x100, r0=pos, r1=128, r2=b0)), a16_setup_items()
        )
        run_items(AttnSim(mem, dict(p0=0x100)), a16_mark_items())
        if list(mem[0x100:0x110].view(np.int32)) != [
            pos,
            128,
            b0,
            int(b0 >= pos // 16),
        ]:
            bad.append((pos, b0))
    mem = np.full(1 << 12, 0xAB, np.uint8)
    run_items(AttnSim(mem, dict(p0=0x100)), pre_init_items())
    if list(mem[0x100:0x10C].view(np.int32)) != [0, 0, 0]:
        bad.append("pre_init")
    return bad


# ---------------------------------------------------------------- draft_attn: the drafters' attention cores


def dra_setup_items():
    """dra_setup(st, pos): no window, from block 0"""
    return schedule(
        [
            P.st_i("r0", "p0", S_P),
            k("r1", 0),
            P.st_i("r1", "p0", S_WIN),
            P.st_i("r1", "p0", S_BLK),
        ]
    )


PIECE = 288  # bytes of a [4 cores][2 limbs][288 B] chunk's piece
# dra_perm: piece q * 2 + l of a chunk takes piece l * 4 + q; as rotations [a, b, c]: a <- b <- c <- a
PERM_CYCLES = ((1, 4, 2), (3, 5, 6))


def dra_perm_items():
    """dra_perm(ob, tmp): each of ob's 4 chunks [2 limbs][4 quarters] as [4 quarters][2 limbs], in place (tmp
    unused): the moved pieces' two 3-cycles, each a store after the loads of the piece it overwrites
    """
    at = {
        n: "p%d" % (n + 1) for n in range(1, 7)
    }  # piece n, + 128 so its 9 words are in reach
    body = []
    for n, p in at.items():
        body += [k("m0", PIECE * n + 128), P.mov_p(p, "p0"), P.padd_m(p, "m0")]
    regs = ["wl%d" % i for i in range(12)] + ["wh%d" % i for i in range(12)]
    loads = {}

    def load(n, ws):
        ops = [
            (ld_w_i if i % 2 else ldb_w_i)(w, at[n], 32 * i - 128)
            for i, w in enumerate(ws)
        ]
        loads[n] = ops
        return ops

    def store(n, ws, tag):
        ops = [P.st_w_i(w, at[n], 32 * i - 128) for i, w in enumerate(ws)]
        mem_after(loads[n], ops, tag)
        return ops

    for c, (a, b, cc) in enumerate(PERM_CYCLES):
        keep, tmp = regs[:9], regs[9:18]
        body += load(a, keep)
        body += load(b, tmp) + store(a, tmp, "perm%d_a" % c)
        tmp2 = regs[18:] + regs[9:12]
        body += load(cc, tmp2) + store(b, tmp2, "perm%d_b" % c)
        body += store(cc, keep, "perm%d_c" % c)
    body += [k("m1", 4 * 2 * PIECE), P.padd_m("p0", "m1")]
    return [*schedule(P.loop_setup("pm", 4, KEY)), P.Loop(schedule(body), "pm")]


def dra_touch_items():
    """dra_touch(b): only the call, which makes the core b's writer for AIR"""
    return [[]]


def sim_dra_small(seed=0):
    rng = np.random.default_rng(seed)
    bad = []
    mem = np.zeros(1 << 16, np.uint8)
    run_items(AttnSim(mem, dict(p0=0x100, r0=1234)), dra_setup_items())
    if list(mem[0x100:0x10C].view(np.int32)) != [1234, 0, 0]:
        bad.append("dra_setup")
    ob = rng.integers(0, 256, 4 * 8 * PIECE, dtype=np.uint8)
    mem[0x1000 : 0x1000 + ob.size] = ob
    mem[0x8000 : 0x8000 + 4096] = rng.integers(0, 256, 4096, dtype=np.uint8)
    keep = mem[0x8000 : 0x8000 + 4096].copy()
    run_items(AttnSim(mem, dict(p0=0x1000, p1=0x3000)), dra_perm_items())
    want = ob.reshape(4, 2, 4, PIECE).transpose(0, 2, 1, 3).reshape(-1)
    if not np.array_equal(mem[0x1000 : 0x1000 + ob.size], want):
        bad.append("dra_perm")
    run_items(AttnSim(mem, dict(p0=0x8000)), dra_touch_items())
    if not np.array_equal(mem[0x8000 : 0x8000 + 4096], keep):
        bad.append("dra_touch")
    return bad


# ---------------------------------------------------------------- layers24_attn: the 24-wave program's attention cores


def a24_setup_items():
    """a24_setup(st, pos, b0s, ns, nf, lay): even layers slide (window 128 from block b0s, ns blocks), odd ones
    are full (from block 0, nf blocks)"""
    return schedule(
        [
            P.st_i("r0", "p0", S_P),
            k("r5", 1),
            P.a2("and", "r27", "r4", "r5"),  # full
            k("r6", 0),
            k("r7", 128),
            P.sel("r7", "r6", "r7"),
            P.sel("r1", "r6", "r1"),
            P.sel("r2", "r3", "r2"),
            P.st_i("r7", "p0", S_WIN),
            P.st_i("r1", "p0", S_BLK),
            P.st_i("r2", "p0", 16),
        ]
    )


def a24_pad_items():
    """a24_pad(ob): ob[0] = 0"""
    return schedule([k("r1", 0), P.st_i("r1", "p0", 0)])


def sim_a24_small():
    bad = []
    for lay in (0, 1, 6, 23):
        mem = np.full(1 << 12, 0xAB, np.uint8)
        run_items(
            AttnSim(mem, dict(p0=0x100, r0=300, r1=11, r2=9, r3=20, r4=lay)),
            a24_setup_items(),
        )
        sl = lay % 2 == 0
        want = [300, 128 if sl else 0, 11 if sl else 0]
        got = list(mem[0x100:0x10C].view(np.int32)) + [
            int(mem[0x110:0x114].view(np.int32)[0])
        ]
        if got != want + [9 if sl else 20]:
            bad.append(("a24_setup", lay))
    mem = np.full(1 << 12, 0xAB, np.uint8)
    run_items(AttnSim(mem, dict(p0=0x100)), a24_pad_items())
    if int(mem[0x100:0x104].view(np.int32)[0]) != 0 or mem[0x104] != 0xAB:
        bad.append("a24_pad")
    return bad


# ---------------------------------------------------------------- draft_pre: the drafters' pre core (q / k norms)

# st (bf16 elements): RoPE rows and q bias at RW + 1024 j, the low limbs at LO, per head at B + BSTR j: k / v
# biases' limbs, sinks, zeros, q_norm (QN), k_norm (KN)
DP_RW, DP_LO, DP_B, DP_BSTR, DP_QN, DP_KN = 0, 2048, 2560, 416, 288, 352
EPS = f32(1e-5)

for _k, _v in {
    "INVSQRT_mRx": (
        "II_INVSQRT_mRx",
        "alu",
        {"d0": 4, "s0": 1},
        {},
        [("R_WA_PORT", 3)],
        None,
    ),
    "VEXTRACT_32_vec_extract_imm_vaddSign1": (
        "II_VEXTRACT_32_vec_extract_imm_vaddSign1",
        "mv",
        {"dst": 2, "s1": 1, "idx": 1},
        {"dst": "NoBypass", "s1": "MV_Bypass", "idx": "NoBypass"},
        [("L_WM_PORT", 1)],
        None,
    ),
}.items():
    itin.TABLE.setdefault(_k, _v)


def invsqrt_model(x):
    """host stand-in for the core's invsqrt instruction (within an ulp of it), which the kernel issues"""
    return (1.0 / np.sqrt(np.asarray(x, np.float64))).astype(f32)


def fmul(a, b):
    """IEEE float32 product"""
    return (np.asarray(a, f32) * np.asarray(b, f32)).astype(f32)


def norm_scale_model(m, n=64):
    """head_norm's scalar part: the sum of squares m of n values -> r = 1 / sqrt(m / n + eps), two Newton steps"""
    m = np.asarray(m, f32)
    x = hw_add((m.astype(np.float64) / n).astype(f32), EPS)
    r, h = invsqrt_model(x), fmul(x, f32(0.5))
    for _ in range(2):
        r = fmul(r, hw_add(fmul(fmul(h, -r), r), f32(1.5)))
    return r


def head_norm_model(a, b, w):
    """head_norm: a, b a head's dims 0-31 / 32-63 (bf16 values), w its weight [64]"""
    s = hw_mac(hw_mul(a, a), b, b)
    m = np.zeros(1, f32)
    for v in s:
        m = hw_add(m, v)
    r = norm_scale_model(m)
    rh = bf(r)
    rl = bf(hw_add(r, -rh))
    na, nb = hw_mac(hw_mul(a, rh), a, rl), hw_mac(hw_mul(b, rh), b, rl)
    return bf(hw_mul(bf(na), w[:32])), bf(hw_mul(bf(nb), w[32:]))


def dpre_head_model(qr, kv, st, j):
    """qr bf16 bits [2][4096], kv f32 [2][1024], st bf16 bits -> (kn bf16 bits [1056], qb bytes)"""
    v = bytes_bf16(np.asarray(st, np.uint16).view(np.uint8))
    bias = v[DP_B + DP_BSTR * j :][:DP_BSTR]
    ch, cl = v[DP_RW + 1024 * j :][:256], v[DP_LO:][:256]
    sh, sl = v[DP_RW + 1024 * j + 256 :][:256], v[DP_LO + 256 :][:256]
    kr, vr = kv[j, :512].reshape(TOK, 64), kv[j, 512:].reshape(TOK, 64)

    def biased(x, bh, bl):
        return hw_mac(hw_mac(np.asarray(x, f32), bh, 1.0), bl, 1.0)

    kn = np.zeros(1056, f32)
    for t in range(TOK):
        a = bf(biased(kr[t, :32], bias[:32], bias[64:96]))
        b = bf(biased(kr[t, 32:], bias[32:64], bias[96:128]))
        a, b = head_norm_model(a, b, bias[DP_KN:][:64])
        c, cc, n, nn = (r[32 * t :][:32] for r in (ch, cl, sh, sl))
        lo = hw_mac(hw_mac(hw_mac(hw_mul(a, c), a, cc), b, n, -1.0), b, nn, -1.0)
        hi = hw_mac(hw_mac(hw_mac(hw_mul(b, c), b, cc), a, n), a, nn)
        kn[64 * t :][:32], kn[64 * t + 32 :][:32] = bf(lo), bf(hi)
        for h in range(2):
            kn[512 + 64 * t + 32 * h :][:32] = bf(
                biased(
                    vr[t, 32 * h :][:32],
                    bias[128 + 32 * h :][:32],
                    bias[192 + 32 * h :][:32],
                )
            )
    kn[1024:] = bias[256:288]
    rw = v[DP_RW + 1024 * j :][:1024]
    cos, sin, bq = (
        rw[:256].reshape(TOK, 32),
        rw[256:512].reshape(TOK, 32),
        rw[512:].reshape(QH, DH),
    )
    q = bytes_bf16(np.asarray(qr[j], np.uint16).view(np.uint8)).reshape(TOK, QH, DH)
    out = []
    for t in range(TOK):
        qq = np.zeros((QH, DH), f32)
        for h in range(QH):
            a = bf(hw_mac(hw_mul(q[t, h, :32], 1.0), bq[h, :32], 1.0))
            c = bf(hw_mac(hw_mul(q[t, h, 32:], 1.0), bq[h, 32:], 1.0))
            a, c = head_norm_model(a, c, bias[DP_QN:][:64])
            lo = hw_mac(hw_mul(a, cos[t]), c, sin[t], -1.0)
            hi = hw_mac(hw_mul(c, cos[t]), a, sin[t])
            qq[h, :32], qq[h, 32:] = bf(hw_mul(bf(lo), 0.125)), bf(
                hw_mul(bf(hi), 0.125)
            )
        for d in range(DT):
            hb, lb, _, _ = split(qq[:, 8 * d : 8 * d + 8].reshape(-1))
            out += [hb, lb]
    return bf16_bytes(kn).view(np.uint16), np.concatenate(out)


def invsqrt_op(d, s):
    return Op(
        "INVSQRT_mRx", f"invsqrt {d}, {s}", [(s, "s0")], [(d, "d0")], ("invsqrt", d)
    )


def vextract32(r, x, i=0):
    return Op(
        "VEXTRACT_32_vec_extract_imm_vaddSign1",
        f"vextract.32 {r}, {x}, #{i}, vaddsign1",
        [(x, "s1")],
        [(r, "dst")],
        ("ext32", r, i),
    )


DP_SCR = -1088  # 1 KB scratch: squares (P0, P1), then the q rows (P3)
DP_MS = DP_SCR - 320  # the 72 sums of squares (64 q, then 8 k)
DP_R = DP_MS - 320  # the 72 scales
DP_FRAME = 1984


def lane_op_ops(name, out, s, kdm):
    """out = the device's fp32 add (name add) or difference (sub: k - s) of scalar s and the constant in kdm's
    first lane: the scalar fp32 add, done as vadd.f / vsub.f on lane 0"""
    return [
        P.vbcst32("x0", s),
        sm_gen.vmov_bm("bmll0", "x0"),
        (
            P.vfadd(name, "dm1", kdm, "dm0", CFG_F)
            if name == "sub"
            else P.vfadd(name, "dm1", "dm0", kdm, CFG_F)
        ),
        vmov_x("x2", "bmll1"),
        vextract32(out, "x2"),
    ]


def div64_ops(K, m, xs, t):
    """xs = m / 64, exact; a smaller m vanishes against eps either way"""
    return [
        P.a2("sub", xs, m, K(6 << 23)),
        P.a2("lt", "r27", xs, K(0)),
        P.sel(xs, K(0), xs),
    ]


def norm_body(K, div=div64_ops):
    """one norm's scale r from its sum of squares m (lda [p0], st [p1]): r = invsqrt(div(m) + eps), two Newton
    steps r (1.5 - x / 2 r r), the products by inline IEEE multiplies. dm2 / dm3: eps / 1.5 in every lane;
    r1 (vadd.f's configuration) and r2 .. r15 (K's constants) are kept"""
    T = ["r20", "r21", "r22", "r23", "r24"]
    m, xs, x, r, h, u = "r16", "r17", "r18", "r25", "r26", "r28"
    s0, s1, s2 = "r29", "r30", "r31"  # the split of h, then of h r, then of 1.5 - h r r
    er, r1, r0 = "r0", "r19", "r16"  # the split of r
    ops = [
        P.lda_p(m, "p0"),
        *div(K, m, xs, T + [r, h, u, s0, s1, s2, er, r1]),
        *lane_op_ops("add", x, xs, "dm2"),
        invsqrt_op(r, x),
        P.a2("sub", h, x, K(1 << 23)),  # x / 2, exact
    ]
    for _ in range(2):
        ops += P.split_ops(K, h, s0, s1, s2) + P.split_ops(K, r, er, r1, r0)
        ops += P.fmul_ops(K, u, s0, s1, s2, er, r1, r0, T)  # h r
        ops += P.split_ops(K, u, s0, s1, s2)
        ops += P.fmul_ops(K, u, s0, s1, s2, er, r1, r0, T)  # h r r
        ops += lane_op_ops("sub", u, u, "dm3")  # 1.5 - h r r
        ops += P.split_ops(K, u, s0, s1, s2)
        ops += P.fmul_ops(K, r, er, r1, r0, s0, s1, s2, T)
    ops += [P.st_p(r, "p1")]
    return ops


def norm_items(n):
    """the norm loop over n sums at sp + DP_MS into sp + DP_R"""
    K = P.Pool(["r%d" % i for i in range(2, 16)])
    body = norm_body(K)
    setup = K.setup() + [
        movxm("r16", 0x3727C5AC),
        movxm("r17", 0x3FC00000),
        P.vbcst32("x4", "r16"),
        P.vbcst32("x6", "r17"),
        sm_gen.vmov_bm("bmll2", "x4"),
        sm_gen.vmov_bm("bmll3", "x6"),
        movxm(CFG_F, 60, True),
        *P.ptr_ops("p0", DP_MS, "m0"),
        *P.ptr_ops("p1", DP_R, "m1"),
        *P.loop_setup("nm", n, KEY),
    ]
    return [*schedule(setup), P.Loop(schedule(body), "nm")]


M_ZLO, M_ZHI, M_HI8 = (
    "r6",
    "r7",
    "r8",
)  # shuffle modes 16, 17 (zip 32-bit lanes), 11 (lanes 8-15 down)


def sum8_ops(at, out):
    """the sequential sums of the 8 rows of 32 f32 at sp + at (128 B apart) into the 8 f32 at [out]
    (lane i = row i): the rows transposed by 3 rounds of 32-bit zips per 16 columns, then the lane-wise adds
    """
    ops = []
    first = True
    for blk in range(2):
        cur = ["x%d" % i for i in range(8)]
        ops += [Q.ld_sp(cur[i], at + 128 * i + 64 * blk) for i in range(8)]
        spare = ["x8", "x9", "x10", "x11"]
        for _ in range(3):
            nxt = []
            for j in range(4):
                lo, hi = spare[0], spare[1]
                ops += [
                    vshuffle(lo, cur[j], cur[j + 4], M_ZLO),
                    vshuffle(hi, cur[j], cur[j + 4], M_ZHI),
                ]
                nxt += [lo, hi]
                spare = spare[2:] + [cur[j], cur[j + 4]]
            cur = nxt
        # cur[k]: columns 2k (lanes 0-7) and 2k + 1 (lanes 8-15)
        for k in range(8):
            for odd in range(2):
                src = cur[k]
                if odd:
                    ops += [vshuffle(spare[0], src, src, M_HI8)]
                    src = spare[0]
                if first:
                    ops += [sm_gen.vmov_bm("bmll4", src)]
                    first = False
                else:
                    ops += [
                        sm_gen.vmov_bm("bmll0", src),
                        P.vfadd("add", "dm4", "dm4", "dm0", CFG_F),
                    ]
    ops += [vmov_x("x0", "bmll4"), P.st_w_i("wl0", out, 0)]
    return ops


def k_rows_ops(t_ptr, bias):
    """a token's k + bk as bf16 (a: dims 0-31 in x1, b: 32-63 in x3), its f32 row from [t_ptr] (post-increment),
    the bias limbs at [bias]"""
    ops = []
    for half, x in ((0, "x1"), (1, "x3")):
        dm = "dm%d" % half
        ops += [
            sm_gen.vlda_bm("bmll" + dm[2:], t_ptr),
            sm_gen.vlda_bm("bmlh" + dm[2:], t_ptr),
        ]
        for off in (64 * half, 128 + 64 * half):
            ops += [sm_gen.vldb_xi("x5", bias, off), xx("mac", dm, "x5", "x11", dm)]
        ops += [sm_gen.vconv_tox(x, "cml" + dm[2:])]
    return ops


def q_rows_ops(qp, bq, h, ones, xa, xc, dms):
    """head h's q + bq as bf16 (dims 0-31 in xa, 32-63 in xc): rows at [qp - 512], biases at [bq - 512], 128 B a
    head"""
    ops = []
    for x, off, dm in ((xa, 0, dms[0]), (xc, 64, dms[1])):
        ops += [
            sm_gen.vldb_xi("x5", qp, 128 * h + off - 512),
            xx("mul", dm, "x5", ones),
        ]
        ops += [
            sm_gen.vldb_xi("x5", bq, 128 * h + off - 512),
            xx("mac", dm, "x5", ones, dm),
        ]
        ops += [sm_gen.vconv_tox(x, "cml" + dm[2:])]
    return ops


def squares_ops(xa, xc, dm, at):
    """xa^2 + xc^2 (32 f32) to sp + at"""
    return [
        xx("mul", dm, xa, xa),
        xx("mac", dm, xc, xc, dm),
        P.st_bm_sp("bmll" + dm[2:], at),
        P.st_bm_sp("bmlh" + dm[2:], at + 64),
    ]


def scale_ops(rp, off, xh, xl):
    """rh / rl of the scale at [rp + off], broadcast to 32 bf16 lanes: rh = bf16(r), rl = bf16(r - rh)"""
    return [
        lda_i("r20", rp, off),
        P.vbcst32("x0", "r20"),
        sm_gen.vmov_bm("bmll3", "x0"),
        sm_gen.vmov_bm("bmlh3", "x0"),
        sm_gen.vconv_tox(xh, "cml3"),
        sm_gen.vconv_toacc("cml4", xh),
        P.vfadd("sub", "dm4", "dm3", "dm4", CFG_F),
        sm_gen.vconv_tox(xl, "cml4"),
    ]


def normed_ops(xa, xh, xl, w, dm):
    """xa = bf16(bf16(xa rh + xa rl) w)"""
    return [
        xx("mul", dm, xa, xh),
        xx("mac", dm, xa, xl, dm),
        sm_gen.vconv_tox(xa, "cml" + dm[2:]),
        xx("mul", dm, xa, w),
        sm_gen.vconv_tox(xa, "cml" + dm[2:]),
    ]


DP_SAVE = DP_R - 64  # j, qr, kv, st, qb, kn
DP_NI = DP_SAVE - 64  # the -I tile's mantissas
SAVED = {"j": 0, "qr": 4, "kv": 8, "st": 12, "qb": 16, "kn": 20}


def saved(*names):
    """the saved scalars into r31 (j) and r28, r29, ... (the rest, in order) through p7"""
    ops = P.ptr_ops("p7", DP_SAVE, "m7")
    regs = {}
    for i, n in enumerate(names):
        r = (
            "r31"
            if n == "j"
            else "r%d" % (28 + len([m for m in names[:i] if m != "j"]))
        )
        ops += [lda_i(r, "p7", SAVED[n])]
        regs[n] = r
    return ops, regs


def based(p, base, mul, add, m):
    """p = base + j mul + add (j in r31)"""
    return [
        k("r20", mul),
        P.a2("mul", "r20", "r31", "r20"),
        k("r21", add),
        P.a2("add", "r20", "r20", "r21"),
    ] + [
        P.movs(m, "r20"),
        P.mov_p(p, base),
        P.padd_m(p, m),
    ]


def dpre_q_out_ops():
    """a token's 8 heads: q + bq, the norm, RoPE, 1/8, then its 8 dim tiles' two limbs into the stream.
    p0 its q rows, p1 the q bias, p3 its scales, p4 q_norm, p5 its cos (sin 512 B on), p6 / p7 the q row
    scratch (+256 / +768); x11 ones, x10 1/8, ex4 -I"""
    ones, eighth, cs, sn, wl, wh = "x11", "x10", "x8", "x9", "x6", "x7"
    ops = [
        sm_gen.vldb_xi(cs, "p5", 0),
        vlda_xj(sn, "p5", "dj0"),
        sm_gen.vldb_xi(wl, "p4", 0),
        sm_gen.vldb_xi(wh, "p4", 64),
    ]
    stores = []
    for h in range(QH):
        a, c, rh, rl = "x1", "x2", "x3", "x0"
        ops += q_rows_ops("p0", "p1", h, ones, a, c, ("dm0", "dm1"))
        ops += scale_ops("p3", 4 * h, rh, rl)
        ops += normed_ops(a, rh, rl, wl, "dm0") + normed_ops(c, rh, rl, wh, "dm1")
        pq, at = ("p6" if h < 4 else "p7"), 128 * (h % 4) - 256
        for out, chain in (
            (0, [("mul", a, cs), ("msc", c, sn)]),
            (64, [("mul", c, cs), ("mac", a, sn)]),
        ):
            for kind, x, y in chain:
                ops += [xx(kind, "dm2", x, y, None if kind == "mul" else "dm2")]
            ops += [
                sm_gen.vconv_tox("x5", "cml2"),
                xx("mul", "dm2", "x5", eighth),
                sm_gen.vconv_tox("x5", "cml2"),
            ]
            st = sm_gen.vst_xi("x5", pq, at + out)
            stores.append(st)
            ops += [st]
    # the tiles: piece pairs k of head pairs [h | h + 1], shuffled into dim tiles 2k, 2k + 1
    X_ = Ring(["x0", "x1", "x2", "x3", "x5", "x6", "x7", "x8", "x9"])
    D_ = Ring(["dm0", "dm1", "dm2", "dm3", "dm4"])
    loads = []
    for kk in range(4):
        src = []
        for hp in range(4):
            x = X_.get()
            pq, off = ("p6" if hp < 2 else "p7"), (2 * (hp % 2) - 2) * 128
            ld = [
                ld_w_i("wl" + x[1:], pq, off + 32 * kk),
                ldb_w_i("wh" + x[1:], pq, off + 128 + 32 * kk),
            ]
            loads += ld
            ops += ld
            src.append(x)
        for mode in ("r8", "r9"):
            dt = D_.get()
            for half, (a, b) in (("l", src[:2]), ("h", src[2:])):
                x = X_.get()
                ops += [
                    vshuffle(x, a, b, mode),
                    sm_gen.vconv_toacc("cm%s%s" % (half, dt[2:]), x),
                ]
                X_.put(x)
            ex, du = X_.get(), D_.get()
            ops += split_push("ex" + ex[1:], dt, du)
            X_.put(ex)
            D_.put(dt, du)
        X_.put(*src)
    mem_after(stores, loads, "qrows")
    ops += [P.padd_m("p0", "m1"), P.padd_m("p3", "m2"), P.padd_m("p5", "m3")]
    return ops


def dpre_k_out_ops():
    """a token's k + bk, the norm, RoPE (two-limb cos / sin) into kn. p0 its k rows (f32, post-increment), p1 the
    biases, p3 its scale, p4 k_norm, p5 / p6 its cos hi / lo (sin 512 B on), p7 its kn row; x11 ones
    """
    ops = [
        sm_gen.vldb_xi("x6", "p4", 0),
        sm_gen.vldb_xi("x7", "p4", 64),
        sm_gen.vldb_xi("x8", "p5", 0),
        vlda_xj("x9", "p5", "dj0"),
        sm_gen.vldb_xi("x10", "p6", 0),
        vlda_xj("x4", "p6", "dj0"),
    ]
    ops += k_rows_ops("p0", "p1")  # a in x1, b in x3
    ops += scale_ops("p3", 0, "x0", "x2")
    ops += normed_ops("x1", "x0", "x2", "x6", "dm0") + normed_ops(
        "x3", "x0", "x2", "x7", "dm1"
    )
    a, b, c, n, cc, nn = "x1", "x3", "x8", "x9", "x10", "x4"
    for out, dm, xo, chain in (
        (
            0,
            "dm2",
            "x5",
            [("mul", a, c), ("mac", a, cc), ("msc", b, n), ("msc", b, nn)],
        ),
        (
            64,
            "dm3",
            "x0",
            [("mul", b, c), ("mac", b, cc), ("mac", a, n), ("mac", a, nn)],
        ),
    ):
        for kind, x, y in chain:
            ops += [xx(kind, dm, x, y, None if kind == "mul" else dm)]
        ops += [sm_gen.vconv_tox(xo, "cml" + dm[2:]), sm_gen.vst_xi(xo, "p7", out)]
    ops += [
        P.padd_m("p3", "m1"),
        P.padd_m("p5", "m2"),
        P.padd_m("p6", "m2"),
        P.padd_m("p7", "m3"),
    ]
    return ops


def dpre_v_out_ops():
    """a token's v + bv as bf16 rows: p0 its v rows (f32, post-increment), p1 the biases, p7 its vn row"""
    ops = []
    for h in range(2):
        dm = "dm%d" % h
        ops += [
            sm_gen.vlda_bm("bmll" + dm[2:], "p0"),
            sm_gen.vlda_bm("bmlh" + dm[2:], "p0"),
        ]
        for i, off in enumerate((256 + 64 * h, 384 + 64 * h)):
            x = "x%d" % (2 + 2 * h + i)
            ops += [sm_gen.vldb_xi(x, "p1", off), xx("mac", dm, x, "x11", dm)]
        ops += [
            sm_gen.vconv_tox("x%d" % (8 + h), "cml" + dm[2:]),
            sm_gen.vst_xi("x%d" % (8 + h), "p7", 64 * h),
        ]
    ops += [P.padd_m("p7", "m3")]
    return ops


def dpre_head_items():
    """dpre_head(qr, kv, st, qb, kn, cnt) for head j = cnt's head count: the k rows' squares and their sums, the q
    rows' per token, the 72 scales, then the q tiles, the k rows, the v rows and the sinks
    """
    bias = (2 * DP_BSTR, 2 * DP_B)
    entry = [
        lda_i("r31", "p5", C_HEAD),
        P.addi("r20", "r31", 1),
        P.st_i("r20", "p5", C_HEAD),
        *P.ptr_ops("p7", DP_SAVE, "m7"),
        P.st_i("r31", "p7", SAVED["j"]),
        P.mov_p("r28", "p0"),
        P.mov_p("r29", "p1"),
        P.mov_p("r30", "p2"),
        P.st_i("r28", "p7", SAVED["qr"]),
        P.st_i("r29", "p7", SAVED["kv"]),
        P.st_i("r30", "p7", SAVED["st"]),
        P.mov_p("r24", "p3"),
        P.st_i("r24", "p7", SAVED["qb"]),
        P.mov_p("r24", "p4"),
        P.st_i("r24", "p7", SAVED["kn"]),
        movxm(CFG_Q, 828),
        movxm(CFG_F, 60, True),
        movxm(M_ZLO, 16, True),
        movxm(M_ZHI, 17, True),
        movxm(M_HI8, 11, True),
        *bcst("x11", "r20", 0x3F80),
        k("dj0", 512),
    ]
    # P0: the k rows' squares
    p0 = entry + based("p0", "r29", 4096, 0, "m0") + based("p1", "r30", *bias, "m1")
    p0 += [*P.ptr_ops("p6", DP_SCR, "m2"), *P.loop_setup("dk", TOK, KEY)]
    body0 = k_rows_ops("p0", "p1") + [
        xx("mul", "dm2", "x1", "x1"),
        xx("mac", "dm2", "x3", "x3", "dm2"),
        sm_gen.vst_bm("bmll2", "p6"),
        sm_gen.vst_bm("bmlh2", "p6"),
    ]
    p0b = [*P.ptr_ops("p6", DP_MS + 4 * 64, "m0")] + sum8_ops(DP_SCR, "p6")
    # P1: the q rows' squares, a token a trip
    l1, r1 = saved("j", "qr", "st")
    p1 = (
        l1
        + based("p0", r1["qr"], 8192, 512, "m0")
        + based("p1", r1["st"], 2048, 1536, "m1")
    )
    p1 += [
        *P.ptr_ops("p6", DP_MS, "m2"),
        k("m3", 1024),
        k("m4", 32),
        *P.loop_setup("dq", TOK, KEY),
    ]
    body1, stores = [*bcst("x11", "r20", 0x3F80)], []
    for h in range(QH):
        body1 += q_rows_ops("p0", "p1", h, "x11", "x1", "x2", ("dm0", "dm1"))
        sq = squares_ops("x1", "x2", "dm2", DP_SCR + 128 * h)
        stores += sq[2:]
        body1 += sq
    sums = sum8_ops(DP_SCR, "p6")
    mem_after(stores, [o for o in sums if o.sem[0] == "ldxi"], "squares")
    body1 += sums + [P.padd_m("p0", "m3"), P.padd_m("p6", "m4")]
    # P3q: the q tiles
    l3, r3 = saved("j", "qr", "st", "qb")
    p3q = l3 + [
        movxm(CFG_Q, 828),
        movxm(CFG_F, 60, True),
        movxm(CFG_B, 780),
        movxm("r8", 8, True),
        movxm("r9", 9, True),
        *bcst("x11", "r20", 0x3F80),
        *bcst("x10", "r21", 0x3E00),
        Q.ld_sp("x4", DP_NI),
        movxm("r22", 0x85858585),
        X.eset_half(4, "l", "r22"),
        X.eset_half(4, "h", "r22"),
        P.mov_p("p2", r3["qb"]),
        movxm("r26", 0, True),
        k("dj0", 512),
    ]
    p3q += based("p0", r3["qr"], 8192, 512, "m0") + based(
        "p1", r3["st"], 2048, 1536, "m1"
    )
    p3q += [*P.ptr_ops("p3", DP_R, "m2")]
    p3q += based("p4", r3["st"], *[bias[0], bias[1] + 2 * DP_QN], "m3")
    p3q += based("p5", r3["st"], 2048, 0, "m4")
    p3q += [*P.ptr_ops("p6", DP_SCR + 256, "m5"), *P.ptr_ops("p7", DP_SCR + 768, "m6")]
    p3q += [k("m1", 1024), k("m2", 32), k("m3", 64), *P.loop_setup("oq", TOK, KEY)]
    # P3k: the k rows; P3v: the v rows; then the sinks
    l4, r4 = saved("j", "kv", "st", "kn")
    p3k = l4 + [
        movxm(CFG_Q, 828),
        movxm(CFG_F, 60, True),
        *bcst("x11", "r20", 0x3F80),
        k("dj0", 512),
    ]
    p3k += based("p0", r4["kv"], 4096, 0, "m0") + based("p1", r4["st"], *bias, "m1")
    p3k += [*P.ptr_ops("p3", DP_R + 4 * 64, "m2")]
    p3k += based("p4", r4["st"], bias[0], bias[1] + 2 * DP_KN, "m3")
    p3k += based("p5", r4["st"], 2048, 0, "m4")
    p3k += [
        k("m5", 2 * DP_LO),
        P.mov_p("p6", r4["st"]),
        P.padd_m("p6", "m5"),
        P.mov_p("p7", r4["kn"]),
    ]
    p3k += [k("m1", 4), k("m2", 64), k("m3", 128), *P.loop_setup("ok", TOK, KEY)]
    l5, r5 = saved("j", "kv", "st", "kn")
    p3v = l5 + [movxm(CFG_Q, 828), *bcst("x11", "r20", 0x3F80)]
    p3v += based("p0", r5["kv"], 4096, 2048, "m0") + based("p1", r5["st"], *bias, "m1")
    p3v += [
        k("m2", 1024),
        P.mov_p("p7", r5["kn"]),
        P.padd_m("p7", "m2"),
        k("m3", 128),
        *P.loop_setup("ov", TOK, KEY),
    ]
    sinks = [k("m0", 512), P.padd_m("p1", "m0"), sm_gen.vldb_xi("x0", "p1", 0)]
    sinks += [
        k("m1", 2048),
        P.mov_p("p6", r5["kn"]),
        P.padd_m("p6", "m1"),
        sm_gen.vst_xi("x0", "p6", 0),
    ]
    ni = [
        movxm("r16", 0x08040201),
        movxm("r17", 0x80402010),
        movxm("r18", 0, True),
        movxm("r19", 255, True),
        Q.vbcst8("x8", "r18"),
        Q.vbcst8("x9", "r19"),
        X.vsel8("x4", "x8", "x9", "r17:r16"),
        Q.st_sp("x4", DP_NI),
    ]
    return [
        *schedule(p0 + ni),
        P.Loop(schedule(body0), "dk"),
        *schedule(p0b + p1),
        P.Loop(schedule(body1), "dq"),
        *norm_items(QH * TOK + TOK),
        *schedule(p3q),
        P.Loop(schedule(dpre_q_out_ops()), "oq"),
        *schedule(p3k),
        P.Loop(schedule(dpre_k_out_ops()), "ok"),
        *schedule(p3v),
        P.Loop(schedule(dpre_v_out_ops()), "ov"),
        *schedule(sinks),
    ]


def sim_dpre_head(seed=0, j=1):
    rng = np.random.default_rng(seed)
    qr = (
        bf16_bytes(bf(rng.normal(0, 2, 2 * 4096).astype(f32)))
        .view(np.uint16)
        .reshape(2, 4096)
    )
    kv = rng.normal(0, 2, (2, 1024)).astype(f32)
    stv = bf(rng.normal(0, 0.5, 3392).astype(f32))
    stv[DP_LO : DP_LO + 512] *= f32(1 / 256)  # the RoPE rows' low limbs are small
    st = bf16_bytes(stv).view(np.uint16)
    mem = np.zeros(1 << 17, np.uint8)
    QR, KV, ST, QB, KN, CN, SP = 0x1000, 0x6000, 0x8000, 0xA000, 0xD000, 0xE000, 0x1E000
    mem[QR : QR + qr.nbytes] = qr.view(np.uint8).ravel()
    mem[KV : KV + kv.nbytes] = kv.view(np.uint8).ravel()
    mem[ST : ST + st.nbytes] = st.view(np.uint8)
    mem[CN + C_HEAD : CN + C_HEAD + 4] = np.array([j], np.int32).view(np.uint8)
    run_items(
        AttnSim(mem, dict(p0=QR, p1=KV, p2=ST, p3=QB, p4=KN, p5=CN, sp=SP)),
        dpre_head_items(),
    )
    kn, qb = dpre_head_model(qr, kv, st, j)
    bad_kn = np.flatnonzero(mem[KN : KN + 2112].view(np.uint16) != kn)
    bad_qb = np.flatnonzero(mem[QB : QB + qb.size] != qb)
    return bad_kn, bad_qb


# ---------------------------------------------------------------- functions

ARGS = {
    # att_q(q rows, rw, q tiles)
    "att_q": (3, [], Q_FRAME),
    # att_blk(qb, kvb, kf, vf, m, s, y, block, pos, win): y, the 7th pointer, on the stack
    "att_blk": (
        10,
        [
            "mov p6, sp",
            "movxm m0, #-%d" % (BLK_FRAME + 4),
            "padda [p6], m0",
            "lda p6, [p6, #0]",
        ]
        + ["nop"] * 7
        + ["mov crupsmode, #0", "mov crsrsmode, #0"],
        BLK_FRAME,
    ),
    # att_init(sinks, m, y)
    "att_init": (3, [], 0),
    "att16_setup": (4, [], 0),
    "att16_mark": (1, [], 0),
    "att16_init": (3, [], 0),
    "att16_tail": (4, [], 0),
    # att16_blk(qb, kvb, kf, vf, m, s, y, st): y and st, the 7th and 8th pointers, on the stack
    "att16_blk": (
        8,
        [
            "mov p6, sp",
            "movxm m0, #-%d" % (BLK_FRAME + 4),
            "padda [p6], m0",
            "lda p7, [p6, #-4]",
            "lda p6, [p6, #0]",
        ]
        + ["nop"] * 7
        + ["mov crupsmode, #0", "mov crsrsmode, #0"],
        BLK_FRAME,
    ),
    "att16_fin": (4, ["mov crupsmode, #0", "mov crsrsmode, #0"], FIN_FRAME),
    "dra_setup": (2, [], 0),
    "dra_mark": (1, [], 0),
    "dra_init": (3, [], 0),
    "dra_tail": (4, [], 0),
    "dra_fin": (4, ["mov crupsmode, #0", "mov crsrsmode, #0"], FIN_FRAME),
    "dra_perm": (2, [], 0),
    "dra_touch": (1, [], 0),
    "a24_setup": (6, [], 0),
    "a24_perm": (2, [], 0),
    "a24_touch": (1, [], 0),
    "a24_pad": (1, [], 0),
    "dpre_init": (1, [], 0),
    "dpre_blob": (4, [], 0),
    "dpre_feed": (4, [], 0),
    "dpre_head": (6, [], DP_FRAME),
    "pre_init": (1, [], 0),
    "pre_blob": (4, [], 0),
    "pre_feed": (4, [], 0),
    "pre_head": (6, [], Q_FRAME),
    # att_fin(y, m, sinks, ot)
    "att_fin": (4, ["mov crupsmode, #0", "mov crsrsmode, #0"], FIN_FRAME),
}
ARGS["dra_blk"] = ARGS["att16_blk"]  # dra_blk(qb, kvb, kf, vf, m, s, y, st)


FUNCS = ("att_q", "att_init", "att_blk", "att_fin")
A16_FUNCS = (
    "att16_setup",
    "att16_mark",
    "att16_init",
    "att16_tail",
    "att16_blk",
    "att16_fin",
)
PRE_FUNCS = ("pre_init", "pre_blob", "pre_feed", "pre_head")
DPRE_FUNCS = ("dpre_init", "dpre_blob", "dpre_feed", "dpre_head")
LA_FUNCS = A16_FUNCS + ("a24_setup", "a24_perm", "a24_touch", "a24_pad")
DRA_FUNCS = (
    "dra_setup",
    "dra_mark",
    "dra_init",
    "dra_tail",
    "dra_blk",
    "dra_fin",
    "dra_perm",
    "dra_touch",
)
# no rounding mode to set
SCALAR_ONLY = (
    "att16_setup",
    "att16_mark",
    "pre_init",
    "dra_setup",
    "dra_mark",
    "dra_perm",
    "dra_touch",
    "a24_setup",
    "a24_perm",
    "a24_touch",
    "a24_pad",
    "dpre_init",
)


def items_of(f):
    sinks = [k("m0", KN_SINKS)]
    return {
        "att_q": q_items,
        "att_init": init_items,
        "att_blk": blk_items,
        "att_fin": fin_items,
        "att16_setup": a16_setup_items,
        "att16_mark": a16_mark_items,
        "att16_init": lambda: init_items(sinks + [P.padd_m("p0", "m0")]),
        "att16_tail": a16_tail_items,
        "att16_blk": lambda: blk_items(a16_blk_entry()),
        "att16_fin": lambda: fin_items(sinks + [P.padd_m("p2", "m0")]),
        "dra_setup": dra_setup_items,
        "dra_mark": a16_mark_items,
        "dra_init": lambda: init_items(sinks + [P.padd_m("p0", "m0")]),
        "dra_tail": a16_tail_items,
        "dra_blk": lambda: blk_items(a16_blk_entry(), causal=False),
        "dra_fin": lambda: fin_items(sinks + [P.padd_m("p2", "m0")]),
        "dra_perm": dra_perm_items,
        "dra_touch": dra_touch_items,
        "a24_setup": a24_setup_items,
        "a24_perm": dra_perm_items,
        "a24_touch": dra_touch_items,
        "a24_pad": a24_pad_items,
        "dpre_init": pre_init_items,
        "dpre_blob": lambda: pre_blob_items(DP_BSTR),
        "dpre_feed": pre_feed_items,
        "dpre_head": dpre_head_items,
        "pre_init": pre_init_items,
        "pre_blob": pre_blob_items,
        "pre_feed": pre_feed_items,
        "pre_head": pre_head_items,
    }[f]()


def kernel_object(directory, name="attn_b8", funcs=FUNCS):
    """Writes directory/<name>.o (needs Peano) and returns its path."""

    def emit(grow, probe):
        return "".join(
            Q.function(
                f,
                items_of(f),
                args=ARGS,
                key=KEY,
                rnd=f not in SCALAR_ONLY,
                grow=grow.get(f, set()),
                probe=probe,
            )
            for f in funcs
        )

    return Q.assemble(directory, name, emit)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--object", default=None, help="write DIR/attn_b8.o")
    a = ap.parse_args()
    for f, items in (
        ("att_q", q_items),
        ("att_init", init_items),
        ("att_blk", blk_items),
        ("att_fin", fin_items),
    ):
        segs = [
            len(it.body) if isinstance(it, Q.Loop) else 1
            for it in items()
            if not isinstance(it, str)
        ]
        print(f"{f}: {sum(segs)} bundles")
    if a.sim:
        checks = [
            ("att_q", sim_q),
            ("att_init", sim_init),
            ("exp", sim_exp),
            ("att_fin", sim_fin),
        ]
        for f, run in checks:
            bad = run()
            print("sim", f, "OK" if not len(bad) else f"{len(bad)} differ")
            if len(bad):
                sys.exit(1)
        glue = [
            ("att16 small", sim_a16_small),
            (
                "att16_tail",
                lambda: [
                    x
                    for c in ((37, 2), (37, 3), (100, 8))
                    for x in sim_a16_tail(0, *c)
                    if len(x)
                ],
            ),
            ("pre_blob", lambda: sim_pre_blob()),
            ("pre_feed", lambda: [x for x in sim_pre_feed() if len(x)]),
            ("pre_head", lambda: [x for x in sim_pre_head()[:2] if len(x)]),
            ("draft_attn small", sim_dra_small),
            ("layers24_attn small", sim_a24_small),
            (
                "dra_blk",
                lambda: [
                    b
                    for b in check_blk(0, 40, 0, st=True, causal=False)
                    if b[1] or b[2]
                ],
            ),
        ]
        for f, run in glue:
            bad = run()
            print("sim", f, "OK" if not len(bad) else f"{len(bad)} differ")
            if len(bad):
                sys.exit(1)
        for case in ((0, 40, 0), (1, 200, 128), (4, 37, 5)):
            bad = [b for b in check_blk(*case) if b[1] or b[2]]
            print(
                "sim att_blk", case, "OK" if not bad else f"blocks (m, y bytes) {bad}"
            )
            if bad:
                sys.exit(1)
    if a.object:
        print(kernel_object(a.object))


if __name__ == "__main__":
    main()

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""attn_gen.py: GPT-OSS attention for 8 token rows on one core (attn_b8.o), as generated AIE2P assembler functions.

  att_q(qr, rw, qb)                              q tiles: bias, RoPE, then 1/8
  att_init(sinks, m, y)                          m from the sinks, y zero
  att_blk(qb, kvb, kf, vf, m, s, y, b, pos, win) key block b against the tokens at pos + t
  att_fin(y, m, sinks, ot)                       y / (denominator + e^(sink - m)) as o_proj's x

Layouts as in kernels/attn_b8.cc. The numpy model here is the C++ kernel's arithmetic with the device's rounding:
the accumulators' fp32 add and the MACs round both addends to the grid 24 bits below an exponent of the operands
before adding (hw_add, hw_mac, mma), which differs from IEEE in the last place.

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
    movxm_lbl,
    schedule,
    vbcst16,
    vshuffle,
)

import plan_gen as P
import q41_gen as Q

KEY = "at"

TOK, QH, DH, DT = 8, 8, 64, 8
f32 = np.float32


def _e2(x):
    x = np.asarray(x, np.float64)
    return np.where(x == 0, -(10**6), np.frexp(x)[1])


def hw_add(x, y):
    """the accumulators' fp32 add (vadd.f; vsub.f with -y): both rounded to the grid 24 bits below the larger"""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    E = np.maximum(_e2(x), _e2(y))
    g = np.ldexp(1.0, np.where(E < -2000, 0, E) - 24)
    return (np.rint(x / g) * g + np.rint(y / g) * g).astype(f32)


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


def att_blk(qb, kv, m, y, block, pos, win):
    """one block; qb bytes, kv [2048] bf16 bits, m [8][16] f32 (bf16 values), y f32 -> (m, y)"""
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
        hi = pos + t - kbase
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


class AttnSim(P.PlanSim, X.MxSim):
    def compute(self, op, v):
        k = op.sem[0]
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
        if k == "fadd":
            a, b = f(v["acc1"]), f(v["acc2"])
            r = hw_add(a, -b if op.sem[1] == "sub" else b)
            return [(op.sem[2], r.view(np.uint8), d("dst"))]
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


def init_items():
    """p0 = sinks, p1 = m, p2 = y: m[t] = the 8 sinks twice; y = 0"""
    pre = [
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
    ("II_DIVS", "alu", {"d0": 1, "sd_out": 1, "sd": 1, "s0": 1, "s1": 1}, {}, [], None),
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


def fin_items():
    offs, cst = exp_consts(-64)
    b_setup, b = fin_b()
    d_setup, d = fin_d()
    return [
        *schedule(cst + fin_a_ops(offs)),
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

CFG_Q = "r0"  # 828, as in the C++: 32 lanes of x operands into f32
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


def q_items():
    """p0 = q rows, p1 = rw, p2 = q tiles"""
    pre = [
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


def blk_prep_ops():
    """r0 = block, r1 = pos, r2 = win; p0 qb, p1 kvb, p2 kf, p3 vf, p4 m, p6 y. r20 = no live token; r23 the
    live tokens, r15 the first's pos + t - 16 block (its last live key), r21 = win - 1, r22 = win; p7 / p4 / p6
    its q tiles / m / y; r30 / r31 = kf / vf"""
    return [
        movxm("r10", -16, True),
        P.a2("mul", "r11", "r0", "r10"),
        P.a2("add", "r11", "r11", "r1"),  # D = pos - 16 block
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


def blk_c_ops():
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
        P.addi("r15", "r15", 1),
        P.addi("r23", "r23", -1),
        movxm("m1", QT),
        P.padd_m("p7", "m1"),
        movxm("m1", 32),
        P.padd_m("p4", "m1"),
        movxm("m1", YT_B),
        P.padd_m("p6", "m1"),
    ]
    return ops


def blk_items():
    offs, cst = exp_consts(-64)
    br = lambda c, lbl: ["%s, #.L%s_%s" % (c, KEY, lbl)] + ["nop"] * 5  # noqa: E731
    lab = lambda lbl: [".p2align 4", ".L%s_%s:" % (KEY, lbl)]  # noqa: E731
    return [
        *schedule(blk_prep_ops()),
        *br("jnz r20", "blk_end"),
        *schedule(blk_tiles_ops(offs, cst)),
        *lab("tok"),
        *schedule(blk_a1_ops()),
        *br("jz r20", "still"),
        *schedule(blk_b_ops(offs)),
        *lab("still"),
        *schedule(blk_a2_ops(offs) + blk_c_ops()),
        *br("jnz r23", "tok"),
        *lab("blk_end"),
    ]


def blk_run(sim, items):
    """runs items on sim, taking the branches"""
    labels = {
        it[:-1]: i
        for i, it in enumerate(items)
        if isinstance(it, str) and it.endswith(":")
    }
    i, seg = 0, []
    while i < len(items):
        it = items[i]
        if not isinstance(it, str):
            seg.append(it)
            i += 1
            continue
        if seg:
            sim.run2(seg)
            seg = []
        if it.startswith(("jz ", "jnz ")):
            c, rest = it.split(" ", 1)
            reg, lbl = rest.split(", #")
            v = int(sim.get(reg)) & 0xFFFFFFFF
            if (v == 0) == (c == "jz"):
                i = labels[lbl]
                continue
        i += 1
    if seg:
        sim.run2(seg)


def sim_blk(qb, kv, m, y, sk, block, pos, win):
    """att_blk on the simulator: (m, y) after"""
    mem = np.zeros(1 << 17, np.uint8)
    QB, KV, KF, VF, M, Y, SP = 0x1000, 0x4000, 0x6000, 0x7000, 0x8000, 0x9000, 0x1E000
    mem[QB : QB + len(qb)] = np.asarray(qb, np.uint8)
    mem[KV : KV + 4096] = np.asarray(kv).view(np.uint8)
    mem[M : M + 256] = bf16_bytes(m)
    mem[Y : Y + y.size * 4] = np.asarray(y, f32).view(np.uint8)
    regs = dict(p0=QB, p1=KV, p2=KF, p3=VF, p4=M, p6=Y, sp=SP, r0=block, r1=pos, r2=win)
    blk_run(AttnSim(mem, regs), blk_items())
    return bytes_bf16(mem[M : M + 256]), mem[Y : Y + y.size * 4].view(f32).copy()


def check_blk(seed=0, pos=40, win=0, blocks=None):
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
        m, y = att_blk(qb, kv[b], m, y, b, pos, win)
        sm, sy = sim_blk(qb, kv[b], sm, sy, sk, b, pos, win)
        bad.append(
            (
                b,
                int((bf16_bytes(sm) != bf16_bytes(m)).sum()),
                int((sy.view(np.uint32) != y.view(np.uint32)).sum()),
            )
        )
    return bad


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
    # att_fin(y, m, sinks, ot)
    "att_fin": (4, ["mov crupsmode, #0", "mov crsrsmode, #0"], FIN_FRAME),
}


FUNCS = ("att_q", "att_init", "att_blk", "att_fin")


def kernel_object(directory, name="attn_b8", funcs=FUNCS):
    """Writes directory/<name>.o (needs Peano) and returns its path."""
    import subprocess

    items = {
        "att_q": q_items,
        "att_init": init_items,
        "att_blk": blk_items,
        "att_fin": fin_items,
    }
    text = "".join(Q.function(f, items[f](), args=ARGS, key=KEY) for f in funcs)
    src = os.path.join(directory, name + ".s")
    obj = os.path.join(directory, name + ".o")
    with open(src, "w") as f:
        f.write(text)
    clang = os.path.join(os.environ["PEANO_INSTALL_DIR"], "bin", "clang")
    subprocess.check_call(
        [clang, "--target=aie2p-none-unknown-elf", "-c", src, "-o", obj]
    )
    return obj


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

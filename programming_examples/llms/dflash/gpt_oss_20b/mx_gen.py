# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""mx_gen.py: the GPT-OSS bundle's MXFP4 expert block against 8 token rows, as generated AIE2P assembler functions.

  mx_b8_zero(acc)                     acc = 0
  mx_b8_block(x, w, acc, cb)          acc += the block w applied to x; column block 0 also adds the row biases
  mx_b8_block2(x, w, gate, up, cb)    gate += block w, up += the block after it
  mx_b8_flush(acc, y)                 y[token][32 rows] = acc, float32
  mx_b8_glu(gate, up, y)              y[token][32 rows] = the clamped SwiGLU of gate and up, bf16

One block is 32 rows x 128 columns, 2560 bytes, as FastFlowLM stores it: e8m0 scale [4 groups][32 rows]; bytes
128..191 of column block 0 hold the 32 row biases (bf16); nibbles from byte 512 as [2 stripes][64 byte columns]
[16 bytes], bytes 0-7 of a byte column holding element column 2c and bytes 8-15 column 2c + 1, each byte rows 2k
(low nibble) and 2k + 1 (high) of its stripe. x and acc are laid out as for q41_gen.

An e2m1 code c becomes twice its value, an exact int8, and the row's scale 2^(e - 127) / 2 the bfp16 exponent of
that row in the weight tile (exponent byte e + 5), so the matmul applies the scale and the block needs no fold. The
decode, per lane: m = c & 7 (c - 8 where c >= 8), t = m + max(m - 4, 0), v = t + max(t - 8, 0), then -v where c >= 8:
seven vector ALU ops, on the mv slot with the shuffles.

Two groups per trip of a zero-overhead loop, both stripes at once, as in q41_gen: a group's x tiles are popped once,
the hi limb's through the lda fifo and the lo limb's through the ldb fifo, both into ex0. Per column tile k, both
stripes' nibbles are loaded and unpacked, split into row tiles and transposed (vshuffle T64_8x2 lo / hi, then
T8_8x8), decoded in place, and each row tile's accumulator takes the hi then the lo limb's product. The accumulators
hold acc for the whole call.

usage: python3 mx_gen.py [--sim] [--object DIR]
"""

import argparse
import os
import sys

import numpy as np

from air.generators.fa import itin, sm_gen
from air.generators.fa.sm_gen import (
    Op,
    vconv_tox,
    bfp16_decode,
    bf16_bytes,
    bytes_bf16,
    movxm,
    movxm_lbl,
    or_r,
    schedule,
    vbcst16,
    vmac_bfp,
    vmac_yy,
    vshuffle,
)

import q41_gen as Q

for _k, _v in {
    "VSUB_GE_8_vaddSign1": (
        "II_VSUB_GE_8_vaddSign1",
        "mv",
        {"d": 2, "cmp": 2, "s1": 1, "s2": 1, "vaddSign1": 1},
        {"d": "MV_Bypass", "cmp": "NoBypass", "s1": "MV_Bypass", "s2": "MV_Bypass"},
        [("L_WM_PORT", 1)],
        None,
    ),
    "VMAXDIFF_LT_8_vaddSign1": (
        "II_VMAXDIFF_LT_8_vaddSign1",
        "mv",
        {"d": 2, "cmp": 2, "s1": 1, "s2": 1, "vaddSign1": 1},
        {"d": "MV_Bypass", "cmp": "NoBypass", "s1": "MV_Bypass", "s2": "MV_Bypass"},
        [("L_WM_PORT", 1)],
        None,
    ),
    "VADD_8": (
        "II_VADD_8",
        "mv",
        {"d": 2, "s1": 1, "s2": 1},
        {"d": "MV_Bypass", "s1": "MV_Bypass", "s2": "MV_Bypass"},
        [],
        None,
    ),
    "VSEL_8": (
        "II_VSEL_8",
        "mv",
        {"d": 2, "s1": 1, "s2": 1, "sel": 1},
        {"d": "MV_Bypass", "s1": "MV_Bypass", "s2": "MV_Bypass", "sel": "NoBypass"},
        [("L_RM_PORT", 0)],
        None,
    ),
    "VADDSUB_8": (
        "II_VADDSUB_8",
        "mv",
        {"d": 2, "s1": 1, "s2": 1, "sel": 1},
        {"d": "MV_Bypass", "s1": "MV_Bypass", "s2": "MV_Bypass", "sel": "NoBypass"},
        [("L_RM_PORT", 0)],
        None,
    ),
    "LDA_dms_lda_pstm_nrm_imm": (
        "II_LDA_dms_lda_pstm_nrm_imm",
        "lda",
        {"dst": 7, "ptr_out": 1, "ptr": 1, "imm": 1},
        {},
        [
            ("AGUA__AGI_I", 0),
            ("AGUA__AGU_C1", 0),
            ("AGUA__AGU_M_CG20S", 0),
            ("AGUA__AG_P", 0),
            ("DM_ADA", 1),
            ("DC_WM_PORT", 6),
            ("DJ_WM_PORT", 6),
            ("DN_WM_PORT", 6),
            ("M_WM_PORT", 6),
            ("P_WM_PORT", 6),
            ("QEY_WA_L0_PORT", 6),
            ("R_WA_PORT", 6),
        ],
        5,
    ),
    "ADD_alu_r_rr": (
        "II_ADD_alu_r_rr",
        "alu",
        {"d0": 1, "s0": 1, "s1": 1, "srCarry": 1},
        {},
        [],
        None,
    ),
    "VMIN_GE_bf16": (
        "II_VMIN_GE_bf16",
        "mv",
        {"d": 2, "cmp": 2, "s1": 1, "s2": 1},
        {"d": "MV_Bypass", "cmp": "NoBypass", "s1": "MV_Bypass", "s2": "MV_Bypass"},
        [("L_WM_PORT", 1)],
        None,
    ),
    "VADD_16": (
        "II_VADD_16",
        "mv",
        {"d": 2, "s1": 1, "s2": 1},
        {"d": "MV_Bypass", "s1": "MV_Bypass", "s2": "MV_Bypass"},
        [],
        None,
    ),
    "VSUB_16": (
        "II_VSUB_16",
        "mv",
        {"d": 2, "s1": 1, "s2": 1},
        {"d": "MV_Bypass", "s1": "MV_Bypass", "s2": "MV_Bypass"},
        [],
        None,
    ),
    "VUPS_2x_mv_ups_x2c_upsSign1": (
        "II_VUPS_2x_mv_ups_x2c_upsSign1",
        "mv",
        {
            "dst": 3,
            "src": 1,
            "su": 1,
            "srUPS_of": 3,
            "crSat": 1,
            "crUPSMode": 2,
            "upsSign1": 1,
        },
        {},
        [
            ("CRSAT_RA", 0),
            ("CRUPSMODE_RA", 1),
            ("UPS__H__A", 1),
            ("UPS__H__OMUXL", 1),
            ("UPS__L__OMUXL", 1),
            ("DM_WM_L0_PORT", 2),
            ("EVENT_UPS_OF", 2),
            ("UPS__H__K", 2),
        ],
        None,
    ),
    "VSRS_2x_mv_x_srs_cm_srsSign1": (
        "II_VSRS_2x_mv_x_srs_cm_srsSign1",
        "st",
        {
            "dst": 4,
            "src": 1,
            "su": 1,
            "srSRS_of": 4,
            "crRnd": 1,
            "crSRSMode": 1,
            "crSat": 1,
            "srsSign1": 1,
        },
        {},
        [("CRRND_RS", 0), ("QEY_WA_L0_PORT", 3)],
        None,
    ),
    # vmov x <- bm: the itinerary of that register class pair, whose result bypasses to the next mv op a cycle early
    "VMOV_alu_mv_mv_x_eXe_eBM": (
        "II_VMOV_alu_mv_mv_x_eXe_eBMLL",
        "mv",
        {"dst": 2, "src": 1},
        {"dst": "MV_Bypass", "src": "NoBypass"},
        [("DM_RM_L0_PORT", 0)],
        None,
    ),
}.items():
    itin.TABLE.setdefault(_k, _v)

KEY = "mx"
GROUPS, NT = 4, 4
BIAS_AT = 128  # bytes: the row biases (column block 0)
NIB_AT = 512
STRIPE = 1024
X_LIMB = Q.X_LIMB
EXP_SHIFT = (
    0x05050505  # per byte: the bfp16 exponent of mantissa 2v at scale 2^(e - 127)
)
PER = 2  # loop trip: two groups (the fifos are refilled every eight pops)
CFG_BFP = "r1"  # 780
M_LO, M_HI, M_T = "r2", "r3", "r4"  # vshuffle 6, 7, 35
SHIFT = "r5"
K8, K4, KZ = "x1", "x2", "x3"
CMP = "r17:r16"  # the fused compares' fixed mask output
# per row tile: its decode temp and sign mask
TILES = [
    ("x8", "x4", "r19:r18"),
    ("x9", "x5", "r21:r20"),
    ("x10", "x6", "r23:r22"),
    ("x11", "x7", "r27:r26"),
]


def vsub_ge8(d, s1, s2):
    return Op(
        "VSUB_GE_8_vaddSign1",
        f"vsub_ge.8 {d}, {CMP}, {s1}, {s2}, vaddsign1",
        [(s1, "s1"), (s2, "s2")],
        [(d, "d"), (CMP, "cmp")],
        ("subge", d, s1, s2),
    )


def vmaxdiff8(d, s1, s2):
    return Op(
        "VMAXDIFF_LT_8_vaddSign1",
        f"vmaxdiff_lt.8 {d}, {CMP}, {s1}, {s2}, vaddsign1",
        [(s1, "s1"), (s2, "s2")],
        [(d, "d"), (CMP, "cmp")],
        ("maxdiff", d, s1, s2),
    )


def vadd8(d, s1, s2):
    return Op(
        "VADD_8",
        f"vadd.8 {d}, {s1}, {s2}",
        [(s1, "s1"), (s2, "s2")],
        [(d, "d")],
        ("add8", d, s1, s2),
    )


def vsel8(d, s1, s2, sel):
    """d = sel ? s2 : s1, per lane"""
    return Op(
        "VSEL_8",
        f"vsel.8 {d}, {s1}, {s2}, {sel}",
        [(s1, "s1"), (s2, "s2"), (sel, "sel")],
        [(d, "d")],
        ("sel8", d, s1, s2),
    )


def vaddsub8(d, s1, s2, sel):
    """d = sel ? s1 - s2 : s1 + s2, per lane"""
    return Op(
        "VADDSUB_8",
        f"vaddsub.8 {d}, {s1}, {s2}, {sel}",
        [(s1, "s1"), (s2, "s2"), (sel, "sel")],
        [(d, "d")],
        ("addsub8", d, s1, s2),
    )


def lda_w(r, p):
    return Op(
        "LDA_dms_lda_pstm_nrm_imm",
        f"lda {r}, [{p}], #4",
        [(p, "ptr")],
        [(r, "dst"), (p, "ptr_out")],
        ("ldw", r, p),
    )


def add_r(d, a, b):
    return Op(
        "ADD_alu_r_rr",
        f"add {d}, {a}, {b}",
        [(a, "s0"), (b, "s1")],
        [(d, "d0")],
        ("addr", d),
    )


def eset_half(i, h, r):
    """one half of ex i's exponent bytes from r; modelled as a read-modify-write of e i"""
    op = Op(
        "MOV_alu_mv_mv_mv_e_mv_r_to_e%s" % h,
        f"mov e{h}{i}, {r}",
        [(r, "src"), ("e%d" % i, "old")],
        [("e%d" % i, "dst")],
        ("eseth", i, h),
    )
    op.it = dict(op.it, ops=dict(op.it["ops"], old=1))
    return op


def decode(t, tmp, sign):
    """t: 64 e2m1 codes -> twice their values, int8; sign keeps the codes' signs"""
    lo, hi = sign.split(":")[::-1]
    return [
        vsub_ge8(tmp, t, K8),
        or_r(lo, "r16", "r16"),
        or_r(hi, "r17", "r17"),
        vsel8(t, t, tmp, sign),
        vmaxdiff8(tmp, t, K4),
        vadd8(t, t, tmp),
        vmaxdiff8(tmp, t, K8),
        vadd8(t, t, tmp),
        vaddsub8(t, KZ, t, sign),
    ]


def const_ops():
    return [
        movxm(CFG_BFP, 780),
        movxm(M_LO, 6, True),
        movxm(M_HI, 7, True),
        movxm(M_T, 35, True),
        movxm(SHIFT, EXP_SHIFT),
        movxm("r14", 8, True),
        movxm("r15", 4, True),
        Q.vbcst8(K8, "r14"),
        Q.vbcst8(K4, "r15"),
        movxm("r14", 0, True),
        Q.vbcst8(KZ, "r14"),
    ]


def acc_tile(j):
    """acc's row tile j: (pointer, offset); p3 = acc, p2 = acc + 512"""
    return ("p3", 256 * j) if j < 2 else ("p2", 256 * (j - 2))


def trip_ops(per=PER):
    """per groups, the fifos filled once. Pointers (the derive of mx_b8_block): p0 / p1 the hi / lo limb's tiles,
    p4 / p5 stripe 0 / 1's nibbles, p6 the scales; r24 = r25 = 0 before the first."""
    ops = []
    for g in range(per):
        if g == 0:
            ops += [Q.fill("a"), Q.fill("b")]
        # the group's exponents: rows 0-7, 8-15 of stripe 0, then of stripe 1
        words = ["r%d" % (6 + i) for i in range(8)]
        for r in words:
            ops += [lda_w(r, "p6")]
        for r in words:
            ops += [add_r(r, r, SHIFT)]
        for i, (t, _, _) in enumerate(TILES):
            ops += [
                eset_half(int(t[1:]), "l", words[2 * i]),
                eset_half(int(t[1:]), "h", words[2 * i + 1]),
            ]
        for k in range(4):
            ops += [Q.unpack("y2", "p4"), Q.unpack("y3", "p5")]
            chains = [decode(*tile) for tile in TILES]
            # CMP is copied out at once, so a chain's compare and copies run alone; the
            # second stripe's shuffles fill the gaps between them
            for st, y in enumerate(("y2", "y3")):
                a, b = TILES[2 * st][0], TILES[2 * st + 1][0]
                s1, s2 = sm_gen.yx(y)
                ops += [
                    vshuffle(a, s1, s2, M_LO),
                    vshuffle(a, a, a, M_T),
                    vshuffle(b, s1, s2, M_HI),
                    vshuffle(b, b, b, M_T),
                ]
                ops += chains[2 * st][:3] + chains[2 * st + 1][:3]
            for step in zip(*[c[3:] for c in chains]):
                ops += list(step)
            for ab in "ab":
                ops += [Q.pop("ex0", ab)]
                for j, (t, _, _) in enumerate(TILES):
                    ops += [
                        vmac_bfp("dm%d" % j, "dm%d" % j, "ex0", "ex" + t[1:], CFG_BFP)
                    ]
    return ops


def load_ops():
    ops = []
    for j in range(NT):
        p, at = acc_tile(j)
        ops += [Q.ld_bm(bm, p, at + 64 * q) for q, bm in enumerate(Q.bm4("dm%d" % j))]
    return ops


def store_ops():
    ops = []
    for j in range(NT):
        p, at = acc_tile(j)
        ops += [Q.st_bm(bm, p, at + 64 * q) for q, bm in enumerate(Q.bm4("dm%d" % j))]
    return ops


def bias_ops():
    """cb == 0: acc's row tile j += its 8 biases, as a bf16 multiply by 1; p7 = the biases"""
    ops = [
        movxm("r14", 828),
        movxm("r15", 12, True),
        movxm("r13", 13, True),
        Q.vlda_xp("x4", "p7"),
        vbcst16("x10", "r12"),
        vbcst16("x11", "r12"),
        # the biases as [b0 b0 b1 b1] / [b2 b2 b3 b3] in 128-bit pieces (x5, x6)
        vshuffle("x5", "x4", "x4", "r15"),
        vshuffle("x6", "x4", "x4", "r13"),
    ]
    for j in range(NT):
        src = "x5" if j < 2 else "x6"
        mode = "r15" if j % 2 == 0 else "r13"
        ops += [vshuffle("x8", src, src, mode), vshuffle("x9", src, src, mode)]
        ops += [vmac_yy("dm%d" % j, "dm%d" % j, "y4", "y5", "r14")]
    return [movxm("r12", 0x3F80)] + ops


# mx_b8_glu: y[token][32 rows] = (clamp(up, -7, 7) + 1) * g * sigmoid(1.702 g), g = min(gate, 7), bf16; gate and
# up in acc's layout. The C++ kernel's arithmetic op for op (b8_common.h's exp_bf16 and recip_bf16), on a token pair
# (64 lanes, row tile major) at a time. The constants wait on the stack and are loaded where used.
GLU_K = {  # bf16 (or int16) bits
    "k7": 0x40E0,
    "k80": 0x42A0,
    "km7": 0xC0E0,
    "magic": 0x7EF3,  # recip_bf16's first guess, minus d's bits
    "c0": 0xBFDA,  # -1.703125, 0.001125: -1.702 as two bf16 limbs
    "c1": 0x3A93,
    "l2h": 0x3FB9,  # log2(e) as two bf16 limbs
    "l2l": 0xBB2C,
    "rb": 0x4B40,  # 1.5 * 2^23: rounds to an integer
    "nrb": 0xCB40,
    "p1": 0xBF31,  # 2^-r ~ 1 - 0.69140625 r + 0.2421875 r^2 - 0.054931640625 r^3
    "p2": 0x3E78,
    "p3": 0x3D61,
    "m1": 0xBF80,  # SiLU's: -1, the exp argument's range [-87, 55]
    "k55": 0x425C,
    "km87": 0xC2AE,
}
GLU_AT = {k: -64 * (i + 1) for i, k in enumerate(GLU_K)}  # sp offsets
MX_GLU = tuple(GLU_K)[:13]  # the constants mx_b8_glu stores
SILU_GLU = ("magic", "l2h", "l2l", "rb", "nrb", "p1", "p2", "p3", "m1", "k55", "km87")
CFG_GLU = "r0"  # 828


def vmin_bf16(d, s1, s2):
    return Op(
        "VMIN_GE_bf16",
        f"vmin_ge.bf16 {d}, r16, {s1}, {s2}",
        [(s1, "s1"), (s2, "s2")],
        [(d, "d"), ("r16", "cmp")],
        ("min", d, s1, s2),
    )


def v16(op, d, s1, s2):
    return Op(
        "V%s_16" % op.upper(),
        f"v{op}.16 {d}, {s1}, {s2}",
        [(s1, "s1"), (s2, "s2")],
        [(d, "d")],
        (op + "16", d, s1, s2),
    )


def vups(cm, x):
    return Op(
        "VUPS_2x_mv_ups_x2c_upsSign1",
        f"vups.2x {cm}, {x}, s0, upssign1",
        [(x, "src"), ("s0", "su")],
        [(cm, "dst")],
        ("ups", cm, x),
    )


def vsrs(x, cm):
    return Op(
        "VSRS_2x_mv_x_srs_cm_srsSign1",
        f"vsrs.2x {x}, {cm}, s1, srssign1",
        [(cm, "src"), ("s1", "su")],
        [(x, "dst")],
        ("srs", x, cm),
    )


def vmov_x(x, bm):
    return Op(
        "VMOV_alu_mv_mv_x_eXe_eBM",
        f"vmov {x}, {bm}",
        [(bm, "src")],
        [(x, "dst")],
        ("mov", x, bm),
    )


def ld_k(k, x="x2", y=False):
    """constant k into x (into both halves of y1 when y)"""
    xs = ("x2", "x3") if y else (x,)
    return [Q.ld_sp(t, GLU_AT[k]) for t in xs]


def glu_const_ops(keys=MX_GLU):
    ops = [movxm(CFG_GLU, 828), movxm("r1", 0x3F80)]
    for i, (k, v) in enumerate(GLU_K.items()):
        if k not in keys:
            continue
        r, x = "r%d" % (2 + i % 4), "x%d" % (2 + i % 4)
        ops += [movxm(r, v), vbcst16(x, r), Q.st_sp(x, GLU_AT[k])]
    ops += [vbcst16("x0", "r1"), vbcst16("x1", "r1")]
    ops += [sm_gen.vmul_yy("dm0", "y0", "y0", CFG_GLU)]
    return ops


def padd(p, m, v):
    """p += m (= v)"""
    return Op(
        "PADDA_pstm_nrm",
        f"padda [{p}], {m}",
        [(p, "ptr"), (m, "mod")],
        [(p, "ptr_out")],
        ("padd", p, v),
    )


def glu_pair_ops(q=None, silu=False):
    """tokens 2q, 2q + 1 (q None: the next two, each pointer moving on to the next pair). p0 / p1 gate / up, p3 /
    p4 the same + 512, p2 y. Lanes: [row tile][token][row]. silu: y = SiLU(g) u, draft_array's (g and u
    unclamped, the exp's argument -g inside [-87, 55])."""
    at = 0 if q is None else q
    A, B, U = "dm1", "dm2", "dm3"
    yy = lambda d, a, b: sm_gen.vmul_yy(d, a, b, CFG_GLU)  # noqa: E731
    mac = lambda d, acc, a, b: vmac_yy(d, acc, a, b, CFG_GLU)  # noqa: E731
    msc = lambda d, acc, a, b: Q.vmsc_yy(d, acc, a, b, CFG_GLU)  # noqa: E731
    lo, hi = lambda dm: "cml" + dm[2:], lambda dm: "cmh" + dm[2:]  # noqa: E731

    def conv(y, dm):
        a, b = sm_gen.yx(y)
        return [vconv_tox(a, lo(dm)), vconv_tox(b, hi(dm))]

    def load(dm, p):
        # row tiles 2 and 3 through the second pointer: offsets stay in [-512, 511]
        return [
            Q.ld_bm(bm, p[j // 2], 256 * (j % 2) + 64 * at)
            for j, bm in enumerate(Q.bm4(dm))
        ]

    def both(f, y, *args):
        a, b = sm_gen.yx(y)
        return [f(a, a, *args), f(b, b, *args)]

    ops = load(U, ("p0", "p3")) + conv("y2", U)  # g
    if silu:
        ops += ld_k("m1", y=True) + [yy(A, "y2", "y1")] + conv("y3", A)  # -g
        ops += ld_k("km87") + both(sm_gen.vmax, "y3", "x2")
        ops += ld_k("k55") + both(vmin_bf16, "y3", "x2")  # z
    else:
        ops += ld_k("k7") + both(vmin_bf16, "y2", "x2")  # gv = min(g, 7)
        ops += ld_k("c0", y=True) + [yy(A, "y2", "y1")]
        ops += ld_k("c1", y=True) + [mac(A, A, "y2", "y1")]
        ops += conv("y3", A) + ld_k("k80") + both(vmin_bf16, "y3", "x2")  # z
    # exp(-z): biased = z log2e + 1.5 * 2^23, n its low 16 bits, r = biased - 1.5 * 2^23 - z log2e
    ops += ld_k("l2h", y=True) + [yy(A, "y3", "y1")]
    ops += ld_k("l2l", y=True) + [mac(A, A, "y3", "y1")]
    ops += ld_k("rb", y=True) + [mac(A, A, "y0", "y1")]
    ops += ld_k("nrb", y=True) + [mac(B, A, "y0", "y1")]
    ops += ld_k("l2h", y=True) + [msc(B, B, "y3", "y1")]
    ops += ld_k("l2l", y=True) + [msc(B, B, "y3", "y1")]
    bm = Q.bm4(A)
    ops += [vmov_x("x8", bm[0]), vmov_x("x9", bm[1]), vshuffle("x8", "x8", "x9", "r12")]
    ops += [
        vmov_x("x9", bm[2]),
        vmov_x("x10", bm[3]),
        vshuffle("x9", "x9", "x10", "r12"),
    ]
    ops += [vups(lo(A), "x8"), vups(hi(A), "x9"), vsrs("x8", lo(A)), vsrs("x9", hi(A))]
    ops += conv("y3", B)  # r
    ops += [yy(B, "y3", "y3")] + conv("y5", B)  # r2
    ops += ld_k("p1", y=True) + [yy(A, "y3", "y1"), mac(A, A, "y0", "y0")]
    ops += ld_k("p2", y=True) + [mac(A, A, "y5", "y1")]
    ops += [yy(B, "y5", "y3")] + conv("y5", B)  # r3
    ops += ld_k("p3", y=True) + [msc(A, A, "y5", "y1")]
    ops += conv("y5", A) + [
        v16("add", "x10", "x10", "x8"),
        v16("add", "x11", "x11", "x9"),
    ]
    # d = exp + 1; sig = 1 / d: a bit-level guess, then two Newton steps r += r (1 - d r)
    ops += [yy(A, "y5", "y0"), mac(A, A, "y0", "y0")] + conv("y5", A)
    ops += ld_k("magic") + [
        v16("sub", "x6", "x2", "x10"),
        v16("sub", "x7", "x2", "x11"),
    ]
    for _ in range(2):
        ops += [msc(B, "dm0", "y5", "y3"), yy(A, "y3", "y0")] + conv("y4", B)
        ops += [mac(A, A, "y3", "y4")] + conv("y3", A)
    ops += load(U, ("p1", "p4")) + conv("y4", U)  # u
    if not silu:
        ops += ld_k("k7") + both(vmin_bf16, "y4", "x2")
        ops += ld_k("km7") + both(sm_gen.vmax, "y4", "x2")
        ops += [yy(B, "y4", "y0"), mac(B, B, "y0", "y0")] + conv("y4", B)  # u + 1
    ops += [yy(A, "y2", "y3")] + conv("y2", A)  # g sig
    ops += [yy(A, "y2", "y4")] + conv("y5", A)
    # rows back in token order: [tile][token] pieces of 8 -> [token][tile]
    ops += [vshuffle("x6", "x10", "x11", "r13"), vshuffle("x7", "x10", "x11", "r14")]
    ops += [
        sm_gen.vst_xi("x6", "p2", 128 * at),
        sm_gen.vst_xi("x7", "p2", 128 * at + 64),
    ]
    if q is not None:
        return ops
    return (
        ops
        + [padd(p, "m1", 64) for p in ("p0", "p3", "p1", "p4")]
        + [padd("p2", "m2", 128)]
    )


def glu_ops(silu=False):
    ops = glu_const_ops(SILU_GLU if silu else MX_GLU) + [
        movxm("r12", 2, True),
        movxm("r13", 8, True),
        movxm("r14", 9, True),
    ]
    for q in range(4):
        ops += glu_pair_ops(q, silu)
    return ops


def glu_items(small=False, silu=False):
    """the flat schedule; small: a loop of a pair a trip, no overlap between the pairs"""
    if not small and not silu:
        return schedule(glu_ops())
    if not small:
        # the constants' stores land before the first pair loads one (the scheduler does not order memory)
        ops = glu_ops(silu)
        n = 4 * len(glu_pair_ops(0, silu))
        return schedule(ops[:-n]) + schedule(ops[-n:])
    setup = [
        movxm_lbl("ls", ".L%s_ls_glu" % KEY),
        movxm_lbl("le", ".L%s_le_glu" % KEY),
        movxm("lc", 4),
        movxm("m1", 64),
        movxm("m2", 128),
        movxm("r12", 2, True),
        movxm("r13", 8, True),
        movxm("r14", 9, True),
    ]
    body, late = Q.trim_loop(schedule(glu_pair_ops(None, silu)))
    pro = schedule(setup + glu_const_ops(SILU_GLU if silu else MX_GLU))
    return pro + [Q.Loop(body, "glu", compact=True)] + [[]] * late


def glu_model(gate, up, silu=False, mac=None, msc=None):
    """numpy, the kernel's arithmetic: gate, up [256] f32 in acc's layout -> y [8 tokens][32] bf16 bits; mac /
    msc the accumulation (c +- a b) if not f32's"""
    f = np.float32
    bf = lambda a: bytes_bf16(bf16_bytes(np.asarray(a, f)))  # noqa: E731
    k = {
        n: bytes_bf16(np.array([v], np.uint16).view(np.uint8))[0]
        for n, v in GLU_K.items()
    }
    mul = lambda a, b: (np.asarray(a, f) * np.asarray(b, f)).astype(f)  # noqa: E731
    mac = mac or (lambda c, a, b: (np.asarray(c, f) + mul(a, b)).astype(f))
    msc = msc or (lambda c, a, b: (np.asarray(c, f) - mul(a, b)).astype(f))
    i16 = lambda a: bf16_bytes(np.asarray(a, f)).view(np.int16)  # noqa: E731
    tok = lambda a: a.reshape(4, 8, 8).transpose(1, 0, 2).reshape(8, 32)  # noqa: E731
    if silu:
        g = bf(tok(gate))
        z = np.minimum(np.maximum(bf(mul(g, k["m1"])), k["km87"]), k["k55"])
    else:
        g = np.minimum(bf(tok(gate)), k["k7"])
        z = np.minimum(bf(mac(mul(g, k["c0"]), g, k["c1"])), k["k80"])
    biased = mac(mac(mul(z, k["l2h"]), z, k["l2l"]), 1, k["rb"])
    n = biased.view(np.int32).astype(np.int16)
    r = bf(msc(msc(mac(biased, 1, k["nrb"]), z, k["l2h"]), z, k["l2l"]))
    r2 = bf(mul(r, r))
    p = mac(mac(mul(r, k["p1"]), 1, 1), r2, k["p2"])
    r3 = bf(mul(r2, r))
    p = bf(msc(p, r3, k["p3"]))
    e = (i16(p) + (n.astype(np.int16) << 7)).astype(np.int16)
    e = bytes_bf16(e.view(np.uint8))
    d = bf(mac(mul(e, 1), 1, 1))
    s = (np.int16(0x7EF3) - i16(d)).astype(np.int16)
    s = bytes_bf16(s.view(np.uint8))
    for _ in range(2):
        eb = bf(msc(np.ones_like(d), d, s))
        s = bf(mac(mul(s, 1), s, eb))
    if silu:
        u1 = bf(tok(up))
    else:
        u = np.maximum(np.minimum(bf(tok(up)), k["k7"]), k["km7"])
        u1 = bf(mac(mul(u, 1), 1, 1))
    act = bf(mul(g, s))
    return bf16_bytes(mul(act, u1)).view(np.uint16).reshape(-1)


def glu_sim(bundles, seed=0, silu=False):
    rng = np.random.default_rng(seed)
    gate = (rng.standard_normal(256) * 4).astype(np.float32)
    up = (rng.standard_normal(256) * 4).astype(np.float32)
    mem = np.zeros(65536, np.uint8)
    G, U, Y, SP = 0x1000, 0x2000, 0x3000, 0x8000
    mem[G : G + 1024] = gate.view(np.uint8)
    mem[U : U + 1024] = up.view(np.uint8)
    s = MxSim(mem, dict(p0=G, p1=U, p2=Y, p3=G + 512, p4=U + 512, sp=SP, s0=7, s1=0))
    s.run2(bundles)
    got = mem[Y : Y + 512].view(np.uint16)
    want = glu_model(gate, up, silu)
    return np.flatnonzero(got != want), got, want


class MxSim(Q.Q41Sim):
    def compute(self, op, v):
        k = op.sem[0]
        d = lambda n: op.it["ops"][n]  # noqa: E731
        i8 = lambda b: np.asarray(b[:64], np.uint8).view(np.int8)  # noqa: E731
        u8 = lambda a: np.asarray(a, np.int8).view(np.uint8)  # noqa: E731
        bits = lambda m: np.array([(m >> i) & 1 for i in range(64)], bool)  # noqa: E731
        mask = lambda b: int(sum(1 << i for i in range(64) if b[i]))  # noqa: E731
        if k == "subge":
            a, b = i8(v["s1"]).astype(int), i8(v["s2"]).astype(int)
            return [(op.sem[1], u8(a - b), d("d")), (CMP, mask(a >= b), d("cmp"))]
        if k == "maxdiff":
            a, b = i8(v["s1"]).astype(int), i8(v["s2"]).astype(int)
            r = np.where(a > b, a - b, 0)
            return [(op.sem[1], u8(r), d("d")), (CMP, mask(a < b), d("cmp"))]
        if k == "add8":
            r = i8(v["s1"]).astype(int) + i8(v["s2"]).astype(int)
            return [(op.sem[1], u8(r), d("d"))]
        if k == "sel8":
            r = np.where(bits(int(v["sel"])), i8(v["s2"]), i8(v["s1"]))
            return [(op.sem[1], u8(r), d("d"))]
        if k == "addsub8":
            a, b = i8(v["s1"]).astype(int), i8(v["s2"]).astype(int)
            r = np.where(bits(int(v["sel"])), a - b, a + b)
            return [(op.sem[1], u8(r), d("d"))]
        if k == "ldw":
            p = int(v["ptr"])
            w = int(self.mem[p : p + 4].view(np.uint32)[0])
            return [(op.sem[1], w, d("dst")), (op.sem[2], p + 4, d("ptr_out"))]
        if k == "addr":
            return [(op.sem[1], (int(v["s0"]) + int(v["s1"])) & 0xFFFFFFFF, d("d0"))]
        if k == "min":
            a, b = bytes_bf16(v["s1"]), bytes_bf16(v["s2"])
            return [(op.sem[1], bf16_bytes(np.minimum(a, b)), d("d"))]
        if k in ("add16", "sub16"):
            a = np.asarray(v["s1"][:64], np.uint8).view(np.int16).astype(int)
            b = np.asarray(v["s2"][:64], np.uint8).view(np.int16).astype(int)
            r = a + b if k == "add16" else a - b
            return [(op.sem[1], r.astype(np.int16).view(np.uint8), d("d"))]
        if k == "ups":
            a = np.asarray(v["src"][:64], np.uint8).view(np.int16).astype(np.int32)
            return [(op.sem[1], (a << int(v["su"])).view(np.uint8), d("dst"))]
        if k == "srs":
            a = np.asarray(v["src"][:128], np.uint8).view(np.int32) >> int(v["su"])
            a = np.clip(a, -32768, 32767).astype(np.int16)
            return [(op.sem[1], a.view(np.uint8), d("dst"))]
        if k == "eseth":
            e = np.zeros(8, np.uint8)
            if not isinstance(v["old"], int):
                e[:] = v["old"]
            half = np.array([int(v["src"]) & 0xFFFFFFFF], np.uint32).view(np.uint8)
            e[(0 if op.sem[2] == "l" else 4) :][:4] = half
            return [("e%d" % op.sem[1], e, d("dst"))]
        return super().compute(op, v)


def decode_e2m1(c):
    """e2m1 codes -> twice their values"""
    v = np.array([0, 1, 2, 3, 4, 6, 8, 12])[c & 7]
    return np.where(c >= 8, -v, v)


def model(w, xt, acc, cb):
    """numpy, the kernel's arithmetic: w [2560] u8, xt [2304] u8, acc [256] f32 -> acc"""

    def tile(raw):  # 72 B -> 8x8 f64
        b = raw.reshape(8, 9)
        return bfp16_decode(b[:, 0], b[:, 1:].reshape(-1).view(np.int8)).reshape(8, 8)

    acc = acc.copy().reshape(4, 8, 8)
    if cb == 0:
        bias = bytes_bf16(w[BIAS_AT : BIAS_AT + 64]).astype(np.float64)
        for j in range(NT):
            acc[j] = (acc[j] + bias[8 * j : 8 * j + 8][None, :]).astype(np.float32)
    words = w[:128].view(np.uint32)
    for g in range(GROUPS):
        for k in range(4):
            A = tile(xt[(4 * g + k) * 72 :][:72])
            L = tile(xt[X_LIMB + (4 * g + k) * 72 :][:72])
            for st in range(2):
                q = w[NIB_AT + st * STRIPE + g * 256 + k * 64 :][:64]
                u = np.stack([q & 15, q >> 4], axis=1).reshape(8, 16)  # [col][row]
                m = decode_e2m1(u.astype(int))
                for h in range(2):
                    j = 2 * st + h
                    wd = words[8 * g + 4 * st + 2 * h :][:2] + np.uint32(EXP_SHIFT)
                    e = wd.astype(np.uint32).view(np.uint8)
                    B = bfp16_decode(
                        e, m[:, 8 * h : 8 * h + 8].T.reshape(-1).astype(np.int8)
                    )
                    B = B.reshape(8, 8)
                    for a in (A, L):
                        r = acc[j].reshape(-1).astype(np.float64) + (a @ B.T).reshape(
                            -1
                        )
                        acc[j] = r.astype(np.float32).reshape(8, 8)
    return acc.reshape(-1)


def block_data(rng):
    w = rng.integers(0, 256, 2560, dtype=np.uint8)
    w[:128] = rng.integers(110, 130, 128, dtype=np.uint8)
    w[BIAS_AT : BIAS_AT + 64] = bf16_bytes(rng.standard_normal(32).astype(np.float32))
    xt = np.zeros(2 * X_LIMB, np.uint8)
    for t in range(32):
        e = rng.integers(115, 125, 8, dtype=np.uint8)
        m = rng.integers(-128, 128, 64).astype(np.int8)
        blk = np.concatenate([e[:, None], m.view(np.uint8).reshape(8, 8)], axis=1)
        xt[72 * t : 72 * t + 72] = blk.reshape(-1)
    return w, xt


def sim(bundles, cb, seed=0):
    rng = np.random.default_rng(seed)
    w, xt = block_data(rng)
    acc0 = rng.standard_normal(256).astype(np.float32)
    mem = np.zeros(65536, np.uint8)
    X, W, A, SP = 0x1000, 0x2000, 0x3000, 0x8000
    mem[X : X + 2 * X_LIMB] = xt
    mem[W : W + 2560] = w
    mem[A : A + 1024] = acc0.view(np.uint8)
    regs = dict(
        p0=X,
        p1=X + X_LIMB,
        p4=W + NIB_AT,
        p5=W + NIB_AT + STRIPE,
        p6=W,
        p7=W + BIAS_AT,
        p3=A,
        p2=A + 512,
        sp=SP,
        r24=0,
        r25=0,
    )
    s = MxSim(mem, regs)
    s.run2(bundles)
    got = mem[A : A + 1024].view(np.float32)
    want = model(w, xt, acc0, cb)
    return np.flatnonzero(got.view(np.uint32) != want.view(np.uint32)), got, want


def schedule_setup(per=PER):
    return schedule(
        [
            movxm_lbl("ls", ".L%s_ls_0" % KEY),
            movxm_lbl("le", ".L%s_le_0" % KEY),
            movxm("lc", GROUPS // per),
        ]
    )


def kernel(per=PER):
    """(prologue, bias + loop setup, loop body, epilogue) bundles; the body runs GROUPS / per times, set up after
    the bias branch as Peano sets its loops up. per = 1 is the smaller, slower loop (a fill a group).
    """
    setup = schedule_setup(per)
    body, late = Q.trim_loop(schedule(trip_ops(per)))
    return (
        schedule(const_ops() + load_ops()),
        schedule(bias_ops()) + setup,
        body,
        [[]] * late + schedule(store_ops()),
    )


def block_bundles(cb, per=PER):
    """the bundles a call with this cb runs, for the simulator"""
    pro, bias, body, epi = kernel(per)
    n = len(bias) - len(schedule_setup(per))
    return pro + (bias if cb == 0 else bias[n:]) + body * (GROUPS // per) + epi


ARGS = {
    "mx_b8_zero": Q.ARGS["q41_b8_zero"],
    "mx_b8_flush": Q.ARGS["q41_b8_flush"],
    # mx_b8_block(x, w, acc, cb)
    "mx_b8_block": (
        3,
        [
            "mov p6, p1",
            "mov p7, p1",
            "padda [p7], #%d" % BIAS_AT,
            "mov p4, p1",
            "movxm m0, #%d" % NIB_AT,
            "padda [p4], m0",
            "mov p5, p1",
            "movxm m0, #%d" % (NIB_AT + STRIPE),
            "padda [p5], m0",
            "mov p3, p2",
            "movxm m0, #512",
            "padda [p2], m0",
            "mov p1, p0",
            "movxm m0, #%d" % X_LIMB,
            "padda [p1], m0",
            "mova r24, #0",
            "mova r25, #0",
            "mov crunpacksize, #0",
        ],
        0,
    ),
    # mx_b8_glu(gate, up, y)
    "mx_b8_glu": (
        3,
        [
            "mov p3, p0",
            "mov p4, p1",
            "movxm m0, #512",
            "padda [p3], m0",
            "padda [p4], m0",
            "mov s0, #7",
            "mov s1, #0",
            "mov crupsmode, #0",
            "mov crsrsmode, #0",
        ],
        64 * (len(MX_GLU) + 1),
    ),
}

# gate += the block at w, then up += the one after it: mx_b8_block twice, x, w and cb kept in callee-saved
# registers, up on the stack. Peano's own code: its nop slots size the bundles so that the return address after
# the call's delay slots is 16-byte aligned.
BLOCK2 = """\t.text
\t.p2align 4
\t.globl mx_b8_block2
\t.type mx_b8_block2,@function
mx_b8_block2:
nopa ; nopb ; paddxm [sp], #64
st p6, [sp, #-52]; jl #mx_b8_block
st p7, [sp, #-48]
st r8, [sp, #-56]
st lr, [sp, #-60]
st p3, [sp, #-64]
movs p6, p0; or r8, r0, r0; mov p7, p1
lda p2, [sp, #-64]; nopb ; nopxm
lda p6, [sp, #-52]
lda r8, [sp, #-56]
lda lr, [sp, #-60]
lda p7, [sp, #-48]
j #mx_b8_block
nop
movs p0, p6; movxm m0, #2560
mov r0, r8
paddb [p7], m0; paddxm [sp], #-64
movs p1, p7
.p2align 4
"""


def block_function(grow=None, probe=False, per=PER):
    pro, bias, body, epi = kernel(per)
    n = len(bias) - len(schedule_setup(per))
    lines = list(pro) + ["jnz r0, #.L%s_nobias" % KEY] + ["nop"] * 5
    # a branch target starts on a 16-byte boundary, as Peano lays it out
    lines += list(bias[:n]) + [".p2align 4", ".L%s_nobias:" % KEY] + list(bias[n:])
    return Q.function(
        "mx_b8_block",
        lines,
        body,
        GROUPS // per,
        epi,
        args=ARGS,
        key=KEY,
        grow=grow,
        probe=probe,
    )


FUNCS = ("mx_b8_zero", "mx_b8_flush", "mx_b8_block", "mx_b8_block2", "mx_b8_glu")


def emit(grow, probe, names=FUNCS, small=False):
    """the functions' text for Q.assemble (other objects take some of them too); small: the block a group a trip
    and the SwiGLU a pair a trip, slower, for a core short of program memory"""

    def g(f):
        return dict(args=ARGS, key=KEY, grow=grow.get(f, set()), probe=probe)

    text = {
        "mx_b8_zero": lambda: Q.function(
            "mx_b8_zero", schedule(Q.zero_ops()), **g("mx_b8_zero")
        ),
        "mx_b8_flush": lambda: Q.function(
            "mx_b8_flush", schedule(Q.flush_ops()), **g("mx_b8_flush")
        ),
        "mx_b8_block": lambda: block_function(
            grow.get("mx_b8_block", set()), probe, 1 if small else PER
        ),
        "mx_b8_block2": lambda: BLOCK2,
        "mx_b8_glu": lambda: Q.function(
            "mx_b8_glu", glu_items(small), **g("mx_b8_glu")
        ),
    }
    return "".join(text[f]() for f in names)


def kernel_object(directory, name="mx_b8"):
    """Writes directory/<name>.o (needs Peano) and returns its path."""
    return Q.assemble(directory, name, emit)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--object", default=None, help="write DIR/mx_b8.o")
    a = ap.parse_args()
    pro, bias, body, epi = kernel()
    print(
        f"mx_b8_block: {len(pro)} + [{len(bias)}] + {len(body)} x {GROUPS // PER}"
        f" + {len(epi)} cycles"
    )
    glu = schedule(glu_ops())
    print(f"mx_b8_glu: {len(glu)} cycles")
    if a.sim:
        bad, _, _ = glu_sim(glu)
        print("sim glu", "OK" if not len(bad) else f"{len(bad)} lanes differ")
        if len(bad):
            sys.exit(1)
        for cb in (0, 1):
            bad, got, want = sim(block_bundles(cb), cb)
            print(
                f"sim cb={cb}",
                "OK" if not len(bad) else f"{len(bad)} lanes differ, first {bad[:8]}",
            )
            if len(bad):
                sys.exit(1)
    if a.object:
        print(kernel_object(a.object))


if __name__ == "__main__":
    main()

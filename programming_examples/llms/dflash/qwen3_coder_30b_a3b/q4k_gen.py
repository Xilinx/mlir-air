# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""q4k_gen.py: the Qwen3-Coder bundle's Q4_K block against 8 token rows, as generated AIE2P assembler functions.

  q4k_b8_zero(acc)                  acc = 0
  q4k_b8_block(x, w, acc, scratch)  x (bf16 [32 col tiles][8 tokens][8]) as bfp16 tiles at scratch, then q4k_tiles
  q4k_tiles(xb, w, acc, sp)         acc += the block w applied to xb (bfp16 tiles); sp: 4 KB
  q4k_b8_flush(acc, y)              y[token][32 rows] = acc as bf16

One block is 32 rows x 256 columns, 4736 bytes (q4k_layout.py): scales u8 [8 groups][32 rows], mins the same, nibbles
[8 groups][4 col tiles][4 row tiles][8 rows][8 cols] (low nibble first), S bf16 [32], M bf16 [32]; acc f32 [4 row
tiles][8 tokens][8 rows]. Per 32-column group g the nibbles go into the bfp16 matmul as they are, and each row tile
j's group sum and the tokens' sum of x (x . 1) are folded in as two bf16 limbs, hi then lo:

  sp[j] += sc_g (x_g . q_g),  sp[4 + j] += mn_g sum(x_g)

then acc[j] += S sp[j] + M sp[4 + j], again as limbs: the decode's GEMV in matrix form. One group a trip of a
zero-overhead loop: its four x tiles popped through the lda fifo, two unpacks a column tile for the four row tiles,
five accumulators; then the scales' products for each row tile, then the mins'. The scales and mins are bf16 rows
first: widened to 32 bits, plus 2^23 as float bits, minus 2^23 as floats.

sp: the scale paths [4][256 B], the min paths [4][256 B], the scales as bf16 [8][32], the mins the same.

usage: python3 q4k_gen.py [--sim] [--object DIR]
"""

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gpt_oss_20b"))

from air.generators.fa import itin, sm_gen  # noqa: E402
from air.generators.fa.sm_gen import (  # noqa: E402
    Op,
    bf16_bytes,
    bfp16_blocks,
    bfp16_decode,
    bytes_bf16,
    movxm,
    schedule,
    vbcst16,
    vconv_tox,
    vmac_bfp,
    vmac_yy,
    vmul_bfp,
    vshuffle,
)

import attn_gen as A  # noqa: E402
import plan_gen as P  # noqa: E402
import q41_gen as Q  # noqa: E402

KEY = "q4k"
GROUPS, NT, BLK = 8, 4, 72
BB = 4736  # a block's bytes
MN_AT, NIB_AT, S_AT = (
    256,
    512,
    4608,
)  # the mins, nibbles and S after the scales; M after S
XB = 32 * BLK  # x as bfp16 tiles, at scratch
SP_MN, SP_SC, SP_RMN = (
    1024,
    2048,
    2560,
)  # sp: the min paths, the scales' and the mins' bf16 rows
EXP1 = 0x85858585  # bfp16 exponent bytes 133: a mantissa stands for itself
CFG_BFP, CFG_BF, CFG_I, CFG_AF = (
    "r16",
    "r17",
    "r18",
    "r19",
)  # 780, 828, 0: int32 add, 60: f32 add / sub
M_C0, M_C1 = (
    "r20",
    "r21",
)  # vshuffle 12, 13: [v0 v0 v1 v1] / [v2 v2 v3 v3] in 128-bit pieces
M_T256, M_T256H = "r22", "r23"  # vshuffle 10, 11
MAGIC = 0x4B00  # bf16 2^23
SCR = -256  # sp offset of x . 1's limbs (4 x 64 B)

for _k, _v in {
    "VUPS_4x_mv_ups_w2c_upsSign0": (
        "II_VUPS_4x_mv_ups_w2c_upsSign0",
        "mv",
        {
            "dst": 3,
            "src": 1,
            "su": 1,
            "srUPS_of": 3,
            "crSat": 1,
            "crUPSMode": 2,
            "upsSign0": 1,
        },
        {},
        [
            ("CRSAT_RA", 0),
            ("CRUPSMODE_RA", 1),
            ("DM_WM_L0_PORT", 2),
            ("EVENT_UPS_OF", 2),
        ],
        None,
    ),
    "VADD_vmac_cm2_add_reg": (
        "II_VADD_vmac_cm2_add_reg",
        "vec",
        {"dst": 6, "acc1": 4, "acc2": 4, "acc": 1},
        {
            "dst": "VEC_Bypass",
            "acc1": "VEC_Bypass",
            "acc2": "VEC_Bypass",
            "acc": "NoBypass",
        },
        [("DM_RM_L0_PORT", 3)],
        None,
    ),
}.items():
    itin.TABLE.setdefault(_k, _v)


def vups4(cm, w):
    """32 u8 -> 32 int32 lanes"""
    return Op(
        "VUPS_4x_mv_ups_w2c_upsSign0",
        f"vups.4x {cm}, {w}, s0, upssign0",
        [(w, "src"), ("s0", "su")],
        [(cm, "dst")],
        ("ups4", cm, w),
    )


def vadd32(d, a, b):
    """int32 lanes"""
    return Op(
        "VADD_vmac_cm2_add_reg",
        f"vadd {d}, {a}, {b}, {CFG_I}",
        [(a, "acc1"), (b, "acc2"), (CFG_I, "acc")],
        [(d, "dst")],
        ("add32", d),
    )


def const_ops():
    ops = [
        movxm(CFG_BFP, 780),
        movxm(CFG_BF, 828),
        movxm(CFG_I, 0, True),
        movxm(CFG_AF, 60, True),
        movxm(M_C0, 12, True),
        movxm(M_C1, 13, True),
        movxm("r26", 1, True),
        movxm("r27", 0x3F80),
        movxm("r28", EXP1),
    ]
    for i in (2, 4, 5, 6, 7):
        ops += Q.eset(i, "r28")
    return ops


def rows_ops():
    """the paths' zeros, then the scales and mins as bf16 rows, through p7 from sp (p1 = w -> w + 512)"""
    ops = [movxm("r1", 0, True), P.vbcst32("x1", "r1")]
    ops += [sm_gen.vst_x("x1", "p7") for _ in range(32)]
    ops += [movxm("r0", MAGIC), vbcst16("x0", "r0")]
    ops += [
        sm_gen.vconv_toacc("cml4", "x0"),
        sm_gen.vconv_toacc("cmh4", "x0"),
    ]  # dm4: 2^23
    for i in range(8):  # 64 bytes: the rows of groups 2 i, 2 i + 1
        dm = "dm%d" % (i % 4)
        x = "x%d" % (2 + i % 4)
        ops += [sm_gen.vlda_x(x, "p1")]
        ops += [
            vups4("cml" + dm[2:], "wl" + x[1:]),
            vups4("cmh" + dm[2:], "wh" + x[1:]),
        ]
        ops += [vadd32(dm, dm, "dm4"), P.vfadd("sub", dm, dm, "dm4", CFG_AF)]
        ops += [vconv_tox("x%d" % (8 + 2 * (i % 2)), "cml" + dm[2:])]
        ops += [vconv_tox("x%d" % (9 + 2 * (i % 2)), "cmh" + dm[2:])]
        ops += [sm_gen.vst_x("x%d" % (8 + 2 * (i % 2)), "p7")]
        ops += [sm_gen.vst_x("x%d" % (9 + 2 * (i % 2)), "p7")]
    return ops


def group_ops():
    """one group: p0 the x tiles (lda fifo), p1 the nibbles, p3 / p4 the scale / min paths + 512 B (immediate
    offsets reach 511), p5 / p6 the group's scale / min row"""
    ops = [Q.fill("a"), Q.vbcst8("x2", "r26")]  # ex2: 64 ones
    accs = ["dm0", "dm1", "dm3", "dm4"]  # row tiles 0..3; dm2 x . 1
    for k in range(4):
        a = "ex%d" % (k % 2)
        ops += [Q.pop(a, "a"), Q.unpack("y2", "p1"), Q.unpack("y3", "p1")]
        for acc, b in zip(accs + ["dm2"], ("ex4", "ex5", "ex6", "ex7", "ex2")):
            ops.append(
                vmac_bfp(acc, acc, a, b, CFG_BFP) if k else vmul_bfp(acc, a, b, CFG_BFP)
            )
    ops += [vbcst16("x4", "r27"), vbcst16("x5", "r27")]  # y2: 64 bf16 ones
    # x . 1's limbs first, to the stack: dm2 then takes the paths, the row tiles' accumulators in turn after it
    ops += limbs_ops("dm2")
    ops += [Q.st_sp(x, SCR + 64 * i) for i, x in enumerate(("x8", "x9", "x10", "x11"))]
    ops += [sm_gen.vlda_x("x0", "p5"), sm_gen.vlda_x("x1", "p6")]
    ops += [vshuffle("x2", "x0", "x0", M_C0), vshuffle("x3", "x0", "x0", M_C1)]
    free = ["dm2"]
    for j, dm in enumerate(accs):
        d = free.pop(0)
        ops += [
            Q.ld_bm(bm, "p3", 256 * j - 512 + 64 * q) for q, bm in enumerate(Q.bm4(d))
        ]
        ops += limbs_ops(dm)
        src, mode = ("x2" if j < 2 else "x3"), (M_C0 if j % 2 == 0 else M_C1)
        ops += [vshuffle("x6", src, src, mode), vshuffle("x7", src, src, mode)]
        ops += [vmac_yy(d, d, "y4", "y3", CFG_BF), vmac_yy(d, d, "y5", "y3", CFG_BF)]
        ops += [
            Q.st_bm(bm, "p3", 256 * j - 512 + 64 * q) for q, bm in enumerate(Q.bm4(d))
        ]
        free += [dm, d]
    ops += [Q.ld_sp(x, SCR + 64 * i) for i, x in enumerate(("x8", "x9", "x10", "x11"))]
    ops += [vshuffle("x2", "x1", "x1", M_C0), vshuffle("x3", "x1", "x1", M_C1)]
    for j in range(NT):
        d = free.pop(0)
        ops += [
            Q.ld_bm(bm, "p4", 256 * j - 512 + 64 * q) for q, bm in enumerate(Q.bm4(d))
        ]
        src, mode = ("x2" if j < 2 else "x3"), (M_C0 if j % 2 == 0 else M_C1)
        ys, y = (("x6", "x7"), "y3") if j % 2 == 0 else (("x0", "x1"), "y0")
        ops += [vshuffle(ys[0], src, src, mode), vshuffle(ys[1], src, src, mode)]
        ops += [vmac_yy(d, d, "y4", y, CFG_BF), vmac_yy(d, d, "y5", y, CFG_BF)]
        ops += [
            Q.st_bm(bm, "p4", 256 * j - 512 + 64 * q) for q, bm in enumerate(Q.bm4(d))
        ]
        free.append(d)
    return ops


def limbs_ops(dm):
    """dm's two bf16 limbs: y4 hi, y5 lo (dm keeps lo's remainder); y2 = ones"""
    i = dm[2:]
    return [
        vconv_tox("x8", "cml" + i),
        vconv_tox("x9", "cmh" + i),
        Q.vmsc_yy(dm, dm, "y4", "y2", CFG_BF),
        vconv_tox("x10", "cml" + i),
        vconv_tox("x11", "cmh" + i),
    ]


def finish_ops():
    """acc[j] += S sp[j] + M sp[4 + j], each path as two limbs: p1 = S; p2, p3, p4 acc and the paths + 512 B. acc's
    tiles in dm0 / dm1, the paths in dm2..dm4 in turn"""
    ops = [sm_gen.vlda_x("x0", "p1"), sm_gen.vlda_x("x1", "p1")]  # S, M: 32 bf16 each
    ops += [vbcst16("x4", "r27"), vbcst16("x5", "r27")]
    free = ["dm2", "dm3", "dm4"]
    for j in range(NT):
        c = "dm%d" % (j % 2)
        ops += [
            Q.ld_bm(bm, "p2", 256 * j - 512 + 64 * q) for q, bm in enumerate(Q.bm4(c))
        ]
        for row, p in (("x0", "p3"), ("x1", "p4")):
            a = free.pop(0)
            ops += [
                Q.ld_bm(bm, p, 256 * j - 512 + 64 * q) for q, bm in enumerate(Q.bm4(a))
            ]
            ops += limbs_ops(a)
            src = "x2" if j < 2 else "x3"
            mode = M_C0 if j % 2 == 0 else M_C1
            ops += [vshuffle("x2", row, row, M_C0), vshuffle("x3", row, row, M_C1)]
            ops += [vshuffle("x6", src, src, mode), vshuffle("x7", src, src, mode)]
            ops += [
                vmac_yy(c, c, "y4", "y3", CFG_BF),
                vmac_yy(c, c, "y5", "y3", CFG_BF),
            ]
            free.append(a)
        ops += [
            Q.st_bm(bm, "p2", 256 * j - 512 + 64 * q) for q, bm in enumerate(Q.bm4(c))
        ]
    return ops


def tiles_items():
    """q4k_tiles: the rows and zeros, the groups' loop, the finish"""
    body, late = Q.trim_loop(schedule(group_ops()))
    return [
        *schedule(const_ops() + rows_ops() + P.loop_setup("g", GROUPS, KEY)),
        Q.Loop(body, "g"),
        *[[]] * late,
        *schedule(finish_ops()),
    ]


def block_items():
    """q4k_b8_block: x's 32 tiles widened and pushed out as bfp16 at scratch (p2), then q4k_tiles' arguments"""
    ops = [movxm("r26", 0, True)]
    for c in range(32):
        dm = "dm%d" % (c % 4)
        ops += [
            sm_gen.vlda_conv("cml" + dm[2:], "p0"),
            sm_gen.vlda_conv("cmh" + dm[2:], "p0"),
        ]
        ops += [P.push_conv(dm), P.flush_conv()]
    ops += [
        P.mov_p("p0", "p3"),
        P.mov_p("p2", "p4"),
        movxm("m0", XB),
        P.padd_m("p3", "m0"),
    ]
    return schedule(ops)


# ---------------------------------------------------------------- the LM head's Q8_0 block (q8_b8.o)

Q8_BB = 8704  # a block's bytes: scales bf16 [8 groups][32 rows], then int8 [256 columns][32 rows]
# q8_b8_block and q4k_tiles round as crRnd stands (q8_b8_zero, q4k_b8_block set it), as the C++ did
M_LO, M_HI, M_T = (
    "r22",
    "r23",
    "r25",
)  # vshuffle 6, 7: even / odd 64-bit pieces; 35: 8x8 bytes transposed


def q8_group_ops():
    """one group: p0 the x tiles (lda fifo), p1 the columns, p5 the group's scales, p2 acc + 512 B. A column tile's
    8 x 32 bytes, column-major, to its four row tiles: the 8-byte pieces of a row tile gathered (even / odd pieces
    twice), each 8 x 8 transposed"""
    ops = [Q.fill("a")]
    accs = ["dm0", "dm1", "dm3", "dm4"]
    for k in range(4):
        a = "ex%d" % (k % 2)
        ops += [Q.pop(a, "a")] + [
            sm_gen.vlda_x(x, "p1") for x in ("x8", "x9", "x10", "x11")
        ]
        ops += [vshuffle("x2", "x8", "x9", M_LO), vshuffle("x3", "x8", "x9", M_HI)]
        ops += [vshuffle("x8", "x10", "x11", M_LO), vshuffle("x9", "x10", "x11", M_HI)]
        ops += [
            vshuffle("x10", "x2", "x8", M_LO),
            vshuffle("x11", "x2", "x8", M_HI),
        ]  # row tiles 0, 2
        ops += [
            vshuffle("x2", "x3", "x9", M_LO),
            vshuffle("x3", "x3", "x9", M_HI),
        ]  # 1, 3
        ops += [vshuffle("x4", "x10", "x10", M_T), vshuffle("x6", "x11", "x11", M_T)]
        ops += [vshuffle("x5", "x2", "x2", M_T), vshuffle("x7", "x3", "x3", M_T)]
        for acc, b in zip(accs, ("ex4", "ex5", "ex6", "ex7")):
            ops.append(
                vmac_bfp(acc, acc, a, b, CFG_BFP) if k else vmul_bfp(acc, a, b, CFG_BFP)
            )
    ops += [sm_gen.vlda_x("x0", "p5")]
    ops += [vshuffle("x2", "x0", "x0", M_C0), vshuffle("x3", "x0", "x0", M_C1)]
    ops += [vbcst16("x4", "r27"), vbcst16("x5", "r27")]
    free = ["dm2"]
    for j, dm in enumerate(accs):
        d = free.pop(0)
        ops += [
            Q.ld_bm(bm, "p2", 256 * j - 512 + 64 * q) for q, bm in enumerate(Q.bm4(d))
        ]
        ops += limbs_ops(dm)
        src, mode = ("x2" if j < 2 else "x3"), (M_C0 if j % 2 == 0 else M_C1)
        ops += [vshuffle("x6", src, src, mode), vshuffle("x7", src, src, mode)]
        ops += [vmac_yy(d, d, "y4", "y3", CFG_BF), vmac_yy(d, d, "y5", "y3", CFG_BF)]
        ops += [
            Q.st_bm(bm, "p2", 256 * j - 512 + 64 * q) for q, bm in enumerate(Q.bm4(d))
        ]
        free += [dm, d]
    return ops


def q8_block_items():
    """q8_b8_block(x, w, acc, cb): x's column block cb"""
    ops = [
        movxm(CFG_BFP, 780),
        movxm(CFG_BF, 828),
        movxm(M_C0, 12, True),
        movxm(M_C1, 13, True),
        movxm(M_LO, 6, True),
        movxm(M_HI, 7, True),
        movxm(M_T, 35, True),
        movxm("r27", 0x3F80),
        movxm("r28", EXP1),
        movxm("r1", XB),
        P.a2("mul", "r2", "r0", "r1"),
        P.movs("m0", "r2"),
        P.padd_m("p0", "m0"),
    ]
    for i in (4, 5, 6, 7):
        ops += Q.eset(i, "r28")
    body, late = Q.trim_loop(schedule(q8_group_ops()))
    return [
        *schedule(ops + P.loop_setup("q8", GROUPS, KEY)),
        Q.Loop(body, "q8"),
        *[[]] * late,
    ]


Q8_ARGS = {
    "q8_b8_zero": (1, [], 0),
    "q8_b8_flush": (2, [], 0),
    "q8_b8_block": (
        3,
        [
            "mov p5, p1",
            "movxm m0, #512",
            "padda [p1], m0",
            "padda [p2], m0",
            "mova r24, #0",
        ],
        0,
    ),
}
Q8_FUNCS = tuple(Q8_ARGS)


def q8_items_of(f):
    return {
        "q8_b8_zero": lambda: schedule(zero_ops()),
        "q8_b8_flush": lambda: schedule(flush_ops()),
        "q8_b8_block": q8_block_items,
    }[f]()


def zero_ops():
    return [movxm("r0", 0, True), P.vbcst32("x0", "r0")] + [
        sm_gen.vst_x("x0", "p0") for _ in range(16)
    ]


def flush_ops():
    """y[t] = [tile 0 .. 3 row t] as bf16: tokens 0-3, then 4-7, each tile's four 16-byte pieces interleaved by 128
    then 256 bits"""
    ops = [
        movxm(M_T256, 10, True),
        movxm(M_T256H, 11, True),
        movxm("r24", 12, True),
        movxm("r25", 13, True),
    ]
    ops += [sm_gen.vlda_bm(bm, "p0") for j in range(NT) for bm in Q.bm4("dm%d" % j)]
    for h in ("cml", "cmh"):
        ops += [vconv_tox("x%d" % j, h + str(j)) for j in range(NT)]
        ops += [vshuffle("x4", "x0", "x1", "r24"), vshuffle("x5", "x0", "x1", "r25")]
        ops += [vshuffle("x6", "x2", "x3", "r24"), vshuffle("x7", "x2", "x3", "r25")]
        ops += [vshuffle("x8", "x4", "x6", M_T256), vshuffle("x9", "x4", "x6", M_T256H)]
        ops += [
            vshuffle("x10", "x5", "x7", M_T256),
            vshuffle("x11", "x5", "x7", M_T256H),
        ]
        ops += [sm_gen.vst_x(x, "p1") for x in ("x8", "x9", "x10", "x11")]
    return ops


ARGS = {
    "q4k_b8_zero": (1, [], 0),
    "q4k_b8_flush": (2, [], 0),
    "q4k_b8_block": (4, ["mov p4, p2", "mov p2, p3"], 0),
    "q4k_tiles": (
        4,
        [
            "mov p7, p3",
            "mov p4, p3",
            "movxm m0, #%d" % (SP_MN + 512),
            "padda [p4], m0",
            "mov p5, p3",
            "movxm m0, #%d" % SP_SC,
            "padda [p5], m0",
            "mov p6, p3",
            "movxm m0, #%d" % SP_RMN,
            "padda [p6], m0",
            "movxm m0, #512",
            "padda [p3], m0",
            "padda [p2], m0",
            "mova r24, #0",
            "mov s0, #0",
            "mov crupsmode, #0",
            "mov crunpacksize, #0",
        ],
        320,
    ),
}
FUNCS = tuple(ARGS)
TAIL = {"q4k_b8_block": "q4k_tiles"}


def items_of(f):
    return {
        "q4k_b8_zero": lambda: schedule(zero_ops()),
        "q4k_b8_flush": lambda: schedule(flush_ops()),
        "q4k_b8_block": block_items,
        "q4k_tiles": tiles_items,
    }[f]()


def emit(grow, probe, names=FUNCS):
    return "".join(
        Q.function(
            f,
            items_of(f),
            args=ARGS,
            key=KEY,
            rnd=f != "q4k_tiles",
            tail=TAIL.get(f),
            grow=grow.get(f, set()),
            probe=probe,
        )
        for f in names
    )


def kernel_object(directory, name="q4k_b8", funcs=None):
    """Writes directory/<name>.o (needs Peano) and returns its path: q4k_b8 or q8_b8."""
    if name == "q8_b8":
        return Q.assemble(
            directory,
            name,
            lambda grow, probe: "".join(
                Q.function(
                    f,
                    q8_items_of(f),
                    args=Q8_ARGS,
                    key=KEY,
                    rnd=f != "q8_b8_block",
                    grow=grow.get(f, set()),
                    probe=probe,
                )
                for f in funcs or Q8_FUNCS
            ),
        )
    return Q.assemble(
        directory, name, lambda grow, probe: emit(grow, probe, funcs or FUNCS)
    )


# ---------------------------------------------------------------- models and simulator checks


def x_tiles_model(x):
    """x bf16 bits [32][64] -> 32 bfp16 tiles of 72 bytes"""
    f = bytes_bf16(np.asarray(x, np.uint16).view(np.uint8)).reshape(32, 64)
    out = []
    for t in f:
        e, m = bfp16_blocks(t.astype(np.float32))
        out.append(A.tile_bytes(e, m))
    return np.concatenate(out)


def tiles_model(xb, w, acc):
    """q4k_tiles: xb [32 x 72] u8, w [4736] u8, acc [256] f32 -> acc"""
    f32 = np.float32
    sc = w[:256].reshape(8, 32).astype(f32)
    mn = w[MN_AT : MN_AT + 256].reshape(8, 32).astype(f32)
    S = bytes_bf16(w[S_AT : S_AT + 64])
    M = bytes_bf16(w[S_AT + 64 : S_AT + 128])
    nib = w[NIB_AT:S_AT]
    sp = np.zeros((8, 64), f32)
    one = f32(1)

    def tile(i):
        b = xb[i * BLK : (i + 1) * BLK].reshape(8, 9)
        return (
            bfp16_decode(b[:, 0], b[:, 1:].reshape(-1).view(np.int8)).reshape(8, 8),
            b[:, 0],
        )

    def limbs(p):
        h = A.bf(p)
        return h, A.bf(A.hw_mac(p, h, one, -1.0))

    def cols8(v):
        return np.tile(np.asarray(v, f32), 8)

    e133 = np.full(8, 133)
    for g in range(GROUPS):
        s = [np.zeros((8, 8), f32) for _ in range(5)]
        for k in range(4):
            a, ea = tile(4 * g + k)
            q = nib[(g * 4 + k) * 128 :][:128]
            u = np.stack([q & 15, q >> 4], axis=1).reshape(4, 8, 8).astype(np.float64)
            for i, b in enumerate(list(u) + [np.ones((8, 8))]):
                s[i] = A.mma(s[i] if k else np.zeros((8, 8), f32), a, b, ea, e133)
        psh, psl = limbs(s[4].reshape(-1))
        for j in range(NT):
            ph, pl = limbs(s[j].reshape(-1))
            c = cols8(sc[g, 8 * j : 8 * j + 8])
            sp[j] = A.hw_mac(A.hw_mac(sp[j], ph, c), pl, c)
            c = cols8(mn[g, 8 * j : 8 * j + 8])
            sp[4 + j] = A.hw_mac(A.hw_mac(sp[4 + j], psh, c), psl, c)
    acc = np.asarray(acc, f32).reshape(4, 64).copy()
    for j in range(NT):
        c = acc[j]
        for row, p in ((S, sp[j]), (M, sp[4 + j])):
            h, lo = limbs(p)
            r = cols8(row[8 * j : 8 * j + 8])
            c = A.hw_mac(A.hw_mac(c, h, r), lo, r)
        acc[j] = c
    return acc.reshape(-1)


def q8_model(xb, w, acc):
    """q8_b8_block on x's column block xb [32 x 72] u8, w [8704] u8, acc [256] f32 -> acc"""
    f32 = np.float32
    sc = bytes_bf16(w[:512]).reshape(8, 32)
    cols = w[512:].view(np.int8).reshape(32, 8, 32)  # [col tile][column][row]
    acc = np.asarray(acc, f32).reshape(4, 64).copy()
    e133 = np.full(8, 133)
    one = f32(1)
    for g in range(GROUPS):
        s_ = [np.zeros((8, 8), f32) for _ in range(NT)]
        for k in range(4):
            b = xb[(4 * g + k) * BLK :][:BLK].reshape(8, 9)
            a = bfp16_decode(b[:, 0], b[:, 1:].reshape(-1).view(np.int8)).reshape(8, 8)
            m = cols[4 * g + k].astype(np.float64)
            for j in range(NT):
                bj = m[:, 8 * j : 8 * j + 8].T  # [row][column]
                s_[j] = A.mma(
                    s_[j] if k else np.zeros((8, 8), f32), a, bj, b[:, 0], e133
                )
        for j in range(NT):
            p = s_[j].reshape(-1)
            h = A.bf(p)
            lo = A.bf(A.hw_mac(p, h, one, -1.0))
            c = np.tile(sc[g, 8 * j : 8 * j + 8], 8).astype(f32)
            acc[j] = A.hw_mac(A.hw_mac(acc[j], h, c), lo, c)
    return acc.reshape(-1)


def flush_model(acc):
    a = np.asarray(acc, np.float32).reshape(4, 8, 8).transpose(1, 0, 2).reshape(-1)
    return bf16_bytes(a)


class Q4kSim(A.AttnSim):
    def compute(self, op, v):
        k = op.sem[0]
        d = lambda n: op.it["ops"][n]  # noqa: E731
        if k == "ups4":
            a = np.asarray(v["src"][:32], np.uint8).astype(np.int32) << int(v["su"])
            return [(op.sem[1], a.view(np.uint8), d("dst"))]
        if k == "add32":
            a = np.asarray(v["acc1"], np.uint8).view(np.int32)
            b = np.asarray(v["acc2"], np.uint8).view(np.int32)
            return [(op.sem[1], (a + b).view(np.uint8), d("dst"))]
        return super().compute(op, v)


AT = {
    "x": 0x1000,
    "w": 0x2400,
    "acc": 0x3800,
    "scratch": 0x4000,
    "y": 0x8000,
    "sp": 0x9000,
}
SIZE = {"x": 4096, "w": BB, "acc": 1024, "scratch": XB + 4096, "y": 512, "sp": 4096}
USE = {
    "q4k_b8_zero": "acc",
    "q4k_b8_flush": "acc y",
    "q4k_b8_block": "x w acc scratch",
    "q4k_tiles": "scratch w acc sp",
}


def inputs(seed=0):
    rng = np.random.default_rng(seed)
    w = rng.integers(0, 256, BB, dtype=np.uint8)
    w[S_AT:BB] = bf16_bytes(rng.standard_normal(64) * 0.01)
    x = bf16_bytes(rng.standard_normal(2048) * 3)
    return {
        "x": x,
        "w": w,
        "acc": (rng.standard_normal(256)).astype(np.float32).view(np.uint8),
        "scratch": rng.integers(0, 256, SIZE["scratch"], dtype=np.uint8),
        "y": rng.integers(0, 256, 512, dtype=np.uint8),
        "sp": rng.integers(0, 256, 4096, dtype=np.uint8),
    }


def model(f, b):
    if f == "q4k_b8_zero":
        b["acc"][:] = 0
    elif f == "q4k_b8_flush":
        b["y"][:] = flush_model(b["acc"].view(np.float32))
    else:
        if f == "q4k_b8_block":
            b["scratch"][:XB] = x_tiles_model(b["x"].view(np.uint16))
        acc = tiles_model(b["scratch"][:XB], b["w"], b["acc"].view(np.float32))
        b["acc"][:] = acc.view(np.uint8)


def sim(f, b):
    """f (and its tail) on the simulator -> the buffers after"""
    mem = np.zeros(1 << 16, np.uint8)
    for n, a in AT.items():
        mem[a : a + SIZE[n]] = b[n]
    regs = {"p%d" % i: AT[n] for i, n in enumerate(USE[f].split())}
    s = Q4kSim(mem, dict(regs, sp=0xF000))
    g = f
    while True:
        items = items_of(g)
        for line in ARGS[g][1]:  # the derive's register moves and constants
            _derive(s, line)
        if not A.run_items(s, items) or g not in TAIL:
            break
        g = TAIL[g]
    return {n: mem[a : a + SIZE[n]].copy() for n, a in AT.items()}


def _derive(s, line):
    op, rest = line.split(None, 1)
    args = [a.strip() for a in rest.split(",")]
    if op == "mov" and args[1].startswith("p"):
        s.put(args[0], s.get(args[1]))
    elif op in ("movxm", "mova", "mov"):
        s.put(args[0], int(args[1].lstrip("#")))
    elif op == "padda":
        p = args[0].strip("[]")
        m = args[1]
        s.put(p, s.get(p) + (int(m[1:]) if m.startswith("#") else s.get(m)))


def sim_all(seeds=(0, 1)):
    bad = []
    for seed in seeds:
        for f in FUNCS:
            b = inputs(seed)
            if f == "q4k_tiles":
                b["scratch"][:XB] = x_tiles_model(b["x"].view(np.uint16))
            want = {n: v.copy() for n, v in b.items()}
            model(f, want)
            got = sim(f, b)
            diff = [
                n
                for n in USE[f].split()
                if n not in ("scratch", "sp") and not np.array_equal(got[n], want[n])
            ]
            if f == "q4k_b8_block" and not np.array_equal(
                got["scratch"][:XB], want["scratch"][:XB]
            ):
                diff.append("xb")
            if diff:
                bad.append((f, seed, diff))
    return bad


def q8_inputs(seed=0):
    rng = np.random.default_rng(seed)
    w = rng.integers(0, 256, Q8_BB, dtype=np.uint8)
    w[:512] = bf16_bytes(rng.standard_normal(256) * 0.01)
    x = np.concatenate(
        [
            x_tiles_model(bf16_bytes(rng.standard_normal(2048) * 3).view(np.uint16))
            for _ in range(2)
        ]
    )
    acc = rng.standard_normal(256).astype(np.float32).view(np.uint8)
    return x, w, acc


def sim_q8(seed=0, cb=1):
    """q8_b8_block on the simulator against q8_model -> indices of acc words that differ"""
    x, w, acc = q8_inputs(seed)
    mem = np.zeros(1 << 16, np.uint8)
    X, W, AC = 0x1000, 0x3000, 0x6000
    mem[X : X + len(x)], mem[W : W + Q8_BB], mem[AC : AC + 1024] = x, w, acc
    s = Q4kSim(mem, dict(p0=X, p1=W, p2=AC, r0=cb, sp=0xF000))
    for line in Q8_ARGS["q8_b8_block"][1]:
        _derive(s, line)
    A.run_items(s, q8_block_items())
    got = mem[AC : AC + 1024].view(np.float32)
    want = q8_model(x[cb * XB : (cb + 1) * XB], w, acc.view(np.float32))
    return np.flatnonzero(got.view(np.uint32) != want.view(np.uint32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--object", default=None, help="write DIR/q4k_b8.o")
    a = ap.parse_args()
    if a.sim:
        bad = sim_all() + [("q8_b8_block", s) for s in (0, 1) if len(sim_q8(s))]
        print("sim", "OK" if not bad else bad)
        if bad:
            sys.exit(1)
    if a.object:
        print(kernel_object(a.object))


if __name__ == "__main__":
    main()

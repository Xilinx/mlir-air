# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""q41_gen.py: the GPT-OSS bundle's Q4_1 block against 8 token rows, as generated AIE2P assembler functions.

  q41_b8_zero(acc)          acc = 0
  q41_b8_block(x, w, acc)   acc += the block w applied to x (one column block's bfp16 tiles)
  q41_b8_flush(acc, y)      y[token][32 rows] = acc, float32

One block is 32 rows x 128 columns, 2560 bytes, as FastFlowLM stores it: scale bf16 [4 groups][32 rows], min bf16
[4][32], then nibbles [2 stripes][128 cols][8 bytes], byte k of a stripe holding its rows 2k (low nibble) and 2k + 1
(high). x is bfp16 tiles [2 limbs][16 col tiles][8 tokens][9 bytes] (x ~ hi + lo), acc f32 [4 row tiles][8 tokens]
[8 rows]. Per 32-column group g:

  acc[t][r] += sc[g][r] (x_g[t] . q_g[r]) + mn[g][r] sum(x_g[t])

The nibbles go into the bfp16 matmul as they are, exact integers with one shared exponent (133 makes a mantissa stand
for itself), and the bf16 scale and min are folded in as two bf16 limbs of the float32 group sums: acc += hi sc + lo
sc + shi mn + slo mn, in that order, as the result's rounding depends on it.

Two groups per trip of a zero-overhead loop, both stripes at once: a group's eight x tiles are popped once, the hi
limb's through the lda fifo and the lo limb's through the ldb fifo, each refilled once a trip. Per column tile k, both
stripes' nibbles are loaded and unpacked (vldb.unpack), each stripe's 8 x 16 column-major nibbles split into its two
row tiles and transposed to [row][column] (vshuffle T64_8x2 lo / hi, then T8_8x8), and five accumulators take the hi
then the lo limb's product: the four row tiles' sums and the tokens' sums of x (x . 1). The fold turns each sum into
its two bf16 limbs (vconv, and vmsc of the sum minus the high limb) and accumulates the scales' products onto acc's
row tiles, then the mins' products: each row tile's own order, the tiles in turn. The scale and min of row tile j are
the group's row of 32 as eight copies of its 8 values (vshuffle T128_2x4 twice). The token sums' limbs wait on the
stack for lack of registers.

usage: python3 q41_gen.py [--sim] [--object DIR]
"""

import argparse
import os
import sys

import numpy as np

from air.generators.fa import itin, sm_gen
from air.generators.fa.sm_gen import (
    Op,
    Sim,
    bf16_bytes,
    bfp16_decode,
    bytes_bf16,
    full_text,
    bundle_text,
    movxm,
    movxm_lbl,
    schedule,
    vbcst16,
    vconv_tox,
    vmac_bfp,
    vmac_yy,
    vmul_bfp,
    vshuffle,
)

# Rows of llvm-aie's AIE2PGenSchedule.td for the instructions sm_gen has no use for
# (python3 -m air.generators.fa.itin <llvm-aie>/llvm/lib/Target/AIE/aie2p DEF...).
for _k, _v in {
    "VLDA_FILL_512": (
        "II_VLDA_FILL_512",
        "lda",
        {
            "ptr_out": 1,
            "fifo_reg_out": 7,
            "pos_out": 1,
            "ptr": 1,
            "fifo_reg": 7,
            "pos": 1,
        },
        {},
        [
            ("AGUA__AGI_I", 0),
            ("DM_ADA", 1),
            ("LD_FIFO_RA_PORT", 6),
            ("LD_FIFO_WA_PORT", 6),
        ],
        5,
    ),
    "VLDB_FILL_512": (
        "II_VLDB_FILL_512",
        "ldb",
        {
            "ptr_out": 1,
            "fifo_reg_out": 7,
            "pos_out": 1,
            "ptr": 1,
            "fifo_reg": 7,
            "pos": 1,
        },
        {},
        [],
        5,
    ),
    "VLDA_POP_576_normal_pop": (
        "II_VLDA_POP_576_normal_pop",
        "lda",
        {
            "dst": 8,
            "ptr_out": 1,
            "fifo_reg_out": 7,
            "pos_out": 1,
            "ptr": 1,
            "fifo_reg": 7,
            "pos": 1,
            "srFifo_uf": 3,
        },
        {},
        [
            ("AGUA__AGI_I", 0),
            ("DM_ADA", 1),
            ("LD_FIFO_RA_PORT", 6),
            ("LD_FIFO_WA_PORT", 6),
            ("QEY_WA_L0_PORT", 7),
        ],
        5,
    ),
    "VLDB_POP_576_normal_pop": (
        "II_VLDB_POP_576_normal_pop",
        "ldb",
        {
            "dst": 8,
            "ptr_out": 1,
            "fifo_reg_out": 7,
            "pos_out": 1,
            "ptr": 1,
            "fifo_reg": 7,
            "pos": 1,
            "srFifo_uf": 3,
        },
        {},
        [("QEY_WB_L0_PORT", 7)],
        5,
    ),
    "VLDB_UNPACK_dmx_ldb_unpack_pstm_nrm_imm_unpackSign0": (
        "II_VLDB_UNPACK_dmx_ldb_unpack_pstm_nrm_imm_unpackSign0",
        "ldb",
        {
            "dst": 7,
            "ptr_out": 1,
            "ptr": 1,
            "imm": 1,
            "crUnpackSize": 7,
            "unpackSign0": 7,
        },
        {},
        [("QEY_WB_L0_PORT", 6)],
        5,
    ),
    "VMSC_f_vmac_bf_vmul_bf_core_Y_Y": (
        "II_VMSC_f_vmac_bf_vmul_bf_core_Y_Y",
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
    "MOV_alu_mv_mv_mv_e_mv_r_to_el": (
        "II_MOV_alu_mv_mv_mv_e_mv_r_to_el",
        "mv",
        {"dst": 2, "src": 1},
        {"dst": "MV_Bypass", "src": "NoBypass"},
        [("L_RM_PORT", 0)],
        None,
    ),
    "MOV_alu_mv_mv_mv_e_mv_r_to_eh": (
        "II_MOV_alu_mv_mv_mv_e_mv_r_to_eh",
        "mv",
        {"dst": 2, "src": 1},
        {"dst": "MV_Bypass", "src": "NoBypass"},
        [("L_RM_PORT", 0)],
        None,
    ),
    "VBCST_8": (
        "II_VBCST_8",
        "mv",
        {"dst": 2, "src": 1},
        {"dst": "MV_Bypass", "src": "NoBypass"},
        [("L_RM_PORT", 0)],
        None,
    ),
    "VLDA_dmx_lda_bm_idx_imm": (
        "II_VLDA_dmx_lda_bm_idx_imm",
        "lda",
        {"dst": 7, "ptr": 1, "imm": 1},
        {},
        [("AGUA__AGI_I", 0), ("DM_ADA", 1), ("DM_WM_L0_PORT", 6)],
        5,
    ),
    "VST_dmx_sts_bm_idx_imm": (
        "II_VST_dmx_sts_bm_idx_imm",
        "st",
        {"src": 1, "ptr": 1, "imm": 1},
        {},
        [("DMX_WRS", 1), ("DM_ADS", 1)],
        5,
    ),
    "VLDA_dmx_lda_x_spill": (
        "II_VLDA_dmx_lda_x_spill",
        "lda",
        {"dst": 7, "imm": 1, "sp": 1},
        {},
        [("AGUA__AGI_I", 0), ("DM_ADA", 1), ("QEY_WA_L0_PORT", 6)],
        5,
    ),
    "VST_dmx_sts_x_spill": (
        "II_VST_dmx_sts_x_spill",
        "st",
        {"src": 1, "imm": 1, "sp": 1},
        {},
        [("QEY_RS_L0_PORT", 0), ("DMX_WRS", 1), ("DM_ADS", 1)],
        5,
    ),
    "VLDA_dmx_lda_x_idx_imm": (
        "II_VLDA_dmx_lda_x_idx_imm",
        "lda",
        {"dst": 7, "ptr": 1, "imm": 1},
        {},
        [("AGUA__AGI_I", 0), ("DM_ADA", 1), ("QEY_WA_L0_PORT", 6)],
        5,
    ),
    "VLDA_dmw_lda_w_pstm_nrm_imm": (
        "II_VLDA_dmw_lda_w_pstm_nrm_imm",
        "lda",
        {"dst": 7, "ptr_out": 1, "ptr": 1, "imm": 1},
        {},
        [
            ("AGUA__AGI_I", 0),
            ("AGUA__AGU_C1", 0),
            ("AGUA__AGU_M_CG20S", 0),
            ("AGUA__AG_P", 0),
            ("DM_ADA", 1),
            ("QEY_WA_L0_PORT", 6),
        ],
        5,
    ),
    "VST_dmw_sts_w_pstm_nrm_imm": (
        "II_VST_dmw_sts_w_pstm_nrm_imm",
        "st",
        {"ptr_out": 1, "src": 1, "ptr": 1, "imm": 1},
        {},
        [("QEY_RS_L0_PORT", 0), ("DMW_WRS", 1), ("DM_ADS", 1)],
        5,
    ),
}.items():
    itin.TABLE.setdefault(_k, _v)

KEY = "q41"
GROUPS, NT = 4, 4
MIN_AT = 256  # bytes: the mins after the scales
NIB_AT = 512  # the nibbles after the mins
STRIPE = 1024  # bytes of one stripe's nibbles
X_LIMB = 16 * 72  # the lo limb's tiles after the hi limb's
EXP1 = 0x85858585  # bfp16 exponent bytes 133: a mantissa stands for itself
CFG_BFP = "r16"  # 780: bfp16 8x8x8, B transposed
CFG_BF = "r17"  # 828: 64 bf16 x bf16 elementwise into f32
M_LO, M_HI, M_T, M_C0, M_C1 = (
    "r18",
    "r19",
    "r20",
    "r21",
    "r22",
)  # vshuffle 6, 7, 35, 12, 13
SCR = -256  # sp offset of the token sums' limbs (4 x 64 B)
PER = 2  # loop trip: two groups (the fifos are refilled every eight pops)


def fill(ab):
    p, lf, pos = ("p0", "lf0", "r24") if ab == "a" else ("p1", "lf1", "r25")
    return Op(
        "VLD%s_FILL_512" % ab.upper(),
        f"vld{ab}.fill.512 [{p}, {lf}, {pos}]",
        [(p, "ptr"), (lf, "fifo_reg"), (pos, "pos")],
        [(p, "ptr_out"), (lf, "fifo_reg_out"), (pos, "pos_out")],
        ("fill", None, p, lf),
    )


def pop(ex, ab):
    p, lf, pos = ("p0", "lf0", "r24") if ab == "a" else ("p1", "lf1", "r25")
    return Op(
        "VLD%s_POP_576_normal_pop" % ab.upper(),
        f"vld{ab}.pop.576 {ex}, [{p}, {lf}, {pos}]",
        [(p, "ptr"), (lf, "fifo_reg"), (pos, "pos")],
        [(ex, "dst"), (p, "ptr_out"), (lf, "fifo_reg_out"), (pos, "pos_out")],
        ("pop", ex, p, lf),
    )


def unpack(y, p):
    return Op(
        "VLDB_UNPACK_dmx_ldb_unpack_pstm_nrm_imm_unpackSign0",
        f"vldb.unpack {y}, unpacksign0, [{p}], #64",
        [(p, "ptr")],
        [(y, "dst"), (p, "ptr_out")],
        ("unpack", y, p),
    )


def vmsc_yy(d, acc, s1, s2, cfg):
    return Op(
        "VMSC_f_vmac_bf_vmul_bf_core_Y_Y",
        f"vmsc.f {d}, {acc}, {s1}, {s2}, {cfg}",
        [(acc, "acc1"), (s1, "s1"), (s2, "s2"), (cfg, "acc")],
        [(d, "dst")],
        ("mscyy", d, acc, s1, s2),
    )


def eset(i, r):
    """both halves of ex i's exponent bytes from r"""
    return [
        Op(
            "MOV_alu_mv_mv_mv_e_mv_r_to_e%s" % h,
            f"mov e{h}{i}, {r}",
            [(r, "src")],
            [("e%d" % i, "dst")],
            ("eset", i, r),
        )
        for h in "lh"
    ]


def vbcst8(x, r):
    return Op(
        "VBCST_8", f"vbcst.8 {x}, {r}", [(r, "src")], [(x, "dst")], ("bcst8", x, r)
    )


def ld_bm(bm, p, imm):
    return Op(
        "VLDA_dmx_lda_bm_idx_imm",
        f"vlda {bm}, [{p}, #{imm}]",
        [(p, "ptr")],
        [(bm, "dst")],
        ("ldxi", bm, p, imm),
        "acc",
    )


def st_bm(bm, p, imm):
    return Op(
        "VST_dmx_sts_bm_idx_imm",
        f"vst {bm}, [{p}, #{imm}]",
        [(bm, "src"), (p, "ptr")],
        [],
        ("stxi", bm, p, imm),
        "acc",
    )


def ld_sp(x, imm):
    return Op(
        "VLDA_dmx_lda_x_spill",
        f"vlda {x}, [sp, #{imm}]",
        [("sp", "sp")],
        [(x, "dst")],
        ("ldxi", x, "sp", imm),
        "stk",
    )


def st_sp(x, imm):
    return Op(
        "VST_dmx_sts_x_spill",
        f"vst {x}, [sp, #{imm}]",
        [(x, "src"), ("sp", "sp")],
        [],
        ("stxi", x, "sp", imm),
        "stk",
    )


def vlda_xp(x, p, imm=64):
    return sm_gen.vlda_x(x, p, imm)


def bm4(dm):
    i = dm[2:]
    return ["bmll" + i, "bmlh" + i, "bmhl" + i, "bmhh" + i]


def const_ops():
    """The loop's constants: configurations, shuffle modes, the B operands' exponents."""
    ops = [
        movxm(CFG_BFP, 780),
        movxm(CFG_BF, 828),
        movxm(M_LO, 6, True),
        movxm(M_HI, 7, True),
        movxm(M_T, 35, True),
        movxm(M_C0, 12, True),
        movxm(M_C1, 13, True),
        movxm("r23", EXP1),
        movxm("r26", 1, True),
        movxm("r27", 0x3F80),
    ]
    for i in (2, 8, 9, 10, 11):
        ops += eset(i, "r23")
    return ops


def trip_ops():
    """Two groups. Pointers (the derive of q41_b8_block): p0 / p1 the hi / lo limb's tiles (the fifos take p0 and p1
    only), p4 / p5 stripe 0 / 1's nibbles, p6 / p7 the scales / mins, p3 / p2 acc's row tiles 0-1 / 2-3; r24 = r25
    = 0 before the first."""
    ops = []
    accs = ["dm0", "dm1", "dm3", "dm4"]  # row tiles 0..3; dm2 the token sums
    for g in range(PER):
        if g == 0:
            ops += [fill("a"), fill("b")]
        ops += [vbcst8("x2", "r26")]  # ex2: 64 ones
        # both stripes' column tiles, hi limb then lo limb into every sum
        for k in range(4):
            ops += [pop("ex0", "a"), pop("ex1", "b")]
            ops += [unpack("y2", "p4"), unpack("y3", "p5")]
            ops += [
                vshuffle("x8", "x4", "x5", M_LO),
                vshuffle("x8", "x8", "x8", M_T),
                vshuffle("x9", "x4", "x5", M_HI),
                vshuffle("x9", "x9", "x9", M_T),
                vshuffle("x10", "x6", "x7", M_LO),
                vshuffle("x10", "x10", "x10", M_T),
                vshuffle("x11", "x6", "x7", M_HI),
                vshuffle("x11", "x11", "x11", M_T),
            ]
            for acc, b in (
                ("dm0", "ex8"),
                ("dm1", "ex9"),
                ("dm2", "ex2"),
                ("dm3", "ex10"),
                ("dm4", "ex11"),
            ):
                if k == 0:
                    ops.append(vmul_bfp(acc, "ex0", b, CFG_BFP))
                else:
                    ops.append(vmac_bfp(acc, acc, "ex0", b, CFG_BFP))
                ops.append(vmac_bfp(acc, acc, "ex1", b, CFG_BFP))
        # the scales' row as [v0 v0 v1 v1] / [v2 v2 v3 v3] in 128-bit pieces (x2, x3); the mins' row waits in x1
        ops += [vlda_xp("x0", "p6"), vlda_xp("x1", "p7")]
        ops += [vshuffle("x2", "x0", "x0", M_C0), vshuffle("x3", "x0", "x0", M_C1)]
        ops += [vbcst16("x4", "r27"), vbcst16("x5", "r27")]  # y2: 64 bf16 ones
        ones = "y2"
        # the token sums' limbs, to the stack until the mins' products
        ops += [vconv_tox("x8", "cml2"), vconv_tox("x9", "cmh2")]
        ops += [vmsc_yy("dm2", "dm2", "y4", ones, CFG_BF)]
        ops += [vconv_tox("x10", "cml2"), vconv_tox("x11", "cmh2")]
        for i, x in enumerate(("x8", "x9", "x10", "x11")):
            ops.append(st_sp(x, SCR + 64 * i))
        # the scales' products: acc tile + hi sc + lo sc
        for j, dm in enumerate(accs):
            p, at = ("p3", 256 * j) if j < 2 else ("p2", 256 * (j - 2))
            src = "x2" if j < 2 else "x3"
            mode = M_C0 if j % 2 == 0 else M_C1
            ops += [vconv_tox("x8", "cml" + dm[2:]), vconv_tox("x9", "cmh" + dm[2:])]
            ops += [vmsc_yy(dm, dm, "y4", ones, CFG_BF)]
            ops += [vconv_tox("x10", "cml" + dm[2:]), vconv_tox("x11", "cmh" + dm[2:])]
            ops += [ld_bm(bm, p, at + 64 * q) for q, bm in enumerate(bm4(dm))]
            ops += [vshuffle("x6", src, src, mode), vshuffle("x7", src, src, mode)]
            ops += [
                vmac_yy(dm, dm, "y4", "y3", CFG_BF),
                vmac_yy(dm, dm, "y5", "y3", CFG_BF),
            ]
        # the mins' products: + shi mn + slo mn, the mins' pieces in x2, x3
        ops += [vshuffle("x2", "x1", "x1", M_C0), vshuffle("x3", "x1", "x1", M_C1)]
        ops += [
            ld_sp(x, SCR + 64 * i) for i, x in enumerate(("x8", "x9", "x10", "x11"))
        ]
        for j, dm in enumerate(accs):
            p, at = ("p3", 256 * j) if j < 2 else ("p2", 256 * (j - 2))
            src = "x2" if j < 2 else "x3"
            mode = M_C0 if j % 2 == 0 else M_C1
            ys = ("x6", "x7") if j % 2 == 0 else ("x0", "x1")
            ops += [vshuffle(ys[0], src, src, mode), vshuffle(ys[1], src, src, mode)]
            y = "y3" if j % 2 == 0 else "y0"
            ops += [
                vmac_yy(dm, dm, "y4", y, CFG_BF),
                vmac_yy(dm, dm, "y5", y, CFG_BF),
            ]
            ops += [st_bm(bm, p, at + 64 * q) for q, bm in enumerate(bm4(dm))]
    return ops


def _e2(x):
    x = np.asarray(x, np.float64)
    return np.where(x == 0, -(10**6), np.frexp(x)[1])


def hw_add(x, y):
    """the accumulators' fp32 add (vadd.f; vsub.f with -y): both rounded to the grid 24 bits below the larger"""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    E = np.maximum(_e2(x), _e2(y))
    g = np.ldexp(1.0, np.where(E < -2000, 0, E) - 24)
    return (np.rint(x / g) * g + np.rint(y / g) * g).astype(np.float32)


class Q41Sim(Sim):
    EARLY = ("push", "flush", "fill", "pop")

    def __init__(self, mem, regs):
        super().__init__(mem, regs)
        self.lf = {"lf0": b"", "lf1": b""}
        self.stream = {}

    def run2(self, bundles):
        """sm_gen's Sim.run2, with the fifo ops computed at issue in program order: their pointer is visible a
        cycle after issue, before their fifo state is read"""
        pend, waiting, saved = {}, {}, {}
        early = self.EARLY
        for T in range(len(bundles) + 24):
            for reg, val in pend.pop(T, []):
                self.put(reg, val)
            if T < len(bundles):
                for op in bundles[T]:
                    rc = (
                        [T]
                        if op.sem[0] in early
                        else ([T + op.it["ops"][n] - 1 for _, n in op.reads] or [T])
                    )
                    waiting.setdefault(max(rc), []).append((op, T))
            for lst in list(waiting.values()):
                for op, T0 in lst:
                    for reg, n in op.reads:
                        if (T if op.sem[0] in early else T0 + op.it["ops"][n] - 1) == T:
                            saved[(id(op), n)] = self.get(reg)
            for op, T0 in waiting.pop(T, []):
                vals = {n: saved.pop((id(op), n)) for _, n in op.reads}
                for reg, val, d in self.compute(op, vals):
                    pend.setdefault(T0 + d, []).append((reg, val))
        assert not pend and not waiting, (pend, waiting)

    def get(self, reg):
        if reg in ("lf0", "lf1"):
            return self.lf[reg]
        return super().get(reg)

    def put(self, reg, val):
        if reg in ("lf0", "lf1"):
            self.lf[reg] = val
            return
        super().put(reg, val)

    def compute(self, op, v):
        k = op.sem[0]
        d = lambda n: op.it["ops"][n]  # noqa: E731
        if "sp" in v and "ptr" not in v:
            v = dict(v, ptr=v["sp"])
        if k in ("fill", "pop"):
            p = int(v["ptr"])
            # the stream's bytes, in program order; a fill loads while the fifo has room for it, a pop when it
            # holds less than a tile (the bytes popped are the same whenever the loads happen)
            lf = op.sem[3]
            q = self.stream.get(lf, b"")
            if len(q) <= 64 if k == "fill" else len(q) < 72:
                q += bytes(self.mem[p : p + 64])
                p += 64
            out = [(op.sem[2], p, d("ptr_out"))]
            if k == "pop":
                blk = np.frombuffer(q[:72], np.uint8).reshape(8, 9)
                q = q[72:]
                ex = np.concatenate([blk[:, 1:].reshape(-1), blk[:, 0]])
                out.append((op.sem[1], ex, d("dst")))
            assert len(q) <= 128 + 72, len(q)
            self.stream[lf] = q
            out.append((op.sem[3], q, d("fifo_reg_out")))
            return out
        if k == "unpack":
            p = int(v["ptr"])
            b = self.mem[p : p + 64]
            u = np.stack([b & 15, b >> 4], axis=1).reshape(-1).astype(np.uint8)
            return [(op.sem[1], u, d("dst")), (op.sem[2], p + 64, d("ptr_out"))]
        if k == "mscyy":
            f32 = np.frombuffer(np.ascontiguousarray(v["acc1"]).tobytes(), np.float32)
            r = f32 - bytes_bf16(v["s1"]) * bytes_bf16(v["s2"])
            return [(op.sem[1], np.asarray(r, np.float32).view(np.uint8), d("dst"))]
        if k == "eset":
            return [
                (
                    "e%d" % op.sem[1],
                    np.full(8, int(v["src"]) & 0xFF, np.uint8),
                    d("dst"),
                )
            ]
        if k == "bcst8":
            return [(op.sem[1], np.full(64, int(v["src"]) & 0xFF, np.uint8), d("dst"))]
        return super().compute(op, v)


def model(blocks, xt, acc):
    """numpy, the kernel's arithmetic: blocks [n][2560] u8, xt [n][2304] u8, acc [256] f32 -> acc"""

    def tile(raw):  # 72 B -> 8x8 f64
        b = raw.reshape(8, 9)
        return bfp16_decode(b[:, 0], b[:, 1:].reshape(-1).view(np.int8)).reshape(8, 8)

    def bf(a):
        return bytes_bf16(bf16_bytes(np.asarray(a, np.float32)))

    acc = acc.copy().reshape(4, 8, 8)
    for w, x in zip(blocks, xt):
        sc = bytes_bf16(w[:256]).reshape(4, 32)
        mn = bytes_bf16(w[256:512]).reshape(4, 32)
        nib = w[512:]
        for g in range(GROUPS):
            sums = [None] * 5
            for k in range(4):
                A = tile(x[(4 * g + k) * 72 :][:72])
                L = tile(x[X_LIMB + (4 * g + k) * 72 :][:72])
                Bs = []
                for st in range(2):
                    q = nib[st * STRIPE + g * 256 + k * 64 :][:64]
                    u = (
                        np.stack([q & 15, q >> 4], axis=1)
                        .reshape(8, 16)
                        .astype(np.float64)
                    )
                    Bs += [u[:, :8].T, u[:, 8:].T]  # [row][col]
                Bs = [Bs[0], Bs[1], np.ones((8, 8)), Bs[2], Bs[3]]
                for i, B in enumerate(Bs):
                    for a in (A, L):
                        r = (a @ B.T).reshape(-1)
                        s = r if sums[i] is None else sums[i].astype(np.float64) + r
                        sums[i] = s.astype(np.float32)
            ps = sums[2]
            psh = bf(ps)
            psl = bf(ps - psh)
            for j, s in enumerate((sums[0], sums[1], sums[3], sums[4])):
                ph = bf(s)
                pl = bf(s - ph)
                scj = np.tile(sc[g, 8 * j : 8 * j + 8], 8).astype(np.float32)
                mnj = np.tile(mn[g, 8 * j : 8 * j + 8], 8).astype(np.float32)
                a = acc[j].reshape(-1)
                for p_, c in ((ph, scj), (pl, scj), (psh, mnj), (psl, mnj)):
                    a = (a + p_ * c).astype(np.float32)
                acc[j] = a.reshape(8, 8)
    return acc.reshape(-1)


def sim(bundles, seed=0):
    rng = np.random.default_rng(seed)
    w = rng.integers(0, 256, 2560, dtype=np.uint8)
    sc = (rng.standard_normal(256) * 0.01).astype(np.float32)
    mn = (rng.standard_normal(256) * 0.01).astype(np.float32)
    w[:256] = bf16_bytes(sc[:128])
    w[256:512] = bf16_bytes(mn[:128])
    xt = np.zeros(2 * X_LIMB, np.uint8)
    for t in range(32):
        e = rng.integers(115, 125, 8, dtype=np.uint8)
        m = rng.integers(-128, 128, 64).astype(np.int8)
        blk = np.concatenate([e[:, None], m.view(np.uint8).reshape(8, 8)], axis=1)
        xt[72 * t : 72 * t + 72] = blk.reshape(-1)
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
        p7=W + MIN_AT,
        p3=A,
        p2=A + 512,
        sp=SP,
        r24=0,
        r25=0,
    )
    s = Q41Sim(mem, regs)
    s.lf = {"lf0": b"", "lf1": b""}
    s.run2(bundles)
    got = mem[A : A + 1024].view(np.float32)
    want = model([w], [xt], acc0)
    bad = np.flatnonzero(got.view(np.uint32) != want.view(np.uint32))
    return bad, got, want


def kernel():
    """(prologue, loop body) bundles; the body runs GROUPS / PER times"""
    setup = [
        movxm_lbl("ls", ".L%s_ls_0" % KEY),
        movxm_lbl("le", ".L%s_le_0" % KEY),
        movxm("lc", GROUPS // PER),
    ]
    return schedule(setup + const_ops()), schedule(trip_ops())


def trim_loop(body):
    """A scheduled loop body without the trailing cycles that only wait for its last results: the shortest body
    whose results still land before the next trip reads or rewrites them, with no pipeline stage of a late op
    meeting the next trip's. Returns (body, cycles the last trip's results land after the body).
    """
    ops = [op for b in body for op in b]
    lat = lambda op, n: op.it["ops"][n]  # noqa: E731

    def accesses(atom):
        rd = [
            op.T + lat(op, n) - 1
            for op in ops
            for r, n in op.reads
            if atom in sm_gen.atoms(r)
        ]
        wr = [
            op.T + lat(op, n)
            for op in ops
            for r, n in op.writes
            if atom in sm_gen.atoms(r)
        ]
        return rd, wr

    stores = [op.T + op.it["mem"] + 1 for op in ops if op.it["mem"] and not op.writes]
    first = max([op.T + 1 for op in ops] + stores)
    for L in range(first, len(body) + 1):
        ok, late = True, L
        for op in ops:
            for reg, n in op.writes:
                land = op.T + lat(op, n)
                late = max(late, land)
                if land <= L:
                    continue
                for a in sm_gen.atoms(reg):
                    rd, wr = accesses(a)
                    ok &= all(t + L >= land for t in rd) and all(
                        t + L > land for t in wr
                    )
            for reg, n in op.reads:
                t = op.T + lat(op, n) - 1
                if t >= L:
                    for a in sm_gen.atoms(reg):
                        ok &= all(w + L > t for w in accesses(a)[1])
            for u, o in op.it["stages"]:
                late = max(late, op.T + o + 1)
                if op.T + o >= L:
                    ok &= not any(
                        u == u2 and q.T + o2 + L == op.T + o
                        for q in ops
                        for u2, o2 in q.it["stages"]
                    )
            if not ok:
                break
        if ok:
            return body[:L], late - L
    return body, 0


def zero_ops():
    """q41_b8_zero(p0 = acc)"""
    return [movxm("r0", 0, True), vbcst16("x0", "r0")] + [
        sm_gen.vst_x("x0", "p0") for _ in range(16)
    ]


def ld_w(w, p, imm):
    return Op(
        "VLDA_dmw_lda_w_pstm_nrm_imm",
        f"vlda {w}, [{p}], #{imm}",
        [(p, "ptr")],
        [(w, "dst"), (p, "ptr_out")],
        ("ldw", w, p, imm),
    )


def st_w(w, p, imm):
    return Op(
        "VST_dmw_sts_w_pstm_nrm_imm",
        f"vst {w}, [{p}], #{imm}",
        [(w, "src"), (p, "ptr")],
        [(p, "ptr_out")],
        ("stw32", w, p, imm),
    )


def flush_ops():
    """q41_b8_flush(p0 = acc, p1 = y): y[t][8 j .. 8 j + 8] = acc[j][t], through p1..p4 at y + 32 j"""
    ops = []
    for j in range(NT):
        for t in range(8):
            w = ("wl%d" if t % 2 == 0 else "wh%d") % (t // 2)
            ops += [ld_w(w, "p0", 32), st_w(w, "p%d" % (1 + j), 128)]
    return ops


ARGS = {
    "q41_b8_zero": (1, [], 0),
    "q41_b8_flush": (
        2,
        [
            "mov p2, p1",
            "movxm m0, #32",
            "padda [p2], m0",
            "mov p3, p2",
            "padda [p3], m0",
            "mov p4, p3",
            "padda [p4], m0",
        ],
        0,
    ),
    # q41_b8_block(x, w, acc)
    "q41_b8_block": (
        3,
        [
            "mov p6, p1",
            "mov p7, p1",
            "padda [p7], #%d" % MIN_AT,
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
        320,
    ),
}


class Loop:
    """A zero-overhead loop's body in a function's bundle list, between .L<key>_ls_<tag> and .L<key>_le_<tag>; the
    code before it sets ls, le and lc."""

    def __init__(self, body, tag, compact=False):
        self.body, self.tag, self.compact = body, tag, compact


LOOP_SETUP_BYTES = 112  # from the last write of ls / le / lc to a loop's end label (else the loop runs once)


def is_full_bundle_text(it):
    """a str item that is a 16-byte bundle: an op or a nop in each of the 6 slots"""
    return len([p for p in it.split(";") if p.strip()]) == 6


def setup_chains(items):
    """For each loop: (its item index, the bundles between the last ls / le / lc write before it and its end label,
    nearest the end first, the item index of that write or None, the 16-byte str bundles among them). A bundle is
    an item index or (loop item, body index)."""
    out = []

    def sets_loop(b):
        return any(r in ("ls", "le", "lc") for op in b for r, _ in op.writes)

    for n, it in enumerate(items):
        if not isinstance(it, Loop):
            continue
        chain = [(n, i) for i in range(len(it.body) - 2, -1, -1)]
        m, texts = n - 1, 0
        while m >= 0 and not (isinstance(items[m], list) and sets_loop(items[m])):
            if isinstance(items[m], list):
                chain.append(m)
            elif isinstance(items[m], str) and is_full_bundle_text(items[m]):
                texts += 1
            m -= 1
        out.append((n, chain, m if m >= 0 else None, texts))
    return out


PROBES = {}  # function -> setup_chains of its last probe emission


def probe_label(name, bid, end=False):
    """the label at a bundle's start (end: just past it)"""
    b = "%d_%d" % bid if isinstance(bid, tuple) else str(bid)
    return "SZ%s_%s_%s" % ("E" if end else "", name, b)


def layout_grow(sym, probes):
    """{function: bundles to widen} so that every loop's setup distance holds in the assembled probe object sym
    (label -> address), with ("pad", loop, k) for k more nop bundles ahead of a loop that widening cannot cover;
    {} when it holds already"""
    grow = {}
    for name, chains in probes.items():
        for n, chain, setup, _ in chains:
            if setup is None:
                continue
            le = sym[probe_label(name, "le%d" % n)]
            deficit = LOOP_SETUP_BYTES - (le - sym[probe_label(name, setup, True)])
            for bid in chain:
                if deficit <= 0:
                    break
                size = sym[probe_label(name, bid, True)] - sym[probe_label(name, bid)]
                if size < 16:
                    grow.setdefault(name, set()).add(bid)
                    deficit -= 16 - size
            if deficit > 0:
                grow.setdefault(name, set()).add(("pad", n, -(-deficit // 16)))
    return grow


def assemble(directory, name, emit):
    """directory/<name>.o from emit(grow, probe) -> assembler text (grow: {function: bundles to widen}), laid out
    so that each loop's setup distance holds: probe, widen, re-probe until it does."""
    import subprocess

    peano = os.path.join(os.environ["PEANO_INSTALL_DIR"], "bin")
    src = os.path.join(directory, name + ".s")
    obj = os.path.join(directory, name + ".o")

    def run(text):
        with open(src, "w") as fh:
            fh.write(text)
        subprocess.check_call(
            [peano + "/clang", "--target=aie2p-none-unknown-elf", "-c", src, "-o", obj]
        )

    grow = {}
    for _ in range(8):
        PROBES.clear()
        run(emit(grow, True))
        sym = {}
        for line in subprocess.run(
            [peano + "/llvm-nm", obj], capture_output=True, text=True, check=True
        ).stdout.splitlines():
            f = line.split()
            if len(f) == 3:
                sym[f[2]] = int(f[0], 16)
        more = layout_grow(sym, PROBES)
        if not more:
            break
        for f, bids in more.items():
            grow.setdefault(f, set()).update(bids)
    else:
        raise RuntimeError("loop setup distance not met in %s" % name)
    run(emit(grow, False))
    return obj


def function(
    name,
    pro,
    body=None,
    trips=0,
    epi=(),
    args=None,
    key=KEY,
    rnd=True,
    grow=None,
    probe=False,
    tail=None,
):
    """One generated function for Peano's AIE2P calling convention (pointer arguments in p0..; r8..r15, p6, p7 and
    lr callee-saved; ret lr has 5 delay slots), crRnd = 12 unless rnd is False (no rounding op); body, if any, a
    zero-overhead loop of trips trips, then epi. A str in pro is emitted as it is, a Loop as a zero-overhead loop.
    grow: the bundles to emit at full width (assemble's layout; None: each loop's last LOOP_SETUP_BYTES / 16);
    probe: labels around every bundle, for assemble to measure; tail: a function to jump to instead of returning
    (its arguments in place, the stores landed).
    """
    import re as _re

    nargs, derive, frame = (args or ARGS)[name]
    items = list(pro) + ([Loop(body, 0)] if body else []) + list(epi)
    text = [b for b in items if isinstance(b, str)]
    used = set()
    for b in items:
        for bb in b.body if isinstance(b, Loop) else [] if isinstance(b, str) else [b]:
            for op in bb:
                for reg, _ in op.reads + op.writes:
                    used.update(sm_gen.atoms(reg))
    used |= set(
        _re.findall(r"(?<![\w.])(r\d+|p\d)(?!\w)", " ".join(list(derive) + text))
    )
    csr = [r for r in ["r%d" % i for i in range(8, 16)] + ["p6", "p7"] if r in used]
    csr += ["lr"] * any(_re.match(r"(.*;)?\s*jl\s", t) for t in text)
    frame = max(frame, (4 * len(csr) + 63) // 64 * 64)
    if (frame or csr) and any(_re.match(r"(.*;)?\s*ret\s", t) for t in text):
        raise ValueError(
            name + ": a ret in the body skips the restore of the saved registers"
        )
    out = [
        "\t.section .text." + name + ',"ax",@progbits',
        "\t.p2align 4",
        "\t.globl " + name,
        "\t.type " + name + ",@function",
        name + ":",
    ]
    if frame:
        out += ["paddxm [sp], #%d" % frame]
        out += ["st %s, [sp, #-%d]" % (r, frame - 4 * i) for i, r in enumerate(csr)]
    out += derive + ["mov crrnd, #12"] * rnd
    exit_ = "j #" + tail if tail else "ret lr"
    # a leaf with nothing to restore returns from inside its last bundles: they are ret's delay slots
    early_ret = not frame and not csr and items and isinstance(items[-1], list)
    if early_ret:
        # ret goes where its 5 delay slots cover the last issue and every register write has landed when it
        # takes effect (stores may still be in flight); it takes the alu slot of the first such bundle. A tail
        # jump's callee may read what the stores wrote: it waits for the schedule's end, stores landed.
        while items and items[-1] == [] and not tail:
            items = items[:-1]
        # and not before the last label: the ret belongs to the final straight-line run
        last = max(
            [n + 1 for n, b in enumerate(items) if not isinstance(b, list)] + [0]
        )
        ret_at = max(last, len(items) - 6 if tail else 0)
        for n, b in enumerate(items):
            for op in b if isinstance(b, list) else []:
                lands = [
                    op.it["ops"][w]
                    for r, w in op.writes
                    if tail or not r.startswith("p")
                ]
                ret_at = max(ret_at, n - 5, n + max(lands, default=1) - 6)
        # ret takes the alu slot, a jump the long one (alu and move)
        busy = {"alu", "mv", "lng"} if tail else {"alu"}
        while ret_at < len(items) and not (
            isinstance(items[ret_at], list)
            and all(not set(o.slots()) & busy for o in items[ret_at])
        ):
            ret_at += 1
        items = list(items) + [[]] * max(0, ret_at + 6 - len(items))
    chains = setup_chains(items)
    if probe:
        PROBES[name] = chains
    if grow is None:
        # no layout pass: the bundles nearest each loop's end widened, nops where there are too few
        need = LOOP_SETUP_BYTES // 16
        grow = {
            bid
            for _, chain, _, texts in chains
            for bid in chain[: max(0, need - texts)]
        }
        pad = {n: max(0, need - texts - len(chain)) for n, chain, _, texts in chains}
    else:
        pad = {}
        for g in grow:
            if isinstance(g, tuple) and g[0] == "pad":
                pad[g[1]] = pad.get(g[1], 0) + g[2]

    def mark(bid, text):
        lbl = (lambda e: [probe_label(name, bid, e) + ":"]) if probe else (lambda e: [])
        return lbl(False) + [text] + lbl(True)

    for n, b in enumerate(items):
        out += [full_text([])] * pad.get(n, 0)
        if early_ret and n == ret_at:
            out += mark(n, "; ".join([bundle_text(b)] * bool(b) + [exit_]))
            continue
        if isinstance(b, Loop):
            # the loop starts on a 16-byte boundary and ends with a 16-byte bundle that ends on one; a compact
            # body keeps its bundles' own sizes and aligns its last bundle (padding run once a trip)
            out += [".p2align 4", ".L%s_ls_%s:" % (key, b.tag)]
            for i, bb in enumerate(b.body):
                if i == len(b.body) - 1:
                    out += [".p2align 4"] * b.compact + [".L%s_le_%s:" % (key, b.tag)]
                    out += mark("le%d" % n, full_text(bb))
                else:
                    out += mark(
                        (n, i),
                        (
                            bundle_text(bb)
                            if b.compact and (n, i) not in grow
                            else full_text(bb)
                        ),
                    )
        elif isinstance(b, str):
            out.append(b)
        else:
            out += mark(n, full_text(b) if n in grow else bundle_text(b))
    if early_ret:
        return "\n".join(out + [".p2align 4"]) + "\n"
    out += ["nop"] * 4
    out += ["lda %s, [sp, #-%d]" % (r, frame - 4 * i) for i, r in enumerate(csr)]
    if csr:
        out += ["nop"] * 6
    out += [
        exit_,
        "nop",
        "nop",
        "nop",
        "paddxm [sp], #-%d" % frame if frame else "nop",
        "nop",
        ".p2align 4",
    ]
    return "\n".join(out) + "\n"


FUNCS = ("q41_b8_zero", "q41_b8_flush", "q41_b8_block")


def emit(grow, probe, names=FUNCS):
    """the functions' text for assemble (other objects take some of them too)"""
    g = lambda f: dict(grow=grow.get(f, set()), probe=probe)  # noqa: E731
    text = {
        "q41_b8_zero": lambda: function(
            "q41_b8_zero", schedule(zero_ops()), **g("q41_b8_zero")
        ),
        "q41_b8_flush": lambda: function(
            "q41_b8_flush", schedule(flush_ops()), **g("q41_b8_flush")
        ),
        "q41_b8_block": lambda: function(
            "q41_b8_block", *kernel(), GROUPS // PER, **g("q41_b8_block")
        ),
    }
    return "".join(text[f]() for f in names)


def kernel_object(directory, name="q41_b8"):
    """Writes directory/<name>.o (needs Peano) and returns its path."""
    return assemble(directory, name, emit)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--object", default=None, help="write DIR/q41_b8.o")
    a = ap.parse_args()
    pro, body = kernel()
    print(f"q41_b8_block: {len(pro)} + {len(body)} x {GROUPS // PER} cycles")
    if a.sim:
        bad, got, want = sim(pro + body * (GROUPS // PER))
        print(
            "sim", "OK" if not len(bad) else f"{len(bad)} lanes differ, first {bad[:8]}"
        )
        if len(bad):
            sys.exit(1)
    if a.object:
        print(kernel_object(a.object))


if __name__ == "__main__":
    main()

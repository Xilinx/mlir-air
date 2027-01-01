# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""layers24_gen.py: the cores of the 24-wave verify program (layers24.py) as generated AIE2P assembler functions.

layers24_plan.o, the planner and the controller:
  pl24_tiles(pc, ch)              a joined piece (f32 [16 dim tiles][8 rows][8]) as an x chunk: hi tiles, then lo
  pl24_hqkv(ch)                   the QKV unit's header chunk
  pl24_msg(plan, msg)             the plan's first 1 KB as the residual cores' message
  pl24_hcopy(plan, ch)            a copy of the plan as a header chunk
  pl24_plan(pc, plan, cnt, lay)   the plan (pl_plan's selection and softmax) in moe16's layout; cnt[0] = T
  ct24_init / ct24_clear / ct24_msg / ct24_end   the controller's turn starts

The plan, moe16's layout (int32 words): [0] turns T, [1 + c] turns of column c, [5] experts in the union, [6] MAGIC,
[7] 0, [8 + s] expert of slot s (+ 32 lay, -1 empty), [64 + 8 s + r] f32 scores.

usage: python3 layers24_gen.py [--sim] [--object DIR]
"""

import argparse
import itertools
import os
import sys

import numpy as np

from air.generators.fa import sm_gen
from air.generators.fa.sm_gen import schedule, movxm

import attn_gen as A
import mx_gen as X
import plan_gen as P
import q41_gen as Q

KEY = "l4"

itin_entry = (
    "II_VST_dmw_sts_w_pstm_nrm",
    "st",
    {"ptr_out": 1, "src": 1, "ptr": 1, "mod": 1},
    {},
    [("QEY_RS_L0_PORT", 0), ("DMW_WRS", 1), ("DM_ADS", 1)],
    5,
)
A.itin.TABLE.setdefault("VST_dmw_sts_w_pstm_nrm", itin_entry)


def st_w_m(w, p, m):
    return sm_gen.Op(
        "VST_dmw_sts_w_pstm_nrm",
        f"vst {w}, [{p}], {m}",
        [(w, "src"), (p, "ptr"), (m, "mod")],
        [(p, "ptr_out")],
        ("stw32m", w, p),
    )


A.itin.TABLE.setdefault(
    "VEXTBCST_16_vec_extract_broadcast_imm",
    (
        "II_VEXTBCST_16_vec_extract_broadcast_imm",
        "mv",
        {"dst": 2, "s1": 1, "idx": 1},
        {"dst": "MV_Bypass", "s1": "MV_Bypass", "idx": "NoBypass"},
        [],
        None,
    ),
)


def vextbcst16(d, s1, i):
    """d = 32 copies of s1's 16-bit lane i"""
    return sm_gen.Op(
        "VEXTBCST_16_vec_extract_broadcast_imm",
        f"vextbcst.16 {d}, {s1}, #{i}",
        [(s1, "s1")],
        [(d, "dst")],
        ("eb16", d, i),
    )


class L24Sim(A.AttnSim):
    calls = {}  # function -> its model on the simulator's state

    def call(self, f):
        """f's model, then the registers a callee may change scrambled"""
        self.calls[f](self)
        rng = np.random.default_rng(len(f))
        keep = {"r%d" % i for i in range(8, 16)} | {"p6", "p7", "sp", "lr"}
        for a, v in list(self.R.items()):
            if a in keep or a.startswith(("cr", "l")):
                continue
            if not isinstance(v, (int, np.integer)):
                self.R[a] = rng.integers(0, 256, np.size(v), dtype=np.uint8)
            else:
                self.R[a] = int(rng.integers(0, 1 << 31))

    def compute(self, op, v):
        if op.sem[0] == "eb16":
            lane = np.asarray(v["s1"][:64], np.uint8).view(np.uint16)[op.sem[2]]
            return [
                (
                    op.sem[1],
                    np.full(32, lane, np.uint16).view(np.uint8),
                    op.it["ops"]["dst"],
                )
            ]
        if op.sem[0] == "stw32m":
            p = int(v["ptr"])
            self.mem[p : p + 32] = np.asarray(v["src"][:32], np.uint8)
            return [(op.sem[2], p + int(v["mod"]), op.it["ops"]["ptr_out"])]
        return super().compute(op, v)


MAGIC, QKV_KIND, TOKEN = 0x504C414E, 0x51, 0x70CE0000
PL_IDS, PL_SC = 8, 64
CH = 2304
k = A.k


def br(cond, lbl):
    to = "#.L%s_%s" % (KEY, lbl)
    return ["j " + to if cond == "j" else "%s, %s" % (cond, to)] + ["nop"] * 5


def lab(lbl):
    return [".p2align 4", ".L%s_%s:" % (KEY, lbl)]


def ni_ops():
    """-I as the bfp16 tile ex4"""
    return [
        movxm("r16", 0x08040201),
        movxm("r17", 0x80402010),
        k("r18", 0),
        k("r19", 255),
        Q.vbcst8("x8", "r18"),
        Q.vbcst8("x9", "r19"),
        X.vsel8("x4", "x8", "x9", "r17:r16"),
        movxm("r18", 0x85858585),
        X.eset_half(4, "l", "r18"),
        X.eset_half(4, "h", "r18"),
    ]


def tiles_items():
    """pl24_tiles(pc, ch): the 16 tiles' hi limbs, then their lo limbs (a stream each pass)"""
    passes = []
    for lo in (0, 1):
        ops = ni_ops() if lo == 0 else []
        ops += [
            movxm(A.CFG_B, 780),
            P.mov_p("p3", "p0"),
            P.mov_p("p2", "p1"),
            k("r26", 0),
        ]
        if lo:
            ops += [k("m0", 16 * 72), P.padd_m("p2", "m0")]
        D_ = A.Ring(["dm0", "dm1", "dm2", "dm3"])
        X_ = A.Ring(["x0", "x1", "x2", "x3", "x5", "x6", "x7"])
        for kt in range(16):
            dm, ex = D_.get(), "ex" + X_.get()[1:]
            ops += [sm_gen.vlda_bm(bm, "p3") for bm in Q.bm4(dm)]
            ops += [sm_gen.vconv_bfp(ex, dm)]
            if lo:
                dl = D_.get()
                ops += [
                    sm_gen.vmac_bfp(dl, dm, ex, "ex4", A.CFG_B),
                    P.push_conv(dl),
                    P.flush_conv(),
                ]
                D_.put(dl)
            else:
                ops += [sm_gen.push(ex), sm_gen.flush()]
            D_.put(dm)
            X_.put("x" + ex[2:])
        passes.append(schedule(ops))
    return passes[0] + passes[1]


def hqkv_items():
    """pl24_hqkv(ch): zero, then [1] the QKV kind, [6] MAGIC"""
    zero = [k("r1", 0), P.vbcst32("x0", "r1"), P.mov_p("p1", "p0")] + [
        sm_gen.vst_x("x0", "p1") for _ in range(CH // 64)
    ]
    words = [
        k("r2", QKV_KIND),
        movxm("r3", MAGIC),
        P.st_i("r2", "p0", 4),
        P.st_i("r3", "p0", 24),
    ]
    return schedule(zero) + schedule(words)


def copy_items(n):
    """(src, dst): n bytes, 64 at a time"""
    ops = []
    for i in range(n // 64):
        x = "x%d" % (i % 8)
        ops += [sm_gen.vlda_x(x, "p0"), sm_gen.vst_x(x, "p1")]
    return schedule(ops)


L24_SAVE = (
    -1728
)  # plan, cnt across pl_plan (below its arrays, above its saved registers)


def plan24_items():
    """pl24_plan(pc, plan, cnt, lay): the logits as pl_plan reads them into the plan's first 1 KB, pl_plan into
    plan + 1 KB, then moe16's layout over the front"""
    # lg[(e >> 3) 64 + r 8 + (e & 7)] = pc[(r & 3) 64 + (r >> 2) 32 + e]: per group g of 8 experts, the rows in
    # source order (0, 4, 1, 5, 2, 6, 3, 7), 128 B apart
    ops = [
        *P.ptr_ops("p7", L24_SAVE, "m7"),
        P.mov_p("r20", "p1"),
        P.mov_p("r21", "p2"),
        P.st_i("r20", "p7", 0),
        P.st_i("r21", "p7", 4),
        k("m1", 128),
    ]
    for g in range(4):
        ops += [k("m0", 32 * g), P.mov_p("p3", "p0"), P.padd_m("p3", "m0")]
        ops += [k("m2", 256 * g + 128), P.mov_p("p4", "p1"), P.padd_m("p4", "m2")]
        for r in (0, 4, 1, 5, 2, 6, 3, 7):
            w = "wl%d" % r
            ops += [P.ld_w_m(w, "p3", "m1"), P.st_w_i(w, "p4", 32 * r - 128)]
    entry = [
        k("r1", 5),
        P.a2("lshl", "r0", "r0", "r1"),
        k("r1", 8),
        k("m0", 1024),
        P.mov_p("p0", "p1"),
        P.padd_m("p1", "m0"),
    ]
    head = schedule(ops)
    plan = P.plan_items(entry)
    # moe16's layout from pl_plan's at plan + 1 KB: [0] T, [1] u, [8 + s] ids, [40 + i] scores
    tail = [
        *P.ptr_ops("p7", L24_SAVE, "m7"),
        A.lda_i("r20", "p7", 0),
        A.lda_i("r21", "p7", 4),
    ]
    tail += [
        P.mov_p("p0", "r20"),
        P.mov_p("p1", "r20"),
        k("m0", 1024),
        P.padd_m("p1", "m0"),
    ]
    tu = [A.lda_i("r2", "p1", 0), A.lda_i("r3", "p1", 4)]  # T, u
    tail += (
        tu
        + [k("r4", 0), P.vbcst32("x0", "r4")]
        + [sm_gen.vst_xi("x0", "p0", 64 * i) for i in range(4)]
    )
    words = [P.st_i("r2", "p0", 0)]
    for c in range(4):
        # u > c ? (u - c + 3) / 4 : 0
        words += [
            P.addi("r5", "r3", 3 - c),
            k("r6", -2),
            P.a2("lshl", "r5", "r5", "r6"),
            k("r6", c),
            P.a2("lt", "r27", "r6", "r3"),
            P.sel("r5", "r5", "r4"),
            P.st_i("r5", "p0", 4 + 4 * c),
        ]
    words += [P.st_i("r3", "p0", 20), movxm("r7", MAGIC), P.st_i("r7", "p0", 24)]
    words += [P.mov_p("p3", "r21"), P.st_i("r2", "p3", 0)]  # cnt[0] = T
    # the slots' experts (4 chunks of 32 B from plan + 1 KB + 32) then the scores (32 from + 160) to plan + 32 /
    # + 256, in address order: the stores from 1 KB on land on source bytes, after the loads that read them
    copy = [
        k("m1", 32),
        k("m2", 96),
        P.mov_p("p2", "p1"),
        P.padd_m("p2", "m1"),
        P.mov_p("p4", "p0"),
        P.padd_m("p4", "m1"),
    ]
    loads, stores = [], []
    for n in range(36):
        w = ("wl%d" if n % 2 == 0 else "wh%d") % (n % 6)
        ld, st = P.ld_w_m(w, "p2", "m1"), st_w_m(w, "p4", "m1")
        loads.append(ld)
        stores.append(st)
        copy += [ld, st] + ([P.padd_m("p4", "m2")] if n == 3 else [])
    # destination score chunk c sits at plan + 256 + 32 c: from c = 24 on that is source (T and u, the ids, scores)
    for c in range(24, 32):
        src = 256 + 32 * c - 1024  # its offset in pl_plan's output
        first = tu if src < 32 else [loads[(src - 32) // 32]]
        A.mem_after(first, [stores[4 + c]], "war%d" % c)
    return [*head, *plan, *schedule(tail), *schedule(words + copy)]


# cs words 16-23 at PA = cs + 64, 24-31 at PB = cs + 96 (scalar offsets reach 28 bytes)
PA, PB = 64, 96


def cs_ptrs(cs="p1"):
    return [
        k("m6", PA),
        P.mov_p("p6", cs),
        P.padd_m("p6", "m6"),
        k("m7", PB),
        P.mov_p("p7", cs),
        P.padd_m("p7", "m7"),
    ]


def ct_init_items():
    """ct24_init(cs, lay): zero, [30] = lay"""
    ops = [k("r1", 0), P.vbcst32("x0", "r1"), P.mov_p("p1", "p0")] + [
        sm_gen.vst_x("x0", "p1") for _ in range(4)
    ]
    return schedule(ops) + schedule(cs_ptrs("p0") + [P.st_i("r0", "p7", 4 * 30 - PB)])


def ct_clear_items():
    """ct24_clear(cs): words 0..15 zero"""
    return schedule([k("r1", 0), P.vbcst32("x0", "r1"), sm_gen.vst_xi("x0", "p0", 0)])


def ct_msg_items():
    """ct24_msg(tb, cs): the wave's first MoE head (the plan) starts every column's turns 0 and 1; a column's token
    for unit u starts its turn u + 2; heads after the first and the QKV unit's messages start nothing
    """
    clear = [
        k("r1", 0),
        P.vbcst32("x0", "r1"),
        sm_gen.vst_xi("x0", "p1", 0),
    ] + cs_ptrs()
    head = [
        A.lda_i("r2", "p0", 24),
        movxm("r3", MAGIC),
        P.a2("eq", "r4", "r2", "r3"),  # a head
        A.lda_i("r5", "p0", 4),
        k("r6", QKV_KIND),
        P.a2("eq", "r7", "r5", "r6"),
        A.lda_i("r8", "p7", 4 * 29 - PB),  # the plan is read
        A.lda_i("r9", "p6", 4 * 16 - PA),  # messages left
    ]
    items = [
        *schedule(clear + head),
        *br("jz r4", "token"),
        *br("jnz r7", "end"),
        *br("jz r8", "first"),
    ]
    items += [
        *schedule([P.addi("r9", "r9", -1), P.st_i("r9", "p6", 4 * 16 - PA)]),
        *br("j", "end"),
    ]
    first = [
        k("r1", 1),
        P.st_i("r1", "p7", 4 * 29 - PB),
        A.lda_i("r2", "p0", 0),
        P.st_i("r2", "p7", 4 * 28 - PB),  # T
        k("r3", 3),
        P.a2("lshl", "r3", "r2", "r3"),  # 8 T
        P.addi("r4", "r3", -1),
        P.st_i("r4", "p6", 4 * 16 - PA),
        P.st_i("r3", "p6", 4 * 17 - PA),
        k("r6", 0),
    ]
    for c in range(4):
        first += [
            A.lda_i("r5", "p0", 4 + 4 * c),
            P.st_i("r5", "p6", 4 * (20 + c) - PA),
            P.st_i("r6", "p7", 4 * (24 + c) - PB),
        ]
    # the slots' experts: tb words 8 .. 39 to cs 32 .. 63, 32 B at a time
    first += [
        k("m0", 32),
        P.mov_p("p2", "p0"),
        P.padd_m("p2", "m0"),
        k("m1", 128),
        P.mov_p("p3", "p1"),
    ]
    first += [P.padd_m("p3", "m1")]
    for i in range(4):
        first += [P.ld_w_m("wl%d" % i, "p2", "m0"), st_w_m("wl%d" % i, "p3", "m0")]
    items += [*lab("first"), *schedule(first)]
    for c in range(4):
        for _ in range(2):
            items += start_items(c)
    items += [*br("j", "end"), *lab("token")]
    token = cs_ptrs() + [
        A.lda_i("r9", "p6", 4 * 16 - PA),
        P.addi("r9", "r9", -1),
        P.st_i("r9", "p6", 4 * 16 - PA),
        A.lda_i("r2", "p0", 0),
        movxm("r3", -65536),
        P.a2("and", "r4", "r2", "r3"),
        movxm("r5", TOKEN),
        P.a2("ne", "r4", "r4", "r5"),
        A.lda_i("r6", "p7", 4 * 29 - PB),
        k("r7", 0),
        P.a2("eq", "r6", "r6", "r7"),
        P.a2("or", "r4", "r4", "r6"),  # not a token, or no plan yet
        k("r7", 3),
        P.a2("and", "r10", "r2", "r7"),  # its column
    ]
    items += [*schedule(token), *br("jnz r4", "end")]
    items += start_items(None)
    items += [*lab("end")]
    return items


_START = [0]


def start_items(c):
    """start(cs, c), c = None for the column in r10: t = cs[24 + c]; if t < cs[20 + c]: site = t & 1,
    cs[2 c + site] = 1, cs[8 + 2 c + site] = cs[32 + 4 t + c], cs[24 + c] = t + 1"""
    _START[0] += 1
    skip = "start%d" % _START[0]
    ops = (
        [k("r12", 4 * c), k("r10", c)]
        if c is not None
        else [k("r11", 2), P.a2("lshl", "r12", "r10", "r11")]
    )
    ops += [
        P.mov_p("p2", "p7"),
        P.movs("m0", "r12"),
        P.padd_m("p2", "m0"),  # cs + 4 (24 + c)
        A.lda_i("r13", "p2", 0),  # t
        A.lda_i("r14", "p2", -16),  # turns
        P.a2("ge", "r15", "r13", "r14"),
    ]
    items = [*schedule(ops), *br("jnz r15", skip)]
    ops = [
        k("r11", 1),
        P.a2("and", "r16", "r13", "r11"),  # site
        P.a2("add", "r17", "r10", "r10"),
        P.a2("add", "r17", "r17", "r16"),  # 2 c + site
        k("r11", 2),
        P.a2("lshl", "r17", "r17", "r11"),
        P.mov_p("p3", "p1"),
        P.movs("m1", "r17"),
        P.padd_m("p3", "m1"),
        k("r18", 1),
        P.st_i("r18", "p3", 0),
        k("m3", 32),
        P.padd_m("p3", "m3"),
        P.a2("lshl", "r19", "r13", "r11"),  # 4 t
        P.a2("add", "r19", "r19", "r10"),  # 4 t + c
        P.a2("lshl", "r19", "r19", "r11"),
        P.addi("r19", "r19", 63),
        P.addi("r19", "r19", 63),
        P.addi("r19", "r19", 2),
        P.mov_p("p4", "p1"),
        P.movs("m2", "r19"),
        P.padd_m("p4", "m2"),
        A.lda_i("r20", "p4", 0),  # cs[32 + 4 t + c]
        P.st_i("r20", "p3", 0),  # cs[8 + 2 c + site]
        P.addi("r13", "r13", 1),
        P.st_i("r13", "p2", 0),
    ]
    items += [*schedule(ops), *lab(skip)]
    return items


def ct_end_items():
    """ct24_end(cs): cs[29] = 0"""
    return schedule(cs_ptrs("p0") + [k("r1", 0), P.st_i("r1", "p7", 4 * 29 - PB)])


# ---------------------------------------------------------------- layers24_res: the residual cores

RD, RSTG = 2880, 256  # a row's dims, a stage's float32 words
# vups / vsrs lane widths: 16-bit elements in 32-bit accumulator lanes, or 32-bit in 64-bit
UPS16, UPS32, SRS32 = "mov crupsmode, #0", "mov crupsmode, #1", "mov crsrsmode, #1"
C_RS, C_T, C_LAY = 0, 8, 9  # cnt words: the rows' 1/rms (float bits), T, the wave
ROW = 4 * RD  # a row of h, bytes


def xcopy(src, dst, n, ld=0):
    """n bytes, 64 at a time, the loads alternating between the two load units from ld"""
    ops = []
    for i in range(n // 64):
        x = "x%d" % (i % 8)
        ldo = sm_gen.vlda_x(x, src) if (i + ld) % 2 == 0 else sm_gen.vldb_x(x, src)
        ops += [ldo, sm_gen.vst_x(x, dst)]
    return ops


def mova_dj(dj, v):
    """dj = v by the short move (lda slot)"""
    return sm_gen.Op("MOVA", f"mova {dj}, #{v}", [], [(dj, "dst")], ("movi", dj, v))


def lda_word(r, p, at, dj):
    """r = word at of [p]: an immediate offset reaches 28 bytes, past that dj"""
    return (
        [A.lda_i(r, p, 4 * at)]
        if 4 * at <= 28
        else [mova_dj(dj, 4 * at), P.lda_j(r, p, dj)]
    )


def st_word(r, p, at, dj):
    return (
        [P.st_i(r, p, 4 * at)]
        if 4 * at <= 28
        else [mova_dj(dj, 4 * at), P.st_j(r, p, dj)]
    )


def word_items(src_at, dst_at):
    """(src, dst): dst word dst_at = src word src_at"""
    return schedule(
        lda_word("r1", "p0", src_at, "dj0") + st_word("r1", "p1", dst_at, "dj1")
    )


def res_init_items():
    """res_init(cnt, lay): the wave"""
    return schedule(st_word("r0", "p0", C_LAY, "dj0"))


def stage_ptr(p, r):
    """p += 1 KB r"""
    return [
        k("r7", 10),
        P.a2("lshl", "r6", r, "r7"),
        P.movs("m6", "r6"),
        P.padd_m(p, "m6"),
    ]


def res_h0_items():
    """res_h0(stg, h, cnt, k): stage k of h0, kept by the dispatch's first wave only"""
    return [
        *schedule(lda_word("r1", "p2", C_LAY, "dj0")),
        *br("jnz r1", "h0_end"),
        *schedule(stage_ptr("p1", "r0") + xcopy("p0", "p1", 4 * RSTG)),
        *lab("h0_end"),
    ]


def res_n2_items():
    """res_n2(stg, n2, k): stage k into the resident n2"""
    return schedule(stage_ptr("p1", "r0") + xcopy("p0", "p1", 4 * RSTG))


def res_fwd_items():
    """res_fwd(yp, cb): rows 4-7 of a partial piece"""
    return schedule([k("m0", 512), P.padd_m("p0", "m0")] + xcopy("p0", "p1", 512))


def res_lgout_items():
    """res_lgout(lg, xr): the logits, then zeros"""
    ops = xcopy("p0", "p1", 512) + [k("r1", 0), P.vbcst32("x8", "r1")]
    return schedule(ops + [sm_gen.vst_x("x8", "p1") for _ in range(24)])


def res_lg0_items():
    """res_lg0(n2, lg): every row's logits = the router bias (bf16 at n2 + 2880)"""
    ops = [
        k("m0", 2 * RD),
        P.padd_m("p0", "m0"),
        sm_gen.vlda_x("x0", "p0"),
        k("r1", 16),
        P.mov_p("s0", "r1"),
    ]
    ops += [X.vups("cml0", "x0")]  # bf16 bits up 16: exact for any bits
    for t in range(4):
        ops += [sm_gen.vst_bm("bmll0", "p1"), sm_gen.vst_bm("bmlh0", "p1")]
    return [UPS16, *schedule(ops)]


def bo_rows(n, tag):
    """h (p2, the stage's start in row 0 + 512) += stg (p0 + 512) for 4 rows of n 64-dim pieces"""
    body = []
    for i in range(n):
        dh, ds = ("dm0", "dm1") if i % 2 == 0 else ("dm2", "dm3")
        at = 256 * i - 512
        body += [Q.ld_bm(bm, "p2", at + 64 * j) for j, bm in enumerate(Q.bm4(dh))]
        body += [Q.ld_bm(bm, "p0", at + 64 * j) for j, bm in enumerate(Q.bm4(ds))]
        body += [P.vfadd("add", dh, dh, ds, A.CFG_F)]
        body += [Q.st_bm(bm, "p2", at + 64 * j) for j, bm in enumerate(Q.bm4(dh))]
    body += [P.padd_m("p2", "m1")]
    return body


def res_bo_items():
    """res_bo(stg, h, k): h += bo over stage k: 256 dims, 64 on the last, none past the row"""
    setup = [
        k("r4", RD // RSTG),
        P.a2("lt", "r2", "r4", "r0"),  # past the row
        P.a2("eq", "r3", "r0", "r4"),  # the short last stage
        *stage_ptr("p1", "r0"),
        k("m0", 512),
        P.mov_p("p2", "p1"),
        P.padd_m("p2", "m0"),
        P.padd_m("p0", "m0"),
        k("m1", ROW),
        movxm(A.CFG_F, 60, True),
    ]
    return [
        *schedule(setup),
        *br("jnz r2", "bo_end"),
        *br("jnz r3", "bo_last"),
        *schedule(P.loop_setup("bo", 4, KEY)),
        P.Loop(schedule(bo_rows(RSTG // 64, "bo")), "bo"),
        *br("j", "bo_end"),
        *lab("bo_last"),
        *schedule(P.loop_setup("bl", 4, KEY)),
        P.Loop(schedule(bo_rows((RD % RSTG) // 64, "bl")), "bl"),
        *lab("bo_end"),
    ]


def div2880_ops(K, m, out, t):
    """out = m / 2880 rounded to nearest (m >= 0; 0 below the normal range, which vanishes against eps): the
    mantissa times 2^6 or 2^5 divided by 45 as integers, with 2^12 = 1 mod 45 reducing it to a quotient of a
    number below 2^13 by a multiply and shift; the remainder rounds (45 is odd: no ties). K holds the constants
    norm_body shares; the others go through temps."""
    e, M, big, N, a, b, z, q = t[:8]
    C = itertools.cycle(t[8:])

    def c(v):
        r = next(C)
        return r, movxm(r, v, -32768 <= v < 32768)

    c0, l0 = c(11796479)
    c1, l1 = c(6)
    c2, l2 = c(11651)
    c3, l3 = c(-19)
    c4, l4 = c(91)
    c5, l5 = c(45)
    c6, l6 = c(22)
    return [
        P.a2("lshl", e, m, K(-23)),
        P.a2("and", M, m, K(0x7FFFFF)),
        P.a2("or", M, M, K(0x800000)),
        l0,
        P.a2("ltu", big, c0, M),  # M / 45 2^6 reaches 2^24
        l1,
        P.a2("sub", N, c1, big),
        P.a2("lshl", N, M, N),
        P.a2("lshl", a, N, K(-12)),
        P.a2("and", b, N, K(4095)),
        P.a2("add", b, a, b),  # N = 45 * 91 a + (a + b)
        P.a2("lshl", z, b, K(-12)),
        P.a2("and", b, b, K(4095)),
        P.a2("add", a, a, z),
        P.a2("add", z, z, b),  # a + b = 45 * 91 z' + (z' + b')
        l2,
        P.a2("mul", z, z, c2),
        l3,
        P.a2("lshl", z, z, c3),  # exact below 74898
        l4,
        P.a2("mul", a, a, c4),
        P.a2("add", q, a, z),
        l5,
        P.a2("mul", a, q, c5),
        P.a2("sub", a, N, a),
        l6,
        P.a2("ltu", a, c6, a),
        P.a2("add", q, q, a),
        P.a2("add", e, e, big),
        P.a2("sub", e, e, K(12)),
        P.a2("lt", "r27", e, K(1)),
        P.a2("lshl", out, e, K(23)),
        P.a2("add", out, out, q),  # q = 2^24 carries into the exponent
        P.a2("sub", out, out, K(0x800000)),
        P.sel(out, K(0), out),
    ]


RS_SCR = -1088  # 8 rows of 32 lane sums (4 used), as sum8_ops reads them
RS_MS = -64  # the 4 rows' sums of squares
RS_FRAME = 1216
RS_LANES = ["dm0", "dm1", "dm2", "dm3"]
RS_LIMBS = ["y0", "y1", "y2", "y3"]
RS_PER = 36  # the flat schedule repeats every 4 iterations, the rings' period


def sumsq_pass_ops():
    """the 32 lane sums of squares of two rows in dm4 (p2's row in the low lanes, p3's in the high) from each f32's
    bf16 limbs: + hi hi + hi lo + hi lo, 90 times in order"""
    S, ones = "dm4", "y5"
    ops = [sm_gen.vmov_bm(bm, "x8") for bm in Q.bm4(S)]
    for i in range(RD // 32):
        D = RS_LANES[i % len(RS_LANES)]
        hi, lo = (RS_LIMBS[(2 * i + j) % len(RS_LIMBS)] for j in (0, 1))
        ll, lh, hl, hh = Q.bm4(D)
        ops += [sm_gen.vlda_bm(ll, "p2"), sm_gen.vlda_bm(lh, "p2")]
        ops += [sm_gen.vlda_bm(hl, "p3"), sm_gen.vlda_bm(hh, "p3")]
        for y, _ in ((hi, 0), (lo, 1)):
            xa, xb = sm_gen.yx(y)
            if y == lo:
                ops += [Q.vmsc_yy(D, D, hi, ones, A.CFG_BF)]
            ops += [
                sm_gen.vconv_tox(xa, "cml" + D[2:]),
                sm_gen.vconv_tox(xb, "cmh" + D[2:]),
            ]
        ops += [sm_gen.vmac_yy(S, S, hi, hi, A.CFG_BF)]
        ops += [
            sm_gen.vmac_yy(S, S, hi, lo, A.CFG_BF),
            sm_gen.vmac_yy(S, S, hi, lo, A.CFG_BF),
        ]
    # the pass's rows at p4 and p4 + 256, so that the rows end up in order on the stack
    ops += [Q.st_bm(bm, "p4", at) for bm, at in zip(Q.bm4(S), (0, 64, 256, 320))]
    ops += [k("m4", 128), P.padd_m("p4", "m4"), P.addi("r4", "r4", -1)]
    return ops


def res_rstd_items():
    """res_rstd(h, cnt): the 4 rows' 1/rms into cnt: rows 0 and 2, then 1 and 3, two to an accumulator; the lane
    sums in order (sum8_ops); the scale as norm_body's with m / 2880"""
    flat = schedule(sumsq_pass_ops())
    pro, body, n, epi = sm_gen.loopify(flat, RS_PER)
    setup = [
        movxm(A.CFG_BF, 828),
        k("r5", 0x3F80),
        sm_gen.vbcst16("x10", "r5"),
        sm_gen.vbcst16("x11", "r5"),
        k("r5", 0),
        P.vbcst32("x8", "r5"),
        P.mov_p("p2", "p0"),
        P.mov_p("p3", "p0"),
        movxm("m0", 2 * ROW),
        P.padd_m("p3", "m0"),
        *P.ptr_ops("p4", RS_SCR, "m1"),
        k("r4", 2),
    ]
    K = P.Pool(["r%d" % i for i in range(2, 16)])
    norm = A.norm_body(K, div2880_ops)
    nsetup = K.setup() + [
        movxm("r16", 0x3727C5AC),
        movxm("r17", 0x3FC00000),
        P.vbcst32("x4", "r16"),
        P.vbcst32("x6", "r17"),
        sm_gen.vmov_bm("bmll2", "x4"),
        sm_gen.vmov_bm("bmll3", "x6"),
        *P.ptr_ops("p0", RS_MS, "m0"),
        *P.loop_setup("rn", 4, KEY),
    ]
    sums = [
        movxm(A.CFG_F, 60, True),
        movxm(A.M_ZLO, 16, True),
        movxm(A.M_ZHI, 17, True),
        movxm(A.M_HI8, 11, True),
        *P.ptr_ops("p6", RS_MS, "m0"),
        *A.sum8_ops(RS_SCR, "p6"),
    ]
    return [
        *schedule(setup),
        *lab("rs_pass"),
        *schedule(P.loop_setup("rs", n, KEY)),
        *pro,
        P.Loop(body, "rs"),
        *epi,
        *br("jnz r4", "rs_pass"),
        *schedule(sums),
        *schedule(nsetup),
        P.Loop(schedule(norm), "rn"),
    ]


def limbs_ops(hi, lo, acc, ones="y5"):
    """y registers hi, lo = the bf16 limbs of acc's 64 f32 (lo = bf16(acc - hi)); acc keeps acc - hi"""
    ops = [
        sm_gen.vconv_tox(x, c + acc[2:]) for x, c in zip(sm_gen.yx(hi), ("cml", "cmh"))
    ]
    ops += [Q.vmsc_yy(acc, acc, hi, ones, A.CFG_BF)]
    return ops + [
        sm_gen.vconv_tox(x, c + acc[2:]) for x, c in zip(sm_gen.yx(lo), ("cml", "cmh"))
    ]


def normed_ops(D, G, out, ins, tmp):
    """out = h rs n in 64 lanes, f32 to ~2^-24: h in D, ins = y registers n, rh, rl (rs's bf16 limbs); g = n rh +
    n rl in G, then h's limbs times g's. tmp: 4 y registers (may be ins)"""
    yn, yrh, yrl = ins
    gh, gl, hh, hl = tmp
    return [
        sm_gen.vmul_yy(G, yn, yrh, A.CFG_BF),
        sm_gen.vmac_yy(G, G, yn, yrl, A.CFG_BF),
        *limbs_ops(gh, gl, G),
        *limbs_ops(hh, hl, D),
        sm_gen.vmul_yy(out, hh, gh, A.CFG_BF),
        sm_gen.vmac_yy(out, out, hh, gl, A.CFG_BF),
        sm_gen.vmac_yy(out, out, hl, gh, A.CFG_BF),
        sm_gen.vmac_yy(out, out, hl, gl, A.CFG_BF),
    ]


RX_R = -1600  # per row: rh, then rl, 32 bf16 copies each
RX_SCR = -1088  # where the last piece's second half goes (it is past the row)
RX_FRAME = 1664
RX_LAST = RD // 128  # the piece with 64 dims


def xrow_items(x2):
    """res_x1 / res_x2(h, n2, cnt, xr, k): row piece k of RMSNorm(h) n, f32 [16 dim tiles][4 rows][8]. A trip
    normalizes 64 dims of a row (4 output tiles in each half of an accumulator): rows 0-3 for dims 0-63 of the
    piece, then for 64-127. n is n2 + 128 k (x2) or the n1 stage copied to n2 (x1); each row's 1/rms splits into
    bf16 limbs rh, rl = bf16(rs - rh)."""
    S, G, D, XA = "dm0", "dm1", "dm2", "dm3"
    setup = [
        P.mov_p("r20", "r0"),
        movxm(A.CFG_BF, 828),
        movxm(A.CFG_F, 60, True),
        k("r2", 0x3F80),
        sm_gen.vbcst16("x10", "r2"),
        sm_gen.vbcst16("x11", "r2"),
        # h + 512 k, n2 + 256 k (or 256 (k % 4))
        k("r2", 9),
        P.a2("lshl", "r3", "r20", "r2"),
        P.movs("m0", "r3"),
        P.padd_m("p0", "m0"),
        k("r2", 3),
        P.a2("and", "r3", "r20", "r2") if not x2 else P.mov_p("r3", "r20"),
        k("r2", 8),
        P.a2("lshl", "r3", "r3", "r2"),
        P.movs("m0", "r3"),
        P.padd_m("p1", "m0"),
        # the second half's h and output: past the row on the last piece
        k("r2", RX_LAST),
        P.a2("eq", "r27", "r20", "r2"),
        P.mov_p("r7", "r27"),
        movxm("r8", ROW - 256),
        movxm("r9", -3 * ROW),
        movxm("r10", -3 * ROW - 256),
        P.sel("r9", "r10", "r9"),
        P.mov_p("r24", "sp"),
        movxm("r2", RX_SCR + 256),
        P.a2("add", "r24", "r24", "r2"),
        P.mov_p("r25", "p3"),
        movxm("r2", 1024 + 256),
        P.a2("add", "r25", "r25", "r2"),
        P.sel("r24", "r24", "r25"),
        movxm("r2", 512),
        P.a2("add", "r25", "r24", "r2"),
        P.mov_p("r22", "p3"),
        movxm("r2", 256),
        P.a2("add", "r22", "r22", "r2"),
        movxm("r2", 512),
        P.a2("add", "r23", "r22", "r2"),
        movxm("r10", -128),
        k("r11", 0),
        k("r12", 128),
        movxm("r13", -384),
        k("r14", 32),
        k("r21", 0),
        *P.ptr_ops("p4", RX_R, "m1"),
        P.mov_p("p5", "p4"),
    ]
    # each row's limbs, once
    for t in range(4):
        setup += [
            A.lda_i("r2", "p2", 4 * t),
            P.vbcst32("x0", "r2"),
            sm_gen.vmov_bm("bmll0", "x0"),
            sm_gen.vmov_bm("bmlh0", "x0"),
            sm_gen.vconv_tox("x1", "cml0"),
            sm_gen.vconv_toacc("cml1", "x1"),
            P.vfadd("sub", S, S, "dm1", A.CFG_F),
            sm_gen.vconv_tox("x2", "cml0"),
            Q.st_sp("x1", RX_R + 128 * t),
            Q.st_sp("x2", RX_R + 128 * t + 64),
        ]
    tag = "x2" if x2 else "x1"
    setup += [P.mov_p("p6", "r22"), P.mov_p("p7", "r23"), *P.loop_setup(tag, 8, KEY)]
    body = [sm_gen.vlda_bm(bm, "p0") for bm in Q.bm4(D)]
    body += [sm_gen.vlda_x(x, "p1") for x in sm_gen.yx("y0")]
    body += [sm_gen.vldb_xi(x, "p5", 0) for x in sm_gen.yx("y1")]
    body += [sm_gen.vldb_xi(x, "p5", 64) for x in sm_gen.yx("y2")]
    body += normed_ops(D, G, XA, ("y0", "y1", "y2"), ("y0", "y1", "y2", "y3"))
    for j, bm in enumerate(Q.bm4(XA)):
        x = "x%d" % (8 + j % 2)
        body += [X.vmov_x(x, bm)]
        for h_, w in enumerate(("wl", "wh")):
            tile = 2 * j + h_
            p = "p6" if tile < 4 else "p7"
            body += [P.st_w_i(w + x[1:], p, 128 * (tile % 4) - 256)]
    # the next trip: the next row, or row 0 of the second half
    body += [
        P.a2("eq", "r27", "r21", "r6"),
        P.addi("r21", "r21", 1),
        P.a2("and", "r21", "r21", "r6"),
        P.sel("r2", "r9", "r8"),
        P.movs("m0", "r2"),
        P.padd_m("p0", "m0"),
        P.sel("r3", "r11", "r10"),
        P.movs("m1", "r3"),
        P.padd_m("p1", "m1"),
        P.sel("r4", "r13", "r12"),
        P.movs("m2", "r4"),
        P.padd_m("p5", "m2"),
        P.a2("add", "r22", "r22", "r14"),
        P.sel("r22", "r24", "r22"),
        P.mov_p("p6", "r22"),
        P.a2("add", "r23", "r23", "r14"),
        P.sel("r23", "r25", "r23"),
        P.mov_p("p7", "r23"),
    ]
    tbody, late = Q.trim_loop(schedule(body))
    zero = [
        k("r2", 0),
        P.vbcst32("x0", "r2"),
        P.mov_p("p6", "p3"),
        movxm("m0", 1024),
        P.padd_m("p6", "m0"),
    ]
    zero += [sm_gen.vst_x("x0", "p6") for _ in range(16)]
    return [
        *schedule(setup + [k("r6", 3)]),
        P.Loop(tbody, tag),
        *[[]] * late,
        *br("jz r7", tag + "_end"),
        *schedule(zero),
        *lab(tag + "_end"),
    ]


RL_P = -256  # per row: its 16 dims' hi limbs, then their lo limbs (bf16)
RL_FRAME = 320


def rs_limbs_ops(t, rh, rl):
    """x registers rh, rl = 32 copies of the bf16 limbs of row t's 1/rms (cnt in p2; rl = bf16(rs - rh))"""
    return [
        A.lda_i("r2", "p2", 4 * t),
        P.vbcst32("x10", "r2"),
        sm_gen.vmov_bm("bmll0", "x10"),
        sm_gen.vmov_bm("bmlh0", "x10"),
        sm_gen.vconv_tox(rh, "cml0"),
        sm_gen.vconv_toacc("cml1", rh),
        P.vfadd("sub", "dm0", "dm0", "dm1", A.CFG_F),
        sm_gen.vconv_tox(rl, "cml0"),
    ]


def res_lg_items():
    """res_lg(h, n2, cnt, stg, lg, k): logits += x2[:, 16 k .. 16 k + 16) . router stage k ([16 dims][32] bf16),
    x2 = RMSNorm 2 as bf16 limbs xh, xl. Rows 0, 1 and 2, 3 two to an accumulator; a row's 16 dims' limbs go into
    one register (a 256-bit transpose picks the half), then per dim logits += wv xh + wv xl
    """
    setup = [
        P.mov_p("r20", "r0"),
        movxm(A.CFG_BF, 828),
        movxm(A.CFG_F, 60, True),
        # v0 = 32 (k >> 1): h + 4 v0, n2 + 2 v0; the half: mode 10 + (k & 1)
        k("r2", -1),
        P.a2("lshl", "r3", "r20", "r2"),
        k("r2", 7),
        P.a2("lshl", "r4", "r3", "r2"),
        P.movs("m0", "r4"),
        P.padd_m("p0", "m0"),
        k("r2", 6),
        P.a2("lshl", "r4", "r3", "r2"),
        P.movs("m0", "r4"),
        P.padd_m("p1", "m0"),
        k("r2", 1),
        P.a2("and", "r21", "r20", "r2"),
        P.addi("r21", "r21", 10),
        movxm("m1", ROW),
        P.mov_p("p5", "p0"),
        P.padd_m("p5", "m1"),
        P.mov_p("p6", "p5"),
        P.padd_m("p6", "m1"),
        P.mov_p("p7", "p6"),
        P.padd_m("p7", "m1"),
    ]
    rows = ("p0", "p5", "p6", "p7")
    norm = []
    for pair in range(2):
        t0 = 2 * pair
        norm += rs_limbs_ops(t0, "x0", "x2") + rs_limbs_ops(t0 + 1, "x1", "x3")
        norm += [
            Q.ld_bm(bm, rows[t0 + i // 2], 64 * (i % 2))
            for i, bm in enumerate(Q.bm4("dm2"))
        ]
        norm += [sm_gen.vldb_xi(x, "p1", 0) for x in sm_gen.yx("y2")]
        norm += [
            k("r2", 0x3F80),
            sm_gen.vbcst16("x10", "r2"),
            sm_gen.vbcst16("x11", "r2"),
        ]
        norm += normed_ops(
            "dm2", "dm1", "dm3", ("y2", "y0", "y1"), ("y0", "y1", "y2", "y3")
        )
        norm += limbs_ops("y4", "y0", "dm3")
        for i in range(2):
            xh, xl = sm_gen.yx("y4")[i], sm_gen.yx("y0")[i]
            norm += [
                sm_gen.vshuffle("x6", xh, xl, "r21"),
                Q.st_sp("x6", RL_P + 64 * (t0 + i)),
            ]
    packed = ["x0", "x1", "x2", "x3"]
    macs = [Q.ld_sp(x, RL_P + 64 * t) for t, x in enumerate(packed)]
    macs += [
        Q.ld_bm(bm, "p4", 64 * i) for i, bm in enumerate(Q.bm4("dm0") + Q.bm4("dm1"))
    ]
    ring = A.Ring(["y2", "y3", "y4"])
    for i in range(16):
        macs += [sm_gen.vlda_x("x10", "p3", 0), sm_gen.vldb_x("x11", "p3", 64)]
        for acc, (a, b) in (("dm0", packed[:2]), ("dm1", packed[2:])):
            for lane in (i, 16 + i):
                y = ring.get()
                xa, xb = sm_gen.yx(y)
                macs += [vextbcst16(xa, a, lane), vextbcst16(xb, b, lane)]
                macs += [sm_gen.vmac_yy(acc, acc, "y5", y, A.CFG_BF)]
                ring.put(y)
    macs += [
        Q.st_bm(bm, "p4", 64 * i) for i, bm in enumerate(Q.bm4("dm0") + Q.bm4("dm1"))
    ]
    return [*schedule(setup), *schedule(norm), *schedule(macs)]


OVF = -(2**31)  # an int32 sum out of range
# the sum phases' constants, 16 lanes each, on the stack
GK = 0xBC00000  # mb = (e << 23) + GK: 1.5 2^23 on the grid 2^(e - 127)
GCONST = {
    "exp": 0x7F800000,
    "k16": GK - (16 << 23),  # a group's largest exponent field - 16, as an mb
    "lok": None,  # the row's floor, as an mb (set per row)
    "hik": (220 << 23) + GK,
    "nine": 9 << 23,
    "t": (1 << 20) - 256,
    "nt": 256 - (1 << 20),
    "ovf": OVF,
    "lo9": 511,
    "nan": 0x7FC00000,
}
G_AT = {n: -1024 + 64 * i for i, n in enumerate(GCONST)}
G_FRAME = 1088


def gconst_ops(names):
    ops = []
    for n in names:
        if GCONST[n] is not None:
            ops += [
                movxm("r2", GCONST[n]),
                P.vbcst32("x0", "r2"),
                Q.st_sp("x0", G_AT[n]),
            ]
    return ops


def gc(x, n):
    """x = constant n"""
    return Q.ld_sp(x, G_AT[n])


def to_grid_ops(D, MB, out, dms, cms):
    """out (2 x) = the 32 f32 in D's low half as int32 on the grids of mb (MB: 2 x), OVF where |v / 2^9 G| is too
    large; dms: 4 accumulators, cms: 2 halves for the shifts. s2 = 9, s3 = 0; x4 .. x11 are used.
    """
    DM2, DMB, TH, W = dms
    m2, t, nh, tl = ("x4", "x5"), ("x6", "x7"), ("x8", "x9"), ("x10", "x11")
    ops = []
    for i in range(2):
        ops += [gc(t[i], "nine"), P.v2("add", m2[i], MB[i], t[i])]
        ops += [
            sm_gen.vmov_bm(Q.bm4(DM2)[i], m2[i]),
            sm_gen.vmov_bm(Q.bm4(DMB)[i], MB[i]),
        ]
    ops += [
        P.vfadd("add", TH, D, DM2, A.CFG_F),
        P.vfadd("sub", W, TH, DM2, A.CFG_F),
        P.vfadd("sub", W, D, W, A.CFG_F),
        P.vfadd("add", W, W, DMB, A.CFG_F),
    ]
    for i in range(2):
        ops += [
            X.vmov_x(nh[i], Q.bm4(TH)[i]),
            X.vmov_x(tl[i], Q.bm4(W)[i]),
            P.v2("sub", nh[i], nh[i], m2[i]),
            P.v2("sub", tl[i], tl[i], MB[i]),
            P.vups64(cms[i], nh[i], "s2"),
            P.vsrs64(t[i], cms[i], "s3"),
            P.v2("add", tl[i], tl[i], t[i]),
            gc(t[i], "t"),
            P.vlt32("r18", nh[i], t[i]),
            gc(t[i], "nt"),
            P.vlt32("r19", t[i], nh[i]),
            P.a2("and", "r18", "r18", "r19"),
            gc(t[i], "ovf"),
            P.vsel32(out[i], t[i], tl[i], "r18"),
        ]
    return ops


def mb_of_max_ops(E, t):
    """E: 16 lanes of exponent bits; -> lanes 0 and 8: the mb of each 8-lane group (clamped); t: a temp x"""
    ops = []
    for sh in ("r12", "r13", "r14"):  # 4, 2, 1 lanes
        ops += [P.vshift(t, E, E, sh), P.vmax32(E, E, t)]
    ops += [gc(t, "k16"), P.v2("add", E, E, t), gc(t, "lok"), P.vmax32(E, E, t)]
    ops += [gc(t, "hik"), P.vmin32(E, E, t)]
    return ops


def grid_setup_ops(names):
    return [
        movxm(A.CFG_F, 60, True),
        k("r2", 9),
        P.mov_p("s2", "r2"),
        k("r2", 0),
        P.mov_p("s3", "r2"),
        *gconst_ops(names),
    ]


def res_grid_items():
    """res_grid(h, gs): per row, its largest exponent field (the floor), then per 32 dims: each 8-dim group's
    grid exponent (a byte to gs) and the dims as int32 on those grids, in place"""
    setup = grid_setup_ops(["exp", "k16", "hik", "nine", "t", "nt", "ovf"]) + [
        k("r11", 32),
        k("r12", 16),
        k("r13", 8),
        k("r14", 4),
        movxm("r24", 0xFF00),
        k("r20", 4),
        P.mov_p("p2", "p0"),
        P.mov_p("p3", "p0"),
        P.mov_p("p4", "p0"),
        P.mov_p("p5", "p0"),
    ]
    top = [
        k("r2", 0),
        P.vbcst32("x2", "r2"),
        gc("x3", "exp"),
        *P.loop_setup("g1", RD // 32, KEY),
    ]
    b1 = [sm_gen.vlda_x("x0", "p2"), sm_gen.vldb_x("x1", "p2")]
    b1 += [P.v2("band", x, x, "x3") for x in ("x0", "x1")]
    b1 += [P.vmax32("x2", "x2", x) for x in ("x0", "x1")]
    floor = []
    for sh in ("r11", "r12", "r13", "r14"):
        floor += [P.vshift("x0", "x2", "x2", sh), P.vmax32("x2", "x2", "x0")]
    floor += [
        A.vextract32("r2", "x2"),
        movxm("r3", 24 << 23),
        P.a2("sub", "r2", "r2", "r3"),
        movxm("r3", 1 << 23),
        P.a2("lt", "r27", "r2", "r3"),
        P.sel("r2", "r3", "r2"),
        movxm("r3", GK),
        P.a2("add", "r2", "r2", "r3"),
        P.vbcst32("x0", "r2"),
        Q.st_sp("x0", G_AT["lok"]),
        *P.loop_setup("g2", RD // 32, KEY),
    ]
    b2 = [sm_gen.vlda_x("x0", "p3"), sm_gen.vldb_x("x1", "p3")]
    b2 += [sm_gen.vlda_bm("bmll0", "p4"), sm_gen.vlda_bm("bmlh0", "p4")]
    # the 4 groups' exponents, a byte each: (mb >> 23) - 23
    ge = ["r4", "r5", "r6", "r7"]
    for i, E in enumerate(("x0", "x1")):
        b2 += [gc("x2", "exp"), P.v2("band", E, E, "x2"), *mb_of_max_ops(E, "x3")]
        for j, lane in enumerate((0, 8)):
            b2 += [A.vextract32(ge[2 * i + j], E, lane)]
        b2 += [
            P.vextbcst32("x2", E, 0),
            P.vextbcst32("x3", E, 8),
            P.vsel32(E, "x2", "x3", "r24"),
        ]
    b2 += [k("r3", -23), k("r8", 8)]
    for j, r in enumerate(ge):
        b2 += [P.a2("lshl", r, r, "r3"), P.addi(r, r, -23)]
        if j:
            b2 += (
                [P.a2("lshl", r, r, "r8"), k("r8", 8 * (j + 1))]
                if j < 3
                else [P.a2("lshl", r, r, "r8")]
            )
    b2 += [
        P.a2("or", "r4", "r4", "r5"),
        P.a2("or", "r6", "r6", "r7"),
        P.a2("or", "r4", "r4", "r6"),
    ]
    b2 += [P.st_p("r4", "p1")]
    b2 += to_grid_ops(
        "dm0",
        ("x0", "x1"),
        ("x2", "x3"),
        ("dm1", "dm2", "dm3", "dm4"),
        ("cml1", "cmh1"),
    )
    b2 += [sm_gen.vst_x("x2", "p5"), sm_gen.vst_x("x3", "p5")]
    body1, late1 = Q.trim_loop(schedule(b1))
    body2, late2 = Q.trim_loop(schedule(b2))
    return [
        UPS32,
        SRS32,
        *schedule(setup),
        *lab("gr_row"),
        *schedule(top),
        P.Loop(body1, "g1"),
        *[[]] * late1,
        *schedule(floor),
        P.Loop(body2, "g2"),
        *[[]] * late2,
        *schedule([P.addi("r20", "r20", -1)]),
        *br("jnz r20", "gr_row"),
    ]


def mb_of_word_ops(w, MB):
    """MB (2 x) = the mb of 4 groups from their exponent bytes in the word w; r2 .. r8 temps, r24 = 0xFF00"""
    b = ["r4", "r5", "r6", "r7"]
    ops = [k("r2", 255), movxm("r3", GK)]
    for j, r in enumerate(b):
        if j:
            ops += [k(r, -8 * j), P.a2("lshl", r, w, r)]
        ops += [
            P.a2("and", r, w if j == 0 else r, "r2"),
            k("r8", 23),
            P.a2("lshl", r, r, "r8"),
            P.a2("add", r, r, "r3"),
        ]
    for i in range(2):
        ops += [
            P.vbcst32("x2", b[2 * i]),
            P.vbcst32("x3", b[2 * i + 1]),
            P.vsel32(MB[i], "x2", "x3", "r24"),
        ]
    return ops


def res_ungrid_items():
    """res_ungrid(h, gs): h from int32 on the grids back to f32, both parts exact then their sum rounded once;
    NaN where a sum overflowed. n >> 9 floors (crRnd 0)."""
    setup = grid_setup_ops(["nine", "ovf", "lo9", "nan"]) + [
        k("r2", 0),
        P.mov_p("s2", "r2"),
        k("r2", 9),
        P.mov_p("s3", "r2"),
        movxm("r24", 0xFF00),
        P.mov_p("p2", "p0"),
        *P.loop_setup("ug", 4 * RD // 32, KEY),
    ]
    MB, n, nh, t = ("x0", "x1"), ("x4", "x5"), ("x6", "x7"), ("x8", "x9")
    body = [P.lda_p("r9", "p1"), *mb_of_word_ops("r9", MB)]
    body += [sm_gen.vlda_x(n[0], "p0"), sm_gen.vldb_x(n[1], "p0")]
    for i in range(2):
        m2 = ("x10", "x11")[i]
        ops = [
            gc(m2, "nine"),
            P.v2("add", m2, MB[i], m2),
            P.vups64(("cml0", "cmh0")[i], n[i], "s2"),
            P.vsrs64(nh[i], ("cml0", "cmh0")[i], "s3"),
            P.v2("add", nh[i], nh[i], m2),
            gc(t[i], "lo9"),
            P.v2("band", t[i], n[i], t[i]),
            P.v2("add", t[i], t[i], MB[i]),
            sm_gen.vmov_bm(Q.bm4("dm1")[i], nh[i]),
            sm_gen.vmov_bm(Q.bm4("dm2")[i], m2),
            sm_gen.vmov_bm(Q.bm4("dm3")[i], t[i]),
            sm_gen.vmov_bm(Q.bm4("dm4")[i], MB[i]),
        ]
        body += ops
    body += [
        P.vfadd("sub", "dm1", "dm1", "dm2", A.CFG_F),
        P.vfadd("sub", "dm3", "dm3", "dm4", A.CFG_F),
        P.vfadd("add", "dm1", "dm1", "dm3", A.CFG_F),
    ]
    for i in range(2):
        body += [
            X.vmov_x(nh[i], Q.bm4("dm1")[i]),
            gc(t[i], "ovf"),
            P.v2("add", t[i], n[i], t[i]),
            P.veqz32(("r18", "r19")[i], t[i]),
            gc(t[i], "nan"),
            P.vsel32(nh[i], nh[i], t[i], ("r18", "r19")[i]),
            sm_gen.vst_x(nh[i], "p2"),
        ]
    tbody, late = Q.trim_loop(schedule(body))
    return [
        "mov crrnd, #0",
        UPS32,
        SRS32,
        *schedule(setup),
        P.Loop(tbody, "ug"),
        *[[]] * late,
    ]


def res_gadd_items(tag):
    """res_gadd(yp, h, gs, k) / res_gaddc(cb, h, gs, k): h += rows 0-3 of partial piece k on the grids (OVF stays
    OVF): q = k mod 96, dims 128 (q mod 24) + 32 (q / 24); none past the row"""
    setup = grid_setup_ops(["nine", "t", "nt", "ovf"]) + [
        movxm("r24", 0xFF00),
        # q = k - 96 floor(k / 96), r = floor(q / 24) by multiply and shift (exact for k < 2111)
        movxm("r2", 683),
        P.a2("mul", "r3", "r0", "r2"),
        k("r2", -16),
        P.a2("lshl", "r3", "r3", "r2"),
        k("r2", 96),
        P.a2("mul", "r3", "r3", "r2"),
        P.a2("sub", "r3", "r0", "r3"),
        movxm("r2", 2731),
        P.a2("mul", "r4", "r3", "r2"),
        k("r2", -16),
        P.a2("lshl", "r4", "r4", "r2"),
        k("r2", 24),
        P.a2("mul", "r5", "r4", "r2"),
        P.a2("sub", "r5", "r3", "r5"),
        # d0 = 128 rg + 32 r
        k("r2", 7),
        P.a2("lshl", "r5", "r5", "r2"),
        k("r2", 5),
        P.a2("lshl", "r4", "r4", "r2"),
        P.a2("add", "r20", "r5", "r4"),
        movxm("r2", RD - 1),
        P.a2("lt", "r21", "r2", "r20"),
        # h + 4 d0, gs + d0 / 8
        k("r2", 2),
        P.a2("lshl", "r3", "r20", "r2"),
        P.movs("m0", "r3"),
        P.padd_m("p1", "m0"),
        k("r2", -3),
        P.a2("lshl", "r3", "r20", "r2"),
        P.movs("m0", "r3"),
        P.padd_m("p2", "m0"),
        movxm("m1", ROW),
        movxm("m2", NGRP - 4),
        *P.loop_setup(tag, 4, KEY),
    ]
    MB, out = ("x0", "x1"), ("x2", "x3")
    body = [P.lda_p("r9", "p2"), P.padd_m("p2", "m2"), *mb_of_word_ops("r9", MB)]
    body += [sm_gen.vlda_bm("bmll0", "p0"), sm_gen.vlda_bm("bmlh0", "p0")]
    body += to_grid_ops("dm0", MB, out, ("dm1", "dm2", "dm3", "dm4"), ("cml1", "cmh1"))
    for i, a in enumerate(("x4", "x5")):
        body += [
            sm_gen.vldb_xi(a, "p1", 64 * i),
            gc("x6", "ovf"),
            P.v2("add", "x7", a, "x6"),
            P.veqz32("r22", "x7"),
            P.v2("add", "x7", out[i], "x6"),
            P.veqz32("r23", "x7"),
            P.a2("or", "r22", "r22", "r23"),
            P.v2("add", a, a, out[i]),
            P.vsel32(a, a, "x6", "r22"),
            sm_gen.vst_xi(a, "p1", 64 * i),
        ]
    body += [P.padd_m("p1", "m1")]
    tbody, late = Q.trim_loop(schedule(body))
    end = tag + "_end"
    return [
        UPS32,
        SRS32,
        *schedule(setup),
        *br("jnz r21", end),
        P.Loop(tbody, tag),
        *[[]] * late,
        *lab(end),
    ]


# ---------------------------------------------------------------- models and simulator checks


# ---------------------------------------------------------------- the array cores (layers24_array.o)

# cnt words of the array program: moe16's step machine, the wave's x / weight buffer parities, the run-time loop bounds
AW = {n: i for i, n in enumerate("XA0 XA1 XB0 XB1 CX HF DONE".split())}
AW.update(
    {
        n: 8 + i
        for i, n in enumerate(
            "STEP TURN NTURN XP HDR PEND COL ROW DBGS PASS CB J NROWS LOCAL".split()
        )
    }
)
AW.update({n: 24 + i for i, n in enumerate("WP TALL NR R0 SKIP LIVE UIDX HOI".split())})
AW["K2"] = 40
AR_K = (2, 4, 8, 10, 11, 12, 23, 96, 119, 69 * 23, 24)  # words K2 on
# st, bytes: 12 accumulators of 1 KB | the down block | h bf16 [8][32] | the scores' bf16 limbs | the MoE sum
ST_T, ST_H, ST_SC, ST_SUM = 12 * 1024, 13 * 1024, 13 * 1024 + 512, 14 * 1024
NRG_DN = 23
UNIT = 69 * 23  # steps of a MoE turn
HP = 2 * 4 * 72  # h's tiles, hi then lo
CFG_AF = "r24"  # 60: f32 add / sub
M_T128, M_T128H, M_T256, M_T256H = "r20", "r21", "r22", "r23"  # vshuffle 12, 13, 10, 11


def call(f):
    """jl f from a 16-byte boundary, its delay slots 16-byte bundles: the return address is aligned too"""
    nop16 = sm_gen.full_text([])
    return [".p2align 4", "nopa ; nopb ; nops ; jl #%s ; nopv" % f] + [nop16] * 5


def flip(p, at, t, one, dj):
    """word at of [p] ^= 1"""
    return [
        *lda_word(t, p, at, dj),
        k(one, 1),
        P.a2("xor", t, t, one),
        *st_word(t, p, at, dj),
    ]


def copy_loop(tag, src, dst, n, per=384):
    """n bytes, per a trip of a zero-overhead loop"""
    body, late = Q.trim_loop(schedule(xcopy(src, dst, per)))
    return [
        *schedule(P.loop_setup(tag, n // per, KEY)),
        P.Loop(body, tag),
        *[[]] * late,
    ]


def zero_kb(p, x="x0", t="r1"):
    """1 KB of zeros from p"""
    return [k(t, 0), P.vbcst32(x, t)] + [sm_gen.vst_x(x, p) for _ in range(16)]


def zero_loop(tag, p, trips):
    """trips (a register) KB of zeros from p"""
    return [
        *schedule(
            [
                k("r1", 0),
                P.vbcst32("x0", "r1"),
                sm_gen.movxm_lbl("ls", ".L%s_ls_%s" % (KEY, tag)),
                sm_gen.movxm_lbl("le", ".L%s_le_%s" % (KEY, tag)),
                A.lc_from(trips),
            ]
        ),
        P.Loop(schedule([sm_gen.vst_x("x0", p) for _ in range(16)]), tag),
    ]


def kb_ptr(p, r, t, m, base=0, t2="r7"):
    """p += base + 1 KB r"""
    return [
        k(t, 10),
        P.a2("lshl", t, r, t),
        *([k(t2, base), P.a2("add", t, t, t2)] if base else []),
        P.movs(m, t),
        P.padd_m(p, m),
    ]


def ar_init_items(W=AW, bounds=AR_K):
    """ar_init(cnt, lay, c, r): the dispatch's first wave clears cnt; the column, row and loop bounds"""
    ops = st_word("r1", "p0", W["COL"], "dj0") + st_word("r2", "p0", W["ROW"], "dj1")
    ops += [k("r3", 0), *st_word("r3", "p0", W["HOI"], "dj2")]
    ops += [k("m0", 4 * W["K2"]), P.mov_p("p1", "p0"), P.padd_m("p1", "m0")]
    for i, v in enumerate(bounds):
        t = "r%d" % (16 + i % 8)
        ops += [k(t, v), P.st_p(t, "p1")]
    zero = [P.mov_p("p1", "p0"), k("r3", 0), P.vbcst32("x0", "r3")]
    return [
        *br("jnz r0", "ai_keep"),
        *schedule(zero + [sm_gen.vst_x("x0", "p1") for _ in range(4)]),
        *lab("ai_keep"),
        *schedule(ops),
    ]


def ar_ho_items(W=AW, first=12, n=8, sums=ST_SUM):
    """ar_ho(x, st, cnt): h feed chunk HOI; first .. first + n - 1 are the pair's o, into the sums' place. Without
    a copy it returns straight after the two updates."""
    # both loads first: constants by movxm keep the load slot free
    ops = [mova_dj("dj0", 4 * W["HOI"]), mova_dj("dj1", 4 * W["XP"])]
    ops += [P.lda_j("r1", "p2", "dj0"), P.lda_j("r4", "p2", "dj1")]
    ops += [movxm("r7", n), movxm("r2", 1)]
    ops += [P.addi("r6", "r1", -first), P.a2("ltu", "r7", "r6", "r7")]
    ops += [P.a2("add", "r3", "r1", "r2"), P.a2("xor", "r4", "r4", "r2")]
    upd = [P.st_j("r3", "p2", "dj0"), P.st_j("r4", "p2", "dj1")]
    copy = [
        k("r16", CH),
        P.a2("mul", "r17", "r6", "r16"),
        k("r18", sums),
        P.a2("add", "r17", "r17", "r18"),
        P.movs("m0", "r17"),
        P.padd_m("p1", "m0"),
    ]
    return [
        *schedule(ops),
        *br("jnz r7", "ho_copy"),
        "ret lr",  # the updates in its delay slots
        *(schedule(upd)[:2] + [[]] * 3),
        *lab("ho_copy"),
        *schedule(upd + copy),
    ]


def ar_tok_items():
    """ar_tok(hu, cnt): the token piece, words 0, 1 and 6"""
    ops = lda_word("r1", "p1", AW["COL"], "dj0") + lda_word(
        "r4", "p1", AW["UIDX"], "dj1"
    )
    ops += [movxm("r2", TOKEN), P.a2("or", "r3", "r1", "r2"), k("r5", 0)]
    ops += [P.st_i("r3", "p0", 0), P.st_i("r4", "p0", 4), P.st_i("r5", "p0", 24)]
    return schedule(ops)


def ar_qpass_items(W=AW):
    """ar_qpass(cnt, p): the pass's row groups, 3 3 2 2 from 0 3 6 8"""
    ops = [
        k("r1", 2),
        P.a2("ge", "r2", "r0", "r1"),
        k("r3", 3),
        P.a2("sub", "r4", "r3", "r2"),
        P.a2("mul", "r5", "r0", "r3"),
        P.a2("eq", "r6", "r0", "r3"),
        P.a2("sub", "r7", "r5", "r6"),
    ]
    ops += st_word("r4", "p0", W["NR"], "dj0") + st_word("r7", "p0", W["R0"], "dj1")
    return schedule(ops)


def ar_qblk_items(W=AW):
    """ar_qblk(xc, w, st, cnt, j): q41_b8_block(xc, w, accumulator R0 + j)"""
    ops = flip("p3", W["WP"], "r4", "r5", "dj0")
    ops += lda_word("r1", "p3", W["R0"], "dj1")
    ops += [P.a2("add", "r2", "r1", "r0"), *kb_ptr("p2", "r2", "r3", "m0")]
    return schedule(ops)


def ar_oblk_items(W=AW, sums=ST_SUM):
    """ar_oblk(st, w, cnt, j, k): q41_b8_block(o chunk k, w, accumulator j)"""
    ops = flip("p2", W["WP"], "r4", "r5", "dj0")
    ops += [
        P.mov_p("p3", "p0"),
        *kb_ptr("p3", "r0", "r2", "m0"),
        k("r6", CH),
        P.a2("mul", "r7", "r1", "r6"),
        k("r16", sums),
        P.a2("add", "r7", "r7", "r16"),
        P.movs("m1", "r7"),
        P.padd_m("p0", "m1"),
        P.mov_p("p2", "p3"),
    ]
    return schedule(ops)


def ar_qflush_items():
    """ar_qflush(st, yb, j): q41_b8_flush(accumulator j, yb)"""
    return schedule(kb_ptr("p0", "r0", "r1", "m0"))


def read_plan_items(tag, px, ps, pc, rt):
    """mo_readplan(x, st, cnt, t), moe16's read_plan with the turn t in rt: NTURN, the turn's 8 scores (slot
    4 t + c) as bf16 limbs, and on turn 0 the MoE sum cleared (by ar_qzero)"""
    ops = lda_word("r1", pc, AW["COL"], "dj0")
    ops += [
        k("r2", 2),
        P.a2("lshl", "r3", "r1", "r2"),
        P.addi("r3", "r3", 4),
        P.movs("dj1", "r3"),
        P.lda_j("r4", px, "dj1"),
        *st_word("r4", pc, AW["NTURN"], "dj2"),
        # the scores: x + 256 + 32 (4 t + c), twice into x0 (32 lanes of four copies)
        P.a2("lshl", "r5", rt, "r2"),
        P.a2("add", "r5", "r5", "r1"),
        k("r6", 5),
        P.a2("lshl", "r5", "r5", "r6"),
        k("r7", 4 * PL_SC),
        P.a2("add", "r5", "r5", "r7"),
        P.movs("m0", "r5"),
        P.mov_p("p5", px),
        P.padd_m("p5", "m0"),
        A.ld_w_i("wl0", "p5", 0),
        A.ldb_w_i("wh0", "p5", 0),
        sm_gen.vmov_bm("bmll0", "x0"),
        sm_gen.vmov_bm("bmlh0", "x0"),
        sm_gen.vconv_tox("x1", "cml0"),
        sm_gen.vconv_toacc("cml1", "x1"),
        movxm(CFG_AF, 60, True),
        P.vfadd("sub", "dm2", "dm0", "dm1", CFG_AF),
        sm_gen.vconv_tox("x2", "cml2"),
        # sh (lanes 24-31 of the hi limbs), then sl
        k("r16", 48),
        P.vshift("x3", "x1", "x2", "r16"),
        k("m1", ST_SC),
        P.mov_p("p4", ps),
        P.padd_m("p4", "m1"),
        P.st_w_i("wl3", "p4", 0),
    ]
    clear = [k("m2", ST_SUM), P.mov_p("p0", ps), P.padd_m("p0", "m2"), k("r0", NRG_DN)]
    return [
        *schedule(ops),
        *br("jz " + rt, tag + "_clear"),
        "ret lr",
        *[[]] * 5,
        *lab(tag + "_clear"),
        *schedule(clear),  # ar_qzero
    ]


def mo_plan0_items():
    """mo_plan0(x, st, cnt): T, turn 0's plan (mo_readplan); the step machine skips this chunk"""
    ops = [A.lda_i("r1", "p0", 0), *st_word("r1", "p2", AW["TALL"], "dj0"), k("r2", 0)]
    ops += st_word("r2", "p2", AW["TURN"], "dj1") + st_word(
        "r2", "p2", AW["UIDX"], "dj2"
    )
    ops += [k("r3", 1), *st_word("r3", "p2", AW["SKIP"], "dj3")]
    ops += flip("p2", AW["XP"], "r4", "r5", "dj0")
    return schedule(ops + [k("r0", 0)])


def mo_unit_items():
    """mo_unit(cnt): live turn or not; the step machine's start"""
    ops = lda_word("r1", "p0", AW["TURN"], "dj0") + lda_word(
        "r2", "p0", AW["NTURN"], "dj1"
    )
    ops += [P.a2("lt", "r3", "r1", "r2"), *st_word("r3", "p0", AW["LIVE"], "dj2")]
    ops += [k("r4", 0), k("r5", 12)]
    for n in ("STEP", "PASS", "CB", "J", "LOCAL", "PEND", "HDR"):
        ops += st_word("r4", "p0", AW[n], "dj3")
    return schedule(ops + st_word("r5", "p0", AW["NROWS"], "dj0"))


def mo_next_items():
    """mo_next(cnt): the next turn"""
    ops = [mova_dj("dj0", 4 * AW["TURN"]), movxm("dj1", 4 * AW["UIDX"])]
    ops += [P.lda_j("r1", "p0", "dj0"), P.lda_j("r2", "p0", "dj1")]
    ops += [P.addi("r1", "r1", 1), P.addi("r2", "r2", 1)]
    return schedule(ops + [P.st_j("r1", "p0", "dj0"), P.st_j("r2", "p0", "dj1")])


def mo_pre_items(skip=True):
    """mo_pre(cnt): the x chunks the step takes (XA0 / XA1 / XB0 / XB1, the copy's CX), XP the next buffer; moe16's
    without SKIP, and straight back when there are none"""
    ld = [] if skip else [k("r4", 0)]
    for n, r in (
        ("J", "r1"),
        ("CB", "r2"),
        ("PASS", "r3"),
        ("SKIP", "r4"),
        ("XP", "r5"),
        ("HDR", "r6"),
    ):
        if skip or n != "SKIP":
            ld += lda_word(r, "p0", AW[n], "dj0")
    ops = [
        k("r7", 0),
        k("r16", 1),
        k("r17", 4),
        P.a2("eq", "r18", "r1", "r7"),  # need
        P.a2("eq", "r19", "r2", "r7"),
        P.a2("lt", "r20", "r3", "r17"),
        P.a2("and", "r19", "r19", "r20"),
        P.a2("and", "r19", "r19", "r18"),  # plan before SKIP
        P.a2("eq", "r20", "r4", "r7"),
        P.a2("and", "r21", "r19", "r20"),  # plan
        P.a2("xor", "r22", "r19", "r16"),
        P.a2("and", "r4", "r4", "r22"),  # SKIP
        P.a2("xor", "r22", "r21", "r16"),
        P.a2("and", "r22", "r22", "r18"),  # a plain chunk: CX = XP, XP flips
        P.a2("eq", "r23", "r5", "r7"),
        P.a2("and", "r25", "r18", "r23"),  # XA0
        P.a2("xor", "r26", "r23", "r16"),
        P.a2("and", "r26", "r18", "r26"),  # XA1
        P.a2("and", "r28", "r21", "r26"),  # XB0
        P.a2("and", "r29", "r21", "r23"),  # XB1
        P.a2("xor", "r30", "r22", "r16"),
        P.a2("xor", "r30", "r30", "r5"),  # CX
        P.a2("xor", "r5", "r5", "r22"),
        P.a2("or", "r6", "r6", "r21"),
    ]
    st = [
        P.st_i(r, "p0", 4 * i)
        for i, r in enumerate(("r25", "r26", "r28", "r29", "r30", "r7"))
    ]
    for n, r in (("SKIP", "r4"), ("XP", "r5"), ("HDR", "r6")):
        if skip or n != "SKIP":
            st += st_word(r, "p0", AW[n], "dj1")
    if skip:
        return schedule(ld + ops + st)
    # the words loaded (J first) and the flags cleared while jz waits for J; J > 0, no chunk before the step:
    # CX = XP ^ 1 and back
    head = [movxm("dj0", 4 * AW["J"]), P.lda_j("r1", "p0", "dj0"), k("r7", 0)]
    words = zip(("XP", "CB", "PASS", "HDR"), ("r5", "r2", "r3", "r6"))
    for i, (n, r) in enumerate(words):
        dj = "dj%d" % (i + 1)
        head += [movxm(dj, 4 * AW[n]), P.lda_j(r, "p0", dj), P.st_i("r7", "p0", 4 * i)]
    head += [P.st_i("r7", "p0", 4 * AW["HF"])]
    b = schedule(head)
    at = head[1].T + head[1].it["ops"]["dst"]
    assert len(b) <= at + 6, "the head outlasts jz's delay slots"
    back = [k("r16", 1), P.a2("xor", "r2", "r5", "r16")]
    back += [P.st_i("r2", "p0", 4 * AW["CX"])]
    # a chunk first: a plan chunk (x's buffer XP and the next) at a gate/up pass's start, else x into XP
    a2 = P.a2
    need = [k("r7", 0), k("r16", 1), k("r17", 4)]
    need += [a2("eq", "r19", "r2", "r7"), a2("lt", "r20", "r3", "r17")]
    need += [a2("and", "r21", "r19", "r20")]  # plan
    need += [a2("eq", "r23", "r5", "r7"), a2("ne", "r26", "r5", "r7")]
    need += [a2("and", "r28", "r21", "r26"), a2("and", "r29", "r21", "r23")]
    need += [a2("xor", "r30", "r5", "r21"), a2("xor", "r22", "r21", "r16")]
    need += [a2("xor", "r5", "r5", "r22"), a2("or", "r6", "r6", "r21")]
    need += [
        P.st_i(r, "p0", 4 * i)
        for i, r in enumerate(("r23", "r26", "r28", "r29", "r30"))
    ]
    need += [P.st_j("r5", "p0", "dj1"), P.st_j("r6", "p0", "dj4")]  # XP, HDR
    return [
        *b[:at],
        "jz r1, #.L%s_pr_need" % KEY,
        *(b[at:] + [[]] * 5)[:5],
        "ret lr",
        *(schedule(back) + [[]] * 5)[:5],
        *lab("pr_need"),
        *schedule(need),
    ]


def mo_xin_items(copy="ar_copy"):
    """mo_xin(x, xc, st, cnt): an x chunk into xc, or a plan chunk's header (mo_readplan on the unit's first)"""
    ret = ["ret lr", *[[]] * 5]
    return [
        *schedule(lda_word("r1", "p3", AW["HDR"], "dj0")),
        *br("jnz r1", "xi_hdr"),
        "j #" + copy,
        *[[]] * 5,
        *lab("xi_hdr"),
        *schedule(
            [k("r2", 0), *st_word("r2", "p3", AW["HDR"], "dj0")]
            + lda_word("r3", "p3", AW["STEP"], "dj1")
            + lda_word("r0", "p3", AW["TURN"], "dj2")
        ),
        *br("jz r3", "xi_plan"),
        *ret,
        *lab("xi_plan"),
        *schedule([P.mov_p("p1", "p2"), P.mov_p("p2", "p3")]),
    ]


def h_tiles_ops():
    """moe16's h_tiles: h bf16 [8 tokens][32] (p0) -> 4 column tiles of [token][8], their hi limbs then their lo
    limbs, one stream from p2"""
    ops = ni_ops() + [movxm(A.CFG_B, 780), k("r26", 0)]
    ops += [k(M_T128, 12), k(M_T128H, 13), k(M_T256, 10), k(M_T256H, 11)]
    xs = ["x0", "x1", "x2", "x3", "x5", "x6", "x7", "x10"]
    ops += [sm_gen.vlda_x(x, "p0") for x in xs]
    # per token pair, 16-byte pieces [t j, t' j, t j+1, t' j+1]: columns 0-1, then 2-3
    R = A.Ring(["x8", "x9", "x11", "x0", "x1", "x2", "x3", "x5", "x6", "x7", "x10"])
    a, b = [], []
    for q in range(4):
        s1, s2 = xs[2 * q], xs[2 * q + 1]
        a.append(R.get())
        b.append(R.get())
        ops += [
            sm_gen.vshuffle(a[-1], s1, s2, M_T128),
            sm_gen.vshuffle(b[-1], s1, s2, M_T128H),
        ]
    # tile j's tokens 0-3 and 4-7 from pairs (0, 1) and (2, 3)
    for j in range(4):
        src = a if j < 2 else b
        m = M_T256 if j % 2 == 0 else M_T256H
        lo, hi = R.get(), R.get()
        ops += [
            sm_gen.vshuffle(lo, src[0], src[1], m),
            sm_gen.vshuffle(hi, src[2], src[3], m),
            sm_gen.vconv_toacc("cml%d" % j, lo),
            sm_gen.vconv_toacc("cmh%d" % j, hi),
        ]
        R.put(lo)
        R.put(hi)
        if j % 2 == 1:
            for r in (src[0], src[1], src[2], src[3]):
                R.put(r)
    ex = ["ex0", "ex1", "ex2", "ex3"]
    for j in range(4):
        ops += [sm_gen.vconv_bfp(ex[j], "dm%d" % j), sm_gen.push(ex[j]), sm_gen.flush()]
    for j in range(4):
        ops += [
            sm_gen.vmac_bfp("dm4", "dm%d" % j, ex[j], "ex4", A.CFG_B),
            P.push_conv("dm4"),
            P.flush_conv(),
        ]
    return ops


def add_scaled_items(pa, ps, pm):
    """moe16's add_scaled: sum[t][32] (pm) += (ah + al) (sh[t] + sl[t]), four bf16 MACs in that order; a the down
    block's accumulator ([4 row tiles][8 tokens][8], pa) and its bf16 limbs, sh / sl the scores' limbs (ps). A
    loop over token pairs, two tokens to a 64-lane accumulator; the scores move down two lanes a trip. Uses p1 p3
    p4 p5 for the row tiles."""
    tiles = ["p1", "p3", "p4", "p5"]
    setup = [
        movxm(A.CFG_BF, 828, True),
        movxm("r1", 0x3F80),
        k(M_T256, 10),
        k(M_T256H, 11),
        k("r2", 4),
        sm_gen.vlda_x("x9", ps, 0),
        sm_gen.vbcst16("x10", "r1"),
        sm_gen.vbcst16("x11", "r1"),
        k("m4", -256),
        *P.loop_setup("as", 4, KEY),
    ]
    for j, p in enumerate(tiles):
        setup += [
            P.mov_p(p, pa),
            *([k("m%d" % j, 256 * j), P.padd_m(p, "m%d" % j)] if j else []),
        ]
    L = ["x4", "x5", "x6", "x7"]
    ops = [sm_gen.vlda_x(x, p) for x, p in zip(L, tiles)]
    ops += [
        sm_gen.vshuffle("x8", "x4", "x5", M_T256),
        sm_gen.vshuffle("x0", "x4", "x5", M_T256H),
        sm_gen.vshuffle("x1", "x6", "x7", M_T256),
        sm_gen.vshuffle("x2", "x6", "x7", M_T256H),
        sm_gen.vmov_bm("bmll0", "x8"),
        sm_gen.vmov_bm("bmlh0", "x1"),
        sm_gen.vmov_bm("bmhl0", "x0"),
        sm_gen.vmov_bm("bmhh0", "x2"),
    ]
    ops += limbs_ops("y0", "y1", "dm0", "y5")
    ops += [sm_gen.vlda_bm(bm, pm) for bm in Q.bm4("dm1")]
    ops += [
        vextbcst16("x4", "x9", 0),
        vextbcst16("x5", "x9", 1),
        vextbcst16("x6", "x9", 8),
        vextbcst16("x7", "x9", 9),
        P.vshift("x9", "x9", "x9", "r2"),
    ]
    for a, s_ in (("y0", "y2"), ("y0", "y3"), ("y1", "y2"), ("y1", "y3")):
        ops += [sm_gen.vmac_yy("dm1", "dm1", a, s_, A.CFG_BF)]
    ops += [P.padd_m(pm, "m4")]
    ops += [sm_gen.vst_bm(bm, pm) for bm in Q.bm4("dm1")]
    body, late = Q.trim_loop(schedule(ops))
    return [*schedule(setup), P.Loop(body, "as"), *[[]] * late]


def mo_step_items(moe16=False):
    """mo_step(x, w, st, hp, cnt): moe16's step. The step machine's words first (they depend only on cnt), then a
    pending SwiGLU pair and its h tiles, the accumulator cleared on a pass's first column block, the block, and on
    the down pass add_scaled into the MoE sum. moe16's own: HF on every pending step and on the unit's last, PEND
    cleared the step after the last pair, STEP wraps to the next turn (DONE after the column's last), no WP
    """
    W = lambda n: 4 * AW[n] - 4 * AW["PASS"]  # noqa: E731  (p5 = cnt + PASS)
    ld = [k("m0", 4 * AW["PASS"]), P.mov_p("p5", "p4"), P.padd_m("p5", "m0")]
    ld += lda_word("r16", "p4", AW["STEP"], "dj0") + lda_word(
        "r22", "p4", AW["PEND"], "dj1"
    )
    for n, r in (
        ("PASS", "r17"),
        ("CB", "r18"),
        ("J", "r19"),
        ("NROWS", "r20"),
        ("LOCAL", "r21"),
        ("WP", "r23"),
    ):
        if not moe16 or n != "WP":
            ld += [A.lda_i(r, "p5", W(n))]
    if moe16:  # r9 HF, r10 TURN, r11 NTURN, r12 DONE
        ld += [A.lda_i("r9", "p4", 4 * AW["HF"]), A.lda_i("r12", "p4", 4 * AW["DONE"])]
        ld += lda_word("r10", "p4", AW["TURN"], "dj2") + lda_word(
            "r11", "p4", AW["NTURN"], "dj3"
        )
    a2, sel = P.a2, P.sel

    def pick(d, c, x, y):  # d = c ? x : y
        return [P.mov_p("r27", c), sel(d, x, y)]

    ops = [
        k("r0", 1),
        k("r30", 0),
        k("r1", 4),
        a2("lt", "r8", "r17", "r1"),  # gu
        k("r2", 22),
        a2("eq", "r3", "r18", "r2"),
        P.addi("r4", "r20", -1),
        a2("eq", "r5", "r19", "r4"),
        a2("and", "r3", "r3", "r5"),  # pass end
        k("r6", -1),
        a2("ashl", "r7", "r21", "r6"),  # q
        a2("and", "r28", "r21", "r0"),
        a2("xor", "r28", "r28", "r0"),
        a2("lt", "r29", "r7", "r22"),
        a2("ne", "r31", "r22", "r30"),
    ]
    if moe16:
        ops += [
            a2("and", "r5", "r31", "r28"),  # a pending step
            a2("and", "r29", "r29", "r5"),  # a SwiGLU pair
            a2("xor", "r4", "r29", "r5"),  # past the last one
            *pick("r6", "r4", "r30", "r22"),
            *pick("r9", "r5", "r0", "r9"),  # HF
        ]
    else:
        ops += [
            a2("and", "r29", "r29", "r31"),
            a2("and", "r29", "r29", "r28"),  # a SwiGLU pair
            P.addi("r4", "r22", -1),
            a2("eq", "r5", "r7", "r4"),
            a2("and", "r5", "r5", "r29"),  # the last one
            *pick("r6", "r5", "r30", "r22"),
        ]
    ops += [
        a2("and", "r2", "r8", "r3"),
        k("r1", 3),
        a2("eq", "r4", "r17", "r1"),
        k("r1", 6),
        a2("sub", "r4", "r1", "r4"),  # PASS_ROWS[p] / 2
        *pick("r6", "r2", "r4", "r6"),  # PEND
        a2("add", "r1", "r19", "r0"),
        a2("ge", "r2", "r1", "r20"),  # the column block's last row group
        *pick("r3", "r2", "r30", "r1"),  # J
        a2("add", "r4", "r18", "r0"),
        k("r5", 23),
        a2("ge", "r5", "r4", "r5"),
        *pick("r4", "r5", "r30", "r4"),
        a2("and", "r5", "r5", "r2"),  # the pass's end
        *pick("r4", "r2", "r4", "r18"),  # CB
        a2("add", "r24", "r21", "r0"),
        *pick("r24", "r5", "r30", "r24"),  # LOCAL
        a2("add", "r25", "r17", "r0"),
        k("r26", 5),
        a2("eq", "r26", "r25", "r26"),
        *pick("r25", "r26", "r30", "r25"),
        k("r26", 3),
        a2("eq", "r26", "r25", "r26"),
        a2("add", "r26", "r26", "r26"),
        k("r28", 12),
        a2("sub", "r26", "r28", "r26"),
        k("r28", 4),
        a2("lt", "r28", "r25", "r28"),
        k("r31", NRG_DN),
        *pick("r26", "r28", "r26", "r31"),
        *pick("r26", "r5", "r26", "r20"),  # NROWS
        *pick("r25", "r5", "r25", "r17"),  # PASS
    ]
    if moe16:
        ops += [
            k("r1", UNIT - 1),
            a2("eq", "r2", "r16", "r1"),  # the unit's last step
            a2("xor", "r5", "r8", "r0"),
            a2("and", "r5", "r5", "r2"),
            *pick("r9", "r5", "r0", "r9"),  # HF: down's token piece
            a2("add", "r16", "r16", "r0"),
            k("r1", UNIT),
            a2("ge", "r2", "r16", "r1"),
            *pick("r16", "r2", "r30", "r16"),  # STEP
            a2("add", "r10", "r10", "r2"),  # TURN
            a2("eq", "r5", "r10", "r11"),
            a2("and", "r5", "r5", "r2"),
            *pick("r12", "r5", "r0", "r12"),  # DONE
        ]
        ops += [P.st_i("r9", "p4", 4 * AW["HF"]), P.st_i("r12", "p4", 4 * AW["DONE"])]
        ops += st_word("r10", "p4", AW["TURN"], "dj2")
    else:
        ops += [a2("add", "r16", "r16", "r0"), a2("xor", "r23", "r23", "r0")]
    ops += st_word("r16", "p4", AW["STEP"], "dj0") + st_word(
        "r6", "p4", AW["PEND"], "dj1"
    )
    for n, r in (
        ("PASS", "r25"),
        ("CB", "r4"),
        ("J", "r3"),
        ("NROWS", "r26"),
        ("LOCAL", "r24"),
        ("WP", "r23"),
    ):
        if not moe16 or n != "WP":
            ops += [P.st_i(r, "p5", W(n))]
    # kept across the calls: r8 gu, r9 cb, r10 the accumulator, r11 clear it, r12 x, r13 w, r14 st, r15 the MoE
    # sum's row group j, p7 hp
    ops += [
        P.mov_p("r12", "p0"),
        P.mov_p("r13", "p1"),
        P.mov_p("r14", "p2"),
        P.mov_p("p7", "p3"),
        P.mov_p("r9", "r18"),
        k("r1", 10),
        a2("lshl", "r1", "r19", "r1"),
        k("r2", ST_T),
        *pick("r2", "r8", "r1", "r2"),
        a2("add", "r10", "r14", "r2"),
        a2("eq", "r2", "r18", "r30"),
        *pick("r11", "r8", "r2", "r0"),
        k("r2", ST_SUM),
        a2("add", "r15", "r14", "r2"),
        a2("add", "r15", "r15", "r1"),
    ]
    glu = [] if moe16 else [k("r1", 1), *st_word("r1", "p4", AW["HF"], "dj0")]
    glu += [
        k("r2", 11),
        a2("lshl", "r2", "r7", "r2"),
        P.movs("m0", "r2"),
        P.mov_p("p0", "p2"),
        P.padd_m("p0", "m0"),
        P.mov_p("p1", "p0"),
        k("m1", 1024),
        P.padd_m("p1", "m1"),
        k("m2", ST_H),
        P.padd_m("p2", "m2"),
    ]
    tiles = [
        P.mov_p("p0", "r14"),
        k("m0", ST_H),
        P.padd_m("p0", "m0"),
        P.mov_p("p2", "p7"),
    ]
    block = [
        P.mov_p("p0", "r12"),
        P.mov_p("p1", "r13"),
        P.mov_p("p2", "r10"),
        P.mov_p("r0", "r9"),
    ]
    scaled = [
        P.mov_p("p0", "r10"),
        P.mov_p("p2", "r15"),
        P.mov_p("p6", "r14"),
        k("m5", ST_SC),
        P.padd_m("p6", "m5"),
    ]
    return [
        *schedule(ld + ops),
        *br("jz r29", "ms_noglu"),
        *schedule(glu),
        *call("mx_b8_glu"),
        "mov crrnd, #12",
        *schedule(tiles + h_tiles_ops()),
        *lab("ms_noglu"),
        *br("jz r11", "ms_nozero"),
        *schedule([P.mov_p("p0", "r10")] + zero_kb("p0")),
        *lab("ms_nozero"),
        *schedule(block),
        *call("mx_b8_block"),
        *br("jnz r8", "ms_end"),
        *schedule(scaled),
        *add_scaled_items("p0", "p6", "p2"),
        *lab("ms_end"),
    ]


def mo_place_items(W=AW):
    """mo_place(hp, hb, hu, cnt): the core's h piece into row ROW of the column's, which goes on as hu (ar_copy)"""
    ops = lda_word("r1", "p3", W["ROW"], "dj0")
    ops += [
        k("r2", HP),
        P.a2("mul", "r3", "r1", "r2"),
        P.movs("m0", "r3"),
        P.mov_p("p4", "p1"),
        P.padd_m("p4", "m0"),
    ]
    ops += xcopy("p0", "p4", HP) + [P.mov_p("p0", "p1"), P.mov_p("p1", "p2")]
    return schedule(ops)


def mo_sflush_items():
    """mo_sflush(st, yb, j): the MoE sum's row group j, zeros for j = 23 (O's 24 row groups)"""
    return [
        *schedule([k("r1", NRG_DN), P.a2("lt", "r2", "r0", "r1")]),
        *br("jz r2", "sf_zero"),
        *schedule(kb_ptr("p0", "r0", "r3", "m0", ST_SUM) + xcopy("p0", "p1", 1024)),
        *br("j", "sf_end"),
        *lab("sf_zero"),
        *schedule(zero_kb("p1")),
        *lab("sf_end"),
    ]


AR_ARGS = {
    "ar_init": (1, [], 0),
    "ar_x": (3, [], 0),
    "ar_xd": (2, [], 0),
    "ar_ho": (3, [], 0),
    "ar_tok": (2, [], 0),
    "ar_dum": (1, [], 0),
    "ar_qzero": (1, [], 0),
    "ar_qpass": (1, [], 0),
    "ar_qblk": (4, [], 0),
    "ar_oblk": (3, [], 0),
    "ar_qflush": (2, [], 0),
    "mo_plan0": (3, [], 0),
    "mo_unit": (1, [], 0),
    "mo_next": (1, [], 0),
    "mo_pre": (1, [], 0),
    "mo_xin": (4, [], 0),
    "mo_step": (5, [], 0),
    "mo_place": (4, [], 0),
    "mo_sflush": (2, [], 0),
    "mo_readplan": (3, [], 0),
    "ar_copy": (2, [], 0),
}
AR_FUNCS = tuple(AR_ARGS)
AR_RND = ("mo_readplan", "mo_step")  # bf16 / bfp16 conversions
AR_TAIL = {
    "ar_qblk": "q41_b8_block",
    "ar_oblk": "q41_b8_block",
    "ar_qflush": "q41_b8_flush",
    "mo_plan0": "mo_readplan",
    "mo_xin": "mo_readplan",
    "mo_readplan": "ar_qzero",
    "ar_x": "ar_copy",
    "ar_ho": "ar_copy",
    "mo_place": "ar_copy",
}


def ar_items_of(f):
    return {
        "ar_init": ar_init_items,
        "ar_x": lambda: schedule(flip("p2", AW["XP"], "r1", "r2", "dj0")),
        "ar_copy": lambda: copy_loop("cp", "p0", "p1", CH),
        "ar_xd": lambda: schedule(flip("p1", AW["XP"], "r1", "r2", "dj0")),
        "ar_ho": ar_ho_items,
        "ar_tok": ar_tok_items,
        "ar_dum": lambda: schedule([k("r1", 0), P.st_i("r1", "p0", 0)]),
        "ar_qzero": lambda: zero_loop("qz", "p0", "r0"),
        "ar_qpass": ar_qpass_items,
        "ar_qblk": ar_qblk_items,
        "ar_oblk": ar_oblk_items,
        "ar_qflush": ar_qflush_items,
        "mo_plan0": mo_plan0_items,
        "mo_unit": mo_unit_items,
        "mo_next": mo_next_items,
        "mo_pre": mo_pre_items,
        "mo_xin": mo_xin_items,
        "mo_step": mo_step_items,
        "mo_place": mo_place_items,
        "mo_sflush": mo_sflush_items,
        "mo_readplan": lambda: read_plan_items("rp", "p0", "p1", "p2", "r0"),
    }[f]()


# ---------------------------------------------------------------- the drafter's array cores (draft_array.o)

# cnt words of drafter_npu_fused.py's array program
DW = dict(zip("XP WP NR R0 NH HOI COL ROW".split(), range(8)), K2=16)
DR_K = (2, 4, 7, 8, 10, 12, 15, 23, 24)  # words K2 on
# st, bytes: 12 accumulators of 1 KB | h bf16 [8][32] | the down sums [23 rg][1 KB]
DR_ST_H = 12 * 1024
DR_ST_SUM = DR_ST_H + 512
DR_HDUM = 7  # h-path dummies before the pair's 8 o chunks


def dr_gpass_items():
    """dr_gpass(cnt, p): the FFN pass's gate / up row groups, 8 8 8 6, their pairs, from 0"""
    ops = [
        k("r1", 3),
        P.a2("eq", "r2", "r0", "r1"),
        P.a2("add", "r2", "r2", "r2"),
        k("r3", 8),
        P.a2("sub", "r4", "r3", "r2"),
        k("r5", -1),
        P.a2("ashl", "r6", "r4", "r5"),
        k("r7", 0),
    ]
    ops += st_word("r4", "p0", DW["NR"], "dj0") + st_word("r6", "p0", DW["NH"], "dj1")
    return schedule(ops + st_word("r7", "p0", DW["R0"], "dj2"))


def dr_dblk_items():
    """dr_dblk(xc, w, st, cnt, j): q41_b8_block(xc, w, down sum j)"""
    ops = flip("p3", DW["WP"], "r4", "r5", "dj0")
    return schedule(ops + kb_ptr("p2", "r0", "r3", "m0", DR_ST_SUM))


def dr_sflush_items():
    """dr_sflush(st, yb, j): q41_b8_flush of down sum j; zeros for j = 23 (O's 24 row groups)"""
    return [
        *schedule([k("r1", NRG_DN), P.a2("lt", "r2", "r0", "r1")]),
        *br("jnz r2", "ds_sum"),
        *schedule(zero_kb("p1")),
        "ret lr",
        *[[]] * 5,
        *lab("ds_sum"),
        *schedule(kb_ptr("p0", "r0", "r3", "m0", DR_ST_SUM)),
    ]


def dr_glu_items():
    """dr_glu(st, hp, q): h = SiLU(gate) up of the pass's row-group pair q (accumulators 2q, 2q + 1) as bf16,
    then its two-limb tiles into hp"""
    ptrs = [
        P.mov_p("p5", "p1"),
        P.mov_p("p2", "p0"),
        k("m0", DR_ST_H),
        P.padd_m("p2", "m0"),
        k("r1", 11),
        P.a2("lshl", "r1", "r0", "r1"),
        P.movs("m1", "r1"),
        P.padd_m("p0", "m1"),
        P.mov_p("p1", "p0"),
        k("m2", 1024),
        P.padd_m("p1", "m2"),
        P.mov_p("p3", "p0"),
        P.mov_p("p4", "p1"),
        k("m3", 512),
        P.padd_m("p3", "m3"),
        P.padd_m("p4", "m3"),
    ]
    return [
        *schedule(ptrs),
        "mov s0, #7",
        "mov s1, #0",
        "mov crupsmode, #0",
        "mov crsrsmode, #0",
        *X.glu_items(silu=True),
        *schedule([P.mov_p("p0", "p2"), P.mov_p("p2", "p5")] + h_tiles_ops()),
    ]


DR_ARGS = {
    "dr_init": (1, [], 0),
    "dr_x": (3, [], 0),
    "dr_ho": (3, [], 0),
    "dr_dum": (1, [], 0),
    "dr_qzero": (1, [], 0),
    "dr_szero": (1, [], 0),
    "dr_qpass": (1, [], 0),
    "dr_gpass": (1, [], 0),
    "dr_qblk": (4, [], 0),
    "dr_oblk": (3, [], 0),
    "dr_dblk": (4, [], 0),
    "dr_qflush": (2, [], 0),
    "dr_sflush": (2, [], 0),
    "dr_glu": (2, [], 64 * (len(X.GLU_K) + 1)),
    "dr_place": (4, [], 0),
    "dr_copy": (2, [], 0),
}
DR_FUNCS = tuple(DR_ARGS)
DR_RND = ("dr_glu",)
DR_TAIL = {
    "dr_x": "dr_copy",
    "dr_ho": "dr_copy",
    "dr_place": "dr_copy",
    "dr_szero": "dr_qzero",
    "dr_qblk": "q41_b8_block",
    "dr_oblk": "q41_b8_block",
    "dr_dblk": "q41_b8_block",
    "dr_qflush": "q41_b8_flush",
    "dr_sflush": "q41_b8_flush",
}


def dr_items_of(f):
    return {
        "dr_init": lambda: ar_init_items(DW, DR_K),
        "dr_x": lambda: schedule(flip("p2", DW["XP"], "r1", "r2", "dj0")),
        "dr_ho": lambda: ar_ho_items(DW, DR_HDUM, 1 << 16, DR_ST_SUM),
        "dr_dum": lambda: schedule([k("r1", 0), P.st_i("r1", "p0", 0)]),
        "dr_qzero": lambda: zero_loop("qz", "p0", "r0"),
        "dr_szero": lambda: schedule(
            [k("m0", DR_ST_SUM), P.padd_m("p0", "m0"), k("r0", NRG_DN)]
        ),
        "dr_qpass": lambda: ar_qpass_items(DW),
        "dr_gpass": dr_gpass_items,
        "dr_qblk": lambda: ar_qblk_items(DW),
        "dr_oblk": lambda: ar_oblk_items(DW, DR_ST_SUM),
        "dr_dblk": dr_dblk_items,
        "dr_qflush": ar_qflush_items,
        "dr_sflush": dr_sflush_items,
        "dr_glu": dr_glu_items,
        "dr_place": lambda: mo_place_items(DW),
        "dr_copy": lambda: copy_loop("cp", "p0", "p1", CH),
    }[f]()


# ---------------------------------------------------------------- the drafters' LM head cores (draft_head.o)

HW = {
    "XP": 0,
    "WP": 1,
    "K2": 8,
}  # cnt words of drafter_npu_head.py's program; K2: the bounds from
HD_K = (9, 22, 23)
HD_NJ = 22  # accumulators, a chunk's row blocks


def hd_init_items():
    """hd_init(cnt): cnt cleared, then the loop bounds"""
    ops = [k("r1", 0), P.vbcst32("x0", "r1"), sm_gen.vst_x("x0", "p0", 0)]
    ops += [k("m0", 4 * HW["K2"]), P.mov_p("p1", "p0"), P.padd_m("p1", "m0")]
    for i, v in enumerate(HD_K):
        ops += [k("r%d" % (2 + i), v), P.st_p("r%d" % (2 + i), "p1")]
    return schedule(ops)


HD_ARGS = {
    "hd_init": (1, [], 0),
    "hd_zero": (1, [], 0),
    "hd_x": (3, [], 0),
    "hd_blk": (4, [], 0),
    "hd_flush": (2, [], 0),
    "hd_copy": (2, [], 0),
}
HD_FUNCS = tuple(HD_ARGS)
HD_TAIL = {
    "hd_x": "hd_copy",
    "hd_blk": "q41_b8_block",
    "hd_flush": "q41_b8_flush",
}


def hd_items_of(f):
    return {
        "hd_init": hd_init_items,
        "hd_zero": lambda: [*schedule([k("r0", HD_NJ)]), *zero_loop("hz", "p0", "r0")],
        "hd_x": lambda: schedule(flip("p2", HW["XP"], "r1", "r2", "dj0")),
        "hd_blk": lambda: schedule(
            flip("p3", HW["WP"], "r4", "r5", "dj0") + kb_ptr("p2", "r0", "r3", "m0")
        ),
        "hd_flush": ar_qflush_items,
        "hd_copy": lambda: copy_loop("cp", "p0", "p1", CH),
    }[f]()


# ---------------------------------------------------------------- the MoE test's cores (moe16.o)

# moe16_ctl's cs words: [48] start x; [52] plan read, [53] tokens in, [54] tokens expected, [55] round (p3 = cs + 192);
# [56 + c] column c's next transfer (p4 = cs + 224); per site: flags [4 c + site], experts [16 + ..] (p5 = cs + 64),
# row groups [32 + ..] (p6 = cs + 128)
MZ_S, MZ_N = 192, 224


def mz_reset_items():
    """moe16_reset(cnt, c, r): words 0-31 cleared, COL, ROW, NROWS = 12"""
    zero = [k("r2", 0), P.vbcst32("x0", "r2"), P.mov_p("p1", "p0")]
    ops = st_word("r0", "p0", AW["COL"], "dj0") + st_word("r1", "p0", AW["ROW"], "dj1")
    ops += [k("r3", 12), *st_word("r3", "p0", AW["NROWS"], "dj2")]
    return [
        *schedule(zero + [sm_gen.vst_x("x0", "p1") for _ in range(2)]),
        *schedule(ops),
    ]


def div5(d, x, t):
    """d = x / 5 for 0 <= x < 1024"""
    return [movxm(t, 205), P.a2("mul", d, x, t), k(t, -10), P.a2("ashl", d, d, t)]


def live_ops(d, src, t):
    """d = columns c with src[1 + c] > t"""
    ops = []
    for c in range(4):
        ops += [A.lda_i("r%d" % (28 + c % 2), src, 4 + 4 * c)]
        ops += [P.a2("lt", "r%d" % (28 + c % 2), t, "r%d" % (28 + c % 2))]
        ops += [P.a2("add", d, d, "r%d" % (28 + c % 2))] if c else [P.mov_p(d, "r28")]
    return ops


def mz_start_items():
    """moe16_start(pb, cs, c), moe16's start: transfer k = cs[56 + c] of the column's 5 pb[1 + c] (kind k % 5 of
    turn k / 5) on its site, expert pb[8 + 4 t + c] from its first row group"""
    a2 = P.a2
    ops = [k("r1", 2), a2("lshl", "r2", "r0", "r1"), P.movs("dj0", "r2")]
    ops += [P.mov_p("p4", "p1"), k("m0", MZ_N), P.padd_m("p4", "m0")]
    ops += [P.mov_p("p3", "p0"), k("m1", 4), P.padd_m("p3", "m1")]
    ops += [P.lda_j("r16", "p4", "dj0"), P.lda_j("r17", "p3", "dj0")]
    ops += [a2("lshl", "r19", "r17", "r1"), a2("add", "r19", "r19", "r17")]
    items = [
        *schedule(ops + [a2("ge", "r20", "r16", "r19")]),
        *br("jnz r20", "mz_skip"),
    ]
    ops = div5("r19", "r16", "r18")  # t
    ops += [
        a2("lshl", "r20", "r19", "r1"),
        a2("add", "r20", "r20", "r19"),
        a2("sub", "r20", "r16", "r20"),  # kind
        k("r22", 3),
        a2("ge", "r23", "r20", "r22"),
        a2("eq", "r24", "r20", "r1"),
        a2("sub", "r25", "r20", "r23"),
        a2("sub", "r25", "r25", "r24"),
        a2("sub", "r25", "r25", "r24"),  # site: 0 1 0 2 3
        k("r22", 12),
        a2("mul", "r26", "r20", "r22"),
        k("r22", 4),
        a2("eq", "r23", "r20", "r22"),
        a2("sub", "r26", "r26", "r23"),
        a2("sub", "r26", "r26", "r23"),  # row group: 0 12 24 36 46
        a2("lshl", "r25", "r25", "r1"),
        a2("lshl", "r3", "r2", "r1"),
        a2("add", "r25", "r25", "r3"),
        P.movs("dj1", "r25"),  # 4 (4 c + site)
        a2("lshl", "r24", "r19", "r22"),
        a2("add", "r24", "r24", "r2"),
        P.addi("r24", "r24", 32),
        P.movs("dj2", "r24"),
        P.lda_j("r17", "p0", "dj2"),  # the expert
        P.mov_p("p5", "p1"),
        k("m2", 64),
        P.padd_m("p5", "m2"),
        P.mov_p("p2", "p5"),
        P.padd_m("p2", "m2"),
        k("r18", 1),
        P.st_j("r18", "p1", "dj1"),
        P.st_j("r17", "p5", "dj1"),
        P.st_j("r26", "p2", "dj1"),
        P.addi("r16", "r16", 1),
        P.st_j("r16", "p4", "dj0"),
    ]
    return items + [*schedule(ops), *lab("mz_skip")]


def mz_ctl_items():
    """moe16_ctl(tb, pb, cs): the plan's head first (pb, then every column's transfers 0 and 1), then the columns'
    tokens: a round's last starts the next transfer of each column live in its turn, and x after turn t's last
    gate/up pass while turn t + 1 is live. Kept across moe16_start: p6 the plan, p7 cs, r11 the loop's count,
    r13 the round, r14 its turn, r15 its kind."""

    def state():  # p3 = cs + 192
        return [P.mov_p("p3", "p7"), k("m0", MZ_S), P.padd_m("p3", "m0")]

    def start():  # column r0
        return [
            *schedule([P.mov_p("p0", "p6"), P.mov_p("p1", "p7")]),
            *call("moe16_start"),
        ]

    head = [
        P.mov_p("p7", "p2"),
        k("r1", 0),
        P.vbcst32("x0", "r1"),
        sm_gen.vst_x("x0", "p2", 0),
    ]
    head += state() + [P.st_i("r1", "p3", 0), A.lda_i("r8", "p3", 16)]
    ret = br("j", "mz_end")  # the saved registers' restore
    items = [*schedule(head), *br("jnz r8", "mz_round")]
    # the plan's head: read from tb, copied to pb
    first = [P.mov_p("p6", "p0"), *xcopy("p0", "p1", 256), k("r1", 1), k("r2", 0)]
    first += [P.st_i("r1", "p3", 16), P.st_i("r2", "p3", 20), P.st_i("r2", "p3", 28)]
    first += live_ops("r9", "p6", "r2") + [P.st_i("r9", "p3", 24)]
    first += [P.a2("lt", "r10", "r2", "r9"), P.st_i("r10", "p3", 0)]
    items += schedule(first + [k("r11", 0)])
    # every column's transfers 0 and 1: start(r11 / 2), r11 = 0 .. 7
    items += [
        *lab("mz_first"),
        *schedule([k("r1", -1), P.a2("ashl", "r0", "r11", "r1")]),
        *start(),
    ]
    items += [
        *schedule([P.addi("r11", "r11", 1), k("r1", 8), P.a2("lt", "r1", "r11", "r1")])
    ]
    items += [*br("jnz r1", "mz_first"), *ret, *lab("mz_round")]
    tok = [A.lda_i("r1", "p3", 20), A.lda_i("r2", "p3", 24), P.addi("r1", "r1", 1)]
    tok += [P.st_i("r1", "p3", 20), P.a2("lt", "r3", "r1", "r2")]
    items += [*schedule(tok), *br("jz r3", "mz_go"), *ret, *lab("mz_go")]
    rnd = [P.mov_p("p6", "p1"), A.lda_i("r13", "p3", 28), *div5("r14", "r13", "r1")]
    rnd += [
        k("r1", 2),
        P.a2("lshl", "r15", "r14", "r1"),
        P.a2("add", "r15", "r15", "r14"),
    ]
    items += schedule(rnd + [P.a2("sub", "r15", "r13", "r15"), k("r11", 0)])
    # the columns r11 = 0 .. 3 live in turn t
    col = [P.mov_p("p0", "p6"), k("m0", 4), P.padd_m("p0", "m0"), k("r1", 2)]
    col += [
        P.a2("lshl", "r2", "r11", "r1"),
        P.movs("dj0", "r2"),
        P.lda_j("r16", "p0", "dj0"),
    ]
    items += [
        *lab("mz_col"),
        *schedule(col + [P.a2("lt", "r17", "r14", "r16"), P.mov_p("r0", "r11")]),
    ]
    items += [*br("jz r17", "mz_next"), *start(), *lab("mz_next")]
    items += [
        *schedule([P.addi("r11", "r11", 1), k("r1", 4), P.a2("lt", "r1", "r11", "r1")])
    ]
    items += br("jnz r1", "mz_col")
    end = state() + [k("r30", 0), P.addi("r1", "r14", 1), *live_ops("r2", "p6", "r1")]
    end += [k("r3", 3), P.a2("eq", "r3", "r15", "r3"), P.a2("lt", "r4", "r30", "r2")]
    end += [P.a2("and", "r3", "r3", "r4"), P.st_i("r3", "p3", 0)]
    end += [P.addi("r5", "r13", 1), P.st_i("r5", "p3", 28), P.st_i("r30", "p3", 20)]
    end += (
        div5("r6", "r5", "r7") + live_ops("r8", "p6", "r6") + [P.st_i("r8", "p3", 24)]
    )
    return items + schedule(end) + lab("mz_end")


MZ_ARGS = {
    "moe16_reset": (1, [], 0),
    "moe16_pre": (2, [], 0),
    "moe16_xin": (4, [], 0),
    "moe16_step": (5, [], 0),
    "moe16_place": (4, [], 0),
    "moe16_ctl_reset": (1, [], 0),
    "moe16_ctl": (3, [], 0),
    "moe16_start": (2, [], 0),
    "moe16_readplan": (3, [], 0),
    "moe16_zero": (1, [], 0),
    "moe16_copy": (2, [], 0),
}
MZ_FUNCS = tuple(MZ_ARGS)
MZ_RND = ("moe16_step",)  # moe16_xin's bf16 scores round as crRnd stands
MZ_TAIL = {
    "moe16_xin": "moe16_readplan",
    "moe16_readplan": "moe16_zero",
    "moe16_place": "moe16_copy",
}


def mz_function(f, grow=None, probe=False):
    """moe16.o's function f as assembler text"""
    return Q.function(
        f,
        mz_items_of(f),
        args=MZ_ARGS,
        key=KEY,
        rnd=f in MZ_RND,
        tail=MZ_TAIL.get(f),
        grow=grow,
        probe=probe,
    )


def mz_items_of(f):
    return {
        "moe16_reset": mz_reset_items,
        "moe16_pre": lambda: mo_pre_items(skip=False),
        "moe16_xin": lambda: mo_xin_items("moe16_copy"),
        "moe16_step": lambda: mo_step_items(moe16=True),
        "moe16_place": mo_place_items,
        "moe16_ctl_reset": lambda: schedule(
            [k("r1", 0), P.vbcst32("x0", "r1"), P.mov_p("p1", "p0")]
            + [sm_gen.vst_x("x0", "p1") for _ in range(4)]
        ),
        "moe16_ctl": mz_ctl_items,
        "moe16_start": mz_start_items,
        "moe16_readplan": lambda: read_plan_items("rp", "p0", "p1", "p2", "r0"),
        "moe16_zero": lambda: zero_loop("qz", "p0", "r0"),
        "moe16_copy": lambda: copy_loop("cp", "p0", "p1", CH),
    }[f]()


def tiles_model(pc):
    hs, ls = [], []
    for kt in range(16):
        hb, lb, _, _ = A.split(np.asarray(pc[64 * kt : 64 * kt + 64], np.float32))
        hs.append(hb)
        ls.append(lb)
    return np.concatenate(hs + ls)


def plan24_model(pc, lay):
    """moe16's plan (int32 [320]) from the logits piece"""
    lg = np.zeros(256, np.float32)
    for r in range(8):
        for e in range(32):
            lg[(e >> 3) * 64 + r * 8 + (e & 7)] = pc[(r & 3) * 64 + (r >> 2) * 32 + e]
    w = np.asarray(P.plan_model(lg, 32 * lay, 8), np.int64)
    T, u = int(w[0]), int(w[1])
    out = np.zeros(64 + 256, np.int64)
    out[0] = T
    for c in range(4):
        out[1 + c] = (u - c + 3) // 4 if u > c else 0
    out[5], out[6] = u, MAGIC
    out[PL_IDS : PL_IDS + 32] = w[P.IDS : P.IDS + 32]
    out[PL_SC:] = w[P.SCORES : P.SCORES + 256]
    return out.astype(np.int64) & 0xFFFFFFFF, T


def ct_msg_model(tb, cs):
    cs = list(cs)
    cs[:16] = [0] * 16

    def start(c):
        t = cs[24 + c]
        if t >= cs[20 + c]:
            return
        site = t & 1
        cs[2 * c + site] = 1
        cs[8 + 2 * c + site] = cs[32 + 4 * t + c]
        cs[24 + c] = t + 1

    if tb[6] == MAGIC:
        if tb[1] == QKV_KIND:
            return cs
        if cs[29]:
            cs[16] -= 1
            return cs
        cs[29] = 1
        T = tb[0]
        cs[28] = T
        for c in range(4):
            cs[20 + c] = tb[1 + c]
            cs[24 + c] = 0
        for s in range(32):
            cs[32 + s] = tb[PL_IDS + s]
        cs[16], cs[17] = 8 * T - 1, 8 * T
        for c in range(4):
            start(c)
            start(c)
        return cs
    cs[16] -= 1
    if (tb[0] & 0xFFFF0000) != TOKEN or not cs[29]:
        return cs
    start(tb[0] & 3)
    return cs


def run(items, regs, mem):
    A.run_items(L24Sim(mem, dict(regs, sp=0x1E000)), items)


def sim_tiles(seed=0):
    rng = np.random.default_rng(seed)
    pc = (rng.standard_normal(1024) * 3).astype(np.float32)
    mem = np.zeros(1 << 17, np.uint8)
    mem[0x1000 : 0x1000 + 4096] = pc.view(np.uint8)
    run(tiles_items(), dict(p0=0x1000, p1=0x3000), mem)
    return np.flatnonzero(mem[0x3000 : 0x3000 + 32 * 72] != tiles_model(pc))


def sim_small():
    bad = []
    mem = np.full(1 << 17, 0xAB, np.uint8)
    run(hqkv_items(), dict(p0=0x1000), mem)
    want = np.zeros(CH // 4, np.int64)
    want[1], want[6] = QKV_KIND, MAGIC
    if not np.array_equal(
        mem[0x1000 : 0x1000 + CH].view(np.uint32), want.astype(np.uint32)
    ):
        bad.append("pl24_hqkv")
    src = np.random.default_rng(1).integers(0, 256, CH, dtype=np.uint8)
    for n in (1024, CH):
        mem[0x4000 : 0x4000 + CH] = src
        run(copy_items(n), dict(p0=0x4000, p1=0x8000), mem)
        if not np.array_equal(mem[0x8000 : 0x8000 + n], src[:n]):
            bad.append("copy %d" % n)
    cs0 = np.random.default_rng(2).integers(0, 9, 64).astype(np.int64)
    mem[0x6000 : 0x6000 + 256] = cs0.astype(np.int32).view(np.uint8)
    run(ct_init_items(), dict(p0=0x6000, r0=7), mem)
    if list(mem[0x6000 : 0x6000 + 256].view(np.int32)) != [0] * 30 + [7] + [0] * 33:
        bad.append("ct24_init")
    mem[0x6000 : 0x6000 + 256] = cs0.astype(np.int32).view(np.uint8)
    run(ct_clear_items(), dict(p0=0x6000), mem)
    if list(mem[0x6000 : 0x6000 + 256].view(np.int32)) != [0] * 16 + list(cs0[16:]):
        bad.append("ct24_clear")
    return bad


def sim_ct_msg(seed=0):
    """a wave's messages through ct24_msg: the plan head, QKV heads, later heads, tokens"""
    rng = np.random.default_rng(seed)
    T = 3
    plan = np.zeros(64, np.int64)
    plan[0], plan[1:5], plan[6] = T, [3, 2, 2, 1], MAGIC
    plan[PL_IDS : PL_IDS + 32] = rng.integers(0, 32, 32)
    qkv = np.zeros(64, np.int64)
    qkv[1], qkv[6] = QKV_KIND, MAGIC
    msgs = [qkv, plan, plan] + [
        np.array([TOKEN | (u << 2) | c] + [0] * 63) for u in range(T) for c in range(4)
    ]
    msgs += [np.array([0x1234] + [0] * 63)]
    cs = [0] * 64
    mem = np.zeros(1 << 17, np.uint8)
    bad = []
    for i, tb in enumerate(msgs):
        mem[0x1000 : 0x1000 + 256] = (
            (np.asarray(tb, np.int64) & 0xFFFFFFFF).astype(np.uint32).view(np.uint8)
        )
        mem[0x2000 : 0x2000 + 256] = (
            (np.asarray(cs, np.int64) & 0xFFFFFFFF).astype(np.uint32).view(np.uint8)
        )
        run(ct_msg_items(), dict(p0=0x1000, p1=0x2000), mem)
        cs = ct_msg_model(list(np.asarray(tb, np.int64)), cs)
        got = list(mem[0x2000 : 0x2000 + 256].view(np.int32))
        if got != [int(np.int32(np.uint32(v & 0xFFFFFFFF))) for v in cs]:
            bad.append(i)
    return bad


def sim_plan24(seed=0, lay=3):
    rng = np.random.default_rng(seed)
    pc = (rng.standard_normal(256) * 2).astype(np.float32)
    mem = np.zeros(1 << 17, np.uint8)
    PC, PL, CN = 0x1000, 0x2000, 0x3000
    mem[PC : PC + 1024] = pc.view(np.uint8)
    mem[P.SIM_SYM[".Lpl_exp2"] :][: 4 * 257] = np.array(P.EXP2_Q27, np.uint32).view(
        np.uint8
    )
    mem[P.SIM_SYM[".Lpl_idx"] :][:128] = np.arange(32, dtype=np.uint32).view(np.uint8)
    run(plan24_items(), dict(p0=PC, p1=PL, p2=CN, r0=lay), mem)
    want, T = plan24_model(pc, lay)
    got = mem[PL : PL + 4 * 320].view(np.uint32).astype(np.int64)
    bad = list(np.flatnonzero(got != want))
    if int(mem[CN : CN + 4].view(np.int32)[0]) != T:
        bad.append("cnt")
    return bad


def sim_res_glue(seed=0):
    """res_init, res_h0, res_n1, res_n2, res_fwd, res_lgout, res_lg0, the word copies and res_bo"""
    rng = np.random.default_rng(seed)
    bad = []
    S, H, C, Y = 0x1000, 0x2000, 0x1E000, 0x1F000
    rnd = lambda n: rng.integers(0, 256, n, dtype=np.uint8)  # noqa: E731

    def check(name, items, regs, fill, at, want):
        mem = np.zeros(1 << 17, np.uint8)
        for a, v in fill:
            mem[a : a + len(v)] = v
        run(items, regs, mem)
        if not np.array_equal(mem[at : at + len(want)], want):
            bad.append(name)

    cnt = rnd(64)
    want = cnt.copy()
    want[36:40] = np.array([5], np.int32).view(np.uint8)
    check("res_init", res_init_items(), dict(p0=C, r0=5), [(C, cnt)], C, want)
    stg, h = rnd(1024), rnd(8192)
    for lay in (0, 3):
        cnt = np.zeros(64, np.uint8)
        cnt[36:40] = np.array([lay], np.int32).view(np.uint8)
        want = h.copy()
        if lay == 0:
            want[2048:3072] = stg
        regs = dict(p0=S, p1=H, p2=C, r0=2)
        check(
            "res_h0 %d" % lay,
            res_h0_items(),
            regs,
            [(S, stg), (H, h), (C, cnt)],
            H,
            want,
        )
    want = h.copy()
    want[5 * 1024 : 6 * 1024] = stg
    check("res_n2", res_n2_items(), dict(p0=S, p1=H, r0=5), [(S, stg), (H, h)], H, want)
    check(
        "res_n1",
        schedule(xcopy("p0", "p1", 1024)),
        dict(p0=S, p1=H),
        [(S, stg), (H, h)],
        H,
        stg,
    )
    yp = rnd(1024)
    check("res_fwd", res_fwd_items(), dict(p0=S, p1=H), [(S, yp), (H, h)], H, yp[512:])
    want = np.concatenate([yp[:512], np.zeros(1536, np.uint8)])
    check("res_lgout", res_lgout_items(), dict(p0=S, p1=H), [(S, yp), (H, h)], H, want)
    n2 = rnd(6144)
    bias = n2[2 * RD : 2 * RD + 64].view(np.uint16).astype(np.uint32) << 16
    want = np.tile(bias, 4).view(np.uint8)
    check(
        "res_lg0", res_lg0_items(), dict(p0=S, p1=Y), [(S, n2), (Y, h[:512])], Y, want
    )
    words = rnd(64)
    for name, at, to in (
        ("res_tfwd", C_T, 0),
        ("res_tget", 0, C_T),
        ("res_plan", 0, C_T),
    ):
        want = h[:64].copy()
        want[4 * to : 4 * to + 4] = words[4 * at : 4 * at + 4]
        check(
            name,
            word_items(at, to),
            dict(p0=S, p1=H),
            [(S, words), (H, h[:64])],
            H,
            want,
        )
    hf = (rng.standard_normal(4 * RD) * 4).astype(np.float32)
    bo = rng.standard_normal(RSTG).astype(np.float32)
    for kk in (0, 7, 10, 11, 12, 13):
        want = hf.reshape(4, RD).copy()
        d0 = RSTG * kk
        n = max(0, min(RSTG, RD - d0))
        want[:, d0 : d0 + n] = Q.hw_add(want[:, d0 : d0 + n], bo[:n])
        regs = dict(p0=S, p1=H, r0=kk)
        check(
            "res_bo %d" % kk,
            res_bo_items(),
            regs,
            [(S, bo.view(np.uint8)), (H, hf.view(np.uint8))],
            H,
            want.view(np.uint8).ravel(),
        )
    return bad


def rstd_model(h):
    """res_rstd: h f32 [4][2880] -> the rows' 1/rms"""
    h = np.asarray(h, np.float32).reshape(4, RD // 32, 32)
    out = []
    for t in range(4):
        s = np.zeros(32, np.float32)
        for i in range(RD // 32):
            hi = A.bf(h[t, i])
            lo = A.bf(A.hw_mac(h[t, i], hi, np.float32(1), -1.0))
            s = A.hw_mac(s, hi, hi)
            s = A.hw_mac(A.hw_mac(s, hi, lo), hi, lo)
        m = np.zeros(1, np.float32)
        for v in s:
            m = Q.hw_add(m, v)
        out.append(A.norm_scale_model(m, RD)[0])
    return np.array(out, np.float32)


def sim_rstd(seed=0):
    rng = np.random.default_rng(seed)
    h = rng.standard_normal((4, RD)).astype(np.float32)
    h[1] *= np.float32(1e-3)
    h[2] *= np.float32(300)
    h[3, ::7] = 0
    mem = np.zeros(1 << 17, np.uint8)
    H, C = 0x1000, 0x10000
    mem[H : H + 4 * ROW] = h.view(np.uint8).ravel()
    run(res_rstd_items(), dict(p0=H, p1=C, sp=0x1F000), mem)
    got = mem[C : C + 16].view(np.float32)
    want = rstd_model(h)
    return list(np.flatnonzero(got.view(np.uint32) != want.view(np.uint32)))


def normed_model(h, n, rs):
    """h rs n, f32 to ~2^-24: rs as bf16 limbs times n, then h's limbs times g's"""
    one = np.float32(1)
    rh = A.bf(rs)
    rl = A.bf(Q.hw_add(rs, -rh))
    g = A.hw_mac(A.hw_mul(n, rh), n, rl)
    gh = A.bf(g)
    gl = A.bf(A.hw_mac(g, gh, one, -1.0))
    hh = A.bf(h)
    hl = A.bf(A.hw_mac(h, hh, one, -1.0))
    x = A.hw_mac(A.hw_mul(hh, gh), hh, gl)
    return A.hw_mac(A.hw_mac(x, hl, gh), hl, gl)


def xrow_model(h, n, rs, k):
    """a row piece: h f32 [4][2880], n the 128 weights (f32 of bf16) at dims 128 k .., rs [4]"""
    out = np.zeros(512, np.float32)
    for t in range(4):
        for v in range(4):
            d0 = 128 * k + 32 * v
            if d0 >= RD:
                continue
            tmp = normed_model(
                h[t, d0 : d0 + 32], n[32 * v : 32 * v + 32], rs[t : t + 1]
            )
            for q in range(4):
                out[(4 * v + q) * 32 + 8 * t :][:8] = tmp[8 * q : 8 * q + 8]
    return out


def sim_xrow(seed=0):
    rng = np.random.default_rng(seed)
    h = (rng.standard_normal((4, RD)) * 3).astype(np.float32)
    n2 = A.bf(rng.standard_normal(3072).astype(np.float32) * 0.5)
    rs = np.array([0.37, 1.0, 2.5, 0.011], np.float32) * np.float32(1.01)
    H, N, C, XR = 0x1000, 0xC800, 0xE400, 0xE800
    bad = []
    for x2 in (0, 1):
        for kk in (0, 5, 21, 22):
            mem = np.zeros(1 << 17, np.uint8)
            mem[H : H + 4 * ROW] = h.view(np.uint8).ravel()
            mem[N : N + 6144] = sm_gen.bf16_bytes(n2)
            mem[C : C + 16] = rs.view(np.uint8)
            mem[XR : XR + 2048] = 0xA5
            run(xrow_items(x2), dict(p0=H, p1=N, p2=C, p3=XR, r0=kk), mem)
            at = 128 * kk if x2 else 128 * (kk % 4)
            want = xrow_model(h, np.pad(n2, (0, 128))[at : at + 128], rs, kk)
            got = mem[XR : XR + 2048].view(np.float32)
            if not np.array_equal(got.view(np.uint32), want.view(np.uint32)):
                bad.append(
                    (x2, kk, int((got.view(np.uint32) != want.view(np.uint32)).sum()))
                )
    return bad


def lg_model(h, n2, rs, w, lg, k):
    """res_lg: lg [4][32] += the 16 dims' bf16 limbs of RMSNorm 2 times the router stage w [16][32]"""
    v0, off = 32 * (k >> 1), 16 * (k & 1)
    out = np.array(lg, np.float32).copy()
    for t in range(4):
        xa = normed_model(h[t, v0 : v0 + 32], n2[v0 : v0 + 32], rs[t : t + 1])
        xh = A.bf(xa)
        xl = A.bf(A.hw_mac(xa, xh, np.float32(1), -1.0))
        a = out[t]
        for i in range(16):
            a = A.hw_mac(a, w[i], xh[off + i])
            a = A.hw_mac(a, w[i], xl[off + i])
        out[t] = a
    return out


def sim_lg(seed=0):
    rng = np.random.default_rng(seed)
    h = (rng.standard_normal((4, RD)) * 3).astype(np.float32)
    n2 = A.bf(rng.standard_normal(3072).astype(np.float32) * 0.5)
    rs = np.array([0.37, 1.0, 2.5, 0.011], np.float32) * np.float32(1.01)
    w = A.bf(rng.standard_normal((16, 32)).astype(np.float32) * 0.05).reshape(16, 32)
    lg = rng.standard_normal((4, 32)).astype(np.float32)
    H, N, C, W, LG = 0x1000, 0xC800, 0xE400, 0xE800, 0xEC00
    bad = []
    for kk in (0, 1, 7, 179):
        mem = np.zeros(1 << 17, np.uint8)
        mem[H : H + 4 * ROW] = h.view(np.uint8).ravel()
        mem[N : N + 6144] = sm_gen.bf16_bytes(n2)
        mem[C : C + 16] = rs.view(np.uint8)
        mem[W : W + 1024] = sm_gen.bf16_bytes(w.ravel())
        mem[LG : LG + 512] = lg.view(np.uint8).ravel()
        run(res_lg_items(), dict(p0=H, p1=N, p2=C, p3=W, p4=LG, r0=kk), mem)
        want = lg_model(h, n2, rs, w, lg, kk)
        got = mem[LG : LG + 512].view(np.float32).reshape(4, 32)
        if not np.array_equal(got.view(np.uint32), want.view(np.uint32)):
            bad.append((kk, int((got.view(np.uint32) != want.view(np.uint32)).sum())))
    return bad


NGRP = RD // 8  # 8-dim groups a row


def _f(i):
    return np.asarray(i, np.int64).astype(np.uint32).view(np.float32)


def _i(f):
    return np.asarray(f, np.float32).view(np.int32).astype(np.int64)


def magic_model(ge4):
    """mb, m2b of 32 lanes from 4 group exponents"""
    mb = np.repeat((np.asarray(ge4, np.int64) + 23) << 23 | 0x400000, 8)
    return mb, mb + (9 << 23)


def to_grid_model(v, ge4):
    """32 f32 as int32 multiples of their groups' grids (OVF out of range)"""
    mb, m2b = magic_model(ge4)
    th = Q.hw_add(v, _f(m2b))
    vh = Q.hw_add(th, -_f(m2b))
    tl = Q.hw_add(Q.hw_add(v, -vh), _f(mb))
    wrap = lambda x: (np.asarray(x, np.int64) + 2**31) % 2**32 - 2**31  # noqa: E731
    nh = wrap(_i(th) - m2b)
    n = wrap(np.clip(nh << 9, -(2**31), 2**31 - 1) + wrap(_i(tl) - mb))
    bad = ((wrap(_i(th) ^ m2b) >> 23) != 0) | (wrap(np.abs(nh)) >= (1 << 20) - 256)
    return np.where(bad, OVF, n)


def from_grid_model(n, ge4):
    mb, m2b = magic_model(ge4)
    n = np.asarray(n, np.int64)
    nh = n >> 9
    nl = n - (nh << 9)
    a = Q.hw_add(_f(m2b + nh), -_f(m2b))
    b = Q.hw_add(_f(mb + nl), -_f(mb))
    v = Q.hw_add(a, b)
    return np.where(n == OVF, np.uint32(0x7FC00000).view(np.float32), v)


def grid_model(h):
    """res_grid: h f32 [4][2880] -> (h as int32 on the grids, the grid exponents [4][360])"""
    h = np.asarray(h, np.float32).reshape(4, RD)
    e = _i(np.abs(h)) >> 23
    ge = np.zeros((4, NGRP), np.int64)
    out = np.zeros((4, RD), np.int64)
    for t in range(4):
        floor = e[t].max() - 24
        g = e[t].reshape(NGRP, 8).max(1) - 16
        ge[t] = np.clip(np.maximum(g, floor), 1, 220)
        for j in range(RD // 32):
            out[t, 32 * j : 32 * j + 32] = to_grid_model(
                h[t, 32 * j : 32 * j + 32], ge[t, 4 * j : 4 * j + 4]
            )
    return out, ge


def ungrid_model(n, ge):
    n = np.asarray(n, np.int64).reshape(4, RD)
    out = np.zeros((4, RD), np.float32)
    for t in range(4):
        for j in range(RD // 32):
            out[t, 32 * j : 32 * j + 32] = from_grid_model(
                n[t, 32 * j : 32 * j + 32], ge[t, 4 * j : 4 * j + 4]
            )
    return out


GADD_NRG = 24  # row groups of a partial piece


def gadd_model(yp, n, ge, k):
    """res_gadd / res_gaddc: n [4][2880] += rows 0-3 of the piece yp ([rows][32] f32) on the grids"""
    q = k % (4 * GADD_NRG)
    r, rg = q // GADD_NRG, q % GADD_NRG
    d0 = 128 * rg + 32 * r
    n = np.array(n, np.int64).reshape(4, RD)
    if d0 >= RD:
        return n
    for t in range(4):
        a = n[t, d0 : d0 + 32]
        b = to_grid_model(
            np.asarray(yp, np.float32).reshape(-1, 32)[t], ge[t, d0 // 8 : d0 // 8 + 4]
        )
        s = (a + b + 2**31) % 2**32 - 2**31
        n[t, d0 : d0 + 32] = np.where((a == OVF) | (b == OVF), OVF, s)
    return n


def grid_inputs(seed):
    """4 rows with a spread of magnitudes, zeros, and groups far below their row"""
    rng = np.random.default_rng(seed)
    h = (rng.standard_normal((4, RD)) * 3).astype(np.float32)
    h[1] *= np.float32(1e-3)
    h[2, :64] *= np.float32(1e-9)
    h[2, 64:72] = 0
    h[3, ::5] *= np.float32(2.0**12)
    return h


def sim_grid(seed=0):
    h = grid_inputs(seed)
    mem = np.zeros(1 << 17, np.uint8)
    H, G = 0x1000, 0xC800
    mem[H : H + 4 * ROW] = h.view(np.uint8).ravel()
    run(res_grid_items(), dict(p0=H, p1=G), mem)
    n, ge = grid_model(h)
    bad = []
    if not np.array_equal(mem[G : G + 4 * NGRP], ge.astype(np.uint8).ravel()):
        bad.append("ge")
    got = mem[H : H + 4 * ROW].view(np.int32).astype(np.int64)
    if not np.array_equal(got, n.ravel()):
        bad.append(("n", int((got != n.ravel()).sum())))
    return bad


def sim_ungrid(seed=0):
    h = grid_inputs(seed)
    n, ge = grid_model(h)
    n = n.copy()
    n[0, 5] = OVF
    n[3, 100:140] = n[3, 100:140] * 37 + 12345
    mem = np.zeros(1 << 17, np.uint8)
    H, G = 0x1000, 0xC800
    mem[H : H + 4 * ROW] = n.astype(np.int32).view(np.uint8).ravel()
    mem[G : G + 4 * NGRP] = ge.astype(np.uint8).ravel()
    run(res_ungrid_items(), dict(p0=H, p1=G), mem)
    want = ungrid_model(n, ge).view(np.uint32).ravel()
    got = mem[H : H + 4 * ROW].view(np.uint32)
    return list(np.flatnonzero(got != want)[:8])


def sim_gadd(seed=0):
    rng = np.random.default_rng(seed)
    h = grid_inputs(seed)
    n0, ge = grid_model(h)
    bad = []
    for kk in (0, 5, 23, 47, 70, 95, 96 + 22, 383):
        yp = (rng.standard_normal((8, 32)) * 2).astype(np.float32)
        yp[0, 3] = np.float32(3e7)  # past its grid: OVF
        yp[2, 9] = np.float32(-5e6)
        # |v / 2^9 G| at the range's edge
        q = kk % 96
        d0 = 128 * (q % 24) + 32 * (q // 24)
        if d0 < RD:
            g = np.ldexp(1.0, int(ge[1, d0 // 8]) - 127 + 9)
            edge = [(0xFFF00 + d) * sg * g for d in (-1, 0, 1) for sg in (1, -1)]
            yp[1, :6] = np.array(edge, np.float32)
        n = n0.copy()
        n[1, ::97] = OVF
        mem = np.zeros(1 << 17, np.uint8)
        YP, H, G = 0xE000, 0x1000, 0xC800
        mem[YP : YP + 1024] = yp.view(np.uint8).ravel()
        mem[H : H + 4 * ROW] = n.astype(np.int32).view(np.uint8).ravel()
        mem[G : G + 4 * NGRP] = ge.astype(np.uint8).ravel()
        run(res_gadd_items("ga"), dict(p0=YP, p1=H, p2=G, r0=kk), mem)
        want = gadd_model(yp, n, ge, kk).ravel()
        got = mem[H : H + 4 * ROW].view(np.int32).astype(np.int64)
        if not np.array_equal(got, want):
            bad.append((kk, int((got != want).sum())))
    return bad


def sim_div2880(ms):
    """div2880_ops on the simulator for each m (f32) -> the indices whose result is not m / 2880 rounded once (or 0
    below the normal range)"""
    K = P.Pool(["r%d" % i for i in range(2, 16)])
    ops = div2880_ops(
        K,
        "r16",
        "r17",
        ["r20", "r21", "r22", "r23", "r24", "r25", "r26", "r28", "r29", "r30", "r31"],
    )
    items = schedule(K.setup() + [P.lda_p("r16", "p0")] + ops + [P.st_p("r17", "p1")])
    bad = []
    for i, m in enumerate(np.asarray(ms, np.float32)):
        mem = np.zeros(1 << 17, np.uint8)
        mem[0x1000:0x1004] = np.array([m], np.float32).view(np.uint8)
        run(items, dict(p0=0x1000, p1=0x2000), mem)
        want = np.float32(np.float64(m) / 2880)
        want = np.float32(0) if want < np.float32(2.0**-126) else want
        if mem[0x2000:0x2004].view(np.float32)[0] != want:
            bad.append(i)
    return bad


# the array cores' functions as numpy on byte buffers, line for line the C++ they replace

AR_BUFS = {
    "x": CH,
    "xc": CH,
    "w": 2560,
    "st": ST_SUM + NRG_DN * 1024,
    "hp": HP,
    "hb": 4 * HP,
}
AR_BUFS.update({"hu": 4 * HP, "yb": 1024, "cnt": 256})
AR_USE = {
    "ar_init": "cnt",
    "ar_x": "x xc cnt",
    "ar_xd": "x cnt",
    "ar_ho": "x st cnt",
    "ar_tok": "hu cnt",
    "ar_dum": "hu",
    "ar_qzero": "st",
    "ar_qpass": "cnt",
    "ar_qblk": "xc w st cnt",
    "ar_oblk": "st w cnt",
    "ar_qflush": "st yb",
    "mo_plan0": "x st cnt",
    "mo_unit": "cnt",
    "mo_next": "cnt",
    "mo_pre": "cnt",
    "mo_xin": "x xc st cnt",
    "mo_step": "xc w st hp cnt",
    "mo_place": "hp hb hu cnt",
    "mo_sflush": "st yb",
}


def ar_flush_model(acc):
    """q41_b8_flush: y[t][8 j + c] = acc[j][t][c]"""
    return np.asarray(acc, np.float32).reshape(4, 8, 8).transpose(1, 0, 2).reshape(-1)


def h_tiles_model(h):
    """h bf16 bits [8][32] -> the 4 column tiles' hi limbs, then their lo limbs"""
    f = sm_gen.bytes_bf16(np.asarray(h, np.uint16).view(np.uint8)).reshape(8, 32)
    his, los = [], []
    for j in range(4):
        hb, lb, _, _ = A.split(f[:, 8 * j : 8 * j + 8].reshape(-1))
        his.append(hb)
        los.append(lb)
    return np.concatenate(his + los)


def add_scaled_model(acc, sh, sl, s):
    acc, s = np.asarray(acc, np.float32).reshape(4, 8, 8), np.array(
        s, np.float32
    ).reshape(8, 32)
    one = np.float32(1)
    for t in range(8):
        a = acc[:, t, :].reshape(-1)
        ah = A.bf(a)
        al = A.bf(A.hw_mac(a, ah, one, -1.0))
        o = s[t]
        for x, y in ((ah, sh[t]), (ah, sl[t]), (al, sh[t]), (al, sl[t])):
            o = A.hw_mac(o, x, np.float32(y))
        s[t] = o
    return s.reshape(-1)


def ar_model(f, b, sc=()):
    """f on the buffers b (name -> uint8 arrays, changed in place), scalars sc"""
    cnt, st = b["cnt"].view(np.int32), b["st"].view(np.float32)
    W = lambda n: int(cnt[AW[n]])  # noqa: E731
    acc = lambda off: st[off // 4 : off // 4 + 256]  # noqa: E731

    def read_plan():
        pl, ps = b["x"].view(np.int32), b["x"].view(np.float32)[PL_SC:]
        c, t = W("COL"), W("TURN")
        cnt[AW["NTURN"]] = pl[1 + c]
        v = ps[(4 * t + c) * 8 : (4 * t + c) * 8 + 8]
        sh = A.bf(v)
        sl = A.bf(Q.hw_add(v, -sh))
        b["st"][ST_SC : ST_SC + 32] = sm_gen.bf16_bytes(np.concatenate([sh, sl]))
        if t == 0:
            st[ST_SUM // 4 :] = 0

    if f == "ar_init":
        lay, c, r = sc
        if lay == 0:
            cnt[:] = 0
        cnt[AW["COL"]], cnt[AW["ROW"]], cnt[AW["HOI"]] = c, r, 0
        cnt[AW["K2"] : AW["K2"] + len(AR_K)] = AR_K
    elif f in ("ar_x", "ar_xd"):
        if f == "ar_x":
            b["xc"][:] = b["x"]
        cnt[AW["XP"]] ^= 1
    elif f == "ar_ho":
        i = W("HOI")
        cnt[AW["HOI"]] += 1
        if 12 <= i < 20:
            b["st"][ST_SUM + (i - 12) * CH : ST_SUM + (i - 11) * CH] = b["x"]
        cnt[AW["XP"]] ^= 1
    elif f == "ar_tok":
        hu = b["hu"].view(np.int32)
        hu[0], hu[1], hu[6] = TOKEN | W("COL"), W("UIDX"), 0
    elif f == "ar_dum":
        b["hu"].view(np.int32)[0] = 0
    elif f == "ar_qzero":
        st[: sc[0] * 256] = 0
    elif f == "ar_qpass":
        cnt[AW["NR"]], cnt[AW["R0"]] = (3, 3, 2, 2)[sc[0]], (0, 3, 6, 8)[sc[0]]
    elif f in ("ar_qblk", "ar_oblk"):
        if f == "ar_qblk":
            xt, j = b["xc"], W("R0") + sc[0]
        else:
            xt, j = b["st"][ST_SUM + sc[1] * CH : ST_SUM + (sc[1] + 1) * CH], sc[0]
        acc(1024 * j)[:] = Q.model(b["w"][None], xt[None], acc(1024 * j))
        cnt[AW["WP"]] ^= 1
    elif f == "ar_qflush":
        b["yb"].view(np.float32)[:] = ar_flush_model(acc(1024 * sc[0]))
    elif f == "mo_plan0":
        cnt[AW["TALL"]] = b["x"].view(np.int32)[0]
        cnt[AW["TURN"]] = cnt[AW["UIDX"]] = 0
        read_plan()
        cnt[AW["SKIP"]] = 1
        cnt[AW["XP"]] ^= 1
    elif f == "mo_unit":
        cnt[AW["LIVE"]] = W("TURN") < W("NTURN")
        for n in ("STEP", "PASS", "CB", "J", "LOCAL", "PEND", "HDR"):
            cnt[AW[n]] = 0
        cnt[AW["NROWS"]] = 12
    elif f == "mo_next":
        cnt[AW["TURN"]] += 1
        cnt[AW["UIDX"]] += 1
    elif f == "mo_pre":
        cnt[: AW["DONE"]] = 0
        need = W("J") == 0
        plan = need and W("CB") == 0 and W("PASS") < 4
        if plan and W("SKIP"):
            plan, cnt[AW["SKIP"]] = False, 0
        if not need:
            cnt[AW["CX"]] = W("XP") ^ 1
            return
        xp = W("XP")
        cnt[AW["XA1"] if xp else AW["XA0"]] = 1
        if plan:
            cnt[AW["XB0"] if xp else AW["XB1"]] = 1
            cnt[AW["HDR"]] = 1
            cnt[AW["CX"]] = xp ^ 1
        else:
            cnt[AW["CX"]], cnt[AW["XP"]] = xp, xp ^ 1
    elif f == "mo_xin":
        if not W("HDR"):
            b["xc"][:] = b["x"]
            return
        cnt[AW["HDR"]] = 0
        if W("STEP") == 0:
            read_plan()
    elif f == "mo_step":
        s, p, cb, j, n, local = (W(k_) for k_ in "STEP PASS CB J NROWS LOCAL".split())
        gu, pass_end = p < 4, cb == 22 and j == n - 1
        a = acc(1024 * j) if gu else acc(ST_T)
        npend = W("PEND")
        if npend and local % 2 == 0 and local // 2 < npend:
            q = local // 2
            h = X.glu_model(acc(2048 * q), acc(2048 * q + 1024))
            b["st"][ST_H : ST_H + 512] = np.asarray(h, np.uint16).view(np.uint8)
            b["hp"][:] = h_tiles_model(h)
            cnt[AW["HF"]] = 1
            if q == npend - 1:
                cnt[AW["PEND"]] = 0
        if gu:
            if cb == 0:
                a[:] = 0
            a[:] = X.model(b["w"], b["xc"], a, cb)
            if pass_end:
                cnt[AW["PEND"]] = (12, 12, 12, 10)[p] // 2
        else:
            a[:] = 0
            a[:] = X.model(b["w"], b["xc"], a, cb)
            scb = b["st"][ST_SC : ST_SC + 32]
            sh, sl = sm_gen.bytes_bf16(scb[:16]), sm_gen.bytes_bf16(scb[16:])
            m = acc(ST_SUM + 1024 * j)
            m[:] = add_scaled_model(a, sh, sl, m)
        cnt[AW["LOCAL"]] = local + 1
        if j + 1 < n:
            cnt[AW["J"]] = j + 1
        else:
            cnt[AW["J"]] = 0
            if cb + 1 < 23:
                cnt[AW["CB"]] = cb + 1
            else:
                cnt[AW["CB"]] = cnt[AW["LOCAL"]] = 0
                nxt = 0 if p + 1 == 5 else p + 1
                cnt[AW["PASS"]] = nxt
                cnt[AW["NROWS"]] = (12, 12, 12, 10)[nxt] if nxt < 4 else NRG_DN
        cnt[AW["STEP"]] = s + 1
        cnt[AW["WP"]] ^= 1
    elif f == "mo_place":
        r = W("ROW")
        b["hb"][r * HP : (r + 1) * HP] = b["hp"]
        b["hu"][:] = b["hb"]
    elif f == "mo_sflush":
        j = sc[0]
        y = b["yb"].view(np.float32)
        y[:] = acc(ST_SUM + 1024 * j) if j < NRG_DN else 0


AR_AT = {
    "x": 0x1000,
    "xc": 0x2000,
    "w": 0x3000,
    "st": 0x4000,
    "hp": 0xE000,
    "hb": 0xE400,
}
AR_AT.update(
    {
        "hu": 0xED00,
        "yb": 0xF600,
        "cnt": 0xFA00,
        "tb": 0xFB00,
        "pb": 0xFC00,
        "cs": 0xFD00,
    }
)


def ar_calls():
    """the called functions' models on an L24Sim"""

    def f32(sim, p, n=256):
        a = int(sim.get(p))
        return sim.mem[a : a + 4 * n].view(np.float32)

    def blk(sim):
        a = int(sim.get("p0"))
        x = sim.mem[a : a + CH]
        w = sim.mem[int(sim.get("p1")) : int(sim.get("p1")) + 2560]
        acc = f32(sim, "p2")
        acc[:] = X.model(w, x, acc.copy(), int(sim.get("r0")) & 0xFFFFFFFF)

    def glu(sim):
        y = X.glu_model(f32(sim, "p0").copy(), f32(sim, "p1").copy())
        a = int(sim.get("p2"))
        sim.mem[a : a + 512] = np.asarray(y, np.uint16).view(np.uint8)

    def qblk(sim):
        a = int(sim.get("p0"))
        w = sim.mem[int(sim.get("p1")) : int(sim.get("p1")) + 2560]
        acc = f32(sim, "p2")
        acc[:] = Q.model(w[None], sim.mem[a : a + CH][None], acc.copy())

    def qflush(sim):
        y = ar_flush_model(f32(sim, "p0"))
        a = int(sim.get("p1"))
        sim.mem[a : a + 1024] = y.view(np.uint8)

    return {
        "mx_b8_block": blk,
        "mx_b8_glu": glu,
        "q41_b8_block": qblk,
        "q41_b8_flush": qflush,
    }


def ar_inputs(rng, f, words=None):
    """buffers for f: random bytes, sane blocks and values where they are read as numbers; cnt words as given"""
    b = {n: rng.integers(0, 256, m, dtype=np.uint8) for n, m in AR_BUFS.items()}

    def xchunk():
        xt = np.zeros(CH, np.uint8)
        for t in range(32):
            e = rng.integers(115, 125, 8, dtype=np.uint8)
            m = rng.integers(-128, 128, 64).astype(np.int8)
            xt[72 * t : 72 * t + 72] = np.concatenate(
                [e[:, None], m.view(np.uint8).reshape(8, 8)], axis=1
            ).reshape(-1)
        return xt

    b["x"], b["xc"] = xchunk(), xchunk()
    b["st"] = (
        (rng.standard_normal(len(b["st"]) // 4) * 2).astype(np.float32).view(np.uint8)
    )
    if f == "ar_oblk":  # the o chunks are x chunks
        for k_ in range(8):
            b["st"][ST_SUM + k_ * CH : ST_SUM + (k_ + 1) * CH] = xchunk()
    b["st"][ST_SC : ST_SC + 32] = sm_gen.bf16_bytes(rng.standard_normal(16) * 0.3)
    w = b["w"]
    if f in ("ar_qblk", "ar_oblk"):
        w[:512] = sm_gen.bf16_bytes(rng.standard_normal(256) * 0.01)
    else:
        w[:128] = rng.integers(110, 130, 128, dtype=np.uint8)
        w[128:192] = sm_gen.bf16_bytes(rng.standard_normal(32))
    pl = b["x"].view(np.int32)
    if f in ("mo_plan0", "mo_xin"):
        pl[:64] = rng.integers(0, 6, 64)
        pl[PL_SC : PL_SC + 256] = (
            (rng.standard_normal(256) * 0.3).astype(np.float32).view(np.int32)
        )
    cnt = np.zeros(64, np.int32)
    cnt[AW["COL"]], cnt[AW["ROW"]] = rng.integers(0, 4), rng.integers(0, 4)
    cnt[AW["K2"] : AW["K2"] + len(AR_K)] = AR_K
    cnt[: AW["DONE"]] = rng.integers(0, 2, AW["DONE"])
    for n in ("XP", "WP", "SKIP", "HDR", "HF"):
        cnt[AW[n]] = rng.integers(0, 2)
    cnt[AW["TURN"]], cnt[AW["NTURN"]], cnt[AW["UIDX"]] = rng.integers(0, 4, 3)
    cnt[AW["R0"]] = rng.integers(0, 9)
    cnt[AW["HOI"]] = rng.integers(0, 24)
    for n, v in (words or {}).items():
        cnt[AW[n]] = v
    b["cnt"] = cnt.view(np.uint8).copy()
    return b


def step_state(b, p, cb, j, local, pend, step=3):
    cnt = b["cnt"].view(np.int32)
    n = (12, 12, 12, 10)[p] if p < 4 else NRG_DN
    for k_, v in zip(
        "PASS CB J NROWS LOCAL PEND STEP".split(), (p, cb, j, n, local, pend, step)
    ):
        cnt[AW[k_]] = v


def sim_array(f, b, sc=(), core="array"):
    """f's items on the simulator (and its tail function's model) -> the buffers after"""
    items_of, args, tail, use_of, bufs = CORES[core]
    mem = np.zeros(1 << 17, np.uint8)
    for n in bufs:
        mem[AR_AT[n] : AR_AT[n] + bufs[n]] = b[n]
    use = use_of[f].split()
    regs = {"p%d" % i: AR_AT[n] for i, n in enumerate(use)}
    regs.update({"r%d" % i: int(v) for i, v in enumerate(sc)})
    # s0 / s1: the shifts the SwiGLU's text sets
    sim = L24Sim(mem, dict(regs, sp=0x1E000, s0=7, s1=0))
    sim.calls = ar_calls()

    def run(g):  # g, then its tail while it ends in one
        while A.run_items(sim, items_of(g)) and g in tail:
            g = tail[g]
            if g not in args:
                return sim.calls[g](sim)

    for g in args:
        sim.calls.setdefault(g, lambda s, g=g: run(g))
    run(f)
    return {n: mem[AR_AT[n] : AR_AT[n] + bufs[n]].copy() for n in bufs}


AR_CASES = [  # (function, scalars, cnt words)
    ("ar_init", (0, 2, 3), {}),
    ("ar_init", (5, 1, 0), {}),
    ("ar_x", (), {}),
    ("ar_xd", (), {}),
    ("ar_ho", (), {"HOI": 3}),
    ("ar_ho", (), {"HOI": 12}),
    ("ar_ho", (), {"HOI": 19}),
    ("ar_ho", (), {"HOI": 20}),
    ("ar_tok", (), {}),
    ("ar_dum", (), {}),
    ("ar_qzero", (10,), {}),
    ("ar_qzero", (12,), {}),
    ("ar_qpass", (0,), {}),
    ("ar_qpass", (1,), {}),
    ("ar_qpass", (2,), {}),
    ("ar_qpass", (3,), {}),
    ("ar_qblk", (1,), {}),
    ("ar_oblk", (5, 3), {}),
    ("ar_qflush", (4,), {}),
    ("mo_plan0", (), {}),
    ("mo_unit", (), {"TURN": 1, "NTURN": 3}),
    ("mo_unit", (), {"TURN": 3, "NTURN": 3}),
    ("mo_next", (), {}),
    ("mo_pre", (), {"J": 0, "CB": 0, "PASS": 1, "SKIP": 0, "XP": 0}),
    ("mo_pre", (), {"J": 0, "CB": 0, "PASS": 1, "SKIP": 0, "XP": 1}),
    ("mo_pre", (), {"J": 0, "CB": 0, "PASS": 0, "SKIP": 1, "XP": 1}),
    ("mo_pre", (), {"J": 0, "CB": 4, "PASS": 2, "SKIP": 1, "XP": 0}),
    ("mo_pre", (), {"J": 0, "CB": 0, "PASS": 4, "SKIP": 0, "XP": 1}),
    ("mo_pre", (), {"J": 5, "CB": 0, "PASS": 0, "SKIP": 1, "XP": 0}),
    ("mo_xin", (), {"HDR": 0}),
    ("mo_xin", (), {"HDR": 1, "STEP": 0, "TURN": 0}),
    ("mo_xin", (), {"HDR": 1, "STEP": 0, "TURN": 2}),
    ("mo_xin", (), {"HDR": 1, "STEP": 7, "TURN": 2}),
    ("mo_place", (), {}),
    ("mo_sflush", (5,), {}),
    ("mo_sflush", (23,), {}),
]
# mo_step from (PASS, CB, J, LOCAL, PEND): a pass's first block, a middle one, a pass's end, a SwiGLU pair and
# the last one, the down pass and its end
STEP_CASES = [
    (0, 0, 0, 0, 0),
    (2, 5, 3, 7, 0),
    (0, 22, 11, 0, 0),
    (1, 0, 2, 2, 6),
    (3, 0, 9, 8, 5),
    (1, 0, 1, 1, 6),
    (4, 0, 0, 0, 0),
    (4, 7, 13, 0, 0),
    (4, 22, 22, 0, 0),
]


def sim_array_all(seed=0):
    """every case (some several times, over random cnt words) -> the failing ones"""
    bad = []
    rng = np.random.default_rng(seed)
    cases = [(f, sc, w, None) for f, sc, w in AR_CASES for _ in range(3)]
    cases += [("mo_step", (), {}, s) for s in STEP_CASES]
    for f, sc, w, state in cases:
        b = ar_inputs(rng, f, w)
        if state:
            step_state(b, *state)
        want = {n: v.copy() for n, v in b.items()}
        ar_model(f, want, sc)
        got = sim_array(f, b, sc)
        diff = [n for n in AR_BUFS if not np.array_equal(got[n], want[n])]
        if diff:
            bad.append((f, sc, w, state, diff))
    return bad


# the drafter's array cores' functions, the same way

DR_BUFS = dict(AR_BUFS, st=DR_ST_SUM + NRG_DN * 1024)
DR_USE = {
    "dr_init": "cnt",
    "dr_x": "x xc cnt",
    "dr_ho": "x st cnt",
    "dr_dum": "hu",
    "dr_qzero": "st",
    "dr_szero": "st",
    "dr_qpass": "cnt",
    "dr_gpass": "cnt",
    "dr_qblk": "xc w st cnt",
    "dr_oblk": "st w cnt",
    "dr_dblk": "xc w st cnt",
    "dr_qflush": "st yb",
    "dr_sflush": "st yb",
    "dr_glu": "st hp",
    "dr_place": "hp hb hu cnt",
}


def dr_model(f, b, sc=()):
    """f on the buffers b (name -> uint8 arrays, changed in place), scalars sc"""
    cnt, st = b["cnt"].view(np.int32), b["st"].view(np.float32)
    W = lambda n: int(cnt[DW[n]])  # noqa: E731
    acc = lambda off: st[off // 4 : off // 4 + 256]  # noqa: E731

    def block(xt, off):
        acc(off)[:] = Q.model(b["w"][None], xt[None], acc(off))
        cnt[DW["WP"]] ^= 1

    if f == "dr_init":
        lay, c, r = sc
        if lay == 0:
            cnt[:] = 0
        cnt[DW["COL"]], cnt[DW["ROW"]], cnt[DW["HOI"]] = c, r, 0
        cnt[DW["K2"] : DW["K2"] + len(DR_K)] = DR_K
    elif f == "dr_x":
        b["xc"][:] = b["x"]
        cnt[DW["XP"]] ^= 1
    elif f == "dr_ho":
        i = W("HOI")
        cnt[DW["HOI"]] += 1
        if i >= DR_HDUM:
            at = DR_ST_SUM + (i - DR_HDUM) * CH
            b["st"][at : at + CH] = b["x"]
        cnt[DW["XP"]] ^= 1
    elif f == "dr_dum":
        b["hu"].view(np.int32)[0] = 0
    elif f == "dr_qzero":
        st[: sc[0] * 256] = 0
    elif f == "dr_szero":
        st[DR_ST_SUM // 4 :] = 0
    elif f == "dr_qpass":
        cnt[DW["NR"]], cnt[DW["R0"]] = (3, 3, 2, 2)[sc[0]], (0, 3, 6, 8)[sc[0]]
    elif f == "dr_gpass":
        nr = (8, 8, 8, 6)[sc[0]]
        cnt[DW["NR"]], cnt[DW["NH"]], cnt[DW["R0"]] = nr, nr // 2, 0
    elif f == "dr_qblk":
        block(b["xc"], 1024 * (W("R0") + sc[0]))
    elif f == "dr_oblk":
        at = DR_ST_SUM + sc[1] * CH
        block(b["st"][at : at + CH].copy(), 1024 * sc[0])
    elif f == "dr_dblk":
        block(b["xc"], DR_ST_SUM + 1024 * sc[0])
    elif f == "dr_qflush":
        b["yb"].view(np.float32)[:] = ar_flush_model(acc(1024 * sc[0]))
    elif f == "dr_sflush":
        j = sc[0]
        y = b["yb"].view(np.float32)
        y[:] = ar_flush_model(acc(DR_ST_SUM + 1024 * j)) if j < NRG_DN else 0
    elif f == "dr_glu":
        q = sc[0]
        h = X.glu_model(
            acc(2048 * q),
            acc(2048 * q + 1024),
            silu=True,
            mac=lambda c, a, b_: A.hw_mac(c, a, b_),
            msc=lambda c, a, b_: A.hw_mac(c, a, b_, -1.0),
        )
        b["st"][DR_ST_H : DR_ST_H + 512] = np.asarray(h, np.uint16).view(np.uint8)
        b["hp"][:] = h_tiles_model(h)
    elif f == "dr_place":
        r = W("ROW")
        b["hb"][r * HP : (r + 1) * HP] = b["hp"]
        b["hu"][:] = b["hb"]


def dr_inputs(rng, f, words=None):
    """ar_inputs' buffers for draft_array: its st and cnt words"""
    b = ar_inputs(rng, "ar_oblk" if f == "dr_oblk" else "ar_qblk")
    o = b["st"][ST_SUM : ST_SUM + 8 * CH].copy()
    b["st"] = b["st"][: DR_BUFS["st"]].copy()
    if f == "dr_oblk":  # the o chunks where draft_array keeps them
        b["st"][DR_ST_SUM : DR_ST_SUM + 8 * CH] = o
    cnt = np.zeros(64, np.int32)
    cnt[DW["COL"]], cnt[DW["ROW"]] = rng.integers(0, 4), rng.integers(0, 4)
    cnt[DW["K2"] : DW["K2"] + len(DR_K)] = DR_K
    cnt[DW["XP"]], cnt[DW["WP"]] = rng.integers(0, 2, 2)
    cnt[DW["R0"]], cnt[DW["HOI"]] = rng.integers(0, 9), rng.integers(0, 16)
    for n, v in (words or {}).items():
        cnt[DW[n]] = v
    b["cnt"] = cnt.view(np.uint8).copy()
    return b


DR_CASES = [  # (function, scalars, cnt words)
    ("dr_init", (0, 2, 3), {}),
    ("dr_init", (5, 1, 0), {}),
    ("dr_x", (), {}),
    ("dr_ho", (), {"HOI": 3}),
    ("dr_ho", (), {"HOI": 7}),
    ("dr_ho", (), {"HOI": 14}),
    ("dr_dum", (), {}),
    ("dr_qzero", (10,), {}),
    ("dr_qzero", (8,), {}),
    ("dr_szero", (), {}),
    ("dr_qpass", (0,), {}),
    ("dr_qpass", (3,), {}),
    ("dr_gpass", (0,), {}),
    ("dr_gpass", (3,), {}),
    ("dr_qblk", (1,), {}),
    ("dr_oblk", (5, 3), {}),
    ("dr_dblk", (17,), {}),
    ("dr_qflush", (4,), {}),
    ("dr_sflush", (5,), {}),
    ("dr_sflush", (23,), {}),
    ("dr_glu", (0,), {}),
    ("dr_glu", (3,), {}),
    ("dr_place", (), {}),
]


def sim_draft_all(seed=0):
    """every case (some several times, over random cnt words) -> the failing ones"""
    bad = []
    rng = np.random.default_rng(seed)
    for f, sc, w in [c for c in DR_CASES for _ in range(2)]:
        b = dr_inputs(rng, f, w)
        want = {n: v.copy() for n, v in b.items()}
        dr_model(f, want, sc)
        got = sim_array(f, b, sc, "draft")
        diff = [n for n in DR_BUFS if not np.array_equal(got[n], want[n])]
        if diff:
            bad.append((f, sc, w, diff))
    return bad


# the drafters' LM head cores' functions, the same way

HD_BUFS = dict(AR_BUFS, st=HD_NJ * 1024, cnt=64)
HD_USE = {
    "hd_init": "cnt",
    "hd_zero": "st",
    "hd_x": "x xc cnt",
    "hd_blk": "xc w st cnt",
    "hd_flush": "st yb",
}


def hd_model(f, b, sc=()):
    cnt, acc = b["cnt"].view(np.int32), b["st"].view(np.float32)
    if f == "hd_init":
        cnt[:] = 0
        cnt[HW["K2"] : HW["K2"] + len(HD_K)] = HD_K
    elif f == "hd_zero":
        acc[:] = 0
    elif f == "hd_x":
        b["xc"][:] = b["x"]
        cnt[HW["XP"]] ^= 1
    elif f == "hd_blk":
        a = acc[256 * sc[0] : 256 * sc[0] + 256]
        a[:] = Q.model(b["w"][None], b["xc"][None], a)
        cnt[HW["WP"]] ^= 1
    elif f == "hd_flush":
        b["yb"].view(np.float32)[:] = ar_flush_model(
            acc[256 * sc[0] : 256 * sc[0] + 256]
        )


def hd_inputs(rng, f, words=None):
    b = ar_inputs(rng, "ar_qblk")
    b["st"] = b["st"][: HD_BUFS["st"]].copy()
    cnt = rng.integers(0, 2, 16).astype(np.int32)
    for n, v in (words or {}).items():
        cnt[HW[n]] = v
    b["cnt"] = cnt.view(np.uint8).copy()
    return b


HD_CASES = [
    ("hd_init", (), {}),
    ("hd_zero", (), {}),
    ("hd_x", (), {}),
    ("hd_blk", (0,), {}),
    ("hd_blk", (21,), {}),
    ("hd_flush", (0,), {}),
    ("hd_flush", (21,), {}),
]


def sim_head_all(seed=0):
    bad = []
    rng = np.random.default_rng(seed)
    for f, sc, w in [c for c in HD_CASES for _ in range(2)]:
        b = hd_inputs(rng, f, w)
        want = {n: v.copy() for n, v in b.items()}
        hd_model(f, want, sc)
        got = sim_array(f, b, sc, "head")
        diff = [n for n in HD_BUFS if not np.array_equal(got[n], want[n])]
        if diff:
            bad.append((f, sc, w, diff))
    return bad


# the MoE test's cores, the same way

MZ_BUFS = dict(AR_BUFS, tb=256, pb=256, cs=256)
MZ_USE = {
    "moe16_reset": "cnt",
    "moe16_pre": "cnt st",
    "moe16_xin": "x xc st cnt",
    "moe16_step": "xc w st hp cnt",
    "moe16_place": "hp hb hu cnt",
    "moe16_ctl_reset": "cs",
    "moe16_ctl": "tb pb cs",
}


def mz_step_model(b):
    """moe16_step"""
    cnt, st = b["cnt"].view(np.int32), b["st"].view(np.float32)
    W = lambda n: int(cnt[AW[n]])  # noqa: E731
    acc = lambda off: st[off // 4 : off // 4 + 256]  # noqa: E731
    s, p, cb, j, n, local = (W(k_) for k_ in "STEP PASS CB J NROWS LOCAL".split())
    gu, pass_end = p < 4, cb == 22 and j == n - 1
    a = acc(1024 * j) if gu else acc(ST_T)
    npend = W("PEND")
    if npend and local % 2 == 0:
        q = local // 2
        if q < npend:
            h = X.glu_model(acc(2048 * q), acc(2048 * q + 1024))
            b["st"][ST_H : ST_H + 512] = np.asarray(h, np.uint16).view(np.uint8)
            b["hp"][:] = h_tiles_model(h)
        else:
            cnt[AW["PEND"]] = 0
        cnt[AW["HF"]] = 1
    if gu:
        if cb == 0:
            a[:] = 0
        a[:] = X.model(b["w"], b["xc"], a, cb)
        if pass_end:
            cnt[AW["PEND"]] = (12, 12, 12, 10)[p] // 2
    else:
        a[:] = 0
        a[:] = X.model(b["w"], b["xc"], a, cb)
        scb = b["st"][ST_SC : ST_SC + 32]
        sh, sl = sm_gen.bytes_bf16(scb[:16]), sm_gen.bytes_bf16(scb[16:])
        m = acc(ST_SUM + 1024 * j)
        m[:] = add_scaled_model(a, sh, sl, m)
        if s == UNIT - 1:
            cnt[AW["HF"]] = 1
    cnt[AW["LOCAL"]] = local + 1
    if j + 1 < n:
        cnt[AW["J"]] = j + 1
    else:
        cnt[AW["J"]] = 0
        if cb + 1 < 23:
            cnt[AW["CB"]] = cb + 1
        else:
            cnt[AW["CB"]] = cnt[AW["LOCAL"]] = 0
            nxt = 0 if p + 1 == 5 else p + 1
            cnt[AW["PASS"]] = nxt
            cnt[AW["NROWS"]] = (12, 12, 12, 10)[nxt] if nxt < 4 else NRG_DN
    if s + 1 < UNIT:
        cnt[AW["STEP"]] = s + 1
    else:
        cnt[AW["STEP"]] = 0
        cnt[AW["TURN"]] += 1
        if cnt[AW["TURN"]] == cnt[AW["NTURN"]]:
            cnt[AW["DONE"]] = 1


def mz_ctl_model(tb, pb, cs):
    """moe16_ctl"""

    def live(t):
        return sum(int(pb[1 + c] > t) for c in range(4))

    def start(c):
        k_ = int(cs[56 + c])
        if k_ >= 5 * pb[1 + c]:
            return
        kind, t = k_ % 5, k_ // 5
        site = (0, 1, 0, 2, 3)[kind]
        cs[4 * c + site] = 1
        cs[16 + 4 * c + site] = pb[PL_IDS + 4 * t + c]
        cs[32 + 4 * c + site] = (0, 12, 24, 36, 46)[kind]
        cs[56 + c] = k_ + 1

    cs[:16] = 0
    cs[48] = 0
    if not cs[52]:
        pb[:] = tb
        cs[52], cs[53], cs[54], cs[55] = 1, 0, live(0), 0
        for c in range(4):
            for _ in range(2):
                start(c)
        cs[48] = cs[54] > 0
        return
    cs[53] += 1
    if cs[53] < cs[54]:
        return
    r = int(cs[55])
    t, k_ = r // 5, r % 5
    for c in range(4):
        if pb[1 + c] > t:
            start(c)
    if k_ == 3 and live(t + 1) > 0:
        cs[48] = 1
    cs[55], cs[53], cs[54] = r + 1, 0, live((r + 1) // 5)


def mz_model(f, b, sc=()):
    """moe16's f on the buffers b, scalars sc"""
    cnt = b["cnt"].view(np.int32)
    if f == "moe16_reset":
        cnt[:32] = 0
        cnt[AW["COL"]], cnt[AW["ROW"]], cnt[AW["NROWS"]] = sc[0], sc[1], 12
    elif f == "moe16_pre":  # mo_pre without SKIP
        skip = cnt[AW["SKIP"]]
        cnt[AW["SKIP"]] = 0
        ar_model("mo_pre", b)
        cnt[AW["SKIP"]] = skip
    elif f == "moe16_xin":
        ar_model("mo_xin", b)
    elif f == "moe16_place":
        ar_model("mo_place", b)
    elif f == "moe16_step":
        mz_step_model(b)
    elif f == "moe16_ctl_reset":
        b["cs"][:] = 0
    elif f == "moe16_ctl":
        mz_ctl_model(*(b[n].view(np.int32) for n in ("tb", "pb", "cs")))


def mz_inputs(rng, f, words=None, ctl=None):
    """ar_inputs' buffers (a plan chunk in x when moe16_xin reads a header) and the controller's: a plan head in
    tb / pb (ctl: cs[52..55] and cs[56..59])"""
    header = f == "moe16_xin" and (words or {}).get("HDR")
    b = ar_inputs(rng, "mo_xin" if header else f, words)
    b.update({n: rng.integers(0, 256, 256, dtype=np.uint8) for n in ("tb", "pb", "cs")})
    for n in ("tb", "pb"):
        pl = b[n].view(np.int32)
        pl[1:5] = rng.integers(0, 9, 4)
        pl[PL_IDS : PL_IDS + 32] = rng.integers(-1, 32, 32)
    if ctl is not None:
        cs = b["cs"].view(np.int32)
        cs[52:60] = ctl
    return b


MZ_CASES = [  # (function, scalars, cnt words, cs words 52..59)
    ("moe16_reset", (2, 3), {}, None),
    ("moe16_pre", (), {"J": 0, "CB": 0, "PASS": 1, "XP": 0}, None),
    ("moe16_pre", (), {"J": 0, "CB": 0, "PASS": 1, "XP": 1}, None),
    ("moe16_pre", (), {"J": 0, "CB": 4, "PASS": 2, "XP": 0}, None),
    ("moe16_pre", (), {"J": 0, "CB": 0, "PASS": 4, "XP": 1}, None),
    ("moe16_pre", (), {"J": 5, "CB": 0, "PASS": 0, "XP": 0}, None),
    ("moe16_xin", (), {"HDR": 0}, None),
    ("moe16_xin", (), {"HDR": 1, "STEP": 0, "TURN": 0}, None),
    ("moe16_xin", (), {"HDR": 1, "STEP": 0, "TURN": 2}, None),
    ("moe16_xin", (), {"HDR": 1, "STEP": 7, "TURN": 2}, None),
    ("moe16_place", (), {}, None),
    ("moe16_ctl_reset", (), {}, None),
    ("moe16_ctl", (), {}, (0, 5, 5, 5, 0, 0, 0, 0)),  # the plan's head
    ("moe16_ctl", (), {}, (1, 0, 3, 7, 7, 8, 9, 8)),  # a token, not the round's last
    ("moe16_ctl", (), {}, (1, 2, 3, 7, 7, 8, 9, 8)),  # a round's last
    ("moe16_ctl", (), {}, (1, 3, 4, 8, 9, 10, 10, 9)),  # kind 3: x
    ("moe16_ctl", (), {}, (1, 0, 1, 19, 20, 21, 20, 20)),
]
# moe16_step from ((PASS, CB, J, LOCAL, PEND, STEP), cnt words): mo_step's, the step past a pass's last pair, a
# turn's last step with a turn left and on the column's last turn
LAST = {"TURN": 2, "NTURN": 3}
MZ_STEP_CASES = [(c + (3,), LAST) for c in STEP_CASES] + [
    ((1, 0, 6, 12, 6, 300), LAST),
    ((4, 0, 2, 12, 6, 1300), LAST),
    ((4, 22, 22, 0, 0, UNIT - 1), {"TURN": 0, "NTURN": 3}),
    ((4, 22, 22, 0, 0, UNIT - 1), LAST),
    ((4, 22, 21, 0, 0, UNIT - 2), LAST),
]


def sim_moe16_all(seed=0):
    bad = []
    rng = np.random.default_rng(seed)
    cases = [c for c in MZ_CASES for _ in range(3)]
    cases += [("moe16_step", (), w, s) for s, w in MZ_STEP_CASES]
    for f, sc, w, state in cases:
        ctl = state if f != "moe16_step" else None
        b = mz_inputs(rng, f, w, ctl)
        if f == "moe16_step":
            step_state(b, *state)
        want = {n: v.copy() for n, v in b.items()}
        mz_model(f, want, sc)
        got = sim_array(f, b, sc, "moe16")
        diff = [n for n in MZ_BUFS if not np.array_equal(got[n], want[n])]
        if diff:
            bad.append((f, sc, w, state, diff))
    return bad


CORES = {
    "array": (lambda f: ar_items_of(f), AR_ARGS, AR_TAIL, AR_USE, AR_BUFS),
    "draft": (lambda f: dr_items_of(f), DR_ARGS, DR_TAIL, DR_USE, DR_BUFS),
    "head": (lambda f: hd_items_of(f), HD_ARGS, HD_TAIL, HD_USE, HD_BUFS),
    "moe16": (lambda f: mz_items_of(f), MZ_ARGS, MZ_TAIL, MZ_USE, MZ_BUFS),
}


# ---------------------------------------------------------------- functions

ARGS = {
    "pl24_tiles": (2, [], 0),
    "pl24_hqkv": (1, [], 0),
    "pl24_msg": (2, [], 0),
    "pl24_hcopy": (2, [], 0),
    "pl24_plan": (3, [], P.FRAME),
    "ct24_init": (1, [], 0),
    "ct24_clear": (1, [], 0),
    "ct24_msg": (2, [], 0),
    "ct24_end": (1, [], 0),
}
PLAN_FUNCS = tuple(ARGS)
SCALAR_ONLY = (
    "pl24_hqkv",
    "pl24_msg",
    "pl24_hcopy",
    "ct24_init",
    "ct24_clear",
    "ct24_msg",
    "ct24_end",
)


RES_ARGS = {
    "res_init": (1, [], 0),
    "res_h0": (3, [], 0),
    "res_rstd": (2, [], RS_FRAME),
    "res_n1": (2, [], 0),
    "res_x1": (4, [], RX_FRAME),
    "res_x2": (4, [], RX_FRAME),
    "res_bo": (2, [], 0),
    "res_n2": (2, [], 0),
    "res_grid": (2, [], G_FRAME),
    "res_ungrid": (2, [], G_FRAME),
    "res_gadd": (3, [], G_FRAME),
    "res_fwd": (2, [], 0),
    "res_gaddc": (3, [], G_FRAME),
    "res_tfwd": (2, [], 0),
    "res_tget": (2, [], 0),
    "res_lg0": (2, [], 0),
    "res_lg": (5, [], RL_FRAME),
    "res_lgout": (2, [], 0),
    "res_plan": (2, [], 0),
}
RES_FUNCS = tuple(RES_ARGS)
# no bf16 conversion: crRnd is theirs to set or leave
RES_NO_RND = (
    "res_init",
    "res_h0",
    "res_n1",
    "res_n2",
    "res_fwd",
    "res_tfwd",
    "res_tget",
    "res_lg0",
    "res_lgout",
    "res_plan",
    "res_bo",
    "res_grid",
    "res_ungrid",
    "res_gadd",
    "res_gaddc",
)


def res_items_of(f):
    return {
        "res_init": res_init_items,
        "res_h0": res_h0_items,
        "res_rstd": res_rstd_items,
        "res_n1": lambda: schedule(xcopy("p0", "p1", 4 * RSTG)),
        "res_x1": lambda: xrow_items(False),
        "res_x2": lambda: xrow_items(True),
        "res_bo": res_bo_items,
        "res_n2": res_n2_items,
        "res_grid": res_grid_items,
        "res_ungrid": res_ungrid_items,
        "res_gadd": lambda: res_gadd_items("ga"),
        "res_fwd": res_fwd_items,
        "res_gaddc": lambda: res_gadd_items("gc"),
        "res_tfwd": lambda: word_items(C_T, 0),
        "res_tget": lambda: word_items(0, C_T),
        "res_lg0": res_lg0_items,
        "res_lg": res_lg_items,
        "res_lgout": res_lgout_items,
        "res_plan": lambda: word_items(0, C_T),
    }[f]()


def items_of(f):
    return {
        "pl24_tiles": tiles_items,
        "pl24_hqkv": hqkv_items,
        "pl24_msg": lambda: copy_items(1024),
        "pl24_hcopy": lambda: copy_items(CH),
        "pl24_plan": plan24_items,
        "ct24_init": ct_init_items,
        "ct24_clear": ct_clear_items,
        "ct24_msg": ct_msg_items,
        "ct24_end": ct_end_items,
    }[f]()


def kernel_object(directory, name="layers24_plan", funcs=PLAN_FUNCS):
    """Writes directory/<name>.o (needs Peano) and returns its path."""

    def emit(grow, probe):
        if name == "layers24_res":
            return "".join(
                Q.function(
                    f,
                    res_items_of(f),
                    args=RES_ARGS,
                    key=KEY,
                    rnd=f not in RES_NO_RND,
                    grow=grow.get(f, set()),
                    probe=probe,
                )
                for f in funcs
            )
        if name == "layers24_array":
            text = "".join(
                Q.function(
                    f,
                    ar_items_of(f),
                    args=AR_ARGS,
                    key=KEY,
                    rnd=f in AR_RND,
                    tail=AR_TAIL.get(f),
                    grow=grow.get(f, set()),
                    probe=probe,
                )
                for f in funcs
            )
            return (
                text
                + Q.emit(grow, probe, ("q41_b8_flush", "q41_b8_block"))
                # the core's program memory holds all of it only with the smaller MXFP4 loops
                + X.emit(grow, probe, ("mx_b8_block", "mx_b8_glu"), small=True)
            )
        if name == "draft_array":
            text = "".join(
                Q.function(
                    f,
                    dr_items_of(f),
                    args=DR_ARGS,
                    key=KEY,
                    rnd=f in DR_RND,
                    tail=DR_TAIL.get(f),
                    grow=grow.get(f, set()),
                    probe=probe,
                )
                for f in funcs
            )
            return text + Q.emit(grow, probe, ("q41_b8_flush", "q41_b8_block"))
        if name == "draft_head":
            text = "".join(
                Q.function(
                    f,
                    hd_items_of(f),
                    args=HD_ARGS,
                    key=KEY,
                    rnd=False,
                    tail=HD_TAIL.get(f),
                    grow=grow.get(f, set()),
                    probe=probe,
                )
                for f in funcs
            )
            return text + Q.emit(grow, probe, ("q41_b8_flush", "q41_b8_block"))
        if name == "moe16":
            text = "".join(mz_function(f, grow.get(f, set()), probe) for f in funcs)
            return text + X.emit(grow, probe, ("mx_b8_block", "mx_b8_glu"))
        # pl24_plan's loops are pl_plan's, labelled with plan_gen's key
        text = "".join(
            Q.function(
                f,
                items_of(f),
                args=ARGS,
                key=P.KEY if f == "pl24_plan" else KEY,
                rnd=f not in SCALAR_ONLY,
                grow=grow.get(f, set()),
                probe=probe,
            )
            for f in funcs
        )
        return text + P.RODATA

    return Q.assemble(directory, name, emit)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--object", default=None, help="write DIR/layers24_plan.o")
    a = ap.parse_args()
    if a.sim:
        for name, bad in (
            ("pl24_tiles", sim_tiles()),
            ("small", sim_small()),
            ("ct24_msg", sim_ct_msg()),
            ("pl24_plan", sim_plan24()),
            ("res glue", sim_res_glue()),
            ("res_rstd", sim_rstd()),
            ("res_x1 / res_x2", sim_xrow()),
            ("res_lg", sim_lg()),
            ("res_grid", sim_grid()),
            ("res_ungrid", sim_ungrid()),
            ("res_gadd", sim_gadd()),
        ):
            print("sim", name, "OK" if not len(bad) else f"{len(bad)} differ")
            if len(bad):
                sys.exit(1)
    if a.object:
        print(kernel_object(a.object))
        print(kernel_object(a.object, "layers24_res", RES_FUNCS))


if __name__ == "__main__":
    main()

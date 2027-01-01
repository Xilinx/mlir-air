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


class L24Sim(A.AttnSim):
    def compute(self, op, v):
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


# ---------------------------------------------------------------- models and simulator checks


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
    import subprocess

    # pl24_plan's loops are pl_plan's, labelled with plan_gen's key
    text = "".join(
        Q.function(
            f,
            items_of(f),
            args=ARGS,
            key=P.KEY if f == "pl24_plan" else KEY,
            rnd=f not in SCALAR_ONLY,
        )
        for f in funcs
    )
    text += P.RODATA
    src = os.path.join(directory, name + ".s")
    obj = os.path.join(directory, name + ".o")
    with open(src, "w") as fh:
        fh.write(text)
    clang = os.path.join(os.environ["PEANO_INSTALL_DIR"], "bin", "clang")
    subprocess.check_call(
        [clang, "--target=aie2p-none-unknown-elf", "-c", src, "-o", obj]
    )
    return obj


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
        ):
            print("sim", name, "OK" if not len(bad) else f"{len(bad)} differ")
            if len(bad):
                sys.exit(1)
    if a.object:
        print(kernel_object(a.object))


if __name__ == "__main__":
    main()

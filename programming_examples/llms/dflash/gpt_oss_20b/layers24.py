# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# The GPT-OSS-20B 8-row verify body in ONE dispatch: air.launch(repeat=nl), a
# wave per layer, norms, residuals and routing on the device. The design and
# its reasons are in ARCHITECTURE.md.
#
# Tile map
#   (2..5, 2..5)  the array (layers24_array.cc): per wave QKV (Q4_1, 4 passes
#                 over x1), the O projection as a column partial (column c:
#                 pair c's 8 o chunks, held in L1, x all 24 row groups), then
#                 T MoE units (moe16's turns; a column without a slot in the
#                 last turn runs it empty)
#   memtile 2+c   weights in (shim), one block per core; results gathered: 10
#                 QKV groups to pre core c, the 96 KB O partial and the 94 KB
#                 MoE sum to the residual cores (YR, packet)
#   XCOL[c]       moe16's spare memtile: a count-free ring of units [hdT, lx
#                 (header + 23 x chunks) re-fed 4 times, h path lh0..3, token];
#                 hdT and the token to the controller (TOK)
#   pair p        attn16's pre core (p, 4) and attention cores (p, 2|3); row 2
#                 sends the pair's o into the h path of column p's QKV unit
#   (0, 5) (1, 5) residual cores, token rows 0-3 | 4-7: h float32 across waves
#   memtile 6     joins the residual cores' row pieces for the planner
#   (6, 5)        planner: x chunks (two limbs) for every lx, the plan
#   (7, 5)        controller: the experts' transfers, two turns in flight
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "kernel_tests"))

import model_b8 as M  # noqa: E402
import attn16 as A  # noqa: E402
from air import api as air  # noqa: E402
from air.api import bf16, f32, i32, ui8  # noqa: E402
from air.api._index import coerce_index  # noqa: E402

g = M.g
R, RB, BB, TOK, NCB, D = M.R, M.RB, M.BB, M.TOK, M.NCB, M.D
C = 4
COL0, ROW0 = 2, 2
XCOL = (1, 0, 6, 7)  # spare memtile of array column c
PCOL = (0, 1, 6, 7)  # column of attention pair p (pair p feeds array column p)
JOIN = 6  # the residual rows' join memtile
RES_AT = ((0, 5), (1, 5))
PLAN_AT, CTL_AT = (6, 5), (7, 5)
CH = M.CHUNK2  # 2304: an x chunk
YW = TOK * RB  # 256 f32: one row block's result
HP = 2 * 4 * 72  # a core's h piece
NPAIRS = (6, 6, 6, 5)
UNIT = 69 * NCB  # steps of a MoE turn
STW = 12 * 256 + 256 + 128 + 128 + 23 * 256
NBLK_Q, NBLK_O = 10 * NCB, 24 * 8  # dense steps per core: QKV, O partial
NBLK = NBLK_Q + NBLK_O
CAP, CAPB = A.CAP, A.CAPB
STG = 256
NPRM = 45 + 6 + 12 + 6 + 180  # PRM stages per wave and residual core
TOKW = 64
RING = 1 << 20
# debug builds: L24_STOP=1 the residual cores write h after the attention
# half and stop (the rest of the wave hangs; read back with --debug)
STOP = int(os.environ.get("L24_STOP", "0"))
# debug: the array does not wait for the pair's o (L24_SKIPO=1)
SKIPO = int(os.environ.get("L24_SKIPO", "0"))
# every layer streams the whole cache range (no per-wave switch)
FULLKV = int(os.environ.get("L24_FULLKV", "0"))
# debug: the residual herd without run-time parameters (free-running)
NOPRM = int(os.environ.get("L24_NOPRM", "0"))
# debug: rows of the expert tensor (default: every wave's 32)
WEPL = int(os.environ.get("L24_WEPL", "0"))
# debug: dense weights from the host, the controller issues nothing
HOSTDENSE = int(os.environ.get("L24_HOSTDENSE", "0"))
# cnt words of the array program (layers24_array.cc)
XP, WP, TALL, NR, LIVE, HF = 11, 24, 25, 26, 29, 5
K2, K4, K8, K10, K11, K12, K23, K96, K119, KUNIT, K24 = range(40, 51)


def compile_kernels():
    peano = os.environ["PEANO_INSTALL_DIR"]
    inc = Path(os.environ["MLIR_AIE_INSTALL_DIR"]) / "include"
    for name in (
        "layers24_array",
        "layers24_res",
        "layers24_plan",
        "layers24_attn",
        "attn16pre",
    ):
        subprocess.run(
            [
                f"{peano}/bin/clang++",
                "-O2",
                "-std=c++20",
                "--target=aie2p-none-unknown-elf",
                "-DNDEBUG",
                "-D__AIE_API_AIE_ADF_HPP__",
                "-Wno-parentheses",
                "-Wno-deprecated-declarations",
                "-Wno-unused-function",
                *(
                    [f"-DFAKET={os.environ['L24_FAKET']}"]
                    if os.environ.get("L24_FAKET")
                    else []
                ),
                f"-I{inc}",
                f"-I{HERE / 'kernels'}",
                "-c",
                str(HERE / "kernels" / f"{name}.cc"),
                "-o",
                f"{name}.o",
            ],
            check=True,
        )


def build_module(nl):
    def k_(name, obj, s=()):
        return air.extern(name, link_with=f"{obj}.o", scalars=list(s))

    AR, RS, PL, AT = "layers24_array", "layers24_res", "layers24_plan", "layers24_attn"
    ar_init = k_("ar_init", AR, [i32, i32, i32])
    ar_x, ar_xd, ar_dum = k_("ar_x", AR), k_("ar_xd", AR), k_("ar_dum", AR)
    ar_ho, ar_tok = k_("ar_ho", AR), k_("ar_tok", AR)
    ar_qzero, ar_qpass = k_("ar_qzero", AR, [i32]), k_("ar_qpass", AR, [i32])
    ar_qblk, ar_oblk = k_("ar_qblk", AR, [i32]), k_("ar_oblk", AR, [i32, i32])
    ar_qflush = k_("ar_qflush", AR, [i32])
    mo_plan0, mo_unit, mo_next = (
        k_("mo_plan0", AR),
        k_("mo_unit", AR),
        k_("mo_next", AR),
    )
    mo_pre, mo_xin, mo_step = k_("mo_pre", AR), k_("mo_xin", AR), k_("mo_step", AR)
    mo_place, mo_sflush = k_("mo_place", AR), k_("mo_sflush", AR, [i32])
    res_init, res_h0 = k_("res_init", RS, [i32]), k_("res_h0", RS, [i32])
    res_n1 = k_("res_n1", RS)
    res_rstd, res_x1, res_x2 = (
        k_("res_rstd", RS),
        k_("res_x1", RS, [i32]),
        k_("res_x2", RS, [i32]),
    )
    res_bo, res_n2 = k_("res_bo", RS, [i32]), k_("res_n2", RS, [i32])
    res_gadd = k_("res_gadd", RS, [i32, i32, i32])
    res_grid, res_ungrid = k_("res_grid", RS), k_("res_ungrid", RS)
    res_lg0, res_lg, res_lgout = (
        k_("res_lg0", RS),
        k_("res_lg", RS, [i32]),
        k_("res_lgout", RS),
    )
    res_plan = k_("res_plan", RS)
    res_fwd, res_gaddc = k_("res_fwd", RS), k_("res_gaddc", RS, [i32, i32])
    res_tfwd, res_tget = k_("res_tfwd", RS), k_("res_tget", RS)
    res_dbgplan = k_("res_dbgplan", RS)
    pl_tiles, pl_hqkv, pl_hcopy = (
        k_("pl24_tiles", PL),
        k_("pl24_hqkv", PL),
        k_("pl24_hcopy", PL),
    )
    pl_msg = k_("pl24_msg", PL)
    pl_plan = k_(
        "pl24_fake" if os.environ.get("L24_FAKEPLAN") else "pl24_plan", PL, [i32]
    )
    ct_init, ct_msg = k_("ct24_init", PL, [i32]), k_("ct24_msg", PL)
    ct_end = k_("ct24_end", PL)
    a_setup = k_("a24_setup_full" if FULLKV else "a24_setup", AT, [i32] * 5)
    a_perm, a_pad = k_("a24_perm", AT), k_("a24_pad", AT)
    a_touch = k_("a24_touch", AT)
    a_init, a_tail, a_mark = (
        k_("att16_init", AT),
        k_("att16_tail", AT),
        k_("att16_mark", AT),
    )
    a_blk, a_fin = k_("att16_blk", AT), k_("att16_fin", AT)
    pre_init, pre_feed, pre_head = (
        k_(n, "attn16pre") for n in ("pre_init", "pre_feed", "pre_head")
    )
    pre_blob = k_("pre_blob", "attn16pre", [i32])

    # ---- tensors (argument order)
    WD = air.tensor([nl, C, 2, NBLK, 2 * BB], ui8)
    WEP = air.tensor([WEPL or nl * M.E, 2, UNIT, 2 * BB], ui8)
    KVC = air.tensor([nl, 4, CAPB, 2 * 2048], bf16, inout=True)
    BLOB = air.tensor([nl, 4, A.UNIT], bf16)
    PRM = air.tensor([nl, 2, NPRM * STG], f32)
    HO = air.tensor([nl, 2, 4 * D], f32)
    scal = [air.tensor([], i32, name=n) for n in ("P", "b0s", "ns", "nf", "bt")]

    # ---- channels
    ch = air.channel
    pkt = dict(channel_type="npu_dma_packet")
    w_ex = ch("WEx", size=[C, 2])
    w_l1 = ch("WL1", size=[C, R])
    x_b = ch("XB", size=[C, 1], broadcast_shape=[C, R])
    y_a = ch("YA", size=[C, R])
    feed = [ch(f"Feed{p}") for p in range(4)]
    # the partials to residual core A (unicast: a packet BROADCAST with several
    # producers can deadlock, each receiver held by another producer); A
    # forwards rows 4-7 to B over the cascade
    yr = ch("YR", **pkt)
    rcasc = ch("RCasc", size=[1], channel_type="npu_cascade")
    x_l2 = ch("XL2", size=[1], broadcast_shape=[C])
    casc = ch("Casc", size=[C, R - 1], channel_type="npu_cascade")
    h_a = ch("HA", size=[C], **pkt)
    tok = ch("Tok", **pkt)
    x_row = ch("XRow", size=[2])
    p_in = ch("PIn")
    prm = ch("Prm", size=[2])
    h_o = ch("HOut", size=[2])
    pb = ch("Pb", size=[1], broadcast_shape=[4])
    pre = [ch(f"Pre{p}", size=[2]) for p in range(4)]
    kvin = [ch(f"KvIn{p}") for p in range(4)]
    kvc = [ch(f"Kv{p}", size=[2]) for p in range(4)]
    # each pair's tail write-back, both heads, from its row-2 core (row 3's
    # blocks come over the cascade): 4 flows from row 2 to row 1, not 8
    wb = [ch(f"Wb{p}") for p in range(4)]
    acasc = [ch(f"ACasc{p}", size=[1, 1], channel_type="npu_cascade") for p in range(4)]

    with air.launch(name="layers24", repeat=nl) as launch:

        def body(w):
            lay = air.rtp(w)
            rt = [air.rtp(t.value) for t in scal]
            Pp, B0Sp, NSp, NFp, BTp = rt
            with air.segment(name="seg", params=[*rt, lay]) as seg:

                @seg.body
                def _():
                    def l2(shape, col, dt=ui8):
                        return air.alloc(shape, dt, scope=seg.private(), column=col)

                    def herd1(name, at, params=()):
                        return air.herd(
                            [range(1)],
                            name=name,
                            shape=(1,),
                            at=at,
                            params=list(params),
                        )

                    # ================= host side, per wave
                    for c in range(2):
                        prm.put(PRM[w, c, :], indices=[c])
                    pb.put(BLOB[w, :, :], indices=[0])
                    if HOSTDENSE:
                        for c in range(C):
                            for hh in range(2):
                                w_ex.put(WD[w, c, hh, :, :], indices=[c, hh])
                    b0s, ns, nf = B0Sp.as_index(), NSp.as_index(), NFp.as_index()
                    bt = BTp.as_index()
                    # even layers slide: blocks b0s ..; odd layers: 0 .. (the
                    # case folds once the waves unroll)
                    if FULLKV:
                        # every layer streams blocks 0 .. nf (sliding layers
                        # mask what they do not attend)
                        for p in range(4):
                            kvin[p].put(KVC[w, p, 0:nf, :])
                    else:
                        with air.ops.switch(w % 2, cases=[1]) as arm:
                            for p in range(4):
                                kvin[p].put(KVC[w, p, b0s : b0s + ns, :])
                        with arm.case(1):
                            for p in range(4):
                                kvin[p].put(KVC[w, p, 0:nf, :])
                    for p in range(4):
                        wb[p].get(KVC[w, p, bt : bt + 2, :])
                    for c in range(2):
                        h_o.get(HO[w, c, :], indices=[c])

                    # ================= column memtiles
                    for c in range(C):
                        col = COL0 + c
                        lw = [l2([2, BB], col) for _ in range(2)]
                        for _ in air.sequential(0, RING):
                            for hh in range(2):
                                w_ex.get(lw[hh], indices=[c, hh])
                            for r in range(R):
                                w_l1.put(lw[r // 2][r % 2, :], indices=[c, r])
                        # no counted loops here: a loop of transfers becomes
                        # a repeat_count DMA task, and a device with one is
                        # reset between launch iterations (a `seg_reset`
                        # device; the multi-wave ELF then has no main kernel
                        # and never starts). The QKV groups in one buffer,
                        # sent group-major; the O partial and the MoE sum
                        # (padded to 24 row groups) through one buffer twice
                        lq = l2([R, 10, YW], col, f32)
                        for r in range(R):
                            y_a.get(lq[r, :, :], indices=[c, r])
                        feed[c].put(lq.transpose(1, 0, 2))
                        ly = l2([R, 24 * YW], col, f32)
                        for _ in range(2):
                            for r in range(R):
                                y_a.get(ly[r, :], indices=[c, r])
                            yr.put(ly)

                    # ================= spare memtiles: moe16's ring of units
                    for c in range(C):
                        xc = XCOL[c]
                        lhd = l2([CH], xc)
                        lx = l2([1 + NCB, CH], xc)
                        lh = [l2([n, 2, R, HP // 2], xc) for n in NPAIRS]
                        ltk = l2([CH], xc)
                        for _ in air.sequential(0, RING):
                            x_l2.get(lhd, indices=[c])
                            x_l2.get(lx, indices=[c])
                            tok.put(lhd[0 : 4 * TOKW])
                            for _g in air.sequential(0, 4):
                                x_b.put(lx, indices=[c, 0])
                            for p_ in range(4):
                                # [pair][core][limb][288] in, to_tiles2 order
                                h_a.get(lh[p_].transpose(0, 2, 1, 3), indices=[c])
                            h_a.get(ltk, indices=[c])
                            tok.put(ltk[0 : 4 * TOKW])
                            for p_ in range(4):
                                x_b.put(lh[p_], indices=[c, 0])
                    # the KV ring of each pair
                    for p in range(4):
                        lu = l2([2, 2048], PCOL[p], bf16)
                        for _ in air.sequential(0, RING):
                            kvin[p].get(lu)
                            for j in range(2):
                                kvc[p].put(lu[j, :], indices=[j])
                    # the residual rows' join
                    lj = l2([16, 2, 32], JOIN, f32)
                    for _ in air.sequential(0, RING):
                        for c in range(2):
                            x_row.get(lj[:, c : c + 1, :], indices=[c])
                        p_in.put(lj)

                    # ================= residual cores: one herd, core c =
                    # token rows 4c .. 4c + 3; A takes the partials and
                    # forwards B's rows on the cascade
                    with air.herd(
                        [range(2), range(1)],
                        name="res",
                        shape=(2, 1),
                        at=RES_AT[0],
                        params=[] if NOPRM else [lay],
                    ) as h:

                        @h.body
                        def _(tx, ty):
                            p = h.private()
                            hh = air.alloc([4 * D], f32, scope=p)
                            n2 = air.alloc([3072], bf16, scope=p)
                            stg = air.alloc([STG], f32, scope=p)
                            yp = air.alloc([YW], f32, scope=p)
                            cb = air.alloc([128], i32, scope=p)
                            # the sum phases' grid exponents, a byte per row and 8 dims
                            gs = air.alloc([4 * (D // 32)], f32, scope=p)
                            xr = air.alloc([512], f32, scope=p)
                            lg = air.alloc([128], f32, scope=p)
                            cnt = air.alloc([16], i32, scope=p)

                            def partials(n, nrg):
                                # the columns' partials arrive in completion
                                # order: added as integers on a grid, exactly
                                res_grid(hh, gs)
                                with air.ops.branch(tx == 0) as a_:
                                    for k in air.sequential(0, n):
                                        yr.get(yp)
                                        res_gadd(yp, hh, gs, k, 0, nrg)
                                        res_fwd(yp, cb)
                                        rcasc.put(cb, indices=[0])
                                with a_.otherwise():
                                    for k in air.sequential(0, n):
                                        rcasc.get(cb, indices=[0])
                                        res_gaddc(cb, hh, gs, k, nrg)
                                res_ungrid(hh, gs)

                            res_init(cnt, 0 if NOPRM else lay)
                            if STOP == 8:
                                # debug: h before anything (garbage, but lands)
                                h_o.put(hh, indices=[tx])
                            for k in air.sequential(0, 45):
                                prm.get(stg, indices=[tx])
                                res_h0(stg, hh, cnt, k)
                            if STOP == 7:
                                h_o.put(hh, indices=[tx])
                            res_rstd(hh, cnt)
                            for k in air.sequential(0, NCB):
                                with air.ops.branch(k % 4 == 0):
                                    prm.get(stg, indices=[tx])
                                    res_n1(stg, n2)
                                res_x1(hh, n2, cnt, xr, k)
                                x_row.put(xr, indices=[tx])
                            for k in air.sequential(0, 12):
                                prm.get(stg, indices=[tx])
                                res_bo(stg, hh, k)
                            for k in air.sequential(0, 6):
                                prm.get(stg, indices=[tx])
                                res_n2(stg, n2, k)
                            partials(4 * 4 * 24, 24)
                            if STOP == 1:
                                h_o.put(hh, indices=[tx])
                                return
                            res_rstd(hh, cnt)
                            res_lg0(n2, lg)
                            for k in air.sequential(0, 180):
                                prm.get(stg, indices=[tx])
                                res_lg(hh, n2, cnt, stg, lg, k)
                            res_lgout(lg, xr)
                            x_row.put(xr, indices=[tx])
                            if STOP == 5:
                                # debug: h with the logits in its first words
                                res_dbgplan(xr, hh)
                                h_o.put(hh, indices=[tx])
                                return
                            with air.ops.branch(tx == 0) as a_:
                                yr.get(yp)
                                res_plan(yp, cnt)
                                if STOP == 4:
                                    res_dbgplan(yp, hh)
                                res_tfwd(cnt, cb)
                                rcasc.put(cb, indices=[0])
                            with a_.otherwise():
                                rcasc.get(cb, indices=[0])
                                res_tget(cb, cnt)
                            if STOP == 4:
                                # debug: h (A: the plan in its first words)
                                h_o.put(hh, indices=[tx])
                                return
                            for _t in air.sequential(0, coerce_index(cnt[8])):
                                for k in air.sequential(0, NCB):
                                    res_x2(hh, n2, cnt, xr, k)
                                    x_row.put(xr, indices=[tx])
                            partials(4 * 4 * 24, 24)
                            h_o.put(hh, indices=[tx])

                    # ================= planner
                    with herd1("planner", PLAN_AT, [lay]) as h:

                        @h.body
                        def _(tx):
                            p = h.private()
                            pc = air.alloc([16 * 64], f32, scope=p)
                            chb = air.alloc([CH], ui8, scope=p)
                            plan = air.alloc([CH], ui8, scope=p)
                            msg = air.alloc([1024], ui8, scope=p)
                            cnt = air.alloc([16], i32, scope=p)

                            def lx_tiles():
                                for _k in air.sequential(0, NCB):
                                    p_in.get(pc)
                                    pl_tiles(pc, chb)
                                    x_l2.put(chb, indices=[0])

                            # the QKV unit: hdT, then lx = header + x1
                            for _ in range(2):
                                pl_hqkv(chb)
                                x_l2.put(chb, indices=[0])
                            lx_tiles()
                            # route
                            p_in.get(pc)
                            pl_plan(pc, plan, cnt, lay)
                            pl_msg(plan, msg)
                            yr.put(msg)
                            # the MoE units
                            for _t in air.sequential(0, coerce_index(cnt[0])):
                                for _ in range(2):
                                    pl_hcopy(plan, chb)
                                    x_l2.put(chb, indices=[0])
                                lx_tiles()

                    # ================= controller
                    with herd1("ctl", CTL_AT, [lay]) as h:

                        @h.body
                        def _(tx):
                            p = h.private()
                            tb = air.alloc([TOKW], i32, scope=p)
                            cs = air.alloc([64], i32, scope=p)

                            def issue():
                                if HOSTDENSE:
                                    return
                                for c in range(C):
                                    for site in range(2):
                                        with air.ops.branch(cs[2 * c + site] > 0):
                                            e = cs[8 + 2 * c + site]
                                            for hh in range(2):
                                                w_ex.put(
                                                    WEP[e, hh, :, :], indices=[c, hh]
                                                )

                            ct_init(cs, lay)
                            # the wave's dense weights (QKV, O partial): an
                            # index read on the core keeps them device-issued,
                            # as every other transfer on these channels is
                            for c in range(C if not HOSTDENSE else 0):
                                for hh in range(2):
                                    w_ex.put(WD[cs[30], c, hh, :, :], indices=[c, hh])
                            # the QKV unit's heads and tokens
                            for _m in air.sequential(0, 8):
                                tok.get(tb)
                                ct_msg(tb, cs)
                            # the plan (cs[17]: the MoE units' messages, 8 T);
                            # each pass issues what the last message started,
                            # then takes the next while any is left (cs[16])
                            tok.get(tb)
                            ct_msg(tb, cs)
                            for _m in air.sequential(0, coerce_index(cs[17])):
                                issue()
                                with air.ops.branch(cs[16] > 0):
                                    tok.get(tb)
                                    ct_msg(tb, cs)
                            ct_end(cs)

                    # ================= pairs
                    def pair(pi):
                        with herd1(f"pre{pi}", (PCOL[pi], 4)) as hp:

                            @hp.body
                            def _(tx):
                                p_ = hp.private()
                                bu = air.alloc([1024], bf16, scope=p_)
                                stp = air.alloc([3136], bf16, scope=p_)
                                cnt = air.alloc([16], i32, scope=p_)
                                fb = air.alloc([YW], f32, scope=p_)
                                qr = air.alloc([2 * 4096], bf16, scope=p_)
                                kv = air.alloc([2 * 1024], f32, scope=p_)
                                qbs = [
                                    air.alloc([A.QB], ui8, scope=p_) for _ in range(2)
                                ]
                                kns = [
                                    air.alloc([A.KN], bf16, scope=p_) for _ in range(2)
                                ]
                                pre_init(cnt)
                                for _ in air.sequential(0, 16):
                                    pb.get(bu, indices=[pi])
                                    pre_blob(bu, stp, cnt, pi)
                                for _ in air.sequential(0, A.NPIECE):
                                    feed[pi].get(fb)
                                    pre_feed(fb, qr, kv, cnt)
                                for j in range(2):
                                    pre_head(qr, kv, stp, qbs[j], kns[j], cnt)
                                    pre[pi].put(qbs[j], indices=[j])
                                    pre[pi].put(kns[j], indices=[j])

                        with air.herd(
                            [range(1), range(2)],
                            name=f"att{pi}",
                            shape=(1, 2),
                            at=(PCOL[pi], ROW0),
                            params=[Pp, B0Sp, NSp, NFp, lay],
                        ) as ha:

                            @ha.body
                            def _(tx, ty):
                                p_ = ha.private()
                                qb = air.alloc([A.QB], ui8, scope=p_)
                                kf = air.alloc([4 * 8 * 72], ui8, scope=p_)
                                vf = air.alloc([4 * 8 * 72], ui8, scope=p_)
                                m = air.alloc([TOK * 16], bf16, scope=p_)
                                sm = air.alloc([160], bf16, scope=p_)
                                y = air.alloc([TOK * 9 * 64], f32, scope=p_)
                                kvb = air.alloc([2048], bf16, scope=p_)
                                kn = air.alloc([A.KN], bf16, scope=p_)
                                ob = air.alloc([A.CW * 4], i32, scope=p_)
                                tmp = air.alloc([A.CW], i32, scope=p_)
                                wbuf = air.alloc([1024], i32, scope=p_)
                                wb3 = air.alloc([1024], i32, scope=p_)
                                st = air.alloc([16], i32, scope=p_)
                                a_setup(st, Pp, B0Sp, NSp, NFp, lay)
                                pre[pi].get(qb, indices=[ty])
                                pre[pi].get(kn, indices=[ty])
                                a_init(kn, m, y)
                                for _ in air.sequential(0, coerce_index(st[4])):
                                    kvc[pi].get(kvb, indices=[ty])
                                    a_mark(st)
                                    with air.ops.branch(st[3] > 0):
                                        a_tail(kvb, st, kn, wbuf)
                                        with air.ops.branch(ty == 0) as r2:
                                            # this head's block, then row 3's
                                            wb[pi].put(wbuf)
                                            acasc[pi].get(wb3, indices=[tx, ty])
                                            a_touch(wb3)
                                            wb[pi].put(wb3)
                                        with r2.otherwise():
                                            acasc[pi].put(wbuf, indices=[tx, ty - 1])
                                    a_blk(qb, kvb, kf, vf, m, sm, y, st)
                                # row 2: row 3's tiles (cascade), its own, then
                                # 3 chunks of padding, into column pi's h path
                                with air.ops.branch(ty == 0) as lo:
                                    acasc[pi].get(ob, indices=[tx, ty])
                                    a_perm(ob, tmp)
                                    h_a.put(ob, indices=[pi])
                                    a_fin(y, m, kn, ob)
                                    a_perm(ob, tmp)
                                    h_a.put(ob, indices=[pi])
                                    a_pad(ob)
                                    h_a.put(ob[0 : 3 * A.CW], indices=[pi])
                                with lo.otherwise():
                                    a_fin(y, m, kn, ob)
                                    acasc[pi].put(ob, indices=[tx, ty - 1])

                    for pi in range(4):
                        pair(pi)

                    # ================= the array
                    def array_herd(base, col, n):
                        with air.herd(
                            [range(n), range(R)],
                            name=f"arr{base}",
                            shape=(n, R),
                            at=(col, ROW0),
                            params=[lay],
                        ) as he:

                            @he.body
                            def _(tx, ty):
                                cx = tx + base if base else tx
                                p = he.private()
                                ws = [air.alloc([BB], ui8, scope=p) for _ in range(2)]
                                xs = [air.alloc([CH], ui8, scope=p) for _ in range(2)]
                                xc = air.alloc([CH], ui8, scope=p)
                                st = air.alloc([STW], f32, scope=p)
                                hp = air.alloc([HP], ui8, scope=p)
                                hb = air.alloc([R * HP // 4], i32, scope=p)
                                hu = air.alloc([R * HP], ui8, scope=p)
                                yb = air.alloc([YW], f32, scope=p)
                                cnt = air.alloc([64], i32, scope=p)

                                def xget(fn):
                                    with air.ops.branch(cnt[XP] < 1) as b:
                                        x_b.get(xs[0], indices=[cx, ty])
                                        fn(xs[0])
                                    with b.otherwise():
                                        x_b.get(xs[1], indices=[cx, ty])
                                        fn(xs[1])

                                def wget(fn):
                                    with air.ops.branch(cnt[WP] < 1) as b:
                                        w_l1.get(ws[0], indices=[cx, ty])
                                        fn(ws[0])
                                    with b.otherwise():
                                        w_l1.get(ws[1], indices=[cx, ty])
                                        fn(ws[1])

                                def ya():
                                    y_a.put(yb, indices=[cx, ty])

                                def h_tok():
                                    with air.ops.branch(ty == 0):
                                        ar_tok(hu, cnt)
                                        h_a.put(hu, indices=[cx])

                                def h_dummies(n):
                                    with air.ops.branch(ty == 0):
                                        for _d in air.sequential(0, n):
                                            ar_dum(hu)
                                            h_a.put(hu, indices=[cx])

                                def rt(k):
                                    return coerce_index(cnt[k])

                                ar_init(cnt, lay, cx, ty)
                                # ---- QKV unit: x1 4 times, a pass each
                                ar_qzero(st, 10)
                                for pp in air.sequential(0, rt(K4)):
                                    ar_qpass(cnt, pp)
                                    xget(lambda b: ar_xd(b, cnt))
                                    for _cb in air.sequential(0, rt(K23)):
                                        xget(lambda b: ar_x(b, xc, cnt))
                                        for j in air.sequential(0, rt(NR)):
                                            wget(
                                                lambda wv, j=j: ar_qblk(
                                                    xc, wv, st, cnt, j
                                                )
                                            )
                                # its h path: 12 dummies; QKV out; then the
                                # pair's o (8) and padding (3); the token
                                h_dummies(rt(K12))
                                for _i in air.sequential(0, rt(K12)):
                                    xget(lambda b: ar_ho(b, st, cnt))
                                for j in air.sequential(0, rt(K10)):
                                    ar_qflush(st, yb, j)
                                    ya()
                                if not SKIPO:
                                    for _i in air.sequential(0, rt(K11)):
                                        xget(lambda b: ar_ho(b, st, cnt))
                                    h_tok()
                                # ---- O partial over the o in L1, 2 passes
                                for _ps in air.sequential(0, rt(K2)):
                                    ar_qzero(st, 12)
                                    for k in air.sequential(0, rt(K8)):
                                        for j in air.sequential(0, rt(K12)):
                                            wget(
                                                lambda wv, j=j, k=k: ar_oblk(
                                                    st, wv, cnt, j, k
                                                )
                                            )
                                    for j in air.sequential(0, rt(K12)):
                                        ar_qflush(st, yb, j)
                                        ya()
                                # ---- MoE units
                                xget(lambda b: mo_plan0(b, st, cnt))
                                for _u in air.sequential(0, rt(TALL)):
                                    mo_unit(cnt)
                                    with air.ops.branch(cnt[LIVE] > 0) as lv:
                                        for _s in air.sequential(0, rt(KUNIT)):
                                            mo_pre(cnt)
                                            for flag, xb in (
                                                (0, 0),
                                                (1, 1),
                                                (2, 0),
                                                (3, 1),
                                            ):
                                                with air.ops.branch(cnt[flag] > 0):
                                                    x_b.get(xs[xb], indices=[cx, ty])
                                                    mo_xin(xs[xb], xc, st, cnt)
                                            wget(
                                                lambda wv: mo_step(xc, wv, st, hp, cnt)
                                            )
                                            with air.ops.branch(cnt[HF] > 0):
                                                with air.ops.branch(ty < R - 1):
                                                    casc.get(hb, indices=[cx, ty])
                                                with air.ops.branch(ty > 0) as up:
                                                    mo_place(hp, hb, hu, cnt)
                                                    casc.put(hb, indices=[cx, ty - 1])
                                                with up.otherwise():
                                                    mo_place(hp, hb, hu, cnt)
                                                    h_a.put(hu, indices=[cx])
                                    with lv.otherwise():
                                        h_dummies(rt(K23))
                                        for _q in air.sequential(0, rt(K119)):
                                            xget(lambda b: ar_xd(b, cnt))
                                    h_tok()
                                    mo_next(cnt)
                                for j in air.sequential(0, rt(K24)):
                                    mo_sflush(st, yb, j)
                                    ya()

                    array_herd(0, COL0, C)

        launch.body(body)

    return launch.build(target="npu2")


# ------------------------------------------------------------------ packing


def raw(w, L, name):
    return w.raw(f"model.layers.{L}.self_attn.{name}.weight").view(torch.uint8).numpy()


Q_PASSES = ((0, 3), (3, 6), (6, 8), (8, 10))


def pack_wd24(w, L):
    """Dense weights per column and shim channel, in the array's order: QKV
    in 4 passes (local row groups 0-2, 3-5, 6-7, 8-9; cb outer), then the O
    partial of pair c (o_proj's 24 row groups x the pair's 8 column blocks
    in arrival order, row groups 0-11 then 12-23, cb outer):
    [C][2][NBLK][2 * BB]."""
    q, k, v, o = (raw(w, L, n) for n in ("q_proj", "k_proj", "v_proj", "o_proj"))
    wd = np.empty((C, 2, NBLK, 2, BB), np.uint8)
    for c in range(C):
        a = np.concatenate([q[8 * c : 8 * c + 8], k[c : c + 1], v[c : c + 1]])
        parts = []
        for r0, r1 in Q_PASSES:
            parts.append(a[r0:r1].transpose(1, 0, 2, 3))  # [cb][rg][rb][BB]
        # the pair's o chunks: head 2c + 1's 4 (row 3, first), then 2c's
        cbs = [8 * c + 4 + i for i in range(4)] + [8 * c + i for i in range(4)]
        for r0, r1 in ((0, 12), (12, 24)):
            parts.append(o[r0:r1][:, cbs].transpose(1, 0, 2, 3))
        for hh in range(2):
            wd[c, hh] = np.concatenate(
                [pp[:, :, 2 * hh : 2 * hh + 2].reshape(-1, 2, BB) for pp in parts]
            )
    return wd.reshape(C, 2, NBLK, 2 * BB)


def pack_wep(we):
    """One layer's experts [32, 69, 23, 4, BB] in stream order per shim
    channel: [32][2][UNIT][2 * BB], passes 0-3 then down, cb outer."""
    rows = ((0, 12), (12, 24), (24, 36), (36, 46), (46, 69))
    out = np.empty((M.E, 2, UNIT, 2, BB), np.uint8)
    for hh in range(2):
        at = 0
        for r0, r1 in rows:
            n = (r1 - r0) * NCB
            out[:, hh, at : at + n] = (
                we[:, r0:r1, :, 2 * hh : 2 * hh + 2]
                .transpose(0, 2, 1, 3, 4)
                .reshape(M.E, n, 2, BB)
            )
            at += n
    return out.reshape(M.E, 2, UNIT, 2 * BB)


def expert_bundle(w, L):
    name = f"model.layers.{L}.ffn_gate_up_down_exps.weight"
    return w._f.get_slice(name)[:].view(torch.uint8).numpy()


def pack_prm(w, L, h0=None):
    """The wave's PRM for both residual cores: [2][NPRM * STG] float32."""
    n1, n2 = (np.asarray(t, np.float32) for t in w.norms(L))
    bo = np.asarray(w.attn(L)["bo"], np.float32)
    wr, br = (np.asarray(t, np.float32) for t in w.router(L))
    out = np.zeros((2, NPRM * STG), np.float32)
    o = 45 * STG
    nb = np.zeros(3072, bfloat16)
    nb[:D] = n1.astype(bfloat16)
    n1w = nb.view(np.float32)  # 1536 words
    bow = np.zeros(3072, np.float32)
    bow[:D] = bo
    n2b = np.zeros(3072, bfloat16)
    n2b[:D] = n2.astype(bfloat16)
    n2b[D : D + 32] = br.astype(bfloat16)
    n2w = n2b.view(np.float32)
    rt = wr.astype(bfloat16).T.reshape(180, 16, 32)  # [stage][16 dims][32]
    rtw = np.ascontiguousarray(rt).view(np.float32).reshape(-1)
    for c in range(2):
        if h0 is not None:
            out[c, :o] = np.asarray(h0[4 * c : 4 * c + 4], np.float32).ravel()
        at = o
        for seg in (n1w, bow, n2w, rtw):
            out[c, at : at + seg.size] = seg
            at += seg.size
    assert at == NPRM * STG
    return out


def run_scalars(P):
    b0s = max(0, P - (M.WINDOW - 1)) // 16
    bt = P // 16
    return np.array([P, b0s, bt + 2 - b0s, bt + 2, bt], np.int32)


def cache_identity(w, packers):
    """What a packed cache is made from: the bundle file and the source of
    the functions that pack it."""
    import hashlib
    import inspect

    st = Path(w.path).stat()
    h = hashlib.sha256()
    for f in packers:
        h.update(inspect.getsource(f).encode())
    return dict(
        bundle=f"{Path(w.path).resolve()} {st.st_size} {st.st_mtime_ns}",
        packer=h.hexdigest(),
    )


def weight_cache(d, identity, makers, probe, log=print):
    """{name: make()} saved once as d/name.npy and loaded memory-mapped. The
    cache records identity and is rebuilt when it changes; a cache from
    before the record is kept if its `probe` entry repacks identically."""
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    record = d / "manifest.json"
    made = json.loads(record.read_text()) if record.is_file() else None
    if made is None and (d / f"{probe}.npy").is_file():
        old = np.load(d / f"{probe}.npy", mmap_mode="r")
        made = identity if np.array_equal(old, makers[probe]()) else {}
    if made is not None and made != identity:
        log(f"{d}: packed from another bundle or packer; repacking")
        record.unlink(missing_ok=True)
        for name in makers:
            (d / f"{name}.npy").unlink(missing_ok=True)
    t0, packed = time.time(), 0
    for name, make in makers.items():
        f = d / f"{name}.npy"
        if not f.is_file():
            np.save(d / f"{name}.tmp.npy", make())
            os.replace(d / f"{name}.tmp.npy", f)
            packed += 1
    if made != identity or not record.is_file():
        record.write_text(json.dumps(identity, indent=2) + "\n")
        log(f"{d}: {packed} of {len(makers)} packed in {time.time() - t0:.0f} s")
    return {name: np.load(d / f"{name}.npy", mmap_mode="r") for name in makers}


def packed_layers(w, wcache, nl=M.LAYERS, log=print):
    """Layers 0 .. nl - 1's dense (wd24_l) and expert (wep_l) weights in the
    program's stream order."""
    makers = {}
    for l in range(nl):
        makers[f"wd24_{l}"] = lambda l=l: pack_wd24(w, l)
        makers[f"wep_{l}"] = lambda l=l: pack_wep(expert_bundle(w, l))
    identity = cache_identity(w, (raw, pack_wd24, pack_wep, expert_bundle))
    return weight_cache(wcache, identity, makers, "wd24_0", log)


def packed_head(w, head_wcache, log=print):
    """The LM head in dense16's order (verify_b8.lm_head_bundle)."""
    import verify_b8 as V

    identity = cache_identity(w, (V.lm_head_bundle,))
    makers = {"lm_head": lambda: V.lm_head_bundle(w)}
    return weight_cache(head_wcache, identity, makers, "lm_head", log)["lm_head"]


# ------------------------------------------------------------------ runtime


def compile_fused(root, nl):
    """Build layers24 for nl waves in root/layers24_<nl> unless it holds this
    build (sources + module hashed): the verify_b8.compile_program dict."""
    import verify_b8 as V

    return V.compile_program(
        root, f"layers24_{nl}", compile_kernels, lambda: build_module(nl), "layers24"
    )


def compile_head(root):
    """Build verify_b8's LM head (dense16 over the repacked Q4_1 head) in
    root/lm_head unless it holds this build."""
    import verify_b8 as V
    import dense16 as DN
    from q41_b8 import compile_kernel

    return V.compile_program(
        root,
        "lm_head",
        compile_kernel,
        lambda: DN.build_module(V.NRG_HEAD, NCB),
        "dense16",
    )


class Fused24:
    """The 24-layer verify body as one dispatch (layers24) and verify_b8's
    LM head: forward(ids, P, taps) -> (logits [8, vocab], {layer: h [8, D]}),
    VerifyB8's interface. Weights, routers, norms and the KV cache are device
    buffers loaded once; a verify writes h0 (the embeddings), the RoPE rows of
    P when P changes, and the scalars, then reads the taps."""

    def __init__(
        self,
        w,
        root,
        cap=CAP,
        spin=True,
        log=print,
        nl=None,
        wcache=str(M.CACHE / "layers24"),
        head_root=str(M.BUILD / "verify_b8"),
        head_wcache=None,
    ):
        """root and head_root: the build directories of the body
        (layers24_<nl>) and the LM head (lm_head); wcache and head_wcache
        their packed weights (head_wcache: head_root/weights_tiled)."""
        import pyxrt as xrt

        import verify_b8 as V

        self.V, self.xrt = V, xrt
        nl = nl or M.LAYERS
        self.nl, self.w, self.cap, self.spin = nl, w, cap, spin
        assert cap <= CAP
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        art = compile_fused(root, nl)
        head_art = compile_head(head_root)
        log(f"programs ready in {time.time() - t0:.0f} s")
        self.dev = xrt.device(0)
        try:
            self.prog = V.Program(self.dev, art)
        except RuntimeError:
            # a repeated launch's kernel sits in the segment
            art = dict(art, kernel=art["kernel"].replace("main:", "seg:"))
            self.prog = V.Program(self.dev, art)
        b = self.b = V.Bufs(self.dev)
        packed = packed_layers(w, wcache, nl, log)
        head_wcache = head_wcache or Path(head_root) / "weights_tiled"
        t0 = time.time()
        wd_n = C * 2 * NBLK * 2 * BB
        we_n = M.E * 2 * UNIT * 2 * BB
        self.kv_n = 4 * CAPB * 4096 * 2
        bl_n = 4 * A.UNIT * 2
        self.prm_n = 2 * NPRM * STG * 4
        ho_n = 2 * 4 * D * 4
        self.WD, wd = b.new(nl * wd_n)
        self.WE, we = b.new(nl * we_n)
        self.KV, self.kvm = b.new(nl * self.kv_n)
        self.BL, self.blm = b.new(nl * bl_n)
        self.PR, self.prm = b.new(nl * self.prm_n)
        self.HO, self.hom = b.new(nl * ho_n)
        self.kvm[:] = 0
        bl = self.blm.view(bfloat16).reshape(nl, 4, 2, 2, 1024)
        prm = self.prm.view(np.float32).reshape(nl, 2, NPRM * STG)
        for l in range(nl):
            wd[l * wd_n : (l + 1) * wd_n] = (
                np.asarray(packed[f"wd24_{l}"]).view(np.uint8).ravel()
            )
            we[l * we_n : (l + 1) * we_n] = (
                np.asarray(packed[f"wep_{l}"]).view(np.uint8).ravel()
            )
            bl[l, :, :, 1] = A.pack_lb(w, l).reshape(4, 2, 1024)
            prm[l] = pack_prm(w, l, None)
        for bo in (self.WD, self.WE, self.KV, self.BL, self.PR):
            bo.sync(b.TO)
        self.run, self.pad = self.prog.run(
            [self.WD, self.WE, self.KV, self.BL, self.PR, self.HO]
        )
        # the LM head (verify_b8's): 7 dispatches of one ELF
        self.head = V.Program(self.dev, head_art)
        self.WL, wl = b.new(V.NRG_LM * NCB * R * BB)
        wl[:] = np.asarray(packed_head(w, head_wcache, log)).view(np.uint8).ravel()
        self.WL.sync(b.TO)
        self.XL, self.xlm = b.new(NCB * M.CHUNK2)
        self.YL, self.ylm = b.new(V.NRG_LM * R * A.YW * 4)
        wn, yn = V.NRG_HEAD * NCB * R * BB, V.NRG_HEAD * R * A.YW * 4
        self.head_runs = [
            self.head.run(
                [b.sub(self.WL, wn, i * wn), self.XL, b.sub(self.YL, yn, i * yn)]
            )
            for i in range(V.NHEAD)
        ]
        self.final = w.final_norm().double().numpy()
        self.emb = V.embedding(w)
        self.P_at = None
        log(f"weights on the device in {time.time() - t0:.0f} s")
        self.reset_times()

    def reset_times(self):
        self.t = dict.fromkeys(("host", "put", "body", "get", "head"), 0.0)
        self.n = 0

    def seed(self, kv):
        """kv[layer] = (k, v) [n, 8, 64] (post bias, k post RoPE)."""
        for l in range(self.nl):
            m = self.kvm[l * self.kv_n : (l + 1) * self.kv_n].view(bfloat16)
            m[:] = 0
            A.seed_kv(
                np.asarray(kv[l][0]),
                np.asarray(kv[l][1]),
                m.reshape(4, CAPB, 2, 2048),
            )
            self.KV.sync(self.b.TO, self.kv_n, l * self.kv_n)

    def read_kv(self, l, n):
        self.KV.sync(self.b.FROM, self.kv_n, l * self.kv_n)
        m = self.kvm[l * self.kv_n : (l + 1) * self.kv_n].view(bfloat16)
        return A.read_kv(m.reshape(4, CAPB, 2, 2048), n)

    def forward(self, ids, P, taps=(), logits=True):
        """logits=False skips the LM head (returns None for the logits)."""
        clock = time.perf_counter
        t, b, V = self.t, self.b, self.V
        assert 0 <= P and P + TOK <= self.cap
        t0 = clock()
        h0 = self.emb[np.asarray(ids, np.int64)].astype(np.float32)
        prm = self.prm.view(np.float32).reshape(self.nl, 2, NPRM * STG)
        for c in range(2):
            prm[0, c, : 45 * STG] = h0[4 * c : 4 * c + 4].ravel()
        t1 = clock()
        for c in range(2):
            self.PR.sync(b.TO, 45 * STG * 4, c * NPRM * STG * 4)
        if self.P_at != P:
            bl = self.blm.view(bfloat16).reshape(self.nl, 4, 2, 2, 1024)
            bl[:, :, :, 0] = A.pack_rws(P)
            self.BL.sync(b.TO)
            self.prog.scalars(self.pad, dict(enumerate(run_scalars(P), 6)))
            self.P_at = P
        t2 = clock()
        self.prog.go(self.run, self.spin)
        t3 = clock()
        self.HO.sync(b.FROM)
        ho = self.hom.view(np.float32).reshape(self.nl, TOK, D)
        hl = ho[-1].astype(np.float64)
        out = {l: ho[l].astype(np.float64) for l in taps}
        if not np.isfinite(hl).all():
            raise FloatingPointError(M.SUM_OVERFLOW)
        t4 = clock()
        if not logits:
            t["host"] += t1 - t0
            t["put"] += t2 - t1
            t["body"] += t3 - t2
            t["get"] += t4 - t3
            self.n += 1
            return None, out
        xt = V.to_tiles2(M.rmsnorm(hl, self.final))
        self.xlm[: xt.nbytes] = xt.view(np.uint8)
        self.XL.sync(b.TO, xt.nbytes, 0)
        for run, _ in self.head_runs:
            self.head.go(run, self.spin)
        y = self.ylm.view(np.float32)
        self.YL.sync(b.FROM)
        logits = (
            y.reshape(V.NRG_LM, R, TOK, RB)
            .transpose(2, 0, 1, 3)
            .reshape(TOK, -1)[:, : V.VOCAB]
        )
        t5 = clock()
        t["host"] += t1 - t0
        t["put"] += t2 - t1
        t["body"] += t3 - t2
        t["get"] += t4 - t3
        t["head"] += t5 - t4
        self.n += 1
        return logits, out


def bf16_step(x):
    """One BF16 step at the magnitude of x."""
    return float(np.spacing(np.float32(abs(x)))) * 2**16


def check_s4(
    w, root, contexts, compare_b8, out_json, timing_at, ntime, **fused_options
):
    """S4/S5: the 24-wave verify against the CPU Reference (argmax) and,
    optionally, verify_b8 (per-layer taps, same seeded cache). A row passes
    when the device's token is the Reference's, or ties with it: the
    Reference's own logits for the two are within one BF16 step of its top
    (the rule DFlash's loop check applies to its oracle)."""
    import verify_b8 as V

    fz = Fused24(w, root, **fused_options)
    vb = V.VerifyB8(w, str(M.BUILD / "verify_b8")) if compare_b8 else None
    head = V.reference_head(w)
    res, ok = [], True
    for P in contexts:
        ids = A.prompt(w, P + 2 * TOK)
        ref = g.Reference(w)
        ref.forward(ids[:P])
        kv = [
            (k.transpose(0, 1).double().numpy(), v.transpose(0, 1).double().numpy())
            for k, v in ref.kv
        ]
        fz.seed(kv)
        if vb is not None:
            vb.seed(kv)
        blk = ids[P : P + TOK]
        collect = []
        ref.forward(blk, collect=collect)
        lg, taps = fz.forward(blk, P, taps=range(M.LAYERS))
        rows = []
        if vb is not None:
            lgb, tapsb = vb.forward(blk, P, taps=range(M.LAYERS))
        for l in range(M.LAYERS):
            want, want_top = collect[l]
            _, rel = M.compare(taps[l], want.numpy())
            r = dict(layer=l, rel_ref=float(rel))
            if vb is not None:
                r["rel_b8"] = float(M.compare(taps[l], tapsb[l])[1])
            rows.append(r)
        ref_lg = M.rmsnorm(collect[-1][0].double().numpy(), fz.final) @ head.T
        got, want = lg.argmax(-1), ref_lg.argmax(-1)
        agree = int((got == want).sum())
        # routing: per layer, from the device's own input to the layer, the
        # rows whose top-4 differs between the host's float64 router and the
        # device planner's arithmetic (bf16 x2 . bf16 router + bf16 bias)
        h_in = fz.w.embed(torch.as_tensor(list(blk))).double().numpy()
        kvd = []
        route_diff = []
        for l in range(M.LAYERS):
            n1, n2 = (t.double().numpy() for t in w.norms(l))
            kd, vd = fz.read_kv(l, P)
            o, _ = M.attention_reference(w.attn(l), l, M.rmsnorm(h_in, n1), (kd, vd), P)
            x2 = M.rmsnorm(h_in + o, n2)
            wr, br = (t.double().numpy() for t in w.router(l))
            top64, _ = M.route(x2, wr, br)
            bf = (
                lambda a: np.asarray(a, np.float32).astype(bfloat16).astype(np.float64)
            )  # noqa: E731
            topd, _ = M.route(bf(x2), bf(wr), bf(br))
            route_diff.append(
                sum(set(a) != set(b) for a, b in zip(top64.tolist(), topd.tolist()))
            )
            h_in = taps[l]
        misses = [
            dict(
                row=r,
                ref_gap=float(ref_lg[r, want[r]] - ref_lg[r, got[r]]),
                ref_gap_sd=float(
                    (ref_lg[r, want[r]] - ref_lg[r, got[r]]) / ref_lg[r].std()
                ),
                bf16_step=bf16_step(ref_lg[r, want[r]]),
                tied=bool(
                    ref_lg[r, want[r]] - ref_lg[r, got[r]]
                    <= bf16_step(ref_lg[r, want[r]])
                ),
            )
            for r in range(TOK)
            if got[r] != want[r]
        ]
        rec = dict(
            P=P,
            argmax_agree=agree,
            device=got.tolist(),
            reference=want.tolist(),
            layers=rows,
            misses=misses,
            route_rows_differ=route_diff,
            logits_rel=float(M.compare(lg, ref_lg)[1]),
        )
        msg = " ".join(
            f"{r['rel_ref']:.1e}" + (f"/{r['rel_b8']:.1e}" if "rel_b8" in r else "")
            for r in rows
        )
        print(
            f"P={P}: per-layer h rel to Reference"
            + ("/to verify_b8" if vb else "")
            + f": {msg}",
            flush=True,
        )
        if vb is not None:
            agree_b8 = int((lgb.argmax(-1) == want).sum())
            rec["argmax_agree_b8"] = agree_b8
            print(f"P={P}: verify_b8 argmax agree {agree_b8}/8", flush=True)
        print(
            f"P={P}: argmax agree {agree}/8 device {got.tolist()} reference "
            f"{want.tolist()}; logits rel {rec['logits_rel']:.2e}"
            + "".join(
                f"; row {d['row']} miss: Reference gap {d['ref_gap']:.3f} "
                f"({d['ref_gap_sd']:.3f} sd, "
                f"{'within' if d['tied'] else 'over'} one BF16 step "
                f"{d['bf16_step']:.3f})"
                for d in misses
            ),
            flush=True,
        )
        print(
            f"P={P}: rows whose top-4 differs (host float64 vs device-style bf16 "
            f"router, on the device's input) per layer: {route_diff}; total "
            f"{sum(route_diff)} of {8 * M.LAYERS}",
            flush=True,
        )
        ok &= all(d["tied"] for d in misses)
        res.append(rec)
    timing = []
    for Pt in timing_at:
        blk = A.prompt(w, TOK)
        fz.forward(blk, Pt)
        fz.reset_times()
        walls = []
        for _ in range(ntime):
            t0 = time.perf_counter()
            lg, _ = fz.forward(blk, Pt)
            int(lg.argmax(-1)[0])
            walls.append(time.perf_counter() - t0)
        br = {k: v / fz.n * 1e3 for k, v in fz.t.items()}
        wall = float(np.mean(walls)) * 1e3
        # the turns each layer ran (host routing of the device's own x2: it
        # matched the device planner on 192/192 rows in S4)
        _, tp = fz.forward(blk, Pt, taps=range(M.LAYERS))
        h_in = fz.w.embed(torch.as_tensor(list(blk))).double().numpy()
        turns = []
        for l in range(M.LAYERS):
            n1, n2 = (t.double().numpy() for t in w.norms(l))
            kd, vd = fz.read_kv(l, Pt)
            o, _ = M.attention_reference(
                w.attn(l), l, M.rmsnorm(h_in, n1), (kd, vd), Pt
            )
            wr, br_ = (t.double().numpy() for t in w.router(l))
            top, _ = M.route(M.rmsnorm(h_in + o, n2), wr, br_)
            turns.append(-(-len(set(top.ravel().tolist())) // 4))
            h_in = tp[l]
        print(f"timing P={Pt}: turns per layer {turns} (sum {sum(turns)})", flush=True)
        print(
            f"timing P={Pt}: wall {wall:.2f} ms (min {min(walls) * 1e3:.2f}); "
            + ", ".join(f"{k} {v:.2f}" for k, v in br.items()),
            flush=True,
        )
        timing.append(
            dict(
                P=Pt,
                wall_ms=wall,
                walls_ms=[x * 1e3 for x in walls],
                breakdown_ms=br,
                turns=turns,
            )
        )
    if out_json:
        Path(out_json).write_text(
            json.dumps(dict(runs=res, timing=timing, passed=bool(ok)), indent=2) + "\n"
        )
    print("PASS!" if ok else "failed.")
    return ok


# ------------------------------------------------------------------ test


def debug_run(art, args, sc, sts, layers, P, timeout=20):
    """Run through pyxrt; on a timeout read every buffer back and say what
    the device got to: the attention's tail write-back (QKV, pre, attention
    ran) and the taps."""
    import pyxrt as xrt
    from air.backend.xrt import _HostSide

    import verify_b8 as V

    d = Path(".").resolve()

    def program(kname):
        return V.Program(
            xrt.device(0),
            dict(
                elf=str(d / "air.elf"),
                kernel=kname,
                params=str(d / "params.txt"),
                host=_HostSide(str(d / "air_project" / "host")),
            ),
        )

    try:
        prog = program(art.kernel)
    except RuntimeError:
        # a repeated launch's kernel sits in the segment
        prog = program(art.kernel.replace("main:", "seg:"))
    b = V.Bufs(prog.dev)
    bos, maps = [], []
    for x in args:
        bo, m = b.new(x.nbytes)
        m[:] = np.ascontiguousarray(x).view(np.uint8).ravel()
        bo.sync(b.TO)
        bos.append(bo)
        maps.append(m)
    run, pad = prog.run(bos)
    if pad is not None:
        prog.scalars(pad, dict(enumerate([int(v) for v in sc], len(args))))
    t0 = time.perf_counter()
    run.start()
    done = prog.done
    hung = False
    last = None
    while run.state() != done:
        st_ = run.state()
        if st_ != last:
            print(
                f"  state {st_} at {1e3 * (time.perf_counter() - t0):.1f} ms",
                flush=True,
            )
            last = st_
        if time.perf_counter() - t0 > timeout:
            hung = True
            break
    ms = (time.perf_counter() - t0) * 1e3
    print(
        f"{'HUNG' if hung else 'done'} after {ms:.1f} ms, state {run.state()}",
        flush=True,
    )
    for bo in bos:
        bo.sync(b.FROM)
    kv = maps[2].view(bfloat16).reshape(args[2].shape)
    ho = maps[5].view(np.float32).reshape(args[5].shape)
    w = g.GptOssQ4nx()
    h = sts[layers[0]][2][:TOK].astype(np.float64)
    for i, l in enumerate(layers):
        kp, vp, _ = sts[l]
        k_d, v_d = A.read_kv(kv[i], P + TOK)
        n1, n2 = (t.double().numpy() for t in w.norms(l))
        x1 = M.rmsnorm(h, n1)
        o_ref, (kr, vr) = M.attention_reference(w.attn(l), l, x1, (kp, vp), P)
        _, rk = M.compare(k_d[P:], kr)
        _, rv = M.compare(v_d[P:], vr)
        hd = ho[i].reshape(TOK, D).astype(np.float64)
        _, rh = M.compare(hd - h, o_ref)
        print(
            f"wave {i}: new K rel {rk:.2e} V rel {rv:.2e}; HO |max| "
            f"{np.abs(hd).max():.3g}, HO - h vs attention+bo rel {rh:.2e}",
            flush=True,
        )
        if STOP == 5:
            lgd = np.concatenate(
                [ho[i, 0, :128].reshape(4, 32), ho[i, 1, :128].reshape(4, 32)]
            )
            x2 = M.rmsnorm(h + o_ref, n2)
            wr, br = (t.double().numpy() for t in w.router(l))
            lgh = x2 @ wr.T + br
            print(
                f"device logits vs host: rel {M.compare(lgd, lgh)[1]:.2e}; top4 same rows "
                f"{sum(set(np.argsort(-lgd[r])[:4]) == set(np.argsort(-lgh[r])[:4]) for r in range(8))}/8"
            )
        if STOP == 4:
            pl = ho[i, 0, :256].copy()
            T, ids, sc = (
                pl.view(np.int32)[0],
                pl.view(np.int32)[8:40],
                pl[64:256].reshape(-1, 8),
            )
            h_att = h + o_ref
            x2 = M.rmsnorm(h_att, n2)
            wr, br = (t.double().numpy() for t in w.router(l))
            top, wts = M.route(x2, wr, br)
            ex, scr = M.plan(top, wts)
            print(f"device plan: T {T} ids {ids.tolist()}")
            print(f"host plan:   ex {ex.tolist()}")
            dev_sets = (
                [
                    set(
                        int(ids[s])
                        for s in range(32)
                        if ids[s] >= 0 and abs(sc[s % 24 if False else s, r]) > 0
                    )
                    for r in range(TOK)
                ]
                if False
                else None
            )
        h = M.layer_reference(w, l, h, (kp, vp), P)[0]
    return hung


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-p", "--print-module-only", action="store_true")
    ap.add_argument("--compile-only", action="store_true")
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--pos", type=int, default=140)
    ap.add_argument("--wcache", default=str(M.CACHE / "layers24"))
    ap.add_argument("--output")
    ap.add_argument(
        "--debug", action="store_true", help="pyxrt run; on a hang read back"
    )
    ap.add_argument(
        "--s4", default="", help="contexts for the 24-wave check, e.g. 20,140,600"
    )
    ap.add_argument(
        "--b8", action="store_true", help="--s4: also compare with verify_b8"
    )
    ap.add_argument("--root", default=str(M.BUILD / "layers24"))
    ap.add_argument(
        "--head-root", default=str(M.BUILD / "verify_b8"), help="the LM head's build"
    )
    ap.add_argument(
        "--head-wcache",
        default=str(M.CACHE / "lm_head"),
        help="the LM head's packed weights",
    )
    ap.add_argument("--time-at", default="", help="--s4: P values to time")
    ap.add_argument("--ntime", type=int, default=5)
    a = ap.parse_args()
    nl = a.layers
    if a.s4 or a.time_at:
        w = g.GptOssQ4nx()
        ok = check_s4(
            w,
            a.root,
            [int(v) for v in a.s4.split(",") if v],
            a.b8,
            a.output,
            [int(v) for v in a.time_at.split(",") if v],
            a.ntime,
            wcache=a.wcache,
            head_root=a.head_root,
            head_wcache=a.head_wcache,
        )
        raise SystemExit(0 if ok else 1)
    if a.print_module_only:
        print(build_module(nl))
        return
    from air.backend.xrt import XRTBackend

    compile_kernels()
    t0 = time.time()
    be = XRTBackend(instance_name="layers24", output_format="elf", stack_size=4096)
    art = be.compile(build_module(nl))
    print(f"compiled in {time.time() - t0:.0f} s", flush=True)
    if a.compile_only:
        return
    w = g.GptOssQ4nx()
    P = a.pos
    layers = list(range(nl))
    ids = A.prompt(w, P + 16)
    t0 = time.time()
    sts = A.ref_states(w, ids[: P + 16], P, layers)
    print(f"reference states: {time.time() - t0:.0f} s", flush=True)
    cache = Path(a.wcache)
    cache.mkdir(parents=True, exist_ok=True)

    def cached(name, make):
        f = cache / f"{name}.npy"
        if not f.is_file():
            np.save(cache / f"{name}.tmp.npy", make())
            os.replace(cache / f"{name}.tmp.npy", f)
        return np.load(f, mmap_mode="r")

    h0 = sts[0][2][:TOK]
    wd = np.stack([cached(f"wd24_{l}", lambda: pack_wd24(w, l)) for l in layers])
    wep = np.concatenate(
        [cached(f"wep_{l}", lambda: pack_wep(expert_bundle(w, l))) for l in layers]
    )
    if WEPL:
        wep = np.ascontiguousarray(wep[:WEPL])
    kvc = np.zeros((nl, 4, CAPB, 2, 2048), bfloat16)
    blob = np.zeros((nl, 4, A.UNIT), bfloat16)
    prmv = np.zeros((nl, 2, NPRM * STG), np.float32)
    for i, l in enumerate(layers):
        kp, vp, _ = sts[l]
        A.seed_kv(kp, vp, kvc[i])
        blob[i] = A.pack_blob(A.pack_lb(w, l), P)
        prmv[i] = pack_prm(w, l, h0 if i == 0 else None)
    ho = np.zeros((nl, 2, 4 * D), np.float32)
    sc = run_scalars(P)
    if a.debug:
        return debug_run(art, [wd, wep, kvc, blob, prmv, ho], sc, sts, layers, P)
    try:
        run = be.load(art)
    except Exception:
        art.kernel = art.kernel.replace("main:", "seg:")
        run = be.load(art)
    t0 = time.perf_counter()
    res = run(wd, wep, kvc, blob, prmv, ho, *[np.int32(v) for v in sc])
    print(f"dispatch {1e3 * (time.perf_counter() - t0):.1f} ms", flush=True)
    got = np.asarray(res[5]).reshape(nl, 2, 4, D)
    hdev = got.reshape(nl, TOK, D)
    # float64 reference, layer by layer from the device's own input
    h = h0.astype(np.float64)
    out = []
    for i, l in enumerate(layers):
        kp, vp, _ = sts[l]
        hr, _, top = M.layer_reference(w, l, h, (kp, vp), P)
        cos, rel = M.compare(hdev[i] - h, hr - h)
        _, relh = M.compare(hdev[i], hr)
        print(
            f"layer {l}: update cos {cos:.6f} rel {rel:.2e}; h rel {relh:.2e}",
            flush=True,
        )
        out.append(dict(layer=l, update_rel=float(rel), h_rel=float(relh)))
        h = hdev[i].astype(np.float64)
    if a.output:
        Path(a.output).write_text(json.dumps(out, indent=2) + "\n")
    ok = all(r["update_rel"] < 2e-2 for r in out)
    print("PASS!" if ok else "failed.")


if __name__ == "__main__":
    main()

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The GPT-OSS-20B DFlash / DFlare drafter body as ONE dispatch:
air.launch(repeat=8), a wave per drafter layer, layers24.py's structure
without the MoE (no router, planner plan or controller): norms, residuals and
the FFN on the device; then the target's LM head program.

Tile map (layers24's)
  (2..5, 2..5)  the array (kernels/draft_array.cc): per wave QKV (4 passes over
                x1), the O partial over the column's attention pair's 8 o
                chunks, the FFN quarter of the column (gate/up 4 passes over
                x2, SiLU(gate) up into the column's h path, down over the 15 h
                chunks), all Q4_1
  memtile 2+c   weights in (host-issued, one transfer per shim channel and
                wave), one block per core; results: 10 QKV groups to pre core
                c, the O partial and the FFN sum (24 row groups) to the
                residual cores (YR, packet)
  XCOL[c]       count-free ring of units [lx (23 x chunks) re-fed 4 times, h
                path lh (15 chunks)]: unit 1 = x1 (QKV), h path 7 dummies + the
                pair's 8 o chunks; unit 2 = x2 (FFN), h path the 15 h chunks
  pair p        pre core (p, 4) (attn_gen.py's draft_pre.o: bias, q/k norm, RoPE)
                and attention cores (p, 2|3) (attn_gen.py's draft_attn.o:
                non-causal, no sinks), the new rows into the cache tail
  (0, 5) (1, 5) residual cores (layers24_gen.py's layers24_res.o): h float32 across
                waves, RMSNorm 1 and 2 rows, + bo, + the 4 columns' partials
                (exact integer sums, so the order they arrive in does not
                change h)
  memtile 6     joins the residual rows for the tile maker
  (6, 5)        tile maker (layers24_gen.py's pl24_tiles): x chunks, two
                limbs
"""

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
import verify_b8 as V  # noqa: E402
import prepare_draft as PD  # noqa: E402
import drafter_npu as DN  # noqa: E402
import layers24_gen  # noqa: E402
from air import api as air  # noqa: E402
from air.api import bf16, f32, i32, ui8  # noqa: E402
from air.api._index import coerce_index  # noqa: E402

g = M.g
R, RB, BB, TOK, NCB, D = M.R, M.RB, M.BB, M.TOK, M.NCB, M.D
C = 4
COL0, ROW0 = 2, 2
XCOL = (1, 0, 6, 7)
PCOL = (0, 1, 6, 7)
JOIN = 6
RES_AT = ((0, 5), (1, 5))
PLAN_AT = (6, 5)
CH = M.CHUNK2  # 2304
YW = TOK * RB
HP = 2 * 4 * 72
NH_PATH = 15  # h path chunks per unit
STW = 12 * 256 + 128 + 23 * 256
G_PASSES = ((0, 8), (8, 16), (16, 24), (24, 30))
Q_PASSES = ((0, 3), (3, 6), (6, 8), (8, 10))
NBLK_Q, NBLK_O, NBLK_G, NBLK_D = 10 * NCB, 24 * 8, 30 * NCB, 23 * 15
NBLK = NBLK_Q + NBLK_O + NBLK_G + NBLK_D  # 1457
CAP, CAPB = A.CAP, A.CAPB
STG = 256
NPRM = 45 + 6 + 12 + 6
RING = 1 << 20
LAYERS = PD.LAYERS
STP = DN.STP
# cnt words of the array program (draft_array.cc)
XP, WP, NR, NH = 0, 1, 2, 4
K2, K4, K7, K8, K10, K12, K15, K23, K24 = range(16, 25)


def compile_kernels():
    import attn_gen
    import layers24_gen

    attn_gen.kernel_object(".", "draft_attn", attn_gen.DRA_FUNCS)
    attn_gen.kernel_object(".", "draft_pre", attn_gen.DPRE_FUNCS)
    layers24_gen.kernel_object(".")
    layers24_gen.kernel_object(".", "layers24_res", layers24_gen.RES_FUNCS)
    peano = os.environ["PEANO_INSTALL_DIR"]
    inc = Path(os.environ["MLIR_AIE_INSTALL_DIR"]) / "include"
    for name in ("draft_array",):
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

    AR, RS, PL, AT, PR = (
        "draft_array",
        "layers24_res",
        "layers24_plan",
        "draft_attn",
        "draft_pre",
    )
    dr_init = k_("dr_init", AR, [i32, i32, i32])
    dr_x, dr_ho, dr_dum = k_("dr_x", AR), k_("dr_ho", AR), k_("dr_dum", AR)
    dr_qzero, dr_szero = k_("dr_qzero", AR, [i32]), k_("dr_szero", AR)
    dr_qpass, dr_gpass = k_("dr_qpass", AR, [i32]), k_("dr_gpass", AR, [i32])
    dr_qblk, dr_dblk = k_("dr_qblk", AR, [i32]), k_("dr_dblk", AR, [i32])
    dr_oblk = k_("dr_oblk", AR, [i32, i32])
    dr_qflush, dr_sflush = k_("dr_qflush", AR, [i32]), k_("dr_sflush", AR, [i32])
    dr_glu, dr_place = k_("dr_glu", AR, [i32]), k_("dr_place", AR)
    res_init, res_h0 = k_("res_init", RS, [i32]), k_("res_h0", RS, [i32])
    res_n1, res_rstd = k_("res_n1", RS), k_("res_rstd", RS)
    res_x1, res_x2 = k_("res_x1", RS, [i32]), k_("res_x2", RS, [i32])
    res_bo, res_n2 = k_("res_bo", RS, [i32]), k_("res_n2", RS, [i32])
    res_gadd = k_("res_gadd", RS, [i32])
    res_grid, res_ungrid = k_("res_grid", RS), k_("res_ungrid", RS)
    res_fwd, res_gaddc = k_("res_fwd", RS), k_("res_gaddc", RS, [i32])
    pl_tiles = k_("pl24_tiles", PL)
    a_setup = k_("dra_setup", AT, [i32])
    a_init, a_tail, a_mark = k_("dra_init", AT), k_("dra_tail", AT), k_("dra_mark", AT)
    a_blk, a_fin = k_("dra_blk", AT), k_("dra_fin", AT)
    a_perm, a_touch = k_("dra_perm", AT), k_("dra_touch", AT)
    pre_init, pre_feed, pre_head = (
        k_(n, PR) for n in ("dpre_init", "dpre_feed", "dpre_head")
    )
    pre_blob = k_("dpre_blob", PR, [i32])

    # ---- tensors (argument order)
    WD = air.tensor([nl, C, 2, NBLK, 2 * BB], ui8)
    KVC = air.tensor([nl, 4, CAPB, 2 * 2048], bf16, inout=True)
    BLOB = air.tensor([nl, 4, A.UNIT], bf16)
    PRM = air.tensor([nl, 2, NPRM * STG], f32)
    HO = air.tensor([nl, 2, 4 * D], f32)
    scal = [air.tensor([], i32, name=n) for n in ("P", "nf", "bt")]

    # ---- channels
    ch = air.channel
    pkt = dict(channel_type="npu_dma_packet")
    w_ex = ch("WEx", size=[C, 2])
    w_l1 = ch("WL1", size=[C, R])
    x_b = ch("XB", size=[C, 1], broadcast_shape=[C, R])
    y_a = ch("YA", size=[C, R])
    feed = [ch(f"Feed{p}") for p in range(4)]
    yr = ch("YR", **pkt)
    rcasc = ch("RCasc", size=[1], channel_type="npu_cascade")
    x_l2 = ch("XL2", size=[1], broadcast_shape=[C])
    casc = ch("Casc", size=[C, R - 1], channel_type="npu_cascade")
    h_a = ch("HA", size=[C], **pkt)
    x_row = ch("XRow", size=[2])
    p_in = ch("PIn")
    prm = ch("Prm", size=[2])
    h_o = ch("HOut", size=[2])
    pb = ch("Pb", size=[1], broadcast_shape=[4])
    pre = [ch(f"Pre{p}", size=[2]) for p in range(4)]
    kvin = [ch(f"KvIn{p}") for p in range(4)]
    kvc = [ch(f"Kv{p}", size=[2]) for p in range(4)]
    wb = [ch(f"Wb{p}") for p in range(4)]
    acasc = [ch(f"ACasc{p}", size=[1, 1], channel_type="npu_cascade") for p in range(4)]

    with air.launch(name="draft8", repeat=nl) as launch:

        def body(w):
            lay = air.rtp(w)
            rt = [air.rtp(t.value) for t in scal]
            Pp, NFp, BTp = rt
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

                    # ================= host side, per wave: every put, then
                    # every get (a get between two puts makes the second wait)
                    for c in range(2):
                        prm.put(PRM[w, c, :], indices=[c])
                    pb.put(BLOB[w, :, :], indices=[0])
                    for c in range(C):
                        for hh in range(2):
                            w_ex.put(WD[w, c, hh, :, :], indices=[c, hh])
                    nf, bt = NFp.as_index(), BTp.as_index()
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
                        lq = l2([R, 10, YW], col, f32)
                        for r in range(R):
                            y_a.get(lq[r, :, :], indices=[c, r])
                        feed[c].put(lq.transpose(1, 0, 2))
                        ly = l2([R, 24 * YW], col, f32)
                        for _ in range(2):
                            for r in range(R):
                                y_a.get(ly[r, :], indices=[c, r])
                            yr.put(ly)

                    # ================= spare memtiles: the ring of units
                    for c in range(C):
                        xc = XCOL[c]
                        lx = l2([NCB, CH], xc)
                        # the h path in one buffer: every h chunk is in
                        # before the array reads any back (unlike layers24's
                        # MoE), and a memtile's even channels share 24 BDs
                        lh = l2([NH_PATH, 2, R, HP // 2], xc)
                        for _ in air.sequential(0, RING):
                            x_l2.get(lx, indices=[c])
                            for _g in air.sequential(0, 4):
                                x_b.put(lx, indices=[c, 0])
                            # [chunk][core][limb][288] in, to_tiles2 order
                            h_a.get(lh.transpose(0, 2, 1, 3), indices=[c])
                            x_b.put(lh, indices=[c, 0])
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

                    # ================= residual cores: token rows 4c .. 4c+3
                    with air.herd(
                        [range(2), range(1)],
                        name="res",
                        shape=(2, 1),
                        at=RES_AT[0],
                        params=[lay],
                    ) as h:

                        @h.body
                        def _(tx, ty):
                            p = h.private()
                            hh = air.alloc([4 * D], f32, scope=p)
                            n2 = air.alloc([3072], bf16, scope=p)
                            stg = air.alloc([STG], f32, scope=p)
                            yp = air.alloc([YW], f32, scope=p)
                            cb = air.alloc([128], i32, scope=p)
                            # core B receives the cascade into its own buffer:
                            # a put and a get on one buffer in the two branches
                            # cannot be ordered
                            cr = air.alloc([128], i32, scope=p)
                            xr = air.alloc([512], f32, scope=p)
                            cnt = air.alloc([16], i32, scope=p)
                            gs = air.alloc([4 * (D // 32)], f32, scope=p)

                            def partials(n):
                                # the columns' partials arrive in any
                                # order: added as integers on a grid, exactly
                                res_grid(hh, gs)
                                with air.ops.branch(tx == 0) as a_:
                                    for k in air.sequential(0, n):
                                        yr.get(yp)
                                        res_gadd(yp, hh, gs, k)
                                        res_fwd(yp, cb)
                                        rcasc.put(cb, indices=[0])
                                with a_.otherwise():
                                    for k in air.sequential(0, n):
                                        rcasc.get(cr, indices=[0])
                                        res_gaddc(cr, hh, gs, k)
                                res_ungrid(hh, gs)

                            res_init(cnt, lay)
                            for k in air.sequential(0, 45):
                                prm.get(stg, indices=[tx])
                                res_h0(stg, hh, cnt, k)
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
                            partials(4 * 4 * layers24_gen.GADD_NRG)
                            res_rstd(hh, cnt)
                            for k in air.sequential(0, NCB):
                                res_x2(hh, n2, cnt, xr, k)
                                x_row.put(xr, indices=[tx])
                            partials(4 * 4 * layers24_gen.GADD_NRG)
                            h_o.put(hh, indices=[tx])

                    # ================= tile maker
                    with herd1("tiles", PLAN_AT) as h:

                        @h.body
                        def _(tx):
                            p = h.private()
                            pc = air.alloc([16 * 64], f32, scope=p)
                            chb = air.alloc([CH], ui8, scope=p)
                            for _u in air.sequential(0, 2):
                                for _k in air.sequential(0, NCB):
                                    p_in.get(pc)
                                    pl_tiles(pc, chb)
                                    x_l2.put(chb, indices=[0])

                    # ================= pairs
                    def pair(pi):
                        with herd1(f"pre{pi}", (PCOL[pi], 4)) as hp:

                            @hp.body
                            def _(tx):
                                p_ = hp.private()
                                bu = air.alloc([1024], bf16, scope=p_)
                                stp = air.alloc([STP], bf16, scope=p_)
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
                            params=[Pp, NFp],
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
                                a_setup(st, Pp)
                                pre[pi].get(qb, indices=[ty])
                                pre[pi].get(kn, indices=[ty])
                                a_init(kn, m, y)
                                for _ in air.sequential(0, NFp.as_index()):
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
                                # row 2: row 3's tiles (cascade), then its own,
                                # into column pi's h path
                                with air.ops.branch(ty == 0) as lo:
                                    acasc[pi].get(ob, indices=[tx, ty])
                                    a_perm(ob, tmp)
                                    h_a.put(ob, indices=[pi])
                                    a_fin(y, m, kn, ob)
                                    a_perm(ob, tmp)
                                    h_a.put(ob, indices=[pi])
                                with lo.otherwise():
                                    a_fin(y, m, kn, ob)
                                    acasc[pi].put(ob, indices=[tx, ty - 1])

                    for pi in range(4):
                        pair(pi)

                    # ================= the array
                    with air.herd(
                        [range(C), range(R)],
                        name="arr",
                        shape=(C, R),
                        at=(COL0, ROW0),
                        params=[lay],
                    ) as he:

                        @he.body
                        def _(tx, ty):
                            p = he.private()
                            ws = [air.alloc([BB], ui8, scope=p) for _ in range(2)]
                            xs = [air.alloc([CH], ui8, scope=p) for _ in range(2)]
                            xcb = air.alloc([CH], ui8, scope=p)
                            st = air.alloc([STW], f32, scope=p)
                            hp = air.alloc([HP], ui8, scope=p)
                            hb = air.alloc([R * HP // 4], i32, scope=p)
                            hu = air.alloc([R * HP], ui8, scope=p)
                            yb = air.alloc([YW], f32, scope=p)
                            cnt = air.alloc([64], i32, scope=p)

                            def xget(fn):
                                with air.ops.branch(cnt[XP] < 1) as b:
                                    x_b.get(xs[0], indices=[tx, ty])
                                    fn(xs[0])
                                with b.otherwise():
                                    x_b.get(xs[1], indices=[tx, ty])
                                    fn(xs[1])

                            def wget(fn):
                                with air.ops.branch(cnt[WP] < 1) as b:
                                    w_l1.get(ws[0], indices=[tx, ty])
                                    fn(ws[0])
                                with b.otherwise():
                                    w_l1.get(ws[1], indices=[tx, ty])
                                    fn(ws[1])

                            def ya():
                                y_a.put(yb, indices=[tx, ty])

                            def rt_(k):
                                return coerce_index(cnt[k])

                            dr_init(cnt, lay, tx, ty)
                            # ---- QKV unit: x1 4 times, a pass each
                            dr_qzero(st, 10)
                            for pp in air.sequential(0, rt_(K4)):
                                dr_qpass(cnt, pp)
                                for _cb in air.sequential(0, rt_(K23)):
                                    xget(lambda b: dr_x(b, xcb, cnt))
                                    for j in air.sequential(0, rt_(NR)):
                                        wget(
                                            lambda wv, j=j: dr_qblk(xcb, wv, st, cnt, j)
                                        )
                            # its h path: 7 dummies (before QKV goes out, so
                            # they precede the pair's o), QKV out, then the
                            # pair's 8 o chunks come back
                            with air.ops.branch(ty == 0):
                                for _d in air.sequential(0, rt_(K7)):
                                    dr_dum(hu)
                                    h_a.put(hu, indices=[tx])
                            for j in air.sequential(0, rt_(K10)):
                                dr_qflush(st, yb, j)
                                ya()
                            for _i in air.sequential(0, rt_(K15)):
                                xget(lambda b: dr_ho(b, st, cnt))
                            # ---- O partial over the o in L1, 2 passes
                            for _ps in air.sequential(0, rt_(K2)):
                                dr_qzero(st, 12)
                                for k in air.sequential(0, rt_(K8)):
                                    for j in air.sequential(0, rt_(K12)):
                                        wget(
                                            lambda wv, j=j, k=k: dr_oblk(
                                                st, wv, cnt, j, k
                                            )
                                        )
                                for j in air.sequential(0, rt_(K12)):
                                    dr_qflush(st, yb, j)
                                    ya()
                            # ---- FFN unit: gate/up 4 passes over x2, each
                            # pass's h chunks into the h path
                            for pp in air.sequential(0, rt_(K4)):
                                dr_gpass(cnt, pp)
                                dr_qzero(st, 8)
                                for _cb in air.sequential(0, rt_(K23)):
                                    xget(lambda b: dr_x(b, xcb, cnt))
                                    for j in air.sequential(0, rt_(NR)):
                                        wget(
                                            lambda wv, j=j: dr_qblk(xcb, wv, st, cnt, j)
                                        )
                                for q in air.sequential(0, rt_(NH)):
                                    dr_glu(st, hp, q)
                                    with air.ops.branch(ty < R - 1):
                                        casc.get(hb, indices=[tx, ty])
                                    with air.ops.branch(ty > 0) as up:
                                        dr_place(hp, hb, hu, cnt)
                                        casc.put(hb, indices=[tx, ty - 1])
                                    with up.otherwise():
                                        dr_place(hp, hb, hu, cnt)
                                        h_a.put(hu, indices=[tx])
                            # ---- down over the 15 h chunks
                            dr_szero(st)
                            for _cb in air.sequential(0, rt_(K15)):
                                xget(lambda b: dr_x(b, xcb, cnt))
                                for j in air.sequential(0, rt_(K23)):
                                    wget(lambda wv, j=j: dr_dblk(xcb, wv, st, cnt, j))
                            for j in air.sequential(0, rt_(K24)):
                                dr_sflush(st, yb, j)
                                ya()

        launch.body(body)

    return launch.build(target="npu2")


# ------------------------------------------------------------------ packing


def unpack_wa(wa):
    """prepare_draft.pack_wa's inverse: q [32], k [4], v [4], o [24] row
    groups [rg, cb, 4, BB]."""
    wa = np.asarray(wa).reshape(C, 2, A.NBLK, 2, BB)
    q = np.empty((32, NCB, R, BB), np.uint8)
    k = np.empty((4, NCB, R, BB), np.uint8)
    v = np.empty((4, NCB, R, BB), np.uint8)
    o = np.empty((24, 32, R, BB), np.uint8)
    perm = [
        8 * kk + 4 * (1 - hh) + i
        for kk in range(4)
        for hh in range(2)
        for i in range(4)
    ]
    for c in range(C):
        a = np.empty((NCB, 10, R, BB), np.uint8)
        b = np.empty((32, 6, R, BB), np.uint8)
        for h in range(2):
            a[:, :, 2 * h : 2 * h + 2] = wa[c, h, : A.NB_A].reshape(NCB, 10, 2, BB)
            b[:, :, 2 * h : 2 * h + 2] = wa[c, h, A.NB_A :].reshape(32, 6, 2, BB)
        a = a.transpose(1, 0, 2, 3)
        q[8 * c : 8 * c + 8], k[c], v[c] = a[:8], a[8], a[9]
        oc = np.empty((6, 32, R, BB), np.uint8)
        oc[:, perm] = b.transpose(1, 0, 2, 3)
        o[c::4] = oc
    return q, k, v, o


def pack_wd8(wa, wgu, wdn):
    """One layer's weights per column and shim channel in the array's order:
    QKV (4 passes, cb outer), the O partial of pair c (rg 0-11 then 12-23, the
    pair's 8 o chunks outer), gate/up of the column's 15 intermediate row
    groups interleaved (4 passes of 8, 8, 8, 6, cb outer), down over the
    column's 15 column blocks (23 rg, cb outer): [C][2][NBLK][2 BB]."""
    q, k, v, o = unpack_wa(wa)
    wgu = np.asarray(wgu)
    wdn = np.asarray(wdn)
    wd = np.empty((C, 2, NBLK, 2, BB), np.uint8)
    for c in range(C):
        a = np.concatenate([q[8 * c : 8 * c + 8], k[c : c + 1], v[c : c + 1]])
        parts = [a[r0:r1].transpose(1, 0, 2, 3) for r0, r1 in Q_PASSES]
        cbs = [8 * c + 4 + i for i in range(4)] + [8 * c + i for i in range(4)]
        for r0, r1 in ((0, 12), (12, 24)):
            parts.append(o[r0:r1][:, cbs].transpose(1, 0, 2, 3))
        gu = np.empty((30, NCB, R, BB), np.uint8)
        gu[0::2] = wgu[15 * c : 15 * c + 15]
        gu[1::2] = wgu[60 + 15 * c : 60 + 15 * c + 15]
        for r0, r1 in G_PASSES:
            parts.append(gu[r0:r1].transpose(1, 0, 2, 3))
        parts.append(wdn[:23, 15 * c : 15 * c + 15].transpose(1, 0, 2, 3))
        for hh in range(2):
            wd[c, hh] = np.concatenate(
                [pp[:, :, 2 * hh : 2 * hh + 2].reshape(-1, 2, BB) for pp in parts]
            )
    return wd.reshape(C, 2, NBLK, 2 * BB)


def pack_prm(small, l):
    """The wave's PRM for both residual cores without h0: [2][NPRM * STG]
    float32 (h0 | n1 bf16 | bo | n2 bf16)."""
    out = np.zeros((2, NPRM * STG), np.float32)
    o = 45 * STG
    nb = np.zeros(3072, bfloat16)
    nb[:D] = small[f"{l}.n1"].astype(bfloat16)
    bow = np.zeros(3072, np.float32)
    bow[:D] = small[f"{l}.bo"]
    n2b = np.zeros(3072, bfloat16)
    n2b[:D] = small[f"{l}.n2"].astype(bfloat16)
    for c in range(2):
        at = o
        for seg in (nb.view(np.float32), bow, n2b.view(np.float32)):
            out[c, at : at + seg.size] = seg
            at += seg.size
    assert at == NPRM * STG
    return out


def fused_scalars(P):
    assert 0 <= P and P + TOK <= CAP
    bt = P // 16
    return np.array([P, bt + 2, bt], np.int32)


# ------------------------------------------------------------------ runtime


def compile_fused(root, nl):
    return V.compile_program(
        root, f"draft8_{nl}", compile_kernels, lambda: build_module(nl), "draft8"
    )


class DrafterFused:
    """drafter_npu.DrafterNPU's interface over the one-dispatch body."""

    def __init__(
        self,
        arch,
        w,
        head=None,
        root=str(DN.BUILD),
        cache=None,
        snapshot=None,
        spin=True,
        log=print,
        dev=None,
        nl=LAYERS,
    ):
        import pyxrt as xrt

        import prepass as PP

        self.arch, self.w, self.spin, self.nl = arch, w, spin, nl
        t0 = time.time()
        art = compile_fused(Path(root), nl)
        d = PD.prepare(arch, cache, log=log, snap=snapshot)
        log(f"fused drafter program and weights ready in {time.time() - t0:.0f} s")
        t0 = time.time()
        self.dev = dev or xrt.device(0)
        try:
            self.prog = V.Program(self.dev, art)
        except RuntimeError:
            # a repeated launch's kernel sits in the segment
            art = dict(art, kernel=art["kernel"].replace("main:", "seg:"))
            self.prog = V.Program(self.dev, art)
        b = self.b = V.Bufs(self.dev)
        small = dict(np.load(d / "small.npz"))
        self.small = small
        self.pp = PP.Prepass(arch, snapshot)
        self.embed = DN.Embed(w)
        self.taps, self.mask_id, self.rope = self.pp.taps, self.pp.mask_id, self.pp.rope
        wd_n = C * 2 * NBLK * 2 * BB
        self.kv_n = 4 * CAPB * 4096 * 2
        bl_n = 4 * A.UNIT * 2
        prm_n = 2 * NPRM * STG * 4
        ho_n = 2 * 4 * D * 4
        self.WD, wd = b.new(nl * wd_n)
        self.KV, self.kvm = b.new(nl * self.kv_n)
        self.BL, self.blm = b.new(nl * bl_n)
        self.PR, self.prm = b.new(nl * prm_n)
        self.HO, self.hom = b.new(nl * ho_n)
        wa = np.load(d / "wa.npy", mmap_mode="r")
        wgu = np.load(d / "wgu.npy", mmap_mode="r")
        wdn = np.load(d / "wdn.npy", mmap_mode="r")
        self.kvm[:] = 0
        bl = self.blm.view(bfloat16).reshape(nl, 4, 2, 2, 1024)
        prm = self.prm.view(np.float32).reshape(nl, 2, NPRM * STG)
        for l in range(nl):
            wd[l * wd_n : (l + 1) * wd_n] = (
                pack_wd8(wa[l], wgu[l], wdn[l]).view(np.uint8).ravel()
            )
            bl[l, :, :, 1] = DN.pack_lb(small, l).reshape(4, 2, 1024)
            prm[l] = pack_prm(small, l)
        for bo in (self.WD, self.KV, self.BL, self.PR):
            bo.sync(b.TO)
        self.run, self.pad = self.prog.run(
            [self.WD, self.KV, self.BL, self.PR, self.HO]
        )
        if head is None:
            import drafter_npu_head as H

            head = H.Head32(w, self.dev, spin=spin, log=log)
        self.head = head
        self.final = small["norm"].astype(np.float64)
        self.P_at = None
        self.n_ctx = 0
        log(f"fused drafter on the device in {time.time() - t0:.0f} s")
        self.reset_times()

    def reset_times(self):
        self.t = dict.fromkeys(
            ("prepass", "ctx_put", "host", "put", "body", "get", "head"), 0.0
        )
        self.n = 0

    def reset(self):
        self.n_ctx = 0

    def add_context(self, taps, positions):
        t0 = time.perf_counter()
        pos = np.asarray(positions)
        assert pos[0] == self.n_ctx and np.all(np.diff(pos) == 1)
        kv = self.pp(taps, pos)
        t1 = time.perf_counter()
        nb = 2 * 2048 * 2
        for l, (k, v) in enumerate(kv[: self.nl]):
            m = self.kvm[l * self.kv_n : (l + 1) * self.kv_n]
            b0, b1 = DN.write_rows(DN.kv_blocks(m), k, v, int(pos[0]))
            for p in range(4):
                self.KV.sync(
                    self.b.TO, (b1 - b0) * nb, l * self.kv_n + (p * CAPB + b0) * nb
                )
        self.n_ctx = int(pos[-1]) + 1
        self.t["prepass"] += t1 - t0
        self.t["ctx_put"] += time.perf_counter() - t1

    def read_kv(self, l, n):
        self.KV.sync(self.b.FROM, self.kv_n, l * self.kv_n)
        return DN.read_rows(
            DN.kv_blocks(self.kvm[l * self.kv_n : (l + 1) * self.kv_n]), n
        )

    def body(self, ids, P):
        """The 8 waves: h after the last layer [8, D] float64."""
        clock = time.perf_counter
        t, b = self.t, self.b
        t0 = clock()
        h0 = self.embed(ids)
        prm = self.prm.view(np.float32).reshape(self.nl, 2, NPRM * STG)
        for c in range(2):
            prm[0, c, : 45 * STG] = h0[4 * c : 4 * c + 4].ravel()
        t1 = clock()
        for c in range(2):
            self.PR.sync(b.TO, 45 * STG * 4, c * NPRM * STG * 4)
        if self.P_at != P:
            cos, sin = self.rope(np.arange(P, P + TOK))
            bl = self.blm.view(bfloat16).reshape(self.nl, 4, 2, 2, 1024)
            bl[:, :, :, 0] = DN.pack_rws(cos, sin)
            self.BL.sync(b.TO)
            self.prog.scalars(self.pad, dict(enumerate(fused_scalars(P), 5)))
            self.P_at = P
        t2 = clock()
        self.prog.go(self.run, self.spin)
        t3 = clock()
        ho_n = 2 * 4 * D * 4
        self.HO.sync(b.FROM, ho_n, (self.nl - 1) * ho_n)
        h = self.hom.view(np.float32).reshape(self.nl, TOK, D)[-1].astype(np.float64)
        if not np.isfinite(h).all():
            raise FloatingPointError(M.SUM_OVERFLOW)
        t4 = clock()
        t["host"] += t1 - t0
        t["put"] += t2 - t1
        t["body"] += t3 - t2
        t["get"] += t4 - t3
        return h

    def forward(self, ids, P):
        assert P == self.n_ctx, (P, self.n_ctx)
        h = self.body(ids, P)
        t0 = time.perf_counter()
        logits = self.head(M.rmsnorm(h, self.final))
        self.t["head"] += time.perf_counter() - t0
        self.n += 1
        return logits

    def draft(self, last, P):
        lg = self.forward([int(last)] + [self.mask_id] * (TOK - 1), P)[1:]
        return lg.argmax(-1), lg


# ------------------------------------------------------------------ check


def check(arch, positions, nl, log=print):
    """The body against stage A (drafter_npu.DrafterNPU, per-layer
    dispatches, each verified) on the same seeded context: h after nl layers
    from the same embeddings, at each P."""
    w = g.GptOssQ4nx()
    fz = DrafterFused(arch, w, head=False, nl=nl, log=log)
    ops = DN.DrafterNPU(arch, w, head=False, dev=fz.dev, log=log)
    rng = np.random.default_rng(3)
    ok, res = True, []
    import prepass as PP

    for P in positions:
        fz.reset()
        ops.reset()
        if P:
            taps = [rng.standard_normal((P, D)).astype(np.float32) for _ in fz.taps]
            fz.add_context(taps, np.arange(P))
            ops.add_context(taps, np.arange(P))
        ids = [int(v) for v in rng.integers(0, 200000, TOK)]
        t0 = time.perf_counter()
        hf = fz.body(ids, P)
        ms = (time.perf_counter() - t0) * 1e3
        # stage A, layer by layer, against each wave's h
        h = w.embed(torch.as_tensor(ids)).double().numpy()
        fz.HO.sync(fz.b.FROM)
        ho = fz.hom.view(np.float32).reshape(nl, TOK, D)
        # teacher-forced: each layer from the fused program's own input
        per = []
        h_in = h
        for l in range(nl):
            ref = _ops_layers(ops, h_in, P, 1, first=l)
            per.append(float(M.compare(ho[l], ref)[1]))
            h_in = ho[l].astype(np.float64)
        log(f"per wave rel (teacher-forced): {' '.join(f'{v:.1e}' for v in per)}")
        rel = max(per)
        good = rel < 5e-3
        ok &= good
        res.append(dict(P=P, rel_per_wave=per, body_ms=ms, passed=bool(good)))
        log(
            f"fused body ({nl} waves) P={P}: worst wave's h rel vs per-layer "
            f"dispatches on the same input {rel:.2e}, {ms:.2f} ms: "
            f"{'PASS' if good else 'FAIL'}"
        )
    return ok, res


def _ops_layers(dr, h, P, nl, first=0):
    """DrafterNPU.forward's body for layers first .. first + nl - 1 (no
    head)."""
    import types

    from ml_dtypes import bfloat16 as _bf

    cos, sin = dr.rope(np.arange(P, P + TOK))
    bl = dr.blm.view(_bf).reshape(DN.LAYERS, 4, 2, 2, 1024)
    bl[:, :, :, 0] = DN.pack_rws(cos, sin)
    dr.BL.sync(dr.b.TO)
    dr.rws_at = P
    b = dr.b
    for l in range(first, first + nl):
        p = dr.L[l]
        xt = V.to_tiles2(M.rmsnorm(h, p["n1"]))
        dr.xam[: xt.nbytes] = xt.view(np.uint8)
        dr.XA.sync(b.TO, xt.nbytes, 0)
        run, pad = dr.att_runs[l]
        dr.att.scalars(pad, dict(enumerate(DN.attn_scalars(P), 5)))
        dr.P_set[l] = P
        dr.att.go(run, True)
        dr.YA.sync(b.FROM)
        h = h + A.from_device(dr.yam.view(np.float32)) + p["bo"]
        xt = V.to_tiles2(M.rmsnorm(h, p["n2"]))
        dr.xgm[: xt.nbytes] = xt.view(np.uint8)
        dr.XG.sync(b.TO, xt.nbytes, 0)
        dr.gu.go(dr.gu_runs[l], True)
        dr.YG.sync(b.FROM)
        y = (
            dr.ygm.view(np.float32)
            .reshape(PD.NRG_GU, R, TOK, RB)
            .transpose(2, 0, 1, 3)
            .reshape(TOK, -1)
            .astype(np.float64)
        )
        m = DN.silu(y[:, : PD.FFN]) * y[:, PD.FFN :]
        xt = V.to_tiles2(m)
        dr.xdm[: xt.nbytes] = xt.view(np.uint8)
        dr.XD.sync(b.TO, xt.nbytes, 0)
        dr.dn.go(dr.dn_runs[l], True)
        dr.YD.sync(b.FROM)
        y = (
            dr.ydm.view(np.float32)
            .reshape(PD.NRG_DN, R, TOK, RB)
            .transpose(2, 0, 1, 3)
            .reshape(TOK, -1)[:, :D]
        )
        h = h + y
    return h


def timing(arch, positions, nl, n=10, log=print):
    """The body dispatch alone (start to done, spin) and the whole body()
    call, n runs at each P after one warm run: (median, min) ms."""
    w = g.GptOssQ4nx()
    fz = DrafterFused(arch, w, head=False, nl=nl, log=log)
    res = []
    for P in positions:
        fz.n_ctx = P
        ids = [200019] * TOK
        fz.body(ids, P)
        go, call = [], []
        for _ in range(n):
            t = dict(fz.t)
            t0 = time.perf_counter()
            fz.body(ids, P)
            call.append(time.perf_counter() - t0)
            go.append(fz.t["body"] - t["body"])
        go, call = np.array(go) * 1e3, np.array(call) * 1e3
        r = dict(
            P=P,
            nl=nl,
            dispatch_ms_median=float(np.median(go)),
            dispatch_ms_min=float(go.min()),
            call_ms_median=float(np.median(call)),
        )
        res.append(r)
        log(
            f"timing nl={nl} P={P}: dispatch median {r['dispatch_ms_median']:.2f} "
            f"min {r['dispatch_ms_min']:.2f} ms, body() median "
            f"{r['call_ms_median']:.2f} ms ({n} runs)"
        )
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-p", "--print-module-only", action="store_true")
    ap.add_argument("--compile-only", action="store_true")
    ap.add_argument("--arch", default="dflare")
    ap.add_argument("--nl", type=int, default=LAYERS)
    ap.add_argument("--positions", default="0,20,140,600,1100")
    ap.add_argument("--root", default=str(DN.BUILD))
    ap.add_argument("--time", default="", help="P values to time the dispatch at")
    ap.add_argument("--output")
    a = ap.parse_args()
    if a.print_module_only:
        print(build_module(a.nl))
        return
    if a.compile_only:
        compile_fused(Path(a.root), a.nl)
        print("compiled")
        return
    if a.time:
        res = timing(a.arch, [int(v) for v in a.time.split(",")], a.nl)
        if a.output:
            Path(a.output).write_text(json.dumps(res, indent=1) + "\n")
        return
    ok, res = check(a.arch, [int(v) for v in a.positions.split(",")], a.nl)
    if a.output:
        Path(a.output).write_text(json.dumps(res, indent=1) + "\n")
    print("PASS!" if ok else "failed.")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# A Hy-Memory decode layer (attention, then the MoE block) in one dispatch, on
# the Qwen3.6 tile map with four attention units, and the layer's shapes and
# weights the 48-layer decode shares:
#
#   columns 0, 1, 6, 7  the Q4_K GEMV array: k and v, then q, to the RoPE core;
#                 o to the RMS core; then the MoE block (moe_block.py)
#   (2, 2)        RMS: the layer's norms and residual adds
#   (2, 3)        RoPE: q / k RMSNorm and RoPE; this token's k and v go to the
#                 DDR cache at its position, q in the units' layout to the kv
#                 cores
#   memtiles 3, 4 the cache of KV heads 0-1 and 2-3 back in 16-key blocks
#   columns 3, 4  four attention units, one KV head and its 8 query heads each
#   column 5      the router GEMV and the bias, the router, GLU
#
# The context length is fixed at build time here.
import argparse
import os
import sys
import tempfile
import types
from pathlib import Path

import filelock
import numpy as np
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "kernel_tests"))
sys.path.insert(0, str(HERE.parents[1] / "fused_decode"))
# llms/ is imported as the air_examples package, not through sys.path
sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(HERE.parents[1])
]

import common  # noqa: E402
import moe_block as MB  # noqa: E402
import router_sig as RS  # noqa: E402
import hy_memory_30b_a3b_q4nx_weights as W  # noqa: E402
from air import api as air  # noqa: E402
from air.api import bf16, f32, i8, i32, ui8  # noqa: E402
from air.backend.xrt import XRTBackend  # noqa: E402
from air_examples.llms.shared.decode import attention as AT  # noqa: E402
from air_examples.llms.shared.decode import layer as DL  # noqa: E402
from rms_core import moe_residual_add, moe_rms_norm  # noqa: E402
from rope_core import rope_compute  # noqa: E402
from air_examples.llms.shared.decode.array import MvmArray, Phase  # noqa: E402
from air_examples.llms.shared.decode import q4k  # noqa: E402
from air_examples.llms.shared.moe import decode as MD  # noqa: E402
from air_examples.llms.shared.moe import glu as MG  # noqa: E402
from air_examples.llms.shared.moe import router as MR  # noqa: E402

# a check's bound on the relative L2 error
TOL = 0.06

R, RB, CB, BB = MB.R, MB.RB, MB.CB, MB.BB
D, I, E, TURNS, NCOL = MB.D, MB.I, MB.E, MB.TURNS, MB.NCOL
NCB_X, NCB_H, RG_GU, RG_DN, NRB_R = MB.NCB_X, MB.NCB_H, MB.RG_GU, MB.RG_DN, MB.NRB_R
RG_SGU, RG_SDN = MB.RG_SGU, MB.RG_SDN
SLICES, COLUMNS, ASM = MB.SLICES, MB.COLUMNS, MB.ASM
LOGITS_AT, ROUTER_AT, GLU_AT = MB.LOGITS, MB.ROUTER, MB.GLU_AT
RMS_AT, ROPE_AT = (2, 2), (2, 3)
DH, NQ, NKV = W.DH, W.NQ, W.NKV
DQ, DK = NQ * DH, NKV * DH
QKV = DQ + 2 * DK
NCU, QH = NKV, NQ // NKV  # attention units, query heads per unit
BLK = 16 * DH  # a unit's K or V block: 16 keys of its KV head
S_BLK = ((QH * 16 + 16 + 63) // 64) * 64
# each unit's qk core, its kv core one row up; units 2c, 2c + 1 on column
# CU_COLS[c], fed by that column's memtile
CU_COLS = [3, 4]
CU_LOC = [(col, row) for col in CU_COLS for row in (2, 4)]
UPM = NCU // len(CU_COLS)  # units per memtile
HPM = UPM * DH  # a memtile's KV heads' width
O_COL = 3  # the memtile that gathers the units' outputs
ROPE, RMS, GLU = range(3)  # the array's consumers
# rounds of 512 rows: k and v, q, o
RG_KV, RG_Q, RG_O = 2 * DK // 512, DQ // 512, D // 512
NCB_O = DQ // CB
# a layer's dense weights per column, in the array's phase order: k and v, q,
# o, the shared expert's gate/up and down
G_DENSE = (RG_KV + RG_Q + RG_SGU) * NCB_X + RG_O * NCB_O + RG_SDN * NCB_H
# per layer, bf16: the norm weights to the RMS core; the bias block and the
# router blocks to the router GEMV (one transfer, the bias block first)
MISC = {}
_at = 0
for _n, _sz in (
    ("w1", D),
    ("w2", D),
    ("rbias", MB.BLOCK),
    ("router", NRB_R * NCB_X * MB.BLOCK),
):
    MISC[_n] = (_at, _at + _sz)
    _at += _sz
MISC_LEN = _at


def build_module(L):
    """Decode at position L - 1: L keys, this token's the last."""
    nb = (L + 15) // 16
    slot = L - 1
    step, flush = q4k.step, q4k.flush

    arr = MvmArray(
        row_block=RB,
        block_bytes=BB,
        assemble_col=ASM,
        acc_words=2 * RB,
        columns=COLUMNS,
        block_dtype=q4k.BLOCK_DTYPE,
        block_scratch=q4k.Scratch,
        rounding_mode="to_nearest_even",
    )

    WGU = air.tensor([E, RG_GU, NCB_X, R, BB], ui8)
    WDN = air.tensor([E, RG_DN, NCB_H, R, BB], ui8)
    X = air.tensor([D], bf16)
    WD = air.tensor([NCOL, G_DENSE, R, BB], ui8)
    M = air.tensor([MISC_LEN], bf16)
    RW = air.tensor([3 * DH], bf16)
    # K, then V: [position][KV head][DH]; this token's row is written in place
    KV = air.tensor([2, nb * 16, DK], bf16, inout=True)
    OUT = air.tensor([D], bf16)

    def m(n):
        return M[MISC[n][0] : MISC[n][1]]

    ch = air.channel
    m_in, to_rms, xn_ch, xs_ch = ch("MIn"), ch("ToRms"), ch("XN"), ch("XS")
    to_ab, ab_w, out_ch = ch("ToAB"), ch("ABW"), ch("Out")
    to_glu, glu_y = ch("ToGlu"), ch("GluY")
    to_asm = ch("ToAsm", channel_type="npu_dma_packet")
    rw_in = ch("RwIn")
    # q in the units' layout, to every kv core
    q_bc = ch("QBc", size=[1], broadcast_shape=[NCU])
    # k and v share the RoPE core's second MM2S as two packet flows
    k_out = ch("KOut", channel_type="npu_dma_packet")
    v_out = ch("VOut", channel_type="npu_dma_packet")
    k_rd = ch("KRd", size=[len(CU_COLS)])
    v_rd = ch("VRd", size=[len(CU_COLS)])
    k_cu, v_cu, o_cu = (
        ch("KCu", size=[NCU]),
        ch("VCu", size=[NCU]),
        ch("OCu", size=[NCU]),
    )
    arr.channels(n_dests=3)

    with air.launch(name="attn") as launch:

        @launch.body
        def _():
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    def phases():
                        yield Phase(D, RG_KV * NCB_X // 2, NCB_X, step, ROPE)
                        yield Phase(
                            D, RG_Q * NCB_X // 2, NCB_X, step, ROPE, fresh=False
                        )
                        yield Phase(DQ, RG_O * NCB_O // 2, NCB_O, step, RMS, xbuf=1)
                        # the shared expert, then the routed turns on its x
                        yield Phase(D, RG_SGU * NCB_X // 2, NCB_X, step, GLU)
                        yield Phase(I, RG_SDN * NCB_H // 2, NCB_H, step, RMS, xbuf=1)
                        for _t in range(TURNS):
                            yield Phase(
                                D, RG_GU * NCB_X // 2, NCB_X, step, GLU, fresh=False
                            )
                            yield Phase(I, RG_DN * NCB_H // 2, NCB_H, step, GLU, xbuf=1)

                    def l2(shape, col, dt=bf16):
                        return air.alloc(shape, dt, scope=seg.private(), column=col)

                    logits, scores, turn_go = MD.moe_l1(seg, MB.N_LG)
                    # memtile 5: the RMS core's inputs, then its side outputs
                    ins = [l2([D], 5) for _ in range(3)]
                    m_in.put(X)
                    for n in ("w1", "w2"):
                        m_in.put(m(n))
                    for b in ins:
                        m_in.get(b)
                        to_rms.put(b)
                    moe5 = l2([D], 5)
                    x25, sd5, y5 = l2([D], 5), l2([D], 5), l2([D], 5)
                    for b in (x25, sd5, y5):
                        xs_ch.get(b)
                    glu_y.get(moe5)
                    to_rms.put(moe5)
                    to_ab.put(x25)
                    to_glu.put(sd5)
                    out_ch.put(y5)
                    out_ch.get(OUT)
                    # the bias block, then the router blocks
                    ab_w.put(M[MISC["rbias"][0] : MISC["router"][1]])
                    rw_in.put(RW)
                    # this token's k and v into the cache, then each memtile's
                    # KV heads of the cache back
                    k_out.get(KV[0, slot, :])
                    v_out.get(KV[1, slot, :])
                    for c in range(len(CU_COLS)):
                        k_rd.put(KV[0, :, c * HPM : (c + 1) * HPM], indices=[c])
                        v_rd.put(KV[1, :, c * HPM : (c + 1) * HPM], indices=[c])
                    for c, col in enumerate(CU_COLS):
                        km, vm = l2([16, HPM], col), l2([16, HPM], col)
                        for _b in air.sequential(0, nb):
                            k_rd.get(km, indices=[c])
                            v_rd.get(vm, indices=[c])
                            for j in range(UPM):
                                u = c * UPM + j
                                # [key][head j's DH / 8][8] -> [DH / 8][key][8]
                                kh = km.reshape(16, HPM // 8, 8)[
                                    :, j * DH // 8 : (j + 1) * DH // 8, :
                                ]
                                k_cu.put(kh.transpose(1, 0, 2), indices=[u])
                                # -> [key half][DH / 8][key][8]
                                vh = vm.reshape(2, 8, HPM // 8, 8)[
                                    :, :, j * DH // 8 : (j + 1) * DH // 8, :
                                ]
                                v_cu.put(vh.transpose(0, 2, 1, 3), indices=[u])
                    # the units' outputs, in head order
                    om = l2([DQ], O_COL)
                    for u in range(NCU):
                        o_cu.get(
                            om.reshape(NCU, QH, DH // 8, 8)[
                                u : u + 1, :, :, :
                            ].transpose(0, 2, 1, 3),
                            indices=[u],
                        )
                    to_asm.put(om)
                    # the assemble memtile: the normed x (k, v, q), the
                    # attention output (o), the post-attention normed x (the
                    # shared expert and both turns), the shared expert's GLU
                    # output, each turn's GLU outputs
                    xa, x2 = l2([D], ASM), l2([D], ASM)
                    gyl, hs = l2([DQ], ASM), l2([I], ASM)
                    hx = [l2([NCOL, I], ASM) for _ in range(TURNS)]
                    xn_ch.get(xa)
                    xn_ch.get(x2)
                    for b in [gyl, hs] + hx:
                        to_asm.get(b)
                    arr.put_weights(lambda i, h: [WD[i, :, 2 * h : 2 * h + 2, :]])
                    arr.broadcast(
                        lambda i: [xa, gyl, x2, hs]
                        + [hx[t][i, :] for t in range(TURNS)]
                    )
                    rd = RG_KV + RG_Q + RG_O + RG_SGU + RG_SDN
                    arr.gather(seg, rd + TURNS * (RG_GU + RG_DN))
                    arr.feed(seg, G_DENSE + TURNS * (RG_GU * NCB_X + RG_DN * NCB_H))

                    with DL.herd(
                        "rms", RMS_AT, rounding_mode="to_nearest_even", stack_size=4096
                    ) as h:

                        @h.body
                        def _(tx):
                            p = h.private()
                            x, w1, w2, xn, xn2, mix, sdn, moe, y = (
                                air.alloc([D], bf16, scope=p, vector=16)
                                for _ in range(9)
                            )
                            u = air.alloc([arr.round], bf16, scope=p, vector=16)
                            for b in (x, w1, w2):
                                to_rms.get(b)
                            moe_rms_norm(xn, x, w1, D, W.EPS, p)
                            xn_ch.put(xn)
                            for j in air.sequential(0, RG_O):
                                arr.out_y.get(u, indices=[0, RMS])
                                DL.copy_round(mix, u, j)
                            moe_residual_add(y, x, mix, D)
                            moe_rms_norm(xn2, x, w2, D, W.EPS, p)
                            xn_ch.put(xn2)
                            xs_ch.put(xn2)
                            # the shared expert's down rows, on to the GLU core
                            for j in air.sequential(0, RG_SDN):
                                arr.out_y.get(u, indices=[0, RMS])
                                DL.copy_round(sdn, u, j)
                            xs_ch.put(sdn)
                            to_rms.get(moe)
                            moe_residual_add(y, x, moe, D)
                            xs_ch.put(y)

                    with DL.herd("rope", ROPE_AT, rounding_mode="to_nearest_even") as h:

                        @h.body
                        def _(tx):
                            p = h.private()
                            u = air.alloc([arr.round], bf16, scope=p, vector=16)
                            qkv = air.alloc([QKV], bf16, scope=p, vector=16)
                            rw = air.alloc([3 * DH], bf16, scope=p, vector=16)
                            q = air.alloc([DQ], bf16, scope=p, vector=16)
                            qp = air.alloc([DQ], bf16, scope=p, vector=8)
                            k = air.alloc([DK], bf16, scope=p, vector=16)
                            v = air.alloc([DK], bf16, scope=p, vector=16)
                            rw_in.get(rw)
                            # k and v come first, into [q | k | v]
                            for j in air.sequential(0, RG_KV):
                                arr.out_y.get(u, indices=[0, ROPE])
                                DL.copy_round(qkv, u, RG_Q + j)
                            for j in air.sequential(0, RG_Q):
                                arr.out_y.get(u, indices=[0, ROPE])
                                DL.copy_round(qkv, u, j)
                            rope_compute(
                                q,
                                k,
                                v,
                                qkv,
                                rw,
                                p,
                                dh=DH,
                                rope_dim=DH,
                                kv_heads=NCU,
                                q_per_group=QH,
                                q_pad=0,
                                qk_norm="head",
                                eps=W.EPS,
                            )
                            DL.q_pack(qp, q, NCU, QH, DH)
                            q_bc.put(qp, indices=[0])
                            k_out.put(k)
                            v_out.put(v)

                    def unit(c, col, row):
                        s = air.alloc([S_BLK], bf16, scope=seg.shared())
                        qsh = air.alloc([QH * DH], bf16, scope=seg.shared())
                        # (empty, full) each: the writer holds empty -> full
                        # around its access, the reader full -> empty
                        s_tok = (air.counting_token(s, init=1), air.counting_token(s))
                        q_e, q_f = (
                            air.counting_token(qsh, init=1),
                            air.counting_token(qsh),
                        )

                        with AT.herd(f"qk{c}", (col, row)) as hq:

                            @hq.body
                            def _(tx):
                                p = hq.private()
                                q = air.alloc([QH * DH], bf16, scope=p)
                                kb = air.alloc([BLK], bf16, scope=p)
                                mm = AT.running_max(p)
                                sc = AT.scratch(p, DH, QH, QH, "qk")
                                q_f.acquire()
                                q[:] = qsh[:]
                                q_e.release()
                                for b in air.sequential(0, nb):
                                    k_cu.get(kb, indices=[c])
                                    s_tok[0].acquire()
                                    AT.qk_blk(q, kb, mm, s, b, L, sc)
                                    s_tok[1].release()

                        with AT.herd(f"kv{c}", (col, row + 1)) as hk:

                            @hk.body
                            def _(tx):
                                p = hk.private()
                                vb = air.alloc([BLK], bf16, scope=p)
                                sc = AT.scratch(p, DH, QH, QH, "kv")
                                yy, ll = AT.kv_state(p, sc)
                                o = AT.o_buffer(p, sc)
                                qf = air.alloc([DQ], bf16, scope=p)
                                q_bc.get(qf, indices=[c])
                                q_e.acquire()
                                qsh[:] = qf[c * QH * DH : (c + 1) * QH * DH]
                                q_f.release()
                                for b in air.sequential(0, nb):
                                    v_cu.get(vb, indices=[c])
                                    s_tok[1].acquire()
                                    AT.kv_blk(s, vb, yy, ll, b, L, sc)
                                    s_tok[0].release()
                                AT.kv_fin(yy, ll, o, sc)
                                o_cu.put(o, indices=[c])

                    for c, (col, row) in enumerate(CU_LOC):
                        unit(c, col, row)

                    with air.herd(
                        [range(1)], name="logits", shape=(1,), at=LOGITS_AT
                    ) as h:

                        @h.body
                        def _(tx):
                            p = h.private()
                            x = air.alloc([D], bf16, scope=p, vector=16)
                            # i8: the bias block's float32 are read through a view
                            raw = air.alloc([2 * CB * RB], i8, scope=p)
                            blk = raw.view_as(bf16, [CB * RB], vector=16)
                            lg = air.alloc([MB.N_LG], f32, scope=p, vector=16)
                            xs = air.alloc([16], bf16, scope=p, vector=16)
                            to_ab.get(x)
                            ab_w.get(raw)
                            RS.bias(raw, lg)
                            MR.router_zero(lg, E)
                            for rb in air.sequential(0, NRB_R):
                                for cb in air.sequential(0, NCB_X):
                                    ab_w.get(raw)
                                    MR.router_mvm(blk, x, lg, xs, rb, cb)
                            with MD.held(logits, write=True):
                                logits[:] = lg[:]

                    with air.herd(
                        [range(1)],
                        name="router",
                        shape=(1,),
                        at=ROUTER_AT,
                        rounding_mode="downward",
                        stack_size=RS.STACK_SIZE,
                    ) as h:

                        @h.body
                        def _(tx):
                            p = h.private()
                            lg = air.alloc([MB.N_LG], f32, scope=p)
                            idx = air.alloc([16], i32, scope=p)
                            sc = air.alloc([16], f32, scope=p)
                            go = air.alloc([16], f32, scope=p)
                            with MD.held(logits, write=False):
                                lg[:] = logits[:]
                            RS.topk(lg, idx, sc, RS.Scratch(p), 0, 0)
                            with MD.held(scores, write=True):
                                scores[:] = sc[:]
                            for t in range(TURNS):
                                # turn 1 waits for the GLU core to finish turn 0's gate/up
                                if t:
                                    with MD.held(turn_go, write=False):
                                        go[:] = turn_go[:]
                                for Wt in (WGU, WDN):
                                    arr.put_weights(
                                        lambda i, hh, Wt=Wt, t=t: [
                                            Wt[
                                                idx[NCOL * t + i],
                                                :,
                                                :,
                                                2 * hh : 2 * hh + 2,
                                                :,
                                            ]
                                        ]
                                    )

                    with DL.herd("glu", GLU_AT, rounding_mode="to_nearest_even") as h:

                        @h.body
                        def _(tx):
                            p = h.private()
                            u = air.alloc([arr.round], bf16, scope=p, vector=16)
                            g = air.alloc([arr.round], bf16, scope=p, vector=16)
                            hsl = air.alloc([I], bf16, scope=p, vector=16)
                            hh = air.alloc([NCOL * I], bf16, scope=p, vector=16)
                            sdn = air.alloc([D], bf16, scope=p, vector=16)
                            acc = air.alloc([D], f32, scope=p, vector=16)
                            y = air.alloc([D], bf16, scope=p, vector=16)
                            sc = air.alloc([16], f32, scope=p, vector=16)
                            for j in air.sequential(0, RG_SGU):
                                arr.out_y.get(u, indices=[0, GLU])
                                MG.glu_shared_round(hsl, u, j)
                            to_asm.put(hsl)
                            MG.acc_zero(acc)
                            with MD.held(scores, write=False):
                                sc[:] = scores[:]
                            for t in range(TURNS):
                                for s_ in air.sequential(0, SLICES):
                                    # every round lands in u
                                    arr.out_y.get(u, indices=[0, GLU])
                                    g[:] = u[:]
                                    arr.out_y.get(u, indices=[0, GLU])
                                    MG.glu_expert_round(hh, g, u, s_)
                                to_asm.put(hh)
                                if t + 1 < TURNS:
                                    with MD.held(turn_go, write=True):
                                        turn_go[:] = sc[:]
                                for rg in air.sequential(0, RG_DN):
                                    arr.out_y.get(u, indices=[0, GLU])
                                    MG.moe_acc_round(acc, u, sc, t, rg)
                            to_glu.get(sdn)
                            MG.moe_out(y, sdn, acc)
                            glu_y.put(y)

                    arr.herd([DQ, DQ], flush, phases)

    return launch.build(target="npu2")


def by_column(t, ncb):
    """A projection's row blocks [rows / 32, ncb, BB] -> [column, row groups /
    4, ncb, 4, BB]: column i takes row groups i, i + 4, ..."""
    t = t.reshape(-1, NCOL, R, ncb, BB).transpose(1, 0, 3, 2, 4)
    return np.ascontiguousarray(t)


def weights(w, layer):
    """(WD [NCOL, G_DENSE, R, BB], M, WGU, WDN, q_norm, k_norm) of a layer."""
    raw = lambda n: np.asarray(w.raw(W.name(layer, n)))  # noqa: E731
    sa = "self_attn."
    kvb = np.concatenate([raw(sa + "k_proj.weight"), raw(sa + "v_proj.weight")])
    wgu, wdn, sgu, sdn, bb, wr = MB.weights(w, layer)
    parts = [
        by_column(kvb, NCB_X),
        by_column(raw(sa + "q_proj.weight"), NCB_X),
        by_column(raw(sa + "o_proj.weight"), NCB_O),
        sgu,
        sdn,
    ]
    wd = np.concatenate([t.reshape(NCOL, -1, R, BB) for t in parts], axis=1)
    assert wd.shape[1] == G_DENSE, (wd.shape, G_DENSE)
    misc = np.zeros(MISC_LEN, bfloat16)
    n1, n2 = w.norms(layer)
    for n, v in (("w1", n1), ("w2", n2), ("rbias", bb), ("router", wr.ravel())):
        v = v if v.dtype == bfloat16 else np.asarray(v).astype(bfloat16)
        misc[MISC[n][0] : MISC[n][1]] = v.ravel()
    qn, kn = (w.vec(layer, f"self_attn.{n}.weight") for n in ("q_norm", "k_norm"))
    return wd, misc, wgu, wdn, qn, kn


def rope_weights(pos, qn, kn):
    """[cos DH / 2 | sin DH / 2 | q_norm DH | k_norm DH] at position pos."""
    inv = 1.0 / (W.THETA ** (np.arange(0, DH, 2) / DH))
    f = pos * inv
    rw = np.zeros(3 * DH, np.float32)
    rw[: DH // 2], rw[DH // 2 : DH] = np.cos(f), np.sin(f)
    rw[DH : 2 * DH], rw[2 * DH :] = qn, kn
    return rw.astype(bfloat16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-p", "--print-module-only", action="store_true")
    ap.add_argument(
        "--layers", default="0,1", help="layers to check (0 is the dense one)"
    )
    ap.add_argument(
        "--tokens", default="628,6801,279,9391", help="history, then the token"
    )
    ap.add_argument("--bench", type=int, default=0, help="time n dispatches")
    a = ap.parse_args()
    ids = [int(v) for v in a.tokens.split(",")]
    L = len(ids)
    module = build_module(L)
    if a.print_module_only:
        print(module)
        return 0
    from reference import Reference, rmsnorm, t

    w = W.HyMemoryQ4nx()
    be = XRTBackend(instance_name="attn", output_format="elf")
    art = be.compile(module)
    ok = True
    for layer in (int(v) for v in a.layers.split(",")):
        ref = Reference(w, layers=[layer])
        xs = t(np.asarray(w.embed(ids), np.float32))
        n1 = ref.weights(layer)["norms"][0]
        if L > 1:  # the history: K and V of the earlier positions
            ref.attention(layer, rmsnorm(xs[:-1], n1))
            ref.pos = L - 1
        kv = np.zeros((2, (L + 15) // 16 * 16, DK), bfloat16)
        if L > 1:
            k0, v0 = ref.kv[layer]
            kv[0, : L - 1] = k0.reshape(L - 1, DK).numpy().astype(bfloat16)
            kv[1, : L - 1] = v0.reshape(L - 1, DK).numpy().astype(bfloat16)
        x = xs[-1:]
        want = ref.layer(layer, x)[0].numpy()
        k1, v1 = ref.kv[layer]

        wd, misc, wgu, wdn, qn, kn = weights(w, layer)
        rw = rope_weights(L - 1, qn, kn)
        xb = x[0].numpy().astype(bfloat16)
        args = [wgu, wdn, xb, wd, misc, rw, kv, np.zeros(D, bfloat16)]
        if a.bench:
            return MB.bench(art, args, a.bench)
        with filelock.FileLock(os.path.join(tempfile.gettempdir(), "npu.lock")):
            run = be.load(art)
            res = run(*args)
            be.unload()
        out, kv2 = res[7], res[6].reshape(kv.shape)
        for name, got, ref_v in (
            ("new k", kv2[0, L - 1].astype(np.float32), k1[-1].reshape(-1).numpy()),
            ("new v", kv2[1, L - 1].astype(np.float32), v1[-1].reshape(-1).numpy()),
            ("layer out", out.astype(np.float32), want),
        ):
            c, l2, e = common.compare(got, ref_v)
            print(
                f"layer {layer} {name}: cos {c:.6f} rel L2 {l2:.2e}"
                f" max rel err {e:.2e}"
            )
            ok &= c > 0.999 and l2 < TOL
    print("PASS!" if ok else "failed.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

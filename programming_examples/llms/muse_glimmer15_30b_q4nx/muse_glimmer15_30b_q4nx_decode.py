# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Muse Glimmer 1.5 30B decode: the layers in one dispatch, on the tile map of
# Qwen3.8-27B's decode (qwen38_27b_q4nx/qwen38_27b_q4nx_decode.py) without its
# Gated DeltaNet cores: every layer is an attention layer here.
#
# The launch repeats once per four layers: three sliding-window layers, then a
# full-attention one, the model's pattern. Every core loops over the four with
# the same transfers each time; what differs between the two kinds is data: a
# full-attention layer gets the identity RoPE table from the host and no window
# in the attention cores' L word. attn_layer.py holds one layer alone and
# describes each core.
#
#   x stays in the RMS core between a wave's layers; each layer's output also
#   goes out to X.
#   The issuer core (5, 4) starts each layer's dense weights, one transfer per
#   shim channel.
#   A wave's four layers' K and V are one slab of the KV buffers.
#
# The context length L is a run-time scalar: it places this token's K and V
# row, and the attention cores mask by it. A layers' ELF reads a fixed number
# of cache positions back in each layer: maxl.
import argparse
import os
import sys
import types
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
LLMS = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "kernel_tests"))
sys.path.insert(0, str(LLMS.parent / "fused_decode"))
# llms/ is imported as the air_examples package, not through sys.path
sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(LLMS.parent)
]

import attn_layer as A  # noqa: E402
import common  # noqa: E402
import muse_glimmer15_30b_q4nx_weights as W  # noqa: E402
from air import api as air  # noqa: E402
from air.api import ops  # noqa: E402
from air.api import bf16, f32, i32, ui8  # noqa: E402
from air.backend.xrt import XRTBackend  # noqa: E402
from air_examples.llms.shared.decode import attention as AT  # noqa: E402
from air_examples.llms.shared.decode import layer as DL  # noqa: E402
from air_examples.llms.shared.decode.array import MvmArray, Phase  # noqa: E402
from air_examples.llms.shared.decode import q4k  # noqa: E402
from air_examples.llms.shared.gdn import gate as GG  # noqa: E402
from air_examples.llms.shared.moe import glu as MG  # noqa: E402
from air_examples.llms.shared.moe import router as MR  # noqa: E402
from kv_bos import kv_groups  # noqa: E402
from rms_core import residual_add, rms_apply, rms_inv  # noqa: E402
from rope import rope_weights  # noqa: E402
from rope_core import rope_compute  # noqa: E402

R, RB, BB, D, I = A.R, A.RB, A.BB, A.D, A.I
DH, DQ, DK, QR, QPK = A.DH, A.DQ, A.DK, A.QR, A.QPK
NCU, PASSES, BLK, S_BLK = A.NCU, A.PASSES, A.BLK, A.S_BLK
NCOL, NCB_X, NCB_O, NCB_H = A.NCOL, A.NCB_X, A.NCB_O, A.NCB_H
RG_KV, RG_Q, RG_G, RG_O, RG_GU, RG_DN = (
    A.RG_KV,
    A.RG_Q,
    A.RG_G,
    A.RG_O,
    A.RG_GU,
    A.RG_DN,
)
G_DENSE, WP, NORMS = A.G_DENSE, A.WP, A.NORMS
PER_WAVE = 4  # layers per wave: three sliding-window, then a full one
ROPE, GATE, RMS, GLU = A.ROPE, A.GATE, A.RMS, A.GLU
ISSUE_AT = (5, 4)
WINDOW_WORD = (W.WINDOW // 16) << 20  # the window in the cores' L word
# the pieces the RMS core takes a layer: x (or its pad), then the norms
PIECES = (1 + NORMS) * D // WP


def kv_layout(cap, waves):
    """KV buffers for a cache of `cap` positions: (elements per wave, waves
    per buffer, elements per buffer, buffer-arg index per buffer). A wave's
    slab is its four layers' K and V. Buffers past the first follow KV."""
    slab = PER_WAVE * 2 * cap * DK
    group, sizes = kv_groups(waves, slab)
    return slab, group, sizes, [4] + [5 + i for i in range(len(sizes) - 1)]


def build_module(waves, maxl, cap=None):
    """`waves` x (3 sliding-window layers, then a full one), for a context
    of up to `maxl` positions, on a KV cache of `cap` (default maxl)."""
    pw = PER_WAVE
    nl = pw * waves
    cap = cap or maxl
    assert maxl % 16 == 0 and maxl <= cap
    nb = maxl // 16
    # past the window a sliding-window layer reads only the WB blocks the
    # window can reach, from block s0b on (windowed); its full-attention layer
    # all nb. The ELF is then only run with L > WINDOW + 16 (a shorter read
    # covers the rest), so s0b is never negative
    windowed = maxl > W.WINDOW + 16
    WB = W.WINDOW // 16 + 1
    step, flush = q4k.step, q4k.flush

    arr = MvmArray(
        row_block=RB,
        block_bytes=BB,
        assemble_col=A.ASM,
        acc_words=2 * RB,
        columns=A.COLUMNS,
        block_dtype=q4k.BLOCK_DTYPE,
        block_scratch=q4k.Scratch,
        rounding_mode="downward",
    )

    # [wave][layer] outputs; a wave takes x from its predecessor's last layer
    X = air.tensor([waves + 1, pw, D], bf16, inout=True)
    # a shim channel's share of a layer is one run of DDR
    # ([column][channel][G_DENSE][2 row blocks])
    WD = air.tensor([nl, NCOL, 2, G_DENSE, 2, BB], ui8)
    # per layer: a pad where x would be (the wave's first layer takes x from
    # X instead), then the four norm weights in the RMS core's order
    NW = air.tensor([nl, PIECES * WP], bf16)
    RW = air.tensor([nl, 3 * DH], bf16)
    slab, kv_group, kv_sizes, _ = kv_layout(cap, waves)
    kv_rows = [n // slab for n in kv_sizes]
    KV = air.tensor([kv_rows[0], pw, 2, cap, DK], bf16, inout=True)
    KVS = [KV] + [
        air.tensor([n, pw, 2, cap, DK], bf16, inout=True) for n in kv_rows[1:]
    ]
    # the context length, this token's position + 1
    SEQ = air.tensor([], i32, name="L")

    ch = air.channel
    pkt = dict(channel_type="npu_dma_packet")
    m_in, to_rms, xn_ch, xs_ch = ch("MIn"), ch("ToRms"), ch("XN"), ch("XS")
    out_ch = ch("Out")
    to_asm = ch("ToAsm", **pkt)
    rw_in = ch("RwIn")
    q_bc = ch("QBc", size=[1], broadcast_shape=[NCU])
    k_out, v_out = ch("KOut", **pkt), ch("VOut", **pkt)
    k_rd, v_rd = ch("KRd"), ch("VRd")
    k_cu, v_cu, o_cu = (
        ch("KCu", size=[NCU]),
        ch("VCu", size=[NCU]),
        ch("OCu", size=[NCU]),
    )
    o_gate = ch("OGate")
    arr.channels(n_dests=4)

    with air.launch(name="decode", repeat=waves) as launch:

        def body(w):
            # the wave's first layer
            lbase = air.rtp(w * pw)
            Lp = air.rtp(SEQ.value)

            def kv_traffic(i, j, pos):
                kvt, a = KVS[i], (w - i * kv_group if i else w)
                k_out.get(kvt[a, j, 0, pos, :])
                v_out.get(kvt[a, j, 1, pos, :])
                if windowed and j < pw - 1:
                    # the last WB * 16 positions, [L - WB * 16, L): an offset
                    # affine in L, as the ELF's parameters patch it
                    s0 = pos + 1 - WB * 16
                    k_rd.put(kvt[a, j, 0, s0 : s0 + WB * 16, :])
                    v_rd.put(kvt[a, j, 1, s0 : s0 + WB * 16, :])
                else:
                    k_rd.put(kvt[a, j, 0, 0:maxl, :])
                    v_rd.put(kvt[a, j, 1, 0:maxl, :])

            def kv_split_traffic(j, pos):
                # one case per KV buffer, keyed by the wave's
                if len(KVS) == 1:
                    return kv_traffic(0, j, pos)
                last = len(KVS) - 1
                with air.ops.switch(w // kv_group, cases=list(range(last))) as arm:
                    kv_traffic(last, j, pos)
                for i in range(last):
                    with arm.case(i):
                        kv_traffic(i, j, pos)

            # a sliding-window layer's blocks read: WB in a windowed build
            nb_s = WB if windowed else nb

            # in a windowed build its cores take the last WB * 16 positions
            # as a sequence of their own: blocks 0 .., an L word of WB * 16
            # (every key below it) with the window, which keeps the last
            # WINDOW of them
            def s_word():
                """(evaluated in the herd that takes it)"""
                return (WB * 16 if windowed else Lp.as_index()) + WINDOW_WORD

            def layer_reads(j, rd, wd):
                """Wave layer j's (blocks, first block, L word), through the
                core's words rd and wd: a sliding layer's, or on the wave's
                last (full) layer the whole context's. One call site a core,
                so that its attention body is in its program once (program
                memory)."""
                rd[:] = nb_s
                wd[:] = s_word()
                with ops.branch(j == pw - 1):
                    rd[:] = nb
                    wd[:] = Lp.as_index()
                return rd[0].as_index(), 0, wd[0].as_index()

            with air.segment(name="seg", params=[lbase, Lp]) as seg:

                @seg.body
                def _():
                    def l2(shape, col, dt=bf16):
                        return air.alloc(shape, dt, scope=seg.private(), column=col)

                    def wave_loop(n):
                        return air.sequential(0, n)

                    # ---- memtile 5: x and the norm weights to the RMS core a
                    # piece at a time; the layers' outputs out. The memtiles'
                    # buffers serve every layer: allocated in the layer loop,
                    # each would be doubled for ping-pong
                    w5, y5 = l2([WP], 5), l2([D], 5)
                    for _j in wave_loop(pw):
                        for _p in air.sequential(0, PIECES):
                            m_in.get(w5)
                            to_rms.put(w5)
                        xs_ch.get(y5)
                        out_ch.put(y5)

                    # ---- memtile 3: the KV cache to the units, each its KV
                    # head once per pass per block; the units' outputs in
                    # head order to the gate core
                    om = l2([DQ], 3)
                    km, vm = l2([16, DK], 3), l2([16, DK], 3)

                    def mem3_layer(nblk):
                        for _b in air.sequential(0, nblk):
                            k_rd.get(km)
                            v_rd.get(vm)
                            for u in range(NCU):
                                kh = km.reshape(16, DK // 8, 8)[
                                    :, u * DH // 8 : (u + 1) * DH // 8, :
                                ]
                                vh = vm.reshape(2, 8, DK // 8, 8)[
                                    :, :, u * DH // 8 : (u + 1) * DH // 8, :
                                ]
                                for _p in range(PASSES):
                                    k_cu.put(kh.transpose(1, 0, 2), indices=[u])
                                    v_cu.put(vh.transpose(0, 2, 1, 3), indices=[u])
                        for c in range(NCU):
                            for pp in range(PASSES):
                                g = c * PASSES + pp
                                o_cu.get(
                                    om.reshape(NCU * PASSES, QR, DH // 8, 8)[
                                        g : g + 1, :, :, :
                                    ].transpose(0, 2, 1, 3),
                                    indices=[c],
                                )
                        o_gate.put(om)

                    # the wave's sliding-window layers, then its full one
                    for _j in wave_loop(pw - 1):
                        mem3_layer(nb_s)
                    mem3_layer(nb)

                    # ---- the assemble memtile: one buffer for both normed x
                    # of a layer, each broadcast before the next fills it
                    xa = l2([D], A.ASM)
                    gyl, hs = l2([DQ], A.ASM), l2([I], A.ASM)
                    for _j in wave_loop(pw):
                        xn_ch.get(xa)
                        xn_ch.get(xa)
                        to_asm.get(gyl)
                        to_asm.get(hs)
                        arr.broadcast(lambda i: [xa, gyl, xa, hs])
                    rounds = RG_KV + RG_Q + RG_G + RG_O + RG_GU + RG_DN
                    arr.gather(seg, pw * rounds)
                    arr.feed(seg, pw * G_DENSE)

                    herd = DL.herd

                    # ---- RMS core: the sandwich of norms (attn_layer.py)
                    with herd(
                        "rms", A.RMS_AT, rounding_mode="downward", stack_size=4096
                    ) as h:

                        @h.body
                        def _(tx):
                            p = h.private()
                            x, xab, xn, mix = (
                                air.alloc([D], bf16, scope=p, vector=16)
                                for _ in range(4)
                            )
                            u = air.alloc([arr.round], bf16, scope=p, vector=16)
                            wp = air.alloc([WP], bf16, scope=p, vector=16)
                            inv = air.alloc([1], f32, scope=p)

                            def norm(y, src, eps):
                                rms_inv(inv, src, D, eps, p)
                                for jj in air.sequential(0, D // WP):
                                    to_rms.get(wp)
                                    rms_apply(y, src, wp, inv, WP, off=jj * WP)

                            def collect(n):
                                for jj in air.sequential(0, n):
                                    arr.out_y.get(u, indices=[0, RMS])
                                    DL.copy_round(mix, u, jj)

                            for j in wave_loop(pw):
                                # x carries over from layer to layer; only the
                                # wave's first takes it from the host
                                for jj in air.sequential(0, D // WP):
                                    to_rms.get(wp)
                                    with air.ops.branch(j == 0):
                                        DL.copy_round(x, wp, jj)
                                norm(xab, x, W.EPS)
                                xn_ch.put(xab)
                                collect(RG_O)
                                norm(mix, mix, W.POST_EPS)
                                residual_add(x, x, mix, D)
                                norm(xn, x, W.EPS)
                                xn_ch.put(xn)
                                collect(RG_DN)
                                norm(mix, mix, W.POST_EPS)
                                residual_add(x, x, mix, D)
                                xs_ch.put(x)

                    # ---- RoPE (the identity table on a full-attention layer)
                    with herd("rope", A.ROPE_AT, rounding_mode="to_nearest_even") as h:

                        @h.body
                        def _(tx):
                            p = h.private()
                            u = air.alloc([arr.round], bf16, scope=p, vector=16)
                            qkv = air.alloc([A.QKV], bf16, scope=p, vector=16)
                            rw = air.alloc([3 * DH], bf16, scope=p, vector=16)
                            q = air.alloc([DQ], bf16, scope=p, vector=16)
                            k = air.alloc([DK], bf16, scope=p, vector=16)
                            v = air.alloc([DK], bf16, scope=p, vector=16)
                            for _j in wave_loop(pw):
                                rw_in.get(rw)
                                for jj in air.sequential(0, RG_KV):
                                    arr.out_y.get(u, indices=[0, ROPE])
                                    DL.copy_round(qkv, u, RG_Q + jj)
                                for jj in air.sequential(0, RG_Q):
                                    arr.out_y.get(u, indices=[0, ROPE])
                                    DL.copy_round(qkv, u, jj)
                                rope_compute(
                                    q,
                                    k,
                                    v,
                                    qkv,
                                    rw,
                                    p,
                                    dh=DH,
                                    rope_dim=DH,
                                    kv_heads=W.NKV,
                                    q_per_group=QPK,
                                    q_pad=0,
                                    qk_norm="head",
                                    eps=W.EPS,
                                )
                                for g in range(NCU * PASSES):
                                    qg = q[g * QR * DH : (g + 1) * QR * DH]
                                    qg = qg.reshape(QR, DH // 8, 8)
                                    q_bc.put(qg.transpose(1, 0, 2), indices=[0])
                                k_out.put(k)
                                v_out.put(v)

                    # ---- the attention units: one KV head each, its query
                    # heads in two passes; the window in the L word but on
                    # the wave's last (full-attention) layer
                    s_blk = [
                        [
                            air.alloc([S_BLK], bf16, scope=seg.shared())
                            for _ in range(PASSES)
                        ]
                        for _ in range(NCU)
                    ]
                    qsh = [
                        [
                            air.alloc([QR * DH], bf16, scope=seg.shared())
                            for _ in range(PASSES)
                        ]
                        for _ in range(NCU)
                    ]
                    # (empty, full) per buffer: the writer holds empty -> full
                    # around its access, the reader full -> empty; the scores
                    # are handed over once per block
                    tok = {
                        id(b): (air.counting_token(b, init=1), air.counting_token(b))
                        for rows in (s_blk, qsh)
                        for row in rows
                        for b in row
                    }

                    def unit(c, col, row):
                        with AT.herd(f"qk{c}", (col, row), params=[Lp]) as hq:

                            @hq.body
                            def _(tx):
                                p = hq.private()
                                q = [
                                    air.alloc([QR * DH], bf16, scope=p)
                                    for _ in range(PASSES)
                                ]
                                kb = air.alloc([BLK], bf16, scope=p)
                                mm = [AT.running_max(p) for _ in range(PASSES)]
                                # the sliding layers' window in the L word
                                sc = AT.scratch(p, DH, QR, QR, "qk", window=True)

                                def qk_layer(nblk, b0, word):
                                    for pp in range(PASSES):
                                        e, f = tok[id(qsh[c][pp])]
                                        f.acquire()
                                        q[pp][:] = qsh[c][pp][:]
                                        e.release()
                                    for b in air.sequential(0, nblk):
                                        for pp in range(PASSES):
                                            k_cu.get(kb, indices=[c])
                                            e, f = tok[id(s_blk[c][pp])]
                                            e.acquire()
                                            AT.qk_blk(
                                                q[pp],
                                                kb,
                                                mm[pp],
                                                s_blk[c][pp],
                                                b + b0,
                                                word,
                                                sc,
                                            )
                                            f.release()

                                rd, wd = (air.alloc([16], i32, scope=p) for _ in "rw")
                                for j in wave_loop(pw):
                                    qk_layer(*layer_reads(j, rd, wd))

                        # handing the scores over per block (counting tokens)
                        # spills a little more than the default stack
                        with AT.herd(
                            f"kv{c}", (col, row + 1), params=[Lp], stack_size=5632
                        ) as hk:

                            @hk.body
                            def _(tx):
                                p = hk.private()
                                vb = air.alloc([BLK], bf16, scope=p)
                                # a sliding and a full layer's calls: one body
                                # (program memory)
                                sc = AT.scratch(
                                    p, DH, QR, QR, "kv", window=True, outline=True
                                )
                                yy, ll = zip(
                                    *(AT.kv_state(p, sc) for _ in range(PASSES))
                                )
                                o = AT.o_buffer(p, sc)
                                qf = air.alloc([DQ], bf16, scope=p)

                                def kv_layer(nblk, b0, word):
                                    for g in range(NCU * PASSES):
                                        qg = qf[g * QR * DH : (g + 1) * QR * DH]
                                        q_bc.get(qg, indices=[c])
                                    for pp in range(PASSES):
                                        g = c * PASSES + pp
                                        e, f = tok[id(qsh[c][pp])]
                                        e.acquire()
                                        qsh[c][pp][:] = qf[
                                            g * QR * DH : (g + 1) * QR * DH
                                        ]
                                        f.release()
                                    for b in air.sequential(0, nblk):
                                        for pp in range(PASSES):
                                            v_cu.get(vb, indices=[c])
                                            e, f = tok[id(s_blk[c][pp])]
                                            f.acquire()
                                            AT.kv_blk(
                                                s_blk[c][pp],
                                                vb,
                                                yy[pp],
                                                ll[pp],
                                                b + b0,
                                                word,
                                                sc,
                                            )
                                            e.release()
                                    for pp in range(PASSES):
                                        AT.kv_fin(yy[pp], ll[pp], o, sc)
                                        o_cu.put(o, indices=[c])

                                rd, wd = (air.alloc([16], i32, scope=p) for _ in "rw")
                                for j in wave_loop(pw):
                                    kv_layer(*layer_reads(j, rd, wd))

                    for c, (col, row) in enumerate(A.CU_LOC):
                        unit(c, col, row)

                    # ---- gate: sigmoid(gate) * o
                    with herd("gate", A.GATE_AT) as h:

                        @h.body
                        def _(tx):
                            p = h.private()
                            u = air.alloc([arr.round], bf16, scope=p, vector=16)
                            z = air.alloc([DQ], bf16, scope=p)
                            on = air.alloc([DQ], bf16, scope=p)
                            for _j in wave_loop(pw):
                                for jj in air.sequential(0, RG_G):
                                    arr.out_y.get(u, indices=[0, GATE])
                                    GG.z_round(z, u, jj)
                                o_gate.get(on)
                                GG.gate_sigmoid(on, z, on)
                                to_asm.put(on)

                    # ---- the issuer: each layer's dense weights, one transfer
                    # on each of the array's shim channels (one descriptor a
                    # layer: a queued task reads its descriptor when it starts)
                    with herd("issue", ISSUE_AT, params=[lbase]) as h:

                        @h.body
                        def _(tx):
                            p = h.private()
                            idx = air.alloc([16], i32, scope=p)

                            def issue(j):
                                MR.router_slot(idx, 8, lbase, j)
                                arr.put_weights(
                                    lambda i, hh: [WD[idx[8], i, hh, :, :, :]]
                                )

                            for j in range(pw):
                                issue(j)

                    # ---- GLU
                    with herd("glu", A.GLU_AT, rounding_mode="downward") as h:

                        @h.body
                        def _(tx):
                            p = h.private()
                            u = air.alloc([arr.round], bf16, scope=p, vector=16)
                            hsl = air.alloc([I], bf16, scope=p, vector=16)
                            for _j in wave_loop(pw):
                                for jj in air.sequential(0, RG_GU):
                                    arr.out_y.get(u, indices=[0, GLU])
                                    MG.glu_shared_round(hsl, u, jj)
                                to_asm.put(hsl)

                    # ---- the GEMV array
                    def phases(j):
                        yield Phase(D, RG_KV * NCB_X // 2, NCB_X, step, ROPE)
                        yield Phase(
                            D, RG_Q * NCB_X // 2, NCB_X, step, ROPE, fresh=False
                        )
                        yield Phase(
                            D, RG_G * NCB_X // 2, NCB_X, step, GATE, fresh=False
                        )
                        yield Phase(DQ, RG_O * NCB_O // 2, NCB_O, step, RMS)
                        yield Phase(D, RG_GU * NCB_X // 2, NCB_X, step, GLU)
                        yield Phase(I, RG_DN * NCB_H // 2, NCB_H, step, RMS)

                    arr.herd(I, flush, phases, layers=pw)

                    # ---- host side, per wave: x in before the outputs (with
                    # the wave a loop index the two regions of X are not known
                    # apart, and a read after the write would wait for the
                    # whole wave); then each layer's transfers
                    m_in.put(X[w, pw - 1, :])
                    out_ch.get(X[w + 1, :, :])
                    for j in range(pw):
                        lay = w * pw + j
                        if j == 0:
                            m_in.put(NW[lay, D:])
                        else:
                            m_in.put(NW[lay, :])
                        rw_in.put(RW[lay, :])
                        kv_split_traffic(j, Lp.as_index() - 1)

        launch.body(body)

    return launch.build(target="npu2")


def layer_weights(w, l):
    """Layer l's dense weights [NCOL, 2, G_DENSE, 2, BB] (shim channel h
    carries row blocks 2h and 2h + 1), its norm pieces [PIECES * WP] (a pad,
    then the four norms) and its (q norm, k norm)."""
    wd, nw, qn, kn = A.weights(w, l)
    assert wd.shape == (NCOL, G_DENSE, R, BB), wd.shape
    wd = wd.reshape(NCOL, G_DENSE, 2, 2, BB).transpose(0, 2, 1, 3, 4)
    pieces = np.zeros(PIECES * WP, bfloat16)
    pieces[D:] = nw
    return np.ascontiguousarray(wd), pieces, (qn, kn)


class MuseDecoder(DL.Decoder):
    """The layers' ELF and the LM head's, their buffers, and a run of each.
    Per token the host writes x, the layers' RoPE rows and L. The dense
    weights (about 17 GB for the model) go into their buffer layer by layer,
    without a host copy of the whole."""

    # the layers' arguments, in build_module's order
    X, WD, NW, RW, KV = range(5)

    def __init__(self, arts, w, waves, maxl, lm_args):
        """arts: compile_all's ([(positions read, ELF artifact, params.txt)],
        the LM head's artifact)."""
        import lm_head as LM
        from kv_bos import KVBuffers

        super().__init__(waves, PER_WAVE, D, LM.unpack_logits)
        xrt, pw = self.xrt, self.pw
        nl = pw * waves
        to_dev = xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE

        def bo_of(nbytes):
            o = xrt.ext.bo(self.dev, nbytes)
            m = np.frombuffer(o.map(), np.uint8)
            m[:] = 0
            return o, m

        sizes = {
            self.X: (waves + 1) * pw * D * 2,
            self.WD: nl * NCOL * 2 * G_DENSE * 2 * BB,
            self.NW: nl * PIECES * WP * 2,
            self.RW: nl * 3 * DH * 2,
        }
        bos, maps = {}, {}
        for i in sizes:
            bos[i], maps[i] = bo_of(sizes[i])
        self.kv_cap = maxl
        layout = types.SimpleNamespace(kv_layout=lambda c: kv_layout(c, waves))
        self.kv = KVBuffers(layout, maxl, lambda n, _arg: bo_of(n)[0])
        bos[self.KV] = self.kv.kvc
        self.bos = [bos[i] for i in range(5)] + list(self.kv.extra)
        wd = maps[self.WD].reshape(nl, NCOL, 2, G_DENSE, 2, BB)
        nw = maps[self.NW].view(bfloat16).reshape(nl, PIECES * WP)
        self.qkn = []
        for l in range(nl):
            wd[l], nw[l], e = layer_weights(w, l)
            self.qkn.append(e)
        for o in self.bos:
            o.sync(to_dev)
        self.rwmap = maps[self.RW].view(bfloat16).reshape(nl, 3 * DH)
        decs, lart = arts
        self.attach_layers(decs)
        self.attach_lm(lart, lm_args)

    def _set(self, x, L):
        self.xmap[0, self.pw - 1] = x
        for l, (qn, kn) in enumerate(self.qkn):
            self.rwmap[l] = rope_weights(L - 1, qn, kn, W.is_full(l))
        for i in (self.X, self.RW):
            self.bos[i].sync(self.xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
        self.use_read(L)

    def seed(self, pf):
        """A prefill's K and V rows (pf.kv[j] = (K chunks, V chunks), bf16 [t,
        DK] each) into each layer's slab, as the next token's history."""
        to_dev = self.xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE
        n = pf.n
        for j in range(len(pf.layers)):
            bo, off = self.kv.locate(j // self.pw)
            for h in range(2):
                rows = np.concatenate(pf.kv[j][h]).reshape(n, DK).astype(bfloat16)
                rows = np.ascontiguousarray(rows).view(np.uint8).ravel()
                at = off + ((j % self.pw) * 2 + h) * self.kv_cap * DK * 2
                bo.write(rows, at)
                bo.sync(to_dev, rows.nbytes, at)

    def first(self, x, L):
        """The model's logits (softcapped) from the LM head alone on the last
        prompt row's hidden state x, at position L - 1."""
        from reference import softcap

        import torch

        return softcap(torch.from_numpy(self.head(x, L))).numpy()

    def step(self, x, L):
        """Decode x (the token's normed embedding) at position L - 1; returns
        the model's logits (softcapped)."""
        from reference import softcap

        import torch

        self._set(x, L)
        z = self._go((self.run, self.lrun), L)
        return softcap(torch.from_numpy(z)).numpy()


def default_reads(maxl):
    """The shorter cache reads a build for maxl carries, each below maxl:
    powers of two from 1024, and a sliding layer's whole span (the window
    and a block, as build_module's WB). A token takes the shortest read
    that holds its context, so a short context does not read the whole
    cache."""
    spans = {1 << e for e in range(10, maxl.bit_length())} | {W.WINDOW + 16}
    return sorted(r for r in spans if r < maxl)


def compile_all(waves, maxl):
    """Kernels, the layers' ELFs and the LM head's (in lm/): one layers' ELF
    reading the whole cache of maxl positions, here, and one per entry of
    default_reads(maxl) reading only that many, in read<n>/, all on the
    same buffers.
    Returns ([(positions read, ELF artifact, params.txt)], the LM head's
    artifact)."""
    import lm_head as LM

    here = os.getcwd()
    decs = []
    for read in sorted({*default_reads(maxl), maxl}):
        assert read <= maxl, f"a read of {read} is past maxl {maxl}"
        d = here if read == maxl else os.path.join(here, f"read{read}")
        os.makedirs(d, exist_ok=True)
        os.chdir(d)
        for o in Path(here).glob("*.o"):
            if d != here and not Path(o.name).exists():
                os.symlink(o, o.name)
        art = XRTBackend(instance_name="decode", output_format="elf").compile(
            build_module(waves, read, maxl)
        )
        art.output_binary = os.path.abspath(art.output_binary)
        decs.append((read, art, Path(d) / "params.txt"))
        os.chdir(here)
    os.makedirs("lm", exist_ok=True)
    os.chdir("lm")
    lart = LM.compile_lm_head()
    lart.output_binary = os.path.abspath(lart.output_binary)
    os.chdir(here)
    return decs, lart


def load(w, maxl, waves=W.N_LAYERS // PER_WAVE, arts=None):
    """The decode built for context maxl (compile_all) and loaded: a
    MuseDecoder over the first PER_WAVE * waves layers."""
    import lm_head as LM

    arts = arts or compile_all(waves, maxl)
    nw = np.asarray(w.final_norm()).astype(bfloat16)
    y = np.zeros((LM.NCOL, LM.ROUNDS, LM.NROW * LM.RB), bfloat16)
    return MuseDecoder(arts, w, waves, maxl, [nw, LM.pack_weights(w), y])


def generate(a):
    """Greedy decode of the prompt (its tokens through the decode one at a
    time) and `steps` tokens after it, against the reference's ids; then the
    layers' and the LM head's time per token."""
    import filelock
    import tempfile
    import time

    from reference import rmsnorm, t

    w = W.MuseQ4nx()
    tok = w.tokenizer()
    ids = tok.encode(a.prompt).ids
    with filelock.FileLock(os.path.join(tempfile.gettempdir(), "npu.lock")):
        t0 = time.time()
        dec = load(w, a.maxl)
        print(f"[load] {time.time() - t0:.0f} s", flush=True)
        emb = lambda i: rmsnorm(t(np.asarray(w.embed([i]), np.float32)))[
            0
        ]  # noqa: E731
        out, logits = [], None
        for L, i in enumerate(ids, 1):
            logits = dec.step(emb(i).numpy().astype(bfloat16), L)
        for _ in range(a.steps):
            nxt = int(np.argmax(logits))
            out.append(nxt)
            L += 1
            logits = dec.step(emb(nxt).numpy().astype(bfloat16), L)
        print(f"{a.prompt!r} -> {tok.decode(out)!r}  ids {out}")
        want = [int(v) for v in a.expect.split(",")] if a.expect else None
        # the tokens both cover: a longer generation than the reference's
        n = min(len(out), len(want)) if want else 0
        ok = want is None or out[:n] == want[:n]
        if want is not None:
            print(f"reference ids {want[:n]}: {'match' if ok else 'DIFFER'}")
        if a.bench:
            bl = a.bench_l or len(ids)
            dec.bench(emb(ids[-1]).numpy().astype(bfloat16), bl, a.bench)
    return ok


def main():
    """Decode a few tokens through the first `waves` waves. Each layer is
    checked on its own: the reference layer takes the device's input to it
    (the previous layer's device output) and the device's K / V history, so
    one layer's rounding does not reach the next one's check. The chain
    against the reference's own float32 run is printed too, not gated."""
    import filelock
    import tempfile

    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("-p", "--print-module-only", action="store_true")
    ap.add_argument("--waves", type=int, default=1)
    ap.add_argument("--maxl", type=int, default=32)
    ap.add_argument("--tokens", default="760,6511,314,9338,26")
    ap.add_argument(
        "--history",
        type=int,
        default=0,
        help="random K / V at the first N positions, the tokens after them"
        " (a windowed build's check: N past the window)",
    )
    ap.add_argument(
        "--generate", action="store_true", help="greedy tokens of all 52 layers"
    )
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--steps", type=int, default=8)
    # the reference's greedy continuation of the default prompt
    ap.add_argument("--expect", default="13796,26,589,7963,323,11698,373,13796")
    ap.add_argument("--bench", type=int, default=0, help="time n tokens")
    ap.add_argument(
        "--bench-l", type=int, default=0, help="at this context length (<= maxl)"
    )
    a = ap.parse_args()
    if a.generate:
        return 0 if generate(a) else 1
    module = build_module(a.waves, a.maxl)
    if a.print_module_only:
        print(module)
        return 0
    from reference import Reference, rmsnorm, t

    w = W.MuseQ4nx()
    pw, nl = PER_WAVE, PER_WAVE * a.waves
    layers = list(range(nl))
    # the chain only for a few layers: the reference keeps them dequantized
    # (about 1.8 GB a layer); past that each layer is dequantized as checked
    # (a random history is not the reference's own run: no chain then)
    do_chain = nl <= 8 and not a.history
    chain = Reference(w, layers=layers, cache_layers=nl if do_chain else 0)
    local = Reference(w, layers=layers, cache_layers=0)
    local.p = chain.p  # one copy of the dequantized weights
    art = XRTBackend(instance_name="decode", output_format="elf").compile(module)
    X = np.zeros((a.waves + 1, pw, D), bfloat16)
    WDa = np.zeros((nl, NCOL, 2, G_DENSE, 2, BB), np.uint8)
    NWa = np.zeros((nl, PIECES * WP), bfloat16)
    qkn = []
    for l in layers:
        WDa[l], NWa[l], e = layer_weights(w, l)
        qkn.append(e)
    _, _, kv_sizes, _ = kv_layout(a.maxl, a.waves)
    assert len(kv_sizes) == 1
    KVa = np.zeros(kv_sizes[0], bfloat16)
    kv5 = lambda: KVa.reshape(a.waves, pw, 2, a.maxl, W.NKV, DH)  # noqa: E731
    if a.history:
        # a history the reference takes from the device as the layers' K / V
        rng = np.random.default_rng(0)
        kv5()[:, :, :, : a.history] = (
            rng.standard_normal(kv5()[:, :, :, : a.history].shape) * 0.5
        ).astype(bfloat16)

    f32 = lambda v: torch.from_numpy(np.asarray(v, np.float32))  # noqa: E731
    ok = True
    with filelock.FileLock(os.path.join(tempfile.gettempdir(), "npu.lock")):
        be = XRTBackend(instance_name="decode", output_format="elf")
        run = be.load(art)
        for i, tok in enumerate(int(v) for v in a.tokens.split(",")):
            L = a.history + i + 1
            x = rmsnorm(t(np.asarray(w.embed([tok]), np.float32)))
            collect = {}
            if do_chain:
                h = x
                for l in layers:
                    h = chain.layer(l, h, collect)
                chain.pos += 1
            X[0, pw - 1] = x[0].numpy().astype(bfloat16)
            RWa = np.stack(
                [
                    rope_weights(L - 1, qn, kn, W.is_full(l))
                    for l, (qn, kn) in zip(layers, qkn)
                ]
            )
            hist = kv5().copy()  # the device's K / V before this token
            res = run(X, WDa, NWa, RWa, KVa, np.int32(L))
            # the next token's inputs: writable copies of this one's outputs
            X = np.array(res[0]).reshape(X.shape)
            KVa = np.array(res[4]).reshape(KVa.shape)
            for l in layers:
                got = X[1 + l // pw, l % pw].astype(np.float32)
                xin = x if l == 0 else f32(X[1 + (l - 1) // pw, (l - 1) % pw])[None]
                local.pos = L - 1
                local.kv = {}
                if L > 1:
                    kh = hist[l // pw, l % pw]
                    local.kv[l] = (f32(kh[0, : L - 1]), f32(kh[1, : L - 1]))
                want = local.layer(l, xin)[0].numpy()
                c, l2, _ = common.compare(got, want)
                good = c > 0.999 and l2 < A.TOL
                ok &= good
                tail = ""
                if do_chain:
                    cc, _, _ = common.compare(got, collect[l]["out"][0].numpy())
                    tail = f"  (chain corr {cc:.6f})"
                print(
                    f"token {i} layer {l}: corr {c:.6f} rel L2 {l2:.2e}"
                    f" {'ok' if good else 'BAD'}{tail}"
                )
        be.unload()
    print("PASS!" if ok else "failed.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

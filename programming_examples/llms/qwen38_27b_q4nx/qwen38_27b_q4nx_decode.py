# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Qwen3.8-27B decode: the 64 layers in one dispatch, then the LM head
# (lm_head.py) in a second, on the tile map of Qwen3.6-35B-A3B's decode
# (qwen36_35b_a3b_q4nx/qwen36_35b_a3b_q4nx_decode.py) with its MoE block
# replaced by the dense MLP.
#
# The launch repeats once per four layers: three Gated DeltaNet layers, then a
# full-attention one, the model's pattern. Every core that both kinds of layer
# use (the GEMV array, RMS, gate, alpha / beta, GLU, the weight issuer) loops
# over the four with the same transfers each time; what differs between the
# two kinds is computed, not moved. The array sends its first projection to the
# conv core or to the RoPE core by a run-time destination. The cores of one
# kind of layer (conv and the recurrence column; RoPE and the attention column)
# run only in their layers. gdn_layer.py and attn_layer.py hold the two layers
# alone and describe each core.
#
#   GDN layers: the step cores pass their outputs down the column through the
#   L1 they share, and (4, 2) sends the layer's; the gate core applies the
#   DeltaNet norm and the SiLU gate.
#   Attention layers: two units, two KV heads each in turn, q broadcast to both
#   qk cores; each unit sends its output in head order to memtile 3.
#   Memtile 3 hands the gate core the norm weight (a placeholder in an
#   attention layer) and the layer's mixer output.
#   x stays in the RMS core between a wave's layers.
#   The issuer core (5, 4) starts each layer's dense weights, one transfer per
#   shim channel.
#
# The context length L is a run-time scalar: it places this token's K and V
# row, and the attention cores mask by it. A layers' ELF reads a fixed number
# of cache positions back in each attention layer: maxl, or one of `reads`.
# Each token runs the ELF with the fewest that covers L.
import os
import sys
import types
from pathlib import Path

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

import attn_layer as A  # noqa: E402
import gdn_layer as G  # noqa: E402
import mlp_block  # noqa: E402
import qwen38_27b_q4nx_weights as W  # noqa: E402
from air import api as air  # noqa: E402
from air.api import bf16, f32, i8, i32, ui8  # noqa: E402
from air.backend.xrt import XRTBackend  # noqa: E402
from air_examples.llms.shared.decode import attention as AT  # noqa: E402
from air_examples.llms.shared.decode import layer as DL  # noqa: E402
from air_examples.llms.shared.decode.array import MvmArray, Phase  # noqa: E402
from air_examples.llms.shared.decode import q4k  # noqa: E402
from air_examples.llms.shared.gdn import decode as GD  # noqa: E402
from air_examples.llms.shared.moe import glu as MG  # noqa: E402
from air_examples.llms.shared.gdn import step as GS  # noqa: E402
from air_examples.llms.shared.moe import router as MR  # noqa: E402
from kv_bos import kv_groups  # noqa: E402
from rms_core import moe_rms_norm  # noqa: E402
from rope import rope_weights  # noqa: E402
from rope_core import rope_compute  # noqa: E402

R, RB, BB, D, I = G.R, G.RB, G.BB, G.D, G.I
NCOL, HD, NV, NCH, SLOT = G.NCOL, G.HD, G.NV, G.NCH, G.SLOT
DH, DQ, DK, NCU, KPU = A.DH, A.DQ, A.DK, A.NCU, A.KPU
QR, QHP, DQP = A.QR, A.QHP, A.DQP
NCB_X, NCB_H, NCB_O = G.NCB_X, G.NCB_H, G.NCB_O
PER_WAVE, NG_WAVE = 4, 3  # layers per wave, GDN layers of them
CONV, GATE, RMS, GLU, ROPE = range(5)  # the array's consumers, RoPE last
assert DQ == G.DV  # the gate core and the o phase serve both kinds of layer
# one layout for every layer: a GDN layer's, behind a slot that stands in for
# x in the layers that do not take it from the host
MISC = {"xpad": (0, D), **{n: (a + D, b + D) for n, (a, b) in G.MISC.items()}}
MISC_LEN = G.MISC_LEN + D
ISSUE_AT = (5, 4)
STEP_COL = 4
QKV_G = G.QKV
UO = KPU * QR * DH  # an attention unit's output: its two KV heads' query heads


def kv_layout(cap, waves):
    """KV buffers for a cache of `cap` positions: (elements per attention
    layer, attention layers per buffer, elements per buffer, buffer-arg index
    per buffer). Buffers past the first follow SO."""
    layer = 2 * cap * DK
    group, sizes = kv_groups(waves, layer)
    return layer, group, sizes, [5] + [9 + i for i in range(len(sizes) - 1)]


def build_module(waves, maxl, cap=None):
    """`waves` x (3 GDN layers, then an attention one), for a context of up to
    `maxl` positions, on a KV cache of `cap` (default maxl) positions."""
    pw, ngw = PER_WAVE, NG_WAVE
    nl, ng = pw * waves, ngw * waves
    cap = cap or maxl
    assert maxl % 16 == 0 and maxl <= cap
    nb = maxl // 16
    step, flush = q4k.step, q4k.flush

    arr = MvmArray(
        row_block=RB,
        block_bytes=BB,
        assemble_col=G.ASM,
        acc_words=2 * RB,
        columns=G.COLUMNS,
        block_dtype=q4k.BLOCK_DTYPE,
        block_scratch=q4k.Scratch,
        rounding_mode="downward",
    )

    # [wave][layer] outputs; a wave takes x from its predecessor's last layer
    X = air.tensor([waves + 1, pw, D], bf16, inout=True)
    # every layer's dense weights in one layout: an attention layer's k, v, q
    # rows are padded to a GDN layer's qkv rows, so the issuer starts them all
    # from one loop. A shim channel's share of a layer is one run of DDR
    # ([column][channel][G_DENSE][2 row blocks]), a linear transfer: strided
    # out of [column][G_DENSE][4 row blocks] it has no shim-legal tiling
    WD = air.tensor([nl, NCOL, 2, G.G_DENSE, 2, BB], ui8)
    M = air.tensor([nl, MISC_LEN], bf16)
    # the conv cache and the GDN state, read from one copy and written to the
    # other; the host swaps them each token, so a layer's reads and writes
    # need no ordering between them
    CWI = air.tensor([ng, NCH, 7 * HD], bf16)
    SI = air.tensor([ng, NV, R, HD * 32], f32)
    _, kv_group, kv_sizes, _ = kv_layout(cap, waves)
    kv_rows = [n // (2 * cap * DK) for n in kv_sizes]
    KV = air.tensor([kv_rows[0], 2, cap, DK], bf16, inout=True)
    RW = air.tensor([waves, 3 * DH], bf16)
    CWO = air.tensor([ng, NCH, 7 * HD], bf16)
    SO = air.tensor([ng, NV, R, HD * 32], f32)
    KVS = [KV] + [air.tensor([n, 2, cap, DK], bf16, inout=True) for n in kv_rows[1:]]
    # the context length, this token's position + 1
    SEQ = air.tensor([], i32, name="L")

    ch = air.channel
    pkt = dict(channel_type="npu_dma_packet")
    m_in, to_rms, xn_ch, xs_ch = ch("MIn"), ch("ToRms"), ch("XN"), ch("XS")
    to_ab, ab_w, out_ch = ch("ToAB"), ch("ABW"), ch("Out")
    to_asm = ch("ToAsm", **pkt)
    cw_in, cw_out = ch("CWIn"), ch("CWOut")
    kvq_ch = ch("KVQ", size=[1], broadcast_shape=[R])
    s_in, s_out = ch("SIn", size=[R]), ch("SOut", size=[R])
    s_l3, s_l3o = ch("SL3"), ch("SL3Out")
    m_dn, o_in = ch("MDn"), ch("OIn")
    # a GDN layer's mixer output into memtile 3, from (4, 2)
    og_ch = ch("OG")
    rw_in = ch("RwIn")
    # q in the units' layout, to both qk cores
    q_bc = ch("QBc", size=[1], broadcast_shape=[NCU])
    k_out, v_out = ch("KOut", **pkt), ch("VOut", **pkt)
    k_rd, v_rd = ch("KRd"), ch("VRd")
    k_cu, v_cu = ch("KCu", size=[NCU]), ch("VCu", size=[NCU])
    # each unit's output, into memtile 3
    o_cu = ch("OCu", size=[NCU])
    arr.channels(n_dests=5)

    with air.launch(name="decode", repeat=waves) as launch:

        def body(w):
            # the wave's first layer
            lbase = air.rtp(w * pw)
            Lp = air.rtp(SEQ.value)

            def kv_traffic(i, pos):
                kv, a = KVS[i], (w - i * kv_group if i else w)
                k_out.get(kv[a, 0, pos, :])
                v_out.get(kv[a, 1, pos, :])
                k_rd.put(kv[a, 0, 0:maxl, :])
                v_rd.put(kv[a, 1, 0:maxl, :])

            def kv_split_traffic(pos):
                # one case per KV buffer, keyed by the wave's
                if len(KVS) == 1:
                    return kv_traffic(0, pos)
                last = len(KVS) - 1
                with air.ops.switch(w // kv_group, cases=list(range(last))) as arm:
                    kv_traffic(last, pos)
                for i in range(last):
                    with arm.case(i):
                        kv_traffic(i, pos)

            with air.segment(name="seg", params=[lbase, Lp]) as seg:

                @seg.body
                def _():
                    def l2(shape, col, dt=bf16):
                        return air.alloc(shape, dt, scope=seg.private(), column=col)

                    def wave_loop(n):
                        return air.sequential(0, n)

                    # ---- shared L1
                    ab_sh = air.alloc([2 * NV], f32, scope=seg.shared())

                    # ---- memtile 5: the RMS core's inputs and side outputs.
                    # The memtiles' buffers serve every layer: allocated in the
                    # layer loop, each would be doubled for ping-pong
                    ins = [l2([D], 5) for _ in range(3)]
                    xs5, y5 = l2([D], 5), l2([D], 5)
                    for _j in wave_loop(pw):
                        for b in ins:
                            m_in.get(b)
                            to_rms.put(b)
                        xs_ch.get(xs5)
                        xs_ch.get(y5)
                        to_ab.put(xs5)
                        out_ch.put(y5)

                    # ---- memtile 3: the norm weight and the mixer output to
                    # the gate core: a GDN layer's from the recurrence column,
                    # the attention layer's from its two units; the KV cache to
                    # the units, each its two KV heads in turn per block
                    # A buffer per kind of layer: channels that fill one buffer
                    # take its free slots from one lock, so the units' channels
                    # would hold slots a GDN layer's output is waiting for
                    dnw3 = l2([HD], 3)
                    og_g, og_a = l2([DQ], 3), l2([DQ], 3)
                    for j in range(pw):
                        m_dn.get(dnw3)
                        if j < ngw:
                            og_ch.get(og_g)
                        else:
                            for c in range(NCU):
                                o_cu.get(og_a[c * UO : (c + 1) * UO], indices=[c])
                        o_in.put(dnw3)
                        o_in.put(og_g if j < ngw else og_a)
                    km, vm = l2([16, DK], 3), l2([16, DK], 3)
                    for _b in wave_loop(nb):
                        k_rd.get(km)
                        v_rd.get(vm)
                        for u in range(NCU):
                            for kk in range(KPU):
                                hd = u * KPU + kk
                                kh = km.reshape(16, DK // 8, 8)[
                                    :, hd * DH // 8 : (hd + 1) * DH // 8, :
                                ]
                                k_cu.put(kh.transpose(1, 0, 2), indices=[u])
                                vh = vm.reshape(2, 8, DK // 8, 8)[
                                    :, :, hd * DH // 8 : (hd + 1) * DH // 8, :
                                ]
                                v_cu.put(vh.transpose(0, 2, 1, 3), indices=[u])

                    # ---- memtile 4: the GDN state, head by head
                    GD.state_memtile(seg, ngw, G, (s_l3, s_in, s_out, s_l3o))

                    # ---- the assemble memtile: one buffer for both normed x
                    # of a layer, each broadcast before the next fills it
                    xa = l2([D], G.ASM)
                    gyl, hs = l2([DQ], G.ASM), l2([I], G.ASM)
                    for _j in wave_loop(pw):
                        xn_ch.get(xa)
                        xn_ch.get(xa)
                        to_asm.get(gyl)
                        to_asm.get(hs)
                        arr.broadcast(lambda i: [xa, gyl, xa, hs])
                    rounds = G.RG_QKV + G.RG_Z + G.RG_O + G.RG_GU + G.RG_DN
                    arr.gather(seg, pw * rounds)
                    arr.feed(seg, pw * G.G_DENSE)

                    herd = DL.herd

                    # ---- RMS core
                    # the inline norms' frame is past the design's 2 KiB
                    # default; six [D] buffers leave L1 room for 2.5 KiB
                    with herd(
                        "rms", G.RMS_AT, rounding_mode="downward", stack_size=2560
                    ) as h:

                        @h.body
                        def _(tx):
                            p = h.private()
                            # x, its slot from the host, the two norm
                            # weights, the normed x of the mixer and of the
                            # MLP. Each buffer appears once a layer on each
                            # channel that carries it: a buffer received or
                            # sent twice a layer on a channel that carries
                            # others, or written after it is sent, shares a
                            # lock pair the core's accesses do not match. The
                            # projections' rows add into x as they arrive
                            x, xin, w1, w2, xab, xn = (
                                air.alloc([D], bf16, scope=p, vector=16)
                                for _ in range(6)
                            )
                            u = air.alloc([arr.round], bf16, scope=p, vector=16)
                            for j in wave_loop(pw):
                                # x carries over from layer to layer; only the
                                # wave's first takes it from the host
                                for b in (xin, w1, w2):
                                    to_rms.get(b)
                                with air.ops.branch(j == 0):
                                    x[:] = xin[:]
                                moe_rms_norm(xab, x, w1, D, W.EPS, p)
                                xn_ch.put(xab)
                                xs_ch.put(xab)
                                for jj in air.sequential(0, G.RG_O):
                                    arr.out_y.get(u, indices=[0, RMS])
                                    DL.add_round(x, u, jj)
                                moe_rms_norm(xn, x, w2, D, W.EPS, p)
                                xn_ch.put(xn)
                                for jj in air.sequential(0, G.RG_DN):
                                    arr.out_y.get(u, indices=[0, RMS])
                                    DL.add_round(x, u, jj)
                                xs_ch.put(x)

                    # ---- alpha / beta (GDN layers)
                    GD.ab_core(pw, ngw, G, ab_sh, (to_ab, ab_w))

                    # ---- conv (GDN layers)
                    GD.conv_core(arr, ngw, G, ab_sh, (cw_in, cw_out, kvq_ch), CONV)

                    # ---- the recurrence column (GDN layers); outputs passed
                    # down the column through shared L1
                    relay = [
                        air.alloc([(R - r) * NV * 32], bf16, scope=seg.shared())
                        for r in range(1, R)
                    ]
                    # relay[i]'s (empty, full): core i + 1 writes it between
                    # them, core i reads it between (full, empty)
                    relay_tok = [
                        (air.counting_token(b, init=1), air.counting_token(b))
                        for b in relay
                    ]

                    def step_core(r):
                        with herd(
                            f"step{r}", (STEP_COL, 2 + r), rounding_mode="downward"
                        ) as h:

                            @h.body
                            def _(tx):
                                p = h.private()
                                kvq = air.alloc([6 * SLOT], i8, scope=p)
                                si = air.alloc([HD * 32], f32, scope=p, vector=32)
                                so = air.alloc([HD * 32], f32, scope=p, vector=32)
                                gs = GS.Scratch(p)
                                n = NV * 32
                                # this core's output, then those below it, sent
                                # on in one piece; the bottom core's alone
                                og_ = air.alloc([(R - r) * n], bf16, scope=p)
                                for _j in wave_loop(ngw):
                                    for hh in air.sequential(0, NV):
                                        kvq_ch.get(kvq, indices=[r])
                                        s_in.get(si, indices=[r])
                                        GS.gdn_step_ho(si, so, kvq, og_, r, hh, 0, gs)
                                        s_out.put(so, indices=[r])
                                    # [o_r | o_{r+1} ..] to the core below
                                    if r == R - 1:
                                        relay_tok[r - 1][0].acquire()
                                        relay[r - 1][:] = og_[:]
                                        relay_tok[r - 1][1].release()
                                    else:
                                        relay_tok[r][1].acquire()
                                        og_[n:] = relay[r][:]
                                        relay_tok[r][0].release()
                                        if r > 0:
                                            relay_tok[r - 1][0].acquire()
                                            relay[r - 1][:] = og_[:]
                                            relay_tok[r - 1][1].release()
                                        else:
                                            og_ch.put(og_)

                    for r in range(R):
                        step_core(r)

                    # ---- gate: DeltaNet norm and SiLU gate, or sigmoid gate
                    GD.gate_core(arr, pw, ngw, G, DQ, (o_in, to_asm), GATE)

                    # ---- RoPE (attention layers)
                    with herd("rope", A.ROPE_AT, rounding_mode="to_nearest_even") as h:

                        @h.body
                        def _(tx):
                            p = h.private()
                            u = air.alloc([arr.round], bf16, scope=p, vector=16)
                            # [q | k | v] and room for the padded rows (a loop
                            # that only takes rounds loses its count)
                            qkv = air.alloc(
                                [G.RG_QKV * arr.round], bf16, scope=p, vector=16
                            )
                            rw = air.alloc([3 * DH], bf16, scope=p, vector=16)
                            q = air.alloc([DQP], bf16, scope=p, vector=16)
                            k = air.alloc([DK], bf16, scope=p, vector=16)
                            v = air.alloc([DK], bf16, scope=p, vector=16)
                            rw_in.get(rw)
                            for jj in air.sequential(0, A.RG_KV):
                                arr.out_y.get(u, indices=[0, ROPE])
                                DL.copy_round(qkv, u, A.RG_Q + jj)
                            for jj in air.sequential(0, A.RG_Q):
                                arr.out_y.get(u, indices=[0, ROPE])
                                DL.copy_round(qkv, u, jj)
                            # the padded rows
                            for jj in air.sequential(0, G.RG_QKV - A.RG_KV - A.RG_Q):
                                arr.out_y.get(u, indices=[0, ROPE])
                                DL.copy_round(qkv, u, A.RG_KV + A.RG_Q + jj)
                            rope_compute(
                                q,
                                k,
                                v,
                                qkv,
                                rw,
                                p,
                                dh=DH,
                                rope_dim=W.ROPE_DIM,
                                kv_heads=W.NKV,
                                q_per_group=A.QR,
                                q_pad=A.QHP - A.QR,
                                qk_norm="head",
                                eps=W.EPS,
                            )
                            # q in the units' layout, [unit][DH / 8][head][8],
                            # one KV head a put: a core's DMA steps three ways
                            for u in range(W.NKV):
                                qu = q[u * QHP * DH : (u + 1) * QHP * DH]
                                qh = qu.reshape(QHP, DH // 8, 8)
                                q_bc.put(qh.transpose(1, 0, 2), indices=[0])
                            k_out.put(k)
                            v_out.put(v)

                    # ---- the attention units (attention layers), two KV heads
                    # each in turn; each unit's output goes to memtile 3
                    s_blk = [
                        [
                            air.alloc([A.S_BLK], bf16, scope=seg.shared())
                            for _ in range(KPU)
                        ]
                        for _ in range(NCU)
                    ]
                    # (empty, full) per score buffer, handed over once per
                    # block: qk holds empty -> full, kv full -> empty
                    s_tok = {
                        id(b): (air.counting_token(b, init=1), air.counting_token(b))
                        for row in s_blk
                        for b in row
                    }

                    def unit(c, col, row):
                        with AT.herd(f"qk{c}", (col, row), params=[Lp]) as hq:

                            @hq.body
                            def _(tx):
                                p = hq.private()
                                qf = air.alloc([DQP], bf16, scope=p)
                                q = [
                                    air.alloc([QHP * DH], bf16, scope=p)
                                    for _ in range(KPU)
                                ]
                                # one per KV head: the next lands during this one's math
                                kb = [
                                    air.alloc([A.BLK], bf16, scope=p)
                                    for _ in range(KPU)
                                ]
                                mm = [AT.running_max(p) for _ in range(KPU)]
                                sc = AT.scratch(p, DH, QHP, QR, "qk")
                                # this unit's KV heads' q (a kernel takes one
                                # buffer shape, so not slices of qf)
                                for u in range(W.NKV):
                                    qu = qf[u * QHP * DH : (u + 1) * QHP * DH]
                                    q_bc.get(qu, indices=[c])
                                for kk in range(KPU):
                                    hd = c * KPU + kk
                                    q[kk][:] = qf[hd * QHP * DH : (hd + 1) * QHP * DH]
                                for b in air.sequential(0, nb):
                                    for kk in range(KPU):
                                        k_cu.get(kb[kk], indices=[c])
                                        e, f = s_tok[id(s_blk[c][kk])]
                                        e.acquire()
                                        AT.qk_blk(
                                            q[kk],
                                            kb[kk],
                                            mm[kk],
                                            s_blk[c][kk],
                                            b,
                                            Lp,
                                            sc,
                                        )
                                        f.release()

                        with AT.herd(f"kv{c}", (col, row + 1), params=[Lp]) as hk:

                            @hk.body
                            def _(tx):
                                p = hk.private()
                                vb = [
                                    air.alloc([A.BLK], bf16, scope=p)
                                    for _ in range(KPU)
                                ]
                                sc = AT.scratch(p, DH, QHP, QR, "kv")
                                yy, ll = zip(*(AT.kv_state(p, sc) for _ in range(KPU)))
                                ou = air.alloc([UO], bf16, scope=p)
                                for b in air.sequential(0, nb):
                                    for kk in range(KPU):
                                        v_cu.get(vb[kk], indices=[c])
                                        e, f = s_tok[id(s_blk[c][kk])]
                                        f.acquire()
                                        AT.kv_blk(
                                            s_blk[c][kk],
                                            vb[kk],
                                            yy[kk],
                                            ll[kk],
                                            b,
                                            Lp,
                                            sc,
                                        )
                                        e.release()
                                for kk in range(KPU):
                                    AT.kv_fin_natural(
                                        yy[kk], ll[kk], ou, sc, kk * QR * DH
                                    )
                                o_cu.put(ou, indices=[c])

                    for c, (col, row) in enumerate(A.CU_LOC):
                        unit(c, col, row)

                    # ---- the issuer: each layer's dense weights, one transfer
                    # on each of the array's shim channels. A queued task reads
                    # its descriptor when it starts, so each layer has its own
                    # (the loop unrolled): one descriptor patched for every
                    # layer would send the queued layers the last one's address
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
                    with herd("glu", G.GLU_AT, rounding_mode="downward") as h:

                        @h.body
                        def _(tx):
                            p = h.private()
                            u = air.alloc([arr.round], bf16, scope=p, vector=16)
                            hsl = air.alloc([I], bf16, scope=p, vector=16)
                            for _j in wave_loop(pw):
                                for jj in air.sequential(0, G.RG_GU):
                                    arr.out_y.get(u, indices=[0, GLU])
                                    MG.glu_shared_round(hsl, u, jj)
                                to_asm.put(hsl)

                    # ---- the GEMV array: a GDN layer's qkv goes to the conv
                    # core, an attention layer's k, v, q to the RoPE core
                    def phases(j):
                        is_att = j // ngw
                        yield Phase(
                            D,
                            G.RG_QKV * NCB_X // 2,
                            NCB_X,
                            step,
                            CONV + is_att * (ROPE - CONV),
                        )
                        yield Phase(
                            D, G.RG_Z * NCB_X // 2, NCB_X, step, GATE, fresh=False
                        )
                        yield Phase(DQ, G.RG_O * NCB_O // 2, NCB_O, step, RMS)
                        yield Phase(D, G.RG_GU * NCB_X // 2, NCB_X, step, GLU)
                        yield Phase(I, G.RG_DN * NCB_H // 2, NCB_H, step, RMS)

                    # one x buffer: every phase after z brings its own input
                    arr.herd(I, flush, phases, layers=pw)

                    # ---- host side. Per wave: the conv cache outputs, x and
                    # the layers' outputs, and the GDN states, each one run of
                    # DDR. Then each layer's transfers; a conv cache goes per
                    # layer, since its shim channel may also carry the alpha /
                    # beta weights, which wait on that layer's mixer
                    g0 = w * ngw
                    cw_out.get(CWO[g0 : g0 + ngw, :, 0 : 3 * HD])
                    # x in before the outputs: with the wave a loop index the
                    # two regions of X are not known apart, and a read after
                    # the write would wait for the whole wave
                    m_in.put(X[w, pw - 1, :])
                    out_ch.get(X[w + 1, :, :])
                    s_l3.put(SI[g0 : g0 + ngw, :, :, :])
                    s_l3o.get(SO[g0 : g0 + ngw, :, :, :])
                    for j in range(pw):
                        lay = w * pw + j
                        is_att = j == pw - 1
                        if j < ngw:
                            cw_in.put(CWI[g0 + j, :, :])
                        if j == 0:
                            m_in.put(M[lay, MISC["w1"][0] : MISC["w2"][1]])
                        else:
                            m_in.put(M[lay, 0 : MISC["w2"][1]])
                        ab_w.put(M[lay, MISC["adt"][0] : MISC["ab"][1]])
                        m_dn.put(M[lay, MISC["dnw"][0] : MISC["dnw"][1]])
                        if is_att:
                            rw_in.put(RW[w, :])
                            kv_split_traffic(Lp.as_index() - 1)

        launch.body(body)

    return launch.build(target="npu2")


def layer_weights(w, l):
    """Layer l's (dense weights [NCOL, 2, G_DENSE, 2, BB], misc [MISC_LEN]), and
    its (q norm, k norm) or conv weights [4, QKV]."""
    misc = np.zeros(MISC_LEN, bfloat16)
    if W.is_attention(l):
        wd, m, qn, kn = A.weights(w, l)
        # k, v, q padded with zero groups to a GDN layer's qkv
        nkvq = (A.RG_KV + A.RG_Q) * NCB_X
        pad = np.zeros((NCOL, (G.RG_QKV - A.RG_KV - A.RG_Q) * NCB_X, R, BB), np.uint8)
        wd = np.concatenate([wd[:, :nkvq], pad, wd[:, nkvq:]], axis=1)
        for n in ("w1", "w2"):
            misc[MISC[n][0] : MISC[n][1]] = m[A.MISC[n][0] : A.MISC[n][1]]
        extra = (qn, kn)
    else:
        wqkv, wz, wo, m, cw = G.weights(w, l)
        gu, dn = mlp_block.weights(w, l)
        wd = np.concatenate(
            [t.reshape(NCOL, -1, R, BB) for t in (wqkv, wz, wo, gu, dn)], axis=1
        )
        misc[D:] = m
        extra = cw
    assert wd.shape == (NCOL, G.G_DENSE, R, BB), wd.shape
    # [column][channel][G_DENSE][2 row blocks]: channel h carries row blocks
    # 2h and 2h + 1
    wd = wd.reshape(NCOL, G.G_DENSE, 2, 2, BB).transpose(0, 2, 1, 3, 4)
    return np.ascontiguousarray(wd), misc, extra


class Q38Decoder(DL.Decoder):
    """The layers' ELF and the LM head's, their buffers, and a run of each.
    Per token the host writes x, the attention layers' RoPE rows and L, and
    swaps the conv caches' and the GDN states' in and out buffers.

    The dense weights (WD, about 14 GB for the model) go into their buffer
    layer by layer, without a host copy of the whole."""

    # the layers' arguments, in build_module's order
    X, WD, M, CWI, SI, KV, RW, CWO, SO = range(9)

    def __init__(self, arts, w, layers, waves, maxl, lm_args):
        """arts: compile_all's ([(positions read, ELF artifact, params.txt)]
        per layers' ELF, all on the same buffers, the LM head's artifact)."""
        import lm_head as LM
        from decode_elf import param_writers
        from kv_bos import KVBuffers
        from aie.utils.hostruntime.xrtruntime.parameter_scratchpad import (
            ParameterScratchpad,
        )

        super().__init__(waves, PER_WAVE, D, LM.unpack_logits)
        xrt = self.xrt
        pw, nl, ng = self.pw, len(layers), NG_WAVE * waves
        assert nl == pw * waves
        to_dev = xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE

        def bo_of(nbytes):
            o = xrt.ext.bo(self.dev, nbytes)
            m = np.frombuffer(o.map(), np.uint8)
            m[:] = 0
            return o, m

        sizes = {
            self.X: (waves + 1) * pw * D * 2,
            self.WD: nl * NCOL * G.G_DENSE * R * BB,
            self.M: nl * MISC_LEN * 2,
            self.CWI: ng * NCH * 7 * HD * 2,
            self.SI: ng * NV * R * HD * 32 * 4,
            self.RW: waves * 3 * DH * 2,
            self.CWO: ng * NCH * 7 * HD * 2,
            self.SO: ng * NV * R * HD * 32 * 4,
        }
        self.bos, maps = [], {}
        for i in sorted(sizes):
            o, maps[i] = bo_of(sizes[i])
            self.bos.append(o)
        layout = types.SimpleNamespace(kv_layout=lambda c: kv_layout(c, waves))
        self.cap = maxl
        self.kv = KVBuffers(layout, maxl, lambda n, _arg: bo_of(n)[0])
        self.bos = (
            self.bos[: self.KV]
            + [self.kv.kvc]
            + self.bos[self.KV :]
            + list(self.kv.extra)
        )
        wd = maps[self.WD].reshape(nl, NCOL, 2, G.G_DENSE, 2, BB)
        misc = maps[self.M].view(bfloat16).reshape(nl, MISC_LEN)
        cwi = maps[self.CWI].view(bfloat16).reshape(ng, NCH, 7 * HD)
        cwo = maps[self.CWO].view(bfloat16).reshape(ng, NCH, 7 * HD)
        self.qkn, self.conv_w = [], []
        for i, l in enumerate(layers):
            wd[i], misc[i], extra = layer_weights(w, l)
            if W.is_attention(l):
                self.qkn.append(extra)
            else:
                cw = G.conv_cache(np.zeros((3, QKV_G), np.float32), extra)
                cwi[len(self.conv_w)] = cw
                cwo[len(self.conv_w)] = cw
                self.conv_w.append(extra)
        for o in self.bos:
            o.sync(to_dev)

        decs, lart = arts
        self.decs = []
        for read, art, params in sorted(decs, key=lambda d: d[0]):
            ctx, kern = self.kernel(art)
            run = xrt.run(kern)
            for i, b in enumerate(self.bos):
                run.set_arg(i, b)
            self.decs.append(
                dict(
                    read=read,
                    ctx=ctx,
                    run=run,
                    params=ParameterScratchpad(run, str(params)),
                    writers=param_writers(params, {"L": len(self.bos)}),
                )
            )
        self.run = self.decs[-1]["run"]
        self.rwmap = maps[self.RW].view(bfloat16).reshape(waves, 3 * DH)
        self.attach_lm(lart, lm_args)

    def _set(self, x, L):
        xrt = self.xrt
        self.xmap[0, self.pw - 1] = x
        for i, (qn, kn) in enumerate(self.qkn):
            self.rwmap[i] = rope_weights(L - 1, qn, kn).astype(bfloat16)
        for i in (self.X, self.RW):
            self.bos[i].sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
        dec = next((d for d in self.decs if d["read"] >= L), None)
        if dec is None:
            raise ValueError(f"L={L} is past the cache ({self.decs[-1]['read']})")
        for name, fn in dec["writers"]:
            dec["params"].write(name, np.int32(fn({len(self.bos): L})))
        dec["params"].sync()
        self.run = dec["run"]

    def _swap(self):
        """This token's outputs are the next one's inputs."""
        for a, b in ((self.CWI, self.CWO), (self.SI, self.SO)):
            self.bos[a], self.bos[b] = self.bos[b], self.bos[a]
            for d in self.decs:
                d["run"].set_arg(a, self.bos[a])
                d["run"].set_arg(b, self.bos[b])

    def seed(self, pf):
        """A prefill's state as the next token's inputs: each attention
        layer's K and V rows, each Gated DeltaNet layer's conv cache and
        state."""
        xrt, n, nv = self.xrt, pf.n, len(self.conv_w)
        mp = lambda i, dt: np.frombuffer(self.bos[i].map(), dt)  # noqa: E731
        to_dev = xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE
        cw = mp(self.CWI, bfloat16).reshape(nv, NCH, 7 * HD)
        s = mp(self.SI, np.float32).reshape(nv, NV, R, HD * 32)
        g = 0
        for j in range(len(pf.layers)):
            if j in pf.kv:
                bo, off = self.kv.locate(j // self.pw)
                for h in range(2):
                    rows = np.concatenate(pf.kv[j][h]).reshape(n, DK)
                    rows = np.ascontiguousarray(rows.astype(bfloat16)).view(np.uint8)
                    rows = rows.ravel()
                    at = off + h * self.cap * DK * 2
                    bo.write(rows, at)
                    bo.sync(to_dev, rows.nbytes, at)
            else:
                cw[g] = G.conv_cache(pf.conv[j], self.conv_w[g])
                s[g] = G.state_chunks(pf.state[j])
                g += 1
        for i in (self.CWI, self.SI):
            self.bos[i].sync(to_dev)

    def reset(self):
        """A new sequence: every Gated DeltaNet layer's state and conv history
        zero, in both buffers of each pair; the conv weights stay. The KV rows
        need no reset, as a step reads only rows below its position."""
        nv, to = len(self.conv_w), self.xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE
        for i in (self.CWI, self.CWO):
            cw = np.frombuffer(self.bos[i].map(), bfloat16).reshape(nv, NCH, 7, HD)
            cw[:, :, :3] = 0
            self.bos[i].sync(to)
        for i in (self.SI, self.SO):
            np.frombuffer(self.bos[i].map(), np.float32)[:] = 0
            self.bos[i].sync(to)

    def step(self, x, L):
        """Decode x at position L - 1; returns the logits."""
        self._set(x, L)
        logits = self._go((self.run, self.lrun), L)
        self._swap()
        return logits


def compile_all(waves, maxl, reads=()):
    """The layers' ELFs and the LM head's in lm/: one layers' ELF
    reading the whole cache of maxl positions, here, and one per entry of
    reads reading only that many, in read<n>/. Returns ([(positions read,
    ELF artifact, params.txt)], the LM head's artifact)."""
    import lm_head as LM

    here = os.getcwd()
    decs = []
    for read in sorted({*reads, maxl}):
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


def load(w, maxl, waves=W.N_LAYERS // PER_WAVE, arts=None, reads=()):
    """The decode built for context maxl, with layers' ELFs for the shorter
    cache reads `reads` (compile_all, here), and loaded: a Q38Decoder over
    the first PER_WAVE * waves layers."""
    import lm_head as LM

    arts = arts or compile_all(waves, maxl, reads)
    layers = list(range(PER_WAVE * waves))
    nw = np.asarray(w.final_norm()).astype(bfloat16)
    y = np.zeros((LM.NCOL, LM.ROUNDS, LM.NROW * LM.RB), bfloat16)
    lm_args = [nw, LM.pack_weights(w), y]
    return Q38Decoder(arts, w, layers, waves, maxl, lm_args)

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Qwen3.6-35B-A3B decode on FastFlowLM's tile map: the 40 layers in one
# dispatch, then the LM head (lm_head.py) in a second.
#
# The launch repeats once per four layers: three Gated DeltaNet layers, then a
# full-attention one, the model's pattern. Every core that both kinds of layer
# use (the GEMV array, RMS, gate, alpha/beta and router GEMV, router, GLU) loops
# over the four with the same transfers each time; what differs between the
# two kinds is computed, not moved. The array sends its first projection to the
# conv core or to the RoPE core by a run-time destination, as FastFlowLM's
# projection cores pick theirs. The cores of one kind of layer (conv and the
# recurrence column; RoPE and the attention column) run only in their layers.
# gdn_layer.py and attn_layer.py hold the two layers alone and describe each
# core.
#
#   GDN layers: the step cores pass their outputs down the column through the
#   L1 they share, and (4, 2) sends the layer's; the gate core applies the
#   DeltaNet norm and the SiLU gate.
#   Attention layers: the units' outputs, in head order, reach (3, 3) the same
#   way. Both kinds send their mixer output to memtile 3 on one packet channel,
#   and memtile 3 hands the gate core the norm weight (a placeholder in an
#   attention layer) and the output.
#   x stays in the RMS core between a wave's layers.
#   The router core starts each layer's dense weights and its experts. An
#   expert's gate/up and down rows are one run of DDR, one transfer per shim
#   channel per turn.
#
# The context length L is a run-time scalar: it places this token's K and V
# row, and the attention cores mask by it. Every attention layer reads the
# cache back whole, maxl positions.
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
import moe_block  # noqa: E402
import qwen36_35b_a3b_q4nx_weights as W  # noqa: E402
from air import api as air  # noqa: E402
from air.api import bf16, f32, i8, i32, ui8  # noqa: E402
from air.backend.xrt import XRTBackend  # noqa: E402
from air_examples.llms.shared.decode import attention as AT  # noqa: E402
from air_examples.llms.shared.decode import layer as DL  # noqa: E402
from air_examples.llms.shared.gdn import decode as GD  # noqa: E402
from air_examples.llms.shared.moe import decode as MD  # noqa: E402
from air_examples.llms.shared.decode.array import MvmArray, Phase  # noqa: E402
from air_examples.llms.shared.decode import q4k  # noqa: E402
from air_examples.llms.shared.gdn import step as GS  # noqa: E402
from rope import rope_weights  # noqa: E402
from rope_core import rope_compute  # noqa: E402

R, RB, BB, D, I, E = G.R, G.RB, G.BB, G.D, G.I, G.E
NCOL, TURNS, HD, NV, NCH, SLOT = G.NCOL, G.TURNS, G.HD, G.NV, G.NCH, G.SLOT
DH, DQ, DK, QKV, NCU, QH = A.DH, A.DQ, A.DK, A.QKV, A.NCU, A.QH
NCB_X, NCB_H, NCB_O = G.NCB_X, G.NCB_H, G.NCB_O
PER_WAVE, NG_WAVE = 4, 3  # layers per wave, GDN layers of them
CONV, GATE, RMS, GLU, ROPE = range(5)  # the array's consumers, RoPE last
# an expert's rows: gate/up, then down, per column
G_EXP = G.RG_GU * NCB_X + G.RG_DN * NCB_H
# one layout for every layer: a GDN layer's, behind a slot that stands in for
# x in the layers that do not take it from the host
MISC = {"xpad": (0, D), **{n: (a + D, b + D) for n, (a, b) in G.MISC.items()}}
MISC_LEN = G.MISC_LEN + D
ROPE_AT = A.ROPE_AT
STEP_COL = 4
QKV_G = G.QKV


def build_module(waves, maxl):
    """`waves` x (3 GDN layers, then an attention one), for a context of up to
    `maxl` positions."""
    pw, ngw = PER_WAVE, NG_WAVE
    nl, ng = pw * waves, ngw * waves
    assert maxl % 16 == 0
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

    # every layer's experts, gate/up then down: expert e of layer l is E l + e
    WE = air.tensor([nl * E, G_EXP, R, BB], ui8)
    # [wave][layer] outputs; a wave takes x from its predecessor's last layer
    X = air.tensor([waves + 1, pw, D], bf16, inout=True)
    # every layer's dense weights in one layout: an attention layer's k, v, q
    # rows are padded to a GDN layer's qkv rows, so the router starts them all
    # from one loop (its program memory holds one copy of the issue code)
    WD = air.tensor([nl, NCOL, G.G_DENSE, R, BB], ui8)
    M = air.tensor([nl, MISC_LEN], bf16)
    # the conv cache and the GDN state, read from one copy and written to the
    # other; the host swaps them each token, so a layer's reads and writes
    # need no ordering between them
    CWI = air.tensor([ng, NCH, 7 * HD], bf16)
    SI = air.tensor([ng, NV, R, HD * 32], f32)
    KV = air.tensor([waves, 2, maxl, DK], bf16, inout=True)
    RW = air.tensor([waves, 3 * DH], bf16)
    CWO = air.tensor([ng, NCH, 7 * HD], bf16)
    SO = air.tensor([ng, NV, R, HD * 32], f32)
    # the context length, this token's position + 1
    SEQ = air.tensor([], i32, name="L")

    ch = air.channel
    pkt = dict(channel_type="npu_dma_packet")
    m_in, to_rms, xn_ch, xs_ch = ch("MIn"), ch("ToRms"), ch("XN"), ch("XS")
    to_ab, ab_w, out_ch = ch("ToAB"), ch("ABW"), ch("Out")
    to_glu, glu_y = ch("ToGlu"), ch("GluY")
    to_asm = ch("ToAsm", **pkt)
    cw_in, cw_out = ch("CWIn"), ch("CWOut")
    kvq_ch = ch("KVQ", size=[1], broadcast_shape=[R])
    s_in, s_out = ch("SIn", size=[R]), ch("SOut", size=[R])
    s_l3, s_l3o = ch("SL3"), ch("SL3Out")
    m_dn, o_in = ch("MDn"), ch("OIn")
    # a layer's mixer output into memtile 3: GDN from (4, 2), attention from
    # (3, 3); one per layer, in layer order
    og_ch = ch("OG", **pkt)
    rw_in = ch("RwIn")
    q_bc = ch("QBc", size=[1], broadcast_shape=[NCU])
    k_out, v_out = ch("KOut", **pkt), ch("VOut", **pkt)
    k_rd, v_rd = ch("KRd"), ch("VRd")
    k_cu, v_cu = ch("KCu", size=[NCU]), ch("VCu", size=[NCU])
    arr.channels(n_dests=5)

    with air.launch(name="decode", repeat=waves) as launch:

        def body(w):
            # the wave's first expert row in WE, and its first layer
            ebase = air.rtp(w * (pw * E))
            lbase = air.rtp(w * pw)
            Lp = air.rtp(SEQ.value)
            with air.segment(name="seg", params=[ebase, lbase, Lp]) as seg:

                @seg.body
                def _():
                    def l2(shape, col, dt=bf16):
                        return DL.l2(seg, shape, col, dt)

                    wave_loop, herd = DL.wave_loop, DL.herd

                    # ---- shared L1
                    ab_sh = air.alloc([2 * NV], f32, scope=seg.shared())
                    l1 = MD.moe_l1(seg, E)
                    logits = l1[0]

                    # ---- memtile 5: the RMS core's inputs and side outputs
                    MD.memtile5(
                        seg,
                        pw,
                        D,
                        4,
                        (to_ab, to_ab, to_glu, out_ch),
                        m_in,
                        to_rms,
                        glu_y,
                        xs_ch,
                    )

                    # ---- memtile 3: the norm weight and the mixer output to
                    # the gate core; the KV cache to the attention units
                    dnw3, og = l2([HD], 3), l2([DQ], 3)
                    for _j in wave_loop(pw):
                        m_dn.get(dnw3)
                        og_ch.get(og)
                        o_in.put(dnw3)
                        o_in.put(og)
                    km, vm = l2([16, DK], 3), l2([16, DK], 3)
                    for _b in wave_loop(nb):
                        k_rd.get(km)
                        v_rd.get(vm)
                        for u in range(NCU):
                            kh = km.reshape(16, DK // 8, 8)[
                                :, u * DH // 8 : (u + 1) * DH // 8, :
                            ]
                            k_cu.put(kh.transpose(1, 0, 2), indices=[u])
                            vh = vm.reshape(2, 8, DK // 8, 8)[
                                :, :, u * DH // 8 : (u + 1) * DH // 8, :
                            ]
                            v_cu.put(vh.transpose(0, 2, 1, 3), indices=[u])

                    # ---- memtile 4: the GDN state, head by head
                    GD.state_memtile(seg, ngw, G, (s_l3, s_in, s_out, s_l3o))

                    # ---- the assemble memtile: both normed x, the mixer's
                    # output, the shared expert's and each turn's GLU outputs
                    MD.assemble(
                        seg,
                        arr,
                        pw,
                        G.ASM,
                        (D, DQ, I, [NCOL, I]),
                        2,
                        TURNS,
                        xn_ch,
                        to_asm,
                        lambda xa, b, i: [xa, b[0], xa, b[1]] + [b[2][i, :]] * TURNS,
                    )
                    rd_gdn = G.RG_QKV + G.RG_Z + G.RG_O
                    rd_moe = G.RG_SGU + G.RG_SDN + TURNS * (G.RG_GU + G.RG_DN)
                    arr.gather(seg, pw * (rd_gdn + rd_moe))
                    arr.feed(
                        seg,
                        pw * (G.G_DENSE + TURNS * G_EXP),
                    )

                    # ---- RMS core, with the shared expert's gate
                    MD.rms_core(
                        arr,
                        pw,
                        G.RMS_AT,
                        D,
                        G.RG_O,
                        1,
                        (to_rms, xn_ch, xs_ch, RMS),
                        shared=G.RG_SDN,
                        eps=W.EPS,
                    )

                    # ---- alpha / beta (GDN layers) and the router GEMV
                    def router(p):
                        lg = air.alloc([E], f32, scope=p, vector=16)
                        xs = air.alloc([16], bf16, scope=p, vector=16)
                        return lambda j, x, blk: MD.router_gemv(
                            x, blk, lg, logits, to_ab, ab_w, xs, G.NRB_R, NCB_X
                        )

                    GD.ab_core(pw, ngw, G, ab_sh, (to_ab, ab_w), router)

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
                                o = air.alloc([NV * 32], bf16, scope=p)
                                n = NV * 32
                                # this core's output and those below it, sent
                                # on in one piece
                                if r < R - 1:
                                    og = air.alloc([(R - r) * n], bf16, scope=p)
                                for _j in wave_loop(ngw):
                                    for hh in air.sequential(0, NV):
                                        kvq_ch.get(kvq, indices=[r])
                                        s_in.get(si, indices=[r])
                                        GS.gdn_step_h(si, so, kvq, o, r, hh, gs)
                                        s_out.put(so, indices=[r])
                                    # [o_r | o_{r+1} ..] to the core below
                                    if r == R - 1:
                                        relay_tok[r - 1][0].acquire()
                                        relay[r - 1][:] = o[:]
                                        relay_tok[r - 1][1].release()
                                    else:
                                        og[0:n] = o[:]
                                        relay_tok[r][1].acquire()
                                        og[n:] = relay[r][:]
                                        relay_tok[r][0].release()
                                        if r > 0:
                                            relay_tok[r - 1][0].acquire()
                                            relay[r - 1][:] = og[:]
                                            relay_tok[r - 1][1].release()
                                        else:
                                            og_ch.put(og)

                    for r in range(R):
                        step_core(r)

                    # ---- gate: DeltaNet norm and SiLU gate, or sigmoid gate
                    GD.gate_core(arr, pw, ngw, G, DQ, (o_in, to_asm), GATE)

                    # ---- RoPE (attention layers)
                    with herd("rope", ROPE_AT, rounding_mode="to_nearest_even") as h:

                        @h.body
                        def _(tx):
                            p = h.private()
                            u = air.alloc([arr.round], bf16, scope=p, vector=16)
                            # room for the padded rows too: a loop that
                            # only takes rounds loses its count
                            qkv = air.alloc(
                                [G.RG_QKV * arr.round], bf16, scope=p, vector=16
                            )
                            rw = air.alloc([3 * DH], bf16, scope=p, vector=16)
                            q = air.alloc([DQ], bf16, scope=p, vector=16)
                            qp = air.alloc([DQ], bf16, scope=p, vector=8)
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

                    # ---- the attention units (attention layers); unit 1's
                    # output reaches (3, 3) through (3, 4)
                    s_blk = [
                        air.alloc([A.S_BLK], bf16, scope=seg.shared())
                        for _ in range(NCU)
                    ]
                    qsh = [
                        air.alloc([QH * DH], bf16, scope=seg.shared())
                        for _ in range(NCU)
                    ]
                    o_k1 = air.alloc([QH * DH], bf16, scope=seg.shared())  # kv1 -> qk1
                    o_q1 = air.alloc([QH * DH], bf16, scope=seg.shared())  # qk1 -> kv0
                    # (empty, full) per buffer: the writer holds empty -> full
                    # around its access, the reader full -> empty; the scores
                    # are handed over once per block
                    tok = {
                        id(b): (air.counting_token(b, init=1), air.counting_token(b))
                        for b in (*s_blk, *qsh, o_k1, o_q1)
                    }

                    def take(b):
                        tok[id(b)][1].acquire()

                    def give_back(b):
                        tok[id(b)][0].release()

                    def claim(b):
                        tok[id(b)][0].acquire()

                    def publish(b):
                        tok[id(b)][1].release()

                    def unit(c, col, row):
                        with AT.herd(f"qk{c}", (col, row), params=[Lp]) as hq:

                            @hq.body
                            def _(tx):
                                p = hq.private()
                                q = air.alloc([QH * DH], bf16, scope=p)
                                kb = air.alloc([A.BLK], bf16, scope=p)
                                mm = AT.running_max(p)
                                sc = AT.scratch(p, DH, QH, QH, "qk")
                                take(qsh[c])
                                q[:] = qsh[c][:]
                                give_back(qsh[c])
                                for b in air.sequential(0, nb):
                                    k_cu.get(kb, indices=[c])
                                    claim(s_blk[c])
                                    AT.qk_blk(q, kb, mm, s_blk[c], b, Lp, sc)
                                    publish(s_blk[c])
                                if c == 1:
                                    take(o_k1)
                                    claim(o_q1)
                                    o_q1[:] = o_k1[:]
                                    publish(o_q1)
                                    give_back(o_k1)

                        with AT.herd(f"kv{c}", (col, row + 1), params=[Lp]) as hk:

                            @hk.body
                            def _(tx):
                                p = hk.private()
                                vb = air.alloc([A.BLK], bf16, scope=p)
                                sc = AT.scratch(p, DH, QH, QH, "kv")
                                yy, ll = AT.kv_state(p, sc)
                                on = air.alloc([QH * DH], bf16, scope=p)
                                qf = air.alloc([DQ], bf16, scope=p)
                                q_bc.get(qf, indices=[c])
                                claim(qsh[c])
                                qsh[c][:] = qf[c * QH * DH : (c + 1) * QH * DH]
                                publish(qsh[c])
                                for b in air.sequential(0, nb):
                                    v_cu.get(vb, indices=[c])
                                    take(s_blk[c])
                                    AT.kv_blk(s_blk[c], vb, yy, ll, b, Lp, sc)
                                    give_back(s_blk[c])
                                AT.kv_fin_natural(yy, ll, on, sc)
                                if c == 1:
                                    claim(o_k1)
                                    o_k1[:] = on[:]
                                    publish(o_k1)
                                else:
                                    # q is in qsh by now: qf takes the output
                                    qf[0 : QH * DH] = on[:]
                                    take(o_q1)
                                    qf[QH * DH :] = o_q1[:]
                                    give_back(o_q1)
                                    og_ch.put(qf)

                    for c, (col, row) in enumerate(A.CU_LOC):
                        unit(c, col, row)

                    # ---- router: each layer's dense weights, then its two
                    # turns of experts
                    MD.router_core(
                        arr,
                        pw,
                        G.ROUTER_AT,
                        ebase,
                        lbase,
                        E,
                        NCOL,
                        TURNS,
                        WD,
                        WE,
                        l1,
                    )

                    # ---- GLU, with the shared expert
                    MD.glu_core(
                        arr,
                        pw,
                        G.GLU_AT,
                        (D, I, NCOL),
                        (G.RG_GU // 2, G.RG_DN, TURNS),
                        l1,
                        (to_asm, glu_y, to_glu),
                        GLU,
                        "downward",
                        shared=G.RG_SGU,
                    )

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
                        yield Phase(DQ, G.RG_O * NCB_O // 2, NCB_O, step, RMS, xbuf=1)
                        yield from MD.moe_phases(
                            step,
                            (D, I),
                            (G.RG_GU, G.RG_DN, TURNS, NCB_X, NCB_H),
                            (GLU, RMS),
                            fresh=False,
                            shared=(G.RG_SGU, G.RG_SDN),
                        )

                    arr.herd([DQ, DQ], flush, phases, layers=pw)

                    # ---- host side. Per wave: the conv cache outputs, x and
                    # the layers' outputs, and the GDN states, each one run of
                    # DDR. Then each layer's transfers; a conv cache goes per
                    # layer, since its shim channel may also carry the alpha /
                    # beta and router weights, which wait on that layer's
                    # mixer
                    g0 = w * ngw
                    cw_out.get(CWO[g0 : g0 + ngw, :, 0 : 3 * HD])
                    DL.wave_x(m_in, out_ch, X, w, pw)
                    s_l3.put(SI[g0 : g0 + ngw, :, :, :])
                    s_l3o.get(SO[g0 : g0 + ngw, :, :, :])
                    for j in range(pw):
                        lay = w * pw + j
                        is_att = j == pw - 1
                        if j < ngw:
                            cw_in.put(CWI[g0 + j, :, :])
                        MD.layer_misc(m_in, ab_w, M, MISC, lay, j, "wsg", "adt")
                        m_dn.put(M[lay, MISC["dnw"][0] : MISC["dnw"][1]])
                        if is_att:
                            rw_in.put(RW[w, :])
                            pos = Lp.as_index() - 1
                            k_out.get(KV[w, 0, pos, :])
                            v_out.get(KV[w, 1, pos, :])
                            k_rd.put(KV[w, 0, :, :])
                            v_rd.put(KV[w, 1, :, :])

        launch.body(body)

    return launch.build(target="npu2")


def layer_inputs(w, layers, waves, we):
    """Host arrays for `layers`, `waves` of them from layer 0: (WD, M, each
    attention layer's (q_norm, k_norm), each GDN layer's conv weights). Each
    layer's experts go into `we` [len(layers) * E, G_EXP, R, BB] as they are
    read, without a host copy of the whole."""
    nl = len(layers)
    pw = nl // waves
    WD, M = [], np.zeros((nl, MISC_LEN), bfloat16)
    qkn = []
    conv_w = []
    for i, l in enumerate(layers):
        wgu, wdn, sgu, sdn, wr, sg = moe_block.weights(w, l)
        we[i * E : (i + 1) * E] = np.concatenate(
            [wgu.reshape(E, -1, R, BB), wdn.reshape(E, -1, R, BB)], axis=1
        )
        if W.is_attention(l):
            wd, misc, *_, qn, kn = A.weights(w, l)
            # k, v, q padded with zero groups to a GDN layer's qkv
            nkvq = (A.RG_KV + A.RG_Q) * NCB_X
            pad = np.zeros(
                (NCOL, (G.RG_QKV - A.RG_KV - A.RG_Q) * NCB_X, R, BB), np.uint8
            )
            WD.append(np.concatenate([wd[:, :nkvq], pad, wd[:, nkvq:]], axis=1))
            for n in ("w1", "w2", "wsg", "router"):
                M[l, MISC[n][0] : MISC[n][1]] = misc[A.MISC[n][0] : A.MISC[n][1]]
            qkn.append((qn, kn))
        else:
            wqkv, wz, wo, misc, cw = G.weights(w, l)
            WD.append(
                np.concatenate(
                    [t.reshape(NCOL, -1, R, BB) for t in (wqkv, wz, wo, sgu, sdn)],
                    axis=1,
                )
            )
            M[l, D:] = misc
            M[l, MISC["wsg"][0] : MISC["wsg"][1]] = sg
            M[l, MISC["router"][0] : MISC["router"][1]] = wr.ravel()
            conv_w.append(cw)
    return np.stack(WD), M, qkn, conv_w


class Q36Decoder(DL.Decoder):
    """The layers' ELF and the LM head's, their buffers, and a run of each.
    Per token the host writes x, the attention layers' RoPE rows and L, and
    swaps the conv caches' and the GDN states' in and out buffers."""

    def __init__(self, arts, w, layers, lm_args, waves, pw, maxl, we_slack=0):
        """arts: compile_all's (layers' ELF, LM head's, params.txt). The
        weights of `layers` go into their buffers layer by layer; the KV cache
        holds maxl positions. we_slack: bytes past the experts that a reader of
        WE other than this decode may touch."""
        import lm_head as LM
        from decode_elf import param_writers
        from aie.utils.hostruntime.xrtruntime.parameter_scratchpad import (
            ParameterScratchpad,
        )

        super().__init__(waves, pw, D, LM.unpack_logits)
        xrt, nl = self.xrt, len(layers)
        nbytes = nl * E * G_EXP * R * BB
        we_bo = xrt.ext.bo(self.dev, nbytes + we_slack)
        m = np.frombuffer(we_bo.map(), np.uint8)
        m[nbytes:] = 0
        wd, M, self.qkn, self.conv_w = layer_inputs(
            w, layers, waves, m[:nbytes].reshape(nl * E, G_EXP, R, BB)
        )
        we_bo.sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
        cw = np.stack(
            [G.conv_cache(np.zeros((3, QKV_G), np.float32), c) for c in self.conv_w]
        )
        s = np.zeros((len(self.conv_w), NV, R, HD * 32), np.float32)
        kv = np.zeros((waves, 2, maxl, DK), bfloat16)
        xs = np.zeros((waves + 1, pw, D), bfloat16)
        rw = np.zeros((waves, 3 * DH), bfloat16)
        args = [xs, wd, M, cw, s, kv, rw, cw.copy(), s.copy()]
        self.bos = [we_bo] + [self.bo(t) for t in args]
        self.ctx, kern = self.kernel(arts[0])
        self.run = self.xrt.run(kern)
        for i, b in enumerate(self.bos):
            self.run.set_arg(i, b)
        params = arts[2]
        self.params = ParameterScratchpad(self.run, str(params))
        self.writers = param_writers(params, {"L": len(self.bos)})
        self.rwmap = np.frombuffer(self.bos[7].map(), bfloat16).reshape(waves, 3 * DH)
        self.attach_lm(arts[1], lm_args)

    def _set(self, x, L):
        xrt = self.xrt
        self.xmap[0, self.pw - 1] = x
        for i, (qn, kn) in enumerate(self.qkn):
            self.rwmap[i] = rope_weights(L - 1, qn, kn).astype(bfloat16)
        for i in (1, 7):
            self.bos[i].sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
        for name, fn in self.writers:
            self.params.write(name, np.int32(fn({len(self.bos): L})))
        self.params.sync()

    def _swap(self):
        """This token's outputs are the next one's inputs."""
        for a, b in ((4, 8), (5, 9)):
            self.bos[a], self.bos[b] = self.bos[b], self.bos[a]
            self.run.set_arg(a, self.bos[a])
            self.run.set_arg(b, self.bos[b])

    def step(self, x, L):
        """Decode x at position L - 1; returns the logits."""
        self._set(x, L)
        logits = self._go((self.run, self.lrun), L)
        self._swap()
        return logits

    def seed(self, pf):
        """A prefill's state as the next token's inputs: each attention
        layer's K and V rows, each Gated DeltaNet layer's conv cache and
        state."""
        xrt, n, conv_w = self.xrt, pf.n, self.conv_w
        kv = np.frombuffer(self.bos[6].map(), bfloat16).reshape(self.waves, 2, -1, DK)
        cw = np.frombuffer(self.bos[4].map(), bfloat16).reshape(len(conv_w), NCH, -1)
        s = np.frombuffer(self.bos[5].map(), np.float32)
        s = s.reshape(len(conv_w), NV, R, HD * 32)
        g = 0
        for j in range(len(pf.layers)):
            if j in pf.kv:
                for h in range(2):
                    kv[j // self.pw, h, :n] = np.concatenate(pf.kv[j][h])
            else:
                cw[g] = G.conv_cache(pf.conv[j], conv_w[g])
                s[g] = G.state_chunks(pf.state[j])
                g += 1
        for i in (4, 5, 6):
            self.bos[i].sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)


def compile_all(waves, maxl):
    """The layers' ELF here and the LM head's in lm/."""
    import lm_head as LM

    art = XRTBackend(instance_name="decode", output_format="elf").compile(
        build_module(waves, maxl)
    )
    art.output_binary = os.path.abspath(art.output_binary)
    here = os.getcwd()
    os.makedirs("lm", exist_ok=True)
    os.chdir("lm")
    lart = LM.compile_lm_head()
    lart.output_binary = os.path.abspath(lart.output_binary)
    os.chdir(here)
    return art, lart, Path(here) / "params.txt"

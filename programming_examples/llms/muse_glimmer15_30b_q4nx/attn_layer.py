# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# A Muse Glimmer decode layer (attention, then the dense MLP) in one dispatch,
# on Qwen3.8-27B's attention layer (qwen38_27b_q4nx/attn_layer.py), its tile
# map, GEMV array and kernels:
#
#   columns 0, 1, 6, 7  the Q4_K GEMV array: k and v, then q, to the RoPE core;
#                 the output gate to the gate core; o to the RMS core; then the
#                 MLP's up | gate to the GLU core and down to the RMS core
#   (2, 3)        RoPE over the whole head (a full-attention layer gets the
#                 identity table: no RoPE) after the q / k norms; this token's k
#                 and v to the DDR cache at its position, q to both kv cores
#   memtile 3     the cache back in 16-key blocks in the kernels' layout; the
#                 units' outputs back in head order, to the gate core
#   column 3      two attention units, one KV head each: the kernels take 8
#                 query heads at a time, so a unit runs its head's 16 in two
#                 passes over the same keys. A sliding-window layer's window
#                 rides in the cores' L word
#   (2, 4)        gate: sigmoid(gate) * o, the input of o_proj
#   (2, 2)        RMS: the sandwich of norms. x RMS-normed into the mixer's and
#                 the MLP's inputs; the mixer's and the MLP's outputs collected
#                 whole, RMS-normed and added into x. The four norm weights
#                 come in 512-element pieces as they are used: L1 holds x, the
#                 two normed inputs and one collected output, four [D] buffers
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
LLMS = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "kernel_tests"))
sys.path.insert(0, str(LLMS.parent / "fused_decode"))
# llms/ is imported as the air_examples package, not through sys.path
sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(LLMS.parent)
]

import common  # noqa: E402
import muse_glimmer15_30b_q4nx_weights as W  # noqa: E402
from air import api as air  # noqa: E402
from air.api import bf16, f32, ui8  # noqa: E402
from air.backend.xrt import XRTBackend  # noqa: E402
from air_examples.llms.shared.decode import attention as AT  # noqa: E402
from air_examples.llms.shared.decode import layer as DL  # noqa: E402
from air_examples.llms.shared.decode.array import MvmArray, Phase  # noqa: E402
from air_examples.llms.shared.decode import q4k  # noqa: E402
from air_examples.llms.shared.gdn import gate as GG  # noqa: E402
from air_examples.llms.shared.moe import glu as MG  # noqa: E402
from attn import rtp  # noqa: E402
from rms_core import residual_add, rms_apply, rms_inv  # noqa: E402
from rope import rope_weights  # noqa: E402
from rope_core import rope_compute  # noqa: E402

# a check's bound on the relative L2 error
TOL = 0.06

R, RB, CB, BB = 4, 32, 256, 4736
D, I = W.D, W.I
DH, NQ, NKV = W.DH, W.NQ, W.NKV
DQ, DK = NQ * DH, NKV * DH
QKV = DQ + 2 * DK
QR = 8  # query heads a kernel pass takes
QPK = NQ // NKV  # 16 query heads per KV head
NCU, PASSES = NKV, QPK // QR  # a unit per KV head, its query heads in 2 passes
BLK = 16 * DH  # a K or V block: 16 keys of one KV head
S_BLK = ((QR * 16 + 16 + 63) // 64) * 64
NCOL = 4
COLUMNS, ASM = [0, 1, 6, 7], 2
RMS_AT, ROPE_AT, GATE_AT, GLU_AT = (2, 2), (2, 3), (2, 4), (5, 5)
CU_LOC = [(3, 2), (3, 4)]  # each unit's qk core; its kv core one row up
ROPE, GATE, RMS, GLU = range(4)  # the array's consumers
SL = R * RB  # a row group: 128 rows, one column's share of a round
RND = NCOL * SL  # a round: 512 rows
NCB_X, NCB_O, NCB_H = D // CB, DQ // CB, I // CB
# rounds of 512 rows: k and v, q, the output gate, o, the MLP's up | gate, down
RG_KV, RG_Q, RG_G, RG_O = 2 * DK // RND, DQ // RND, DQ // RND, D // RND
RG_GU, RG_DN = 2 * I // RND, D // RND
G_MIX = (RG_KV + RG_Q + RG_G) * NCB_X + RG_O * NCB_O
G_DENSE = G_MIX + RG_GU * NCB_X + RG_DN * NCB_H
# two transfers per shim channel
G_PARTS = [(0, G_MIX), (G_MIX, G_DENSE)]
WP = 512  # a norm weight's piece
NORMS = 4  # input, post-attention, pre-feedforward, post-feedforward


def build_module(L, window):
    """Decode at position L - 1 (L keys, this token's the last), attending
    the last `window` keys (0: all of them)."""
    nb = (L + 15) // 16
    slot = L - 1
    word = rtp(L, window)
    step, flush = q4k.step, q4k.flush

    arr = MvmArray(
        row_block=RB,
        block_bytes=BB,
        assemble_col=ASM,
        acc_words=2 * RB,
        columns=COLUMNS,
        block_dtype=q4k.BLOCK_DTYPE,
        block_scratch=q4k.Scratch,
        rounding_mode="downward",
    )

    # x, then the four norm weights in the order the RMS core uses them: one
    # stream of 512-element pieces (a core channel takes one buffer, many
    # times, or each of several once a layer)
    XW = air.tensor([(1 + NORMS) * D], bf16)
    WD = air.tensor([NCOL, G_DENSE, R, BB], ui8)
    RW = air.tensor([3 * DH], bf16)
    # K, then V: [position][KV head][DH]; this token's row is written in place
    KV = air.tensor([2, nb * 16, DK], bf16, inout=True)
    OUT = air.tensor([D], bf16)

    ch = air.channel
    m_in, to_rms, xn_ch, xs_ch = ch("MIn"), ch("ToRms"), ch("XN"), ch("XS")
    out_ch = ch("Out")
    to_asm = ch("ToAsm", channel_type="npu_dma_packet")
    rw_in = ch("RwIn")
    # q in the units' layout, to both kv cores
    q_bc = ch("QBc", size=[1], broadcast_shape=[NCU])
    # k and v share the RoPE core's second MM2S as two packet flows
    k_out = ch("KOut", channel_type="npu_dma_packet")
    v_out = ch("VOut", channel_type="npu_dma_packet")
    k_rd, v_rd = ch("KRd"), ch("VRd")
    k_cu, v_cu, o_cu = (
        ch("KCu", size=[NCU]),
        ch("VCu", size=[NCU]),
        ch("OCu", size=[NCU]),
    )
    o_gate = ch("OGate")
    arr.channels(n_dests=4)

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
                        yield Phase(
                            D, RG_G * NCB_X // 2, NCB_X, step, GATE, fresh=False
                        )
                        yield Phase(DQ, RG_O * NCB_O // 2, NCB_O, step, RMS)
                        yield Phase(D, RG_GU * NCB_X // 2, NCB_X, step, GLU)
                        yield Phase(I, RG_DN * NCB_H // 2, NCB_H, step, RMS)

                    def l2(shape, col, dt=bf16):
                        return air.alloc(shape, dt, scope=seg.private(), column=col)

                    # memtile 5: x and the norm weights to the RMS core, a
                    # piece at a time (L3 to L2 in one transfer; L2 to the
                    # core in the pieces the core takes)
                    m_in.put(XW)
                    w5 = l2([WP], 5)
                    for _j in air.sequential(0, (1 + NORMS) * D // WP):
                        m_in.get(w5)
                        to_rms.put(w5)
                    # memtile 5: the layer's output
                    y5 = l2([D], 5)
                    xs_ch.get(y5)
                    out_ch.put(y5)
                    out_ch.get(OUT)
                    rw_in.put(RW)
                    # this token's k and v into the cache, then the cache back
                    k_out.get(KV[0, slot, :])
                    v_out.get(KV[1, slot, :])
                    k_rd.put(KV[0, :, :])
                    v_rd.put(KV[1, :, :])
                    # memtile 3: the cache, each unit its KV head once per
                    # pass per block; o
                    om = l2([DQ], 3)
                    km, vm = l2([16, DK], 3), l2([16, DK], 3)
                    for _b in air.sequential(0, nb):
                        k_rd.get(km)
                        v_rd.get(vm)
                        for u in range(NCU):
                            # [key][head's DH / 8][8] -> [DH / 8][key][8]
                            kh = km.reshape(16, DK // 8, 8)[
                                :, u * DH // 8 : (u + 1) * DH // 8, :
                            ]
                            # -> [key half][DH / 8][key][8]
                            vh = vm.reshape(2, 8, DK // 8, 8)[
                                :, :, u * DH // 8 : (u + 1) * DH // 8, :
                            ]
                            for _p in range(PASSES):
                                k_cu.put(kh.transpose(1, 0, 2), indices=[u])
                                v_cu.put(vh.transpose(0, 2, 1, 3), indices=[u])
                    for c in range(NCU):
                        for pp in range(PASSES):
                            g = c * PASSES + pp  # the pass's 8 query heads
                            # [DH / 8][8 heads][8] -> head order
                            o_cu.get(
                                om.reshape(NCU * PASSES, QR, DH // 8, 8)[
                                    g : g + 1, :, :, :
                                ].transpose(0, 2, 1, 3),
                                indices=[c],
                            )
                    o_gate.put(om)
                    # the assemble memtile: the normed x (k, v, q, gate), the
                    # gated output (o), the pre-feedforward normed x, the GLU
                    # output
                    xa, x2 = l2([D], ASM), l2([D], ASM)
                    gyl, hs = l2([DQ], ASM), l2([I], ASM)
                    xn_ch.get(xa)
                    xn_ch.get(x2)
                    to_asm.get(gyl)
                    to_asm.get(hs)
                    arr.put_weights(
                        lambda i, h: [
                            WD[i, a:b, 2 * h : 2 * h + 2, :] for a, b in G_PARTS
                        ]
                    )
                    arr.broadcast(lambda i: [xa, gyl, x2, hs])
                    arr.gather(seg, RG_KV + RG_Q + RG_G + RG_O + RG_GU + RG_DN)
                    arr.feed(seg, G_DENSE)

                    with DL.herd(
                        "rms", RMS_AT, rounding_mode="downward", stack_size=4096
                    ) as h:

                        @h.body
                        def _(tx):
                            p = h.private()
                            # x, the normed x of the mixer and of the MLP, a
                            # mixer or MLP output collected whole. A buffer
                            # sent on a channel that also carries another is
                            # written once per layer: written again after its
                            # send, the compiler holds the send back
                            x, xab, xn, mix = (
                                air.alloc([D], bf16, scope=p, vector=16)
                                for _ in range(4)
                            )
                            u = air.alloc([arr.round], bf16, scope=p, vector=16)
                            wp = air.alloc([WP], bf16, scope=p, vector=16)
                            inv = air.alloc([1], f32, scope=p)

                            def norm(y, src, eps):
                                """y = rms(src) * the next norm weight, its
                                pieces taken as they are applied."""
                                rms_inv(inv, src, D, eps, p)
                                for j in air.sequential(0, D // WP):
                                    to_rms.get(wp)
                                    rms_apply(y, src, wp, inv, WP, off=j * WP)

                            def collect(n):
                                for j in air.sequential(0, n):
                                    arr.out_y.get(u, indices=[0, RMS])
                                    DL.copy_round(mix, u, j)

                            for j in air.sequential(0, D // WP):
                                to_rms.get(wp)
                                DL.copy_round(x, wp, j)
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

                    with DL.herd("rope", ROPE_AT, rounding_mode="to_nearest_even") as h:

                        @h.body
                        def _(tx):
                            p = h.private()
                            u = air.alloc([arr.round], bf16, scope=p, vector=16)
                            # [q | k | v]
                            qkv = air.alloc([QKV], bf16, scope=p, vector=16)
                            rw = air.alloc([3 * DH], bf16, scope=p, vector=16)
                            q = air.alloc([DQ], bf16, scope=p, vector=16)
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
                                kv_heads=NKV,
                                q_per_group=QPK,
                                q_pad=0,
                                qk_norm="head",
                                eps=W.EPS,
                            )
                            # q in the passes' layout, [pass][DH / 8][head][8],
                            # one pass a put: a core's DMA steps three ways
                            for g in range(NCU * PASSES):
                                qg = q[g * QR * DH : (g + 1) * QR * DH]
                                qg = qg.reshape(QR, DH // 8, 8)
                                q_bc.put(qg.transpose(1, 0, 2), indices=[0])
                            k_out.put(k)
                            v_out.put(v)

                    def unit(c, col, row):
                        s = [
                            air.alloc([S_BLK], bf16, scope=seg.shared())
                            for _ in range(PASSES)
                        ]
                        qsh = [
                            air.alloc([QR * DH], bf16, scope=seg.shared())
                            for _ in range(PASSES)
                        ]
                        # (empty, full) each: the writer holds empty -> full
                        # around its access, the reader full -> empty
                        s_tok = [
                            (air.counting_token(b, init=1), air.counting_token(b))
                            for b in s
                        ]
                        q_tok = [
                            (air.counting_token(b, init=1), air.counting_token(b))
                            for b in qsh
                        ]

                        with AT.herd(f"qk{c}", (col, row)) as hq:

                            @hq.body
                            def _(tx):
                                p = hq.private()
                                q = [
                                    air.alloc([QR * DH], bf16, scope=p)
                                    for _ in range(PASSES)
                                ]
                                kb = air.alloc([BLK], bf16, scope=p)
                                mm = [AT.running_max(p) for _ in range(PASSES)]
                                sc = AT.scratch(p, DH, QR, QR, "qk", window=True)
                                for pp in range(PASSES):
                                    q_tok[pp][1].acquire()
                                    q[pp][:] = qsh[pp][:]
                                    q_tok[pp][0].release()
                                for b in air.sequential(0, nb):
                                    for pp in range(PASSES):
                                        k_cu.get(kb, indices=[c])
                                        s_tok[pp][0].acquire()
                                        AT.qk_blk(q[pp], kb, mm[pp], s[pp], b, word, sc)
                                        s_tok[pp][1].release()

                        with AT.herd(f"kv{c}", (col, row + 1)) as hk:

                            @hk.body
                            def _(tx):
                                p = hk.private()
                                vb = air.alloc([BLK], bf16, scope=p)
                                sc = AT.scratch(p, DH, QR, QR, "kv", window=True)
                                yy, ll = zip(
                                    *(AT.kv_state(p, sc) for _ in range(PASSES))
                                )
                                o = AT.o_buffer(p, sc)
                                qf = air.alloc([DQ], bf16, scope=p)
                                for g in range(NCU * PASSES):
                                    qg = qf[g * QR * DH : (g + 1) * QR * DH]
                                    q_bc.get(qg, indices=[c])
                                for pp in range(PASSES):
                                    g = c * PASSES + pp
                                    q_tok[pp][0].acquire()
                                    qsh[pp][:] = qf[g * QR * DH : (g + 1) * QR * DH]
                                    q_tok[pp][1].release()
                                for b in air.sequential(0, nb):
                                    for pp in range(PASSES):
                                        v_cu.get(vb, indices=[c])
                                        s_tok[pp][1].acquire()
                                        AT.kv_blk(
                                            s[pp], vb, yy[pp], ll[pp], b, word, sc
                                        )
                                        s_tok[pp][0].release()
                                for pp in range(PASSES):
                                    AT.kv_fin(yy[pp], ll[pp], o, sc)
                                    o_cu.put(o, indices=[c])

                    for c, (col, row) in enumerate(CU_LOC):
                        unit(c, col, row)

                    with air.herd([range(1)], name="gate", shape=(1,), at=GATE_AT) as h:

                        @h.body
                        def _(tx):
                            p = h.private()
                            u = air.alloc([arr.round], bf16, scope=p, vector=16)
                            z = air.alloc([DQ], bf16, scope=p)
                            on = air.alloc([DQ], bf16, scope=p)
                            for j in air.sequential(0, RG_G):
                                arr.out_y.get(u, indices=[0, GATE])
                                GG.z_round(z, u, j)
                            o_gate.get(on)
                            GG.gate_sigmoid(on, z, on)
                            to_asm.put(on)

                    with DL.herd("glu", GLU_AT, rounding_mode="downward") as h:

                        @h.body
                        def _(tx):
                            p = h.private()
                            u = air.alloc([arr.round], bf16, scope=p, vector=16)
                            hsl = air.alloc([I], bf16, scope=p, vector=16)
                            for j in air.sequential(0, RG_GU):
                                arr.out_y.get(u, indices=[0, GLU])
                                MG.glu_shared_round(hsl, u, j)
                            to_asm.put(hsl)

                    arr.herd(I, flush, phases)

    return launch.build(target="npu2")


def by_column(blocks, ncb):
    """Row blocks [n, ncb, BB] -> [NCOL, n / 4 / NCOL, ncb, 4, BB]: column i
    takes row groups i, i + 4, ... (Qwen3.8's gdn_layer.by_column)."""
    t = blocks.reshape(-1, R, ncb, BB).transpose(0, 2, 1, 3)
    return np.ascontiguousarray(t.reshape(-1, NCOL, ncb, R, BB).swapaxes(0, 1))


def mlp_weights(w, layer):
    """up | gate interleaved per 128-row slice, and down, by column (Qwen3.8's
    mlp_block.weights at this model's sizes)."""
    m = lambda n: np.asarray(w.raw(w.name(layer, f"mlp.{n}.weight")))  # noqa: E731
    n = I // SL
    u = m("up_proj").reshape(n, R, NCB_X, BB).transpose(0, 2, 1, 3)
    g = m("gate_proj").reshape(n, R, NCB_X, BB).transpose(0, 2, 1, 3)
    gu = np.stack([u, g], 1).reshape(2 * n, NCB_X, R, BB)
    dn = m("down_proj").reshape(D // SL, R, NCB_H, BB).transpose(0, 2, 1, 3)

    def per_column(t):
        return np.ascontiguousarray(t.reshape(-1, NCOL, *t.shape[1:]).swapaxes(0, 1))

    return per_column(gu), per_column(dn)


def weights(w, layer):
    """(WD, NW) of a layer: the dense weights by column, and the four norm
    weights (as stored: 1 + w) in the RMS core's order; and its q / k norms."""
    raw = lambda n: np.asarray(w.raw(w.name(layer, n)))  # noqa: E731
    sa = "self_attn."
    kvb = np.concatenate([raw(sa + "k_proj.weight"), raw(sa + "v_proj.weight")])
    gu, dn = mlp_weights(w, layer)
    parts = [
        by_column(kvb, NCB_X),
        by_column(raw(sa + "q_proj.weight"), NCB_X),
        by_column(raw(sa + "gate_proj.weight"), NCB_X),
        by_column(raw(sa + "o_proj.weight"), NCB_O),
        gu,
        dn,
    ]
    wd = np.concatenate([t.reshape(NCOL, -1, R, BB) for t in parts], axis=1)
    assert wd.shape[1] == G_DENSE
    nw = np.concatenate([np.asarray(v) for v in w.norms(layer)]).astype(bfloat16)
    qn = w.vec(layer, "self_attn.q_norm.weight")
    kn = w.vec(layer, "self_attn.k_norm.weight")
    return wd, nw, qn, kn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-p", "--print-module-only", action="store_true")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument(
        "--tokens", default="760,6511,314,9338", help="history, then the token"
    )
    ap.add_argument(
        "--window", type=int, default=None, help="sliding window (default: the model's)"
    )
    ap.add_argument("--bench", type=int, default=0, help="time n dispatches")
    a = ap.parse_args()
    ids = [int(v) for v in a.tokens.split(",")]
    L = len(ids)
    full = W.is_full(a.layer)
    window = 0 if full else (W.WINDOW if a.window is None else a.window)
    module = build_module(L, window)
    if a.print_module_only:
        print(module)
        return 0

    from reference import Reference, rmsnorm, t

    w = W.MuseQ4nx()
    ref = Reference(w, layers=[a.layer], window=window or W.WINDOW)
    xs = rmsnorm(t(np.asarray(w.embed(ids), np.float32)))
    p = ref.weights(a.layer)
    n_in = p["norms"][0]
    if L > 1:  # the history: K and V of the earlier positions
        ref.attention(a.layer, rmsnorm(xs[:-1], n_in), p)
        ref.pos = L - 1
    kv = np.zeros((2, (L + 15) // 16 * 16, DK), bfloat16)
    if L > 1:
        k0, v0 = ref.kv[a.layer]
        kv[0, : L - 1] = k0.reshape(L - 1, DK).numpy().astype(bfloat16)
        kv[1, : L - 1] = v0.reshape(L - 1, DK).numpy().astype(bfloat16)
    x = xs[-1:]
    want = ref.layer(a.layer, x)[0].numpy()
    k1, v1 = ref.kv[a.layer]

    wd, nw, qn, kn = weights(w, a.layer)
    rw = rope_weights(L - 1, qn, kn, full)
    be = XRTBackend(instance_name="attn", output_format="elf")
    art = be.compile(module)
    xw = np.concatenate([x[0].numpy().astype(bfloat16), nw])
    args = [xw, wd, rw, kv, np.zeros(D, bfloat16)]
    with filelock.FileLock(os.path.join(tempfile.gettempdir(), "npu.lock")):
        run = be.load(art)
        res = run(*args)
        be.unload()
    out, kv2 = res[4], res[3].reshape(kv.shape)
    ok = True
    for name, got, ref_v in (
        ("new k", kv2[0, L - 1].astype(np.float32), k1[-1].reshape(-1).numpy()),
        ("new v", kv2[1, L - 1].astype(np.float32), v1[-1].reshape(-1).numpy()),
        ("layer out", out.astype(np.float32), want),
    ):
        c, l2, e = common.compare(got, ref_v)
        print(f"{name}: corr {c:.6f} rel L2 {l2:.2e} max rel err {e:.2e}")
        ok &= c > 0.999 and l2 < TOL
    print("PASS!" if ok else "failed.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

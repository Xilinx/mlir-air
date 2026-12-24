# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Causal GQA flash attention on packed bfp16 operands (head dim 64), writing the O projection's packed A.

Inputs (qkv_bfp16): qp = Q x log2e / sqrt(64) as the generated GEMM's packed A, [head][q block][PS]; kvp = K and V^T
as its packed B, [kv head][block][K | V^T][PS] (64-row blocks of 4608 B). Output: pa, the O
GEMM's packed A, [q block][head][4608 B].

Two segment instances u, each a 4 x 4 herd: column x takes q block lx * 4 + x of q pass lx, row (cascade stage) s
takes key blocks 4 c + 3 - s; a core computes both q heads 4 g + 2 u + j (j = 0, 1) of kv head g per K|V block, so
each block is relayed once per q pass. Stages merge their partial (O, max, sum) north to south over the cascade;
stage 0 finishes the softmax division, packs O and sends it out. Scores are in log2 units (Q carries log2e).

The kernels (fa_kernels.cc around generated assembly: the 64 x 64 x 64 bfp16 GEMMs, the softmax sweeps, the O
rescale, merge and zero fill) are in fa_bfp16.o.
"""

import sys
import types
from pathlib import Path

import numpy as np

sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(Path(__file__).resolve().parents[3])
]

from air import api as air  # noqa: E402
from air.api import ops  # noqa: E402
from air.api.types import bf16, bfp16ebs8, f32, i8  # noqa: E402
from ml_dtypes import bfloat16  # noqa: E402

M = 8  # tile edge of the GEMM layouts
LOWEST = float(
    np.frombuffer(np.uint16(0xFF7F).tobytes(), bfloat16)[0]
)  # the most negative bf16, not -inf


@air.function(minsize=True)
def mask_diagonal(s, above):
    """The diagonal score block s ([qb][cb] 8 x 8 tiles as rows of 64) masked: the tiles above the diagonal and the
    values above each diagonal tile's own diagonal (where `above` is 1) become LOWEST, so exp2 makes them 0.
    """
    for qb in air.sequential(8):
        for cb in air.sequential(8):
            t = s[qb * 8 + cb : qb * 8 + cb + 1, :]
            with ops.branch(cb == qb) as diag:
                s[qb * 8 + cb : qb * 8 + cb + 1, :] = ops.select(
                    above[:] > 0.5, LOWEST, t
                )
            with diag.otherwise():
                with ops.branch(cb > qb):
                    s[qb * 8 + cb : qb * 8 + cb + 1, :] = t * 0.0 + LOWEST


def _exp_d(a, b, out):
    # out = exp2(a - b), the difference in bf16 and floored at LOWEST
    out[:] = ops.cast(ops.exp2(ops.cast(ops.maximum(a[:] - b[:], LOWEST), f32)), bf16)


def _merge_factors(up_c, sp_c, up, sp, up_s, rc, rl, st):
    """Max and sum of two partial softmaxes (the north neighbour's up_c, sp_c and this core's up, sp): up = max,
    rc / rl = the neighbour's / this core's rescale factor, sp_c = sp_c * rc + sp * rl (each product added in f32).
    """
    up_s[:] = up[:]
    up[:] = ops.maximum(up_c[:], up[:])
    _exp_d(up_c, up, rc)
    _exp_d(up_s, up, rl)
    st[:] = ops.cast(ops.cast(sp_c[:], f32) * ops.cast(rc[:], f32), bf16)
    st[:] = ops.cast(
        ops.cast(sp[:], f32) * ops.cast(rl[:], f32) + ops.cast(st[:], f32), bf16
    )
    sp_c[:] = st[:]


merge_factors = air.function(minsize=True)(_merge_factors)


@air.function(minsize=True)
def merge_factors_final(up_c, sp_c, up, sp, up_s, rc, rl, st, inv):
    """merge_factors, then both factors divided by the sum: the merged O is final."""
    _merge_factors(up_c, sp_c, up, sp, up_s, rc, rl, st)
    inv[:] = ops.cast(1.0 / sp_c[:], bf16)
    rc[:] = rc[:] * inv[:]
    rl[:] = rl[:] * inv[:]


@air.function(minsize=True)
def pack_o(o, out, stage):
    """O ([qb][cb] 8 x 8 tiles) as the O GEMM's packed A in out: block (mi, k1, m1) is tile (mi * 2 + m1, k1)."""
    tiles = o.reshape(4, 2, 8, 8, 8)
    blocks = out.view_as(bfp16ebs8, [4, 8, 2])
    for mi in air.sequential(4):
        for k1 in air.sequential(8):
            ops.encode_bfp16(
                tiles[mi : mi + 1, :, k1 : k1 + 1, :, :].transpose(0, 2, 1, 3, 4),
                blocks[mi : mi + 1, k1 : k1 + 1, :],
                staging=stage,
            )


def bodies(launch, t, k, seq=2048, n_heads=32, n_kv=8, hd=64):
    """Register the launch body on `launch`: tensors t (qp, kvp, pa), kernels k (bfp16_parts.externs)."""
    lq = lk = seq
    lkp, lqp, NQ, NS, H = 64, 256, 4, 4, 2
    tq = lqp // NQ
    # K|V chunks are relayed in pairs (seq a multiple of 512) and kv heads ping-pong in pairs between two memtile
    # buffers (n_kv even)
    assert tq == lkp == hd == 64 and seq % (2 * lqp) == 0 and n_kv % 2 == 0
    gqa = n_heads // n_kv
    NJ = gqa // H  # q heads per segment instance, computed together
    assert NJ == 2
    NG, NLX = n_kv, lq // lqp
    CPS = lk // lkp // NS  # K|V blocks per stage
    NB = 2 * CPS  # K and V^T operands per stage
    BW = 64 * 72  # bytes of one packed 64 x 64 operand

    def nch(
        lx,
    ):  # chunks relayed in q pass lx, whole pairs (the K / V L1 buffers alternate in pairs)
        return (lx // 2 + 1) * 2

    f = k.fa

    kv2l1 = [
        air.channel(f"KV2L1_{s}", size=[H, 1, 1], broadcast_shape=[H, 1, NQ])
        for s in range(NS)
    ]
    kvin = [air.channel(f"KVIn_{s}", size=[H]) for s in range(NS)]
    q2l1 = air.channel("Q2L1", size=[H, 1, NQ], broadcast_shape=[H, NS, NQ])
    qin = [air.channel(f"QIn_{c}", size=[H]) for c in range(NQ)]
    cascade_up = air.channel(
        "cascade_up", size=[NQ, NS - 1], channel_type="npu_cascade"
    )
    cascade_sp = air.channel(
        "cascade_sp", size=[NQ, NS - 1], channel_type="npu_cascade"
    )
    gp2l2 = air.channel("Gp2L2", size=[NQ, 1])
    gpout = [air.channel(f"GpOut_{x}", size=[H]) for x in range(NQ)]

    qp, kvp, pa = t.qp, t.kvp, t.pa

    @launch.body
    def _():
        for u in range(H):
            for x in range(NQ):
                # heads g*gqa + u*NJ + j, q block lx*NQ + x, walked (g, lx, j)
                qin[x].put(
                    qp.reshape(NG, H, NJ, NLX, NQ, BW)[
                        :, u : u + 1, :, :, x : x + 1, :
                    ].transpose(0, 1, 3, 2, 4, 5),
                    indices=[u],
                )
            for s in range(NS):
                ss = (
                    NS - 1 - s
                )  # stage s takes blocks 4c + 3 - s (the diagonal on stage 0)
                kvin[s].put(
                    kvp.reshape(NG, CPS, NS, 2, BW)[:, :, ss : ss + 1, :, :],
                    indices=[u],
                )

        with air.segment([range(H), range(1)], name="attn_seg") as seg:

            @seg.body
            def _(seg_x, seg_y):
                kv_l2 = [
                    [air.alloc([NB * BW], i8, scope=seg.private()) for _ in range(2)]
                    for _ in range(NS)
                ]
                q_l2 = [air.alloc([BW], i8, scope=seg.private()) for _ in range(NQ)]
                gp_l2 = [
                    air.alloc([NJ, 4608], i8, scope=seg.private()) for _ in range(NQ)
                ]

                qs = [air.alloc([BW], i8, scope=seg.per_core()) for _ in range(NJ)]
                kv = [air.alloc([BW], i8, scope=seg.per_core()) for _ in range(2)]
                vb = [air.alloc([BW], i8, scope=seg.per_core()) for _ in range(2)]

                # K|V: a kv head's blocks of stage s are loaded once and relayed per q pass; kv heads 2 g2 and
                # 2 g2 + 1 ping-pong between the two memtile buffers
                for s in range(NS):
                    for _g2 in air.sequential(0, NG // 2):
                        for kb in kv_l2[s]:
                            kvin[s].get(kb, indices=[seg_x])
                            for lx in range(NLX):
                                kv2l1[s].put(
                                    kb[0 : 2 * nch(lx) * BW], indices=[seg_x, 0, 0]
                                )

                for x in range(NQ):
                    for _ in air.sequential(0, NG * NLX * NJ):
                        qin[x].get(q_l2[x], indices=[seg_x])
                        q2l1.put(q_l2[x], indices=[seg_x, 0, x])

                with air.herd(
                    [range(NQ), range(NS)], name="herd_0", shape=(NQ, NS)
                ) as h:

                    @h.body
                    def _(tx, ty):
                        p = h.private()
                        g_t = air.alloc(
                            [tq, lkp], bf16, scope=p
                        )  # S, P's scratch, the merged O
                        gp = [
                            air.alloc([tq, hd], bf16, scope=p) for _ in range(NJ)
                        ]  # O per head
                        up = [
                            air.alloc([tq, 1], bf16, scope=p) for _ in range(NJ)
                        ]  # running max
                        sp = [
                            air.alloc([tq, 1], bf16, scope=p) for _ in range(NJ)
                        ]  # running sum
                        ka = air.alloc(
                            [BW], i8, scope=p
                        )  # K as B, then P as A, then the packed O
                        rep = air.alloc(
                            [64 * 8 + 32], bf16, scope=p
                        )  # per-row values over 8 lanes
                        mt = air.alloc(
                            [512], bf16, scope=p
                        )  # tile maxima; the rescale's scratch
                        rsb = air.alloc([64], f32, scope=p)  # row sums of P
                        # [0, 128): the row-sum vmac's ones rows (tile m1 has row m1 = 1); [128, 192): r copy
                        cst = air.alloc([192], bf16, scope=p)
                        mga = air.alloc([512], bf16, scope=p)  # the merge's scratch
                        above = air.alloc(
                            [1, 64], bf16, scope=p
                        )  # 1 above an 8 x 8 tile's diagonal
                        stage = air.alloc([2 * 64], bf16, scope=p)
                        # the merge's per-row values (max and sum from the cascade, factors, sum)
                        up_c, sp_c, up_s, rc, rl, st, inv = (
                            air.alloc([tq, 1], bf16, scope=p) for _ in range(7)
                        )
                        f.init(cst, above)

                        def get_kv(buf):
                            for s in range(NS):
                                with ops.branch(ty == s):
                                    kv2l1[s].get(buf, indices=[seg_x, ty, tx])

                        for _g in air.sequential(0, NG):
                            for lx in air.sequential(0, NLX):
                                for j in range(NJ):
                                    f.zero_gp(gp[j])
                                    ops.fill(sp[j], 0.0)
                                    ops.fill(up[j], LOWEST)
                                for j in range(NJ):
                                    q2l1.get(qs[j], indices=[seg_x, ty, tx])

                                def chunk_body(chunk, kbuf, vbuf):
                                    q_block = lx * NQ + tx
                                    kv_block = chunk * NS + (NS - 1) - ty
                                    get_kv(kbuf)  # K
                                    r_tmp = [
                                        air.alloc([tq, 1], bf16, scope=h.private())
                                        for _ in range(NJ)
                                    ]

                                    def qk_sm(j):
                                        # S = Q K^T; the online softmax: up = max(up, row max), r = exp2(old up -
                                        # up), P = exp2(S - up) as the PV GEMM's A in ka, sp = sp * r + row sum
                                        # of P (r and its copy in cst)
                                        f.qk(qs[j], kbuf, g_t)
                                        with ops.branch(q_block == kv_block):
                                            mask_diagonal(g_t, above)
                                        f.smax(g_t, mt, up[j], r_tmp[j], rep, cst)
                                        f.smp(g_t, ka, rep, rsb, cst, sp[j])

                                    def pv(j):
                                        # O = O * r + P V (r = 1 exactly for the rows whose max did not move)
                                        f.resc(gp[j], gp[j], r_tmp[j], mt)
                                        f.pv(ka, vbuf, gp[j])

                                    with ops.branch(q_block >= kv_block):
                                        qk_sm(0)
                                    get_kv(vbuf)  # V^T
                                    with ops.branch(q_block >= kv_block):
                                        pv(0)  # P of head 0 is in ka
                                        qk_sm(1)
                                        pv(1)

                                for c2 in air.sequential(0, CPS // 2):
                                    with ops.branch(c2 * 2 <= lx):
                                        chunk_body(c2 * 2, kv[0], vb[0])
                                        chunk_body(c2 * 2 + 1, kv[1], vb[1])

                                def merge(j, final):
                                    """The north neighbour's (O, max, sum) over the cascade, merged into head j's."""
                                    f.casc_get(g_t)
                                    cascade_up.get(up_c, indices=[tx, ty])
                                    cascade_sp.get(sp_c, indices=[tx, ty])
                                    if final:
                                        merge_factors_final(
                                            up_c,
                                            sp_c,
                                            up[j],
                                            sp[j],
                                            up_s,
                                            rc,
                                            rl,
                                            st,
                                            inv,
                                        )
                                    else:
                                        merge_factors(
                                            up_c, sp_c, up[j], sp[j], up_s, rc, rl, st
                                        )
                                    f.merge(
                                        g_t, g_t, rc, mga, gp[j], rl
                                    )  # O_c * rc + O * rl
                                    return g_t, sp_c

                                for j in range(NJ):
                                    with ops.branch(ty == NS - 1) as north:
                                        f.casc_put(gp[j])
                                        cascade_up.put(up[j], indices=[tx, ty - 1])
                                        cascade_sp.put(sp[j], indices=[tx, ty - 1])
                                    with north.otherwise():
                                        with ops.branch(ty == 0) as south:
                                            gp_c, _ = merge(j, True)
                                            pack_o(gp_c, ka, stage)
                                            gp2l2.put(ka, indices=[tx, 0])
                                        with south.otherwise():
                                            gp_c, sp_c = merge(j, False)
                                            f.casc_put(gp_c)
                                            cascade_up.put(up[j], indices=[tx, ty - 1])
                                            cascade_sp.put(sp_c, indices=[tx, ty - 1])

                for x in range(NQ):
                    for _ in air.sequential(0, NG * NLX):
                        for j in range(NJ):
                            gp2l2.get(gp_l2[x][j : j + 1, :], indices=[x, 0])
                        gpout[x].put(gp_l2[x], indices=[seg_x])

        for u in range(H):
            for x in range(NQ):
                # [q block lx*NQ + x][head g*gqa + u*NJ + j][4608 B]: (g, lx, 2 x 4608 contiguous)
                gpout[x].get(
                    pa.reshape(NLX, NQ, NG, H, NJ * 4608)[
                        :, x : x + 1, :, u : u + 1, :
                    ].transpose(2, 0, 1, 3, 4),
                    indices=[u],
                )


def tensors(seq=2048, n_heads=32, n_kv=8, hd=64):
    """The kernel's tensors, in argument order: qp, kvp (inputs), pa (output)."""
    from types import SimpleNamespace

    BW, NBLK = 64 * 72, seq // 64
    return SimpleNamespace(
        qp=air.tensor([n_heads * NBLK * BW], i8, name="qp"),
        kvp=air.tensor([n_kv * NBLK * 2 * BW], i8, name="kvp"),
        pa=air.tensor([seq * n_heads * hd * 9 // 8], i8, name="pa"),
    )


def build_flash_attn_bfp16(seq=2048, n_heads=32, n_kv=8, hd=64):
    """The kernel (an air.api launch) as an MLIR module; objects from bfp16_parts.kernel_objects."""
    from air_examples.llms.shared.builders.bfp16_parts import externs

    k = externs()
    t = tensors(seq, n_heads, n_kv, hd)
    with air.launch(name="flash_attn") as launch:
        bodies(launch, t, k, seq, n_heads, n_kv, hd)
    return launch.build(target="npu2")

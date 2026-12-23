# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Causal GQA flash attention on packed bfp16 operands (head dim 64), writing the O projection's packed A.

Inputs (qkv_bfp16): qp = Q x log2e / sqrt(64) as the generated GEMM's packed A, [head][q block][PS]; kvp = K and V^T
as its packed B, [kv head][block][K | V^T][PS] (64-row blocks, PS = 4608 B as 16-bit slots). Output: pa, the O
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

sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(Path(__file__).resolve().parents[3])
]

from air import api as air  # noqa: E402
from air.api import ops  # noqa: E402
from air.api.types import bf16, i32, i8  # noqa: E402

KERNEL = "fa_bfp16.o"
M = 8  # tile edge of the GEMM layouts


def build_flash_attn_bfp16(seq=2048, n_heads=32, n_kv=8, hd=64):
    """The kernel (an air.api launch) as an MLIR module."""
    lq = lk = seq
    lkp, lqp, NQ, NS, H = 64, 256, 4, 4, 2
    tq = lqp // NQ
    assert tq == lkp == hd == 64 and seq % lqp == 0
    gqa = n_heads // n_kv
    NJ = gqa // H  # q heads per segment instance, computed together
    assert NJ == 2
    NG, NLX = n_kv, lq // lqp
    CPS = lk // lkp // NS  # K|V blocks per stage
    NB = 2 * CPS  # K and V^T operands per stage
    NBLK = lq // tq
    BW = 64 * 72 // 2  # one packed 64 x 64 operand, 16-bit slots
    PB = NB * NS * BW  # packed K|V per kv head

    def nch(
        lx,
    ):  # chunks relayed in q pass lx, whole pairs (the K / V L1 buffers alternate in pairs)
        return (lx // 2 + 1) * 2

    ext = lambda n, **kw: air.extern(n, link_with=KERNEL, **kw)  # noqa: E731
    zero_gp = ext("fa2_zero8k_asm")
    zero_sp = ext("zero_fill_sp_bf16")
    neg_inf_up = ext("neg_inf_fill_up_bf16")
    maximum_up_u = ext("maximum_up_u_bf16")
    accum_sp_r_s = ext("accum_sp_r_s")
    vector_copy = ext("vector_copy_32elems", scalars=[i32])
    qk = ext("fa2_qkbq")
    sm = ext("fa2_sm", scalars=[i32, i32])
    sm_nd = ext("fa2_sm_nd")
    pvb = ext("fa2_pvb")
    merge_gp = ext("fa2_merge")
    merge_gp_div = ext("fa2_merge_div")
    exp_d = ext("fa2_exp_d")
    casc_put = ext("fa2_casc_put")
    casc_get = ext("fa2_casc_get")
    pk = ext("fa2_pk")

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

    qp = air.tensor([n_heads * NBLK * BW], bf16, name="qp")
    kvp = air.tensor([NG * PB], bf16, name="kvp")
    pa = air.tensor([lq * n_heads * hd * 9 // 8], i8, name="pa")

    with air.launch([range(1)], name="flash_attn") as launch:

        @launch.body
        def _(g0):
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
                        [
                            air.alloc([NB * BW], bf16, scope=seg.private())
                            for _ in range(2)
                        ]
                        for _ in range(NS)
                    ]
                    q_l2 = [
                        air.alloc([BW], bf16, scope=seg.private()) for _ in range(NQ)
                    ]
                    gp_l2 = [
                        air.alloc([NJ, 4608], i8, scope=seg.private())
                        for _ in range(NQ)
                    ]

                    qs = [
                        air.alloc([BW], bf16, scope=seg.per_core()) for _ in range(NJ)
                    ]
                    kv = [air.alloc([BW], bf16, scope=seg.per_core()) for _ in range(2)]
                    vb = [air.alloc([BW], bf16, scope=seg.per_core()) for _ in range(2)]
                    g_t = air.alloc([tq, lkp], bf16, scope=seg.per_core())
                    gp = [
                        air.alloc([tq, hd], bf16, scope=seg.per_core())
                        for _ in range(NJ)
                    ]
                    up = [
                        air.alloc([tq, 1], bf16, scope=seg.per_core())
                        for _ in range(NJ)
                    ]
                    sp = [
                        air.alloc([tq, 1], bf16, scope=seg.per_core())
                        for _ in range(NJ)
                    ]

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
                            def get_kv(buf):
                                for s in range(NS):
                                    with ops.branch(ty == s):
                                        kv2l1[s].get(buf, indices=[seg_x, ty, tx])

                            for _g in air.sequential(0, NG):
                                for lx in air.sequential(0, NLX):
                                    for j in range(NJ):
                                        zero_gp(gp[j])
                                        zero_sp(sp[j])
                                        neg_inf_up(up[j])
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
                                            qk(qs[j], kbuf, g_t)
                                            with ops.branch(q_block == kv_block) as dg:
                                                sm(
                                                    g_t,
                                                    up[j],
                                                    sp[j],
                                                    r_tmp[j],
                                                    q_block,
                                                    kv_block,
                                                )
                                            with dg.otherwise():
                                                sm_nd(g_t, up[j], sp[j], r_tmp[j])

                                        with ops.branch(q_block >= kv_block):
                                            qk_sm(0)
                                        get_kv(vbuf)  # V^T
                                        with ops.branch(q_block >= kv_block):
                                            pvb(
                                                vbuf, r_tmp[0], gp[0]
                                            )  # P of head 0 is in the GEMM's A slot
                                            qk_sm(1)
                                            pvb(vbuf, r_tmp[1], gp[1])

                                    for c2 in air.sequential(0, CPS // 2):
                                        with ops.branch(c2 * 2 <= lx):
                                            chunk_body(c2 * 2, kv[0], vb[0])
                                            chunk_body(c2 * 2 + 1, kv[1], vb[1])

                                    def merge(j, final):
                                        # the north neighbour's (O, max, sum) over the cascade, merged into ours
                                        gp_c = g_t
                                        casc_get(gp_c)
                                        up_c = air.alloc(
                                            [tq, 1], bf16, scope=h.private()
                                        )
                                        sp_c = air.alloc(
                                            [tq, 1], bf16, scope=h.private()
                                        )
                                        cascade_up.get(up_c, indices=[tx, ty])
                                        cascade_sp.get(sp_c, indices=[tx, ty])
                                        up_s = air.alloc(
                                            [tq, 1], bf16, scope=h.private()
                                        )
                                        vector_copy(0, up[j], up_s)
                                        maximum_up_u(up_c, up[j])
                                        rc = air.alloc([tq, 1], bf16, scope=h.private())
                                        exp_d(up_c, up[j], rc)
                                        rl = air.alloc([tq, 1], bf16, scope=h.private())
                                        exp_d(up_s, up[j], rl)
                                        if not final:
                                            merge_gp(rc, gp_c, rl, gp[j])
                                        st = air.alloc([tq, 1], bf16, scope=h.private())
                                        zero_sp(st)
                                        accum_sp_r_s(sp_c, rc, st)
                                        accum_sp_r_s(sp[j], rl, st)
                                        vector_copy(0, st, sp_c)
                                        if final:
                                            merge_gp_div(rc, gp_c, rl, gp[j], sp_c)
                                        return gp_c, sp_c

                                    for j in range(NJ):
                                        with ops.branch(ty == NS - 1) as north:
                                            casc_put(gp[j])
                                            cascade_up.put(up[j], indices=[tx, ty - 1])
                                            cascade_sp.put(sp[j], indices=[tx, ty - 1])
                                        with north.otherwise():
                                            with ops.branch(ty == 0) as south:
                                                gp_c, _ = merge(j, True)
                                                pk(
                                                    gp_c, gp[j]
                                                )  # gp[j] is dead until the next round's fill
                                                gp2l2.put(
                                                    gp[j][0 : 4608 // (2 * hd), :],
                                                    indices=[tx, 0],
                                                )
                                            with south.otherwise():
                                                gp_c, sp_c = merge(j, False)
                                                casc_put(gp_c)
                                                cascade_up.put(
                                                    up[j], indices=[tx, ty - 1]
                                                )
                                                cascade_sp.put(
                                                    sp_c, indices=[tx, ty - 1]
                                                )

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

    return launch.build(target="npu2")

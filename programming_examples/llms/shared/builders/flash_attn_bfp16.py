# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Causal (or full, with a key count) GQA flash attention on packed bfp16 operands (head dim 64 or 128), writing the O projection's packed A.

Inputs (qkv_bfp16): qp = Q x log2e / sqrt(hd) as the generated GEMM's packed A, [head][q block][hd / 64 x 4608 B];
kvp = K and V^T as its packed B, [kv head][block][K | V^T][hd / 64 x 4608 B]. Output: pa, the O GEMM's packed A,
[q block][head][hd / 64 x 4608 B]. The layout below is head dim 64's; bodies() describes head dim 128's.

Two segment instances u, each a 4 x 4 herd: column x takes q block lx * 4 + x of q pass lx, row (cascade stage) s
takes key blocks 4 c + 3 - s; a core computes both q heads 4 g + 2 u + j (j = 0, 1) of kv head g per K|V block, so
each block is relayed once per q pass. Stages merge their partial (O, max, sum) north to south over the cascade;
stage 0 finishes the softmax division, packs O and sends it out. Scores are in log2 units (Q carries log2e).

The cores' kernels are generated assembly in fa_bfp16.o (kernels_bfp16/fa_gen): the 64 x 64 x 64 bfp16 GEMMs, the
softmax sweeps, the O rescale, merge, pack and zero fill, the causal mask and the cascade copies; the per-row
arithmetic between them is air.api code.

Each kv-head step's K|V blocks of a stage are loaded into a memtile once and relayed to every q pass, while they
fit a memtile buffer (head dim 128: up to 6144 keys); past that each q pass streams them from DDR again, in windows
through two memtile buffers (bodies: STREAM). Tensors laid out for many rows (rows) take a transfer per head where a
head's stride would be past a shim buffer descriptor's (bodies: SPLIT).
"""

import sys
import types
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np

sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(Path(__file__).resolve().parents[3])
]

from air import api as air  # noqa: E402
from air.api import ops  # noqa: E402
from air.api.types import bf16, f32, i8  # noqa: E402
from ml_dtypes import bfloat16  # noqa: E402

M = 8  # tile edge of the GEMM layouts


@contextmanager
def _when(*conds):
    """Code that runs only where every condition holds (nested ops.branch: air.api's conjunction)."""
    with ExitStack() as st:
        for c in conds:
            st.enter_context(ops.branch(c))
        yield


LOWEST = float(
    np.frombuffer(np.uint16(0xFF7F).tobytes(), bfloat16)[0]
)  # the most negative bf16, not -inf
# With a sliding window, the running max starts here: above LOWEST (the masked scores), so a row whose keys in its
# first block are all masked (the window's edge block, its last row) gets P = exp2(LOWEST - NO_MAX) = 0 there, not
# exp2(0) = 1; still far below any score, so every other row and stage comes out as from LOWEST
NO_MAX = -(2.0**120)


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
    inv[:] = ops.cast(1.0 / ops.cast(sp_c[:], f32), bf16)
    rc[:] = rc[:] * inv[:]
    rl[:] = rl[:] * inv[:]


def q_order(n_heads, n_kv, hd):
    """The q heads in the order qp and pa hold them: at head dim 128 each segment instance u's heads together (head
    (u*G + g)*gqa + j of qp is q head (g*H + u)*gqa + j, of kv head g*H + u), so that its reads of qp stride by gqa
    heads, not H*gqa (at 2048 rows and GQA 8 that stride is past a shim buffer descriptor's); None (the heads in
    order) at head dim 64."""
    if hd == 64:
        return None
    H, gqa = 2, n_heads // n_kv
    G = n_kv // H
    return [
        (g * H + u) * gqa + j for u in range(H) for g in range(G) for j in range(gqa)
    ]


def bodies(
    launch,
    t,
    k,
    seq=2048,
    n_heads=32,
    n_kv=8,
    hd=64,
    causal=True,
    keys=None,
    window=None,
    q0=0,
    q1=None,
    rows=None,
):
    """Register the launch body on `launch`: tensors t (qp, kvp, pa), kernels k (bfp16_parts.externs).

    causal False: every query attends to every key, or with keys < seq to the first `keys`: key blocks past the last
    key are skipped and the rest of the last key's block is masked.

    window (causal only): a sliding window of that many keys (a multiple of 64): query q sees key k only if
    q - k < window. Key blocks wholly before a q pass's window are not relayed, a core skips the blocks before its q
    block's window, and the block exactly a window behind the q block keeps only its keys after the diagonal
    (fa2_maskw_asm).

    q0, q1 (causal only): only the queries of rows [q0, q1) (multiples of 256; q1 None: seq), the other q passes
    skipped and their rows of pa not written, so that a prompt's attention can run as dispatches over row ranges on
    the same tensors (causal: rows below q1 read no key at or past q1).

    rows (causal only): the rows the tensors are laid out for (tensors(rows, ...); None: seq), of which the kernel
    takes the first seq: a prompt's first rows can then run on a kernel of their own length on the whole prompt's
    tensors.
    """
    lq = lk = seq
    keys = seq if keys is None else keys
    assert causal and keys == seq or not causal and 0 < keys <= seq
    assert causal or (
        window is None and q0 == 0 and q1 in (None, seq) and rows in (None, seq)
    )
    lkp, lqp, NQ, NS, H = 64, 256, 4, 4, 2
    tq = lqp // NQ
    # K|V chunks are relayed in pairs (seq a multiple of 512) and steps ping-pong in pairs between two memtile
    # buffers
    assert tq == lkp == 64 and hd in (64, 128) and seq % (2 * lqp) == 0
    assert n_heads % n_kv == 0
    gqa = n_heads // n_kv
    BW = 64 * 72  # bytes of one packed 64 x 64 operand
    HB = (
        hd // 64
    )  # 64-column halves of a head: S = Q K^T over all of hd, O = P V per half
    QW = (
        HB * BW
    )  # one packed Q or K block (the A / B operand of S = Q K^T); V^T is HB operands of O = P V
    # Each segment instance u walks NG steps g, each a kv head's K|V blocks; a core computes NJ q heads per K|V block.
    #   head dim 64, GQA 4: both instances see every kv head, heads g * H * NJ + u * NJ + j (two each);
    #   head dim 64, MHA: the instances split the kv heads (kv head g * H + u), one q head each;
    #   head dim 128 (any GQA): the instances split the kv heads and a core computes one q head per step: step
    #   j * G + g is q head (g * H + u) * gqa + j of kv head g * H + u (G = n_kv / H), its K|V read once per step;
    #   qp and pa hold the q heads in q_order.
    if HB == 1:
        assert n_heads in (n_kv, 2 * H * n_kv), (
            f"flash attention supports MHA and GQA {2 * H}, got {n_heads} q heads "
            f"for {n_kv} kv heads"
        )
        NJ = gqa // H if gqa > 1 else 1
        NG = n_kv if gqa > 1 else n_kv // H
    else:
        assert n_kv % H == 0
        G, NJ = n_kv // H, 1
        NG = G * gqa
    assert NG % 2 == 0  # steps ping-pong in pairs
    q1 = lq if q1 is None else q1
    assert q0 % lqp == 0 and q1 % lqp == 0 and 0 <= q0 < q1 <= lq, (q0, q1)
    LX0, LX1 = q0 // lqp, q1 // lqp  # the q passes run
    rows = lq if rows is None else rows
    assert rows % (2 * lqp) == 0 and rows >= lq, rows
    NLXA, CPSA = (
        rows // lqp,
        rows // lkp // NS,
    )  # the tensors' q passes and chunks per stage
    # A stage's K|V blocks ping-pong between two memtile buffers, so that a step's load overlaps the previous
    # step's relays. Past what a memtile holds (head dim 128 at 4096 keys: 2 x 295 KB), or past the buffer
    # descriptors its channel has (a load and a relay per q pass per buffer, 24 BDs; 3072 keys), one buffer, reloaded per
    # step
    NBUF = (
        2
        if 2 * 2 * (lk // lkp // NS) * QW <= 7 * 64 * 1024 and 2 * (LX1 - LX0 + 1) <= 24
        else 1
    )
    assert window is None or (
        window % lkp == 0 and window // lkp % NS == 0 and NQ == NS
    )
    WB = window // lkp if window else None  # the window in key blocks
    CPS = lk // lkp // NS  # K|V blocks per stage
    NB = 2 * CPS  # K and V^T operands per stage
    # Past what one memtile buffer holds (and one buffer descriptor moves, 2^17 words) a stage's K|V blocks are not
    # kept for every q pass: each q pass streams them from DDR again, in windows of KW blocks through two memtile
    # buffers, every pass the same blocks [CL, CH) (those its first pass's window starts at to those its last pass
    # reaches); a core takes them all and skips the ones outside its q block's view
    STREAM = NB * QW > 7 * 64 * 1024
    if STREAM:
        CL = max(0, (LX0 - WB // NS) // 2 * 2) if WB else 0
        CH = ((LX1 - 1) // 2 + 1) * 2 if causal else CPS
        # the window: the most blocks two buffers of a memtile hold that divide the span, an even number of
        # windows when one does (the buffers alternate), else one buffer
        kw_max = (7 * 64 * 1024) // (2 * 2 * QW)
        fits = [w for w in range(1, kw_max + 1) if (CH - CL) % w == 0]
        even = [w for w in fits if (CH - CL) // w % 2 == 0]
        KW = max(even or fits)
        NWIN, PING = (CH - CL) // KW, bool(even)
    # The head strides of qp's and kvp's transfers below grow with the rows the tensors hold; past 7/8 of a shim
    # buffer descriptor's stride range (2^20 words) each head's (each step's) blocks go in a transfer of its own
    nbl = rows // lkp
    # the strides of qp's axes j and g and kvp's axis g, those that have more than one element
    if HB > 1:  # j over gqa, g over G
        strides = [nbl * QW] if gqa > 1 else []
        strides += [gqa * nbl * QW, H * nbl * 2 * QW] if G > 1 else []
    else:  # j over NJ, g over NG
        strides = [nbl * BW] if NJ > 1 else []
        strides += (
            [H * NJ * nbl * BW, nbl * 2 * BW * (1 if gqa > 1 else H)] if NG > 1 else []
        )
    SPLIT = max(strides, default=0) > 7 * 2**19
    # A SPLIT transfer still takes a step's q heads j (HB == 1) at a stride of
    # nbl * BW: past the range, they would need a transfer each in the order
    # the herd takes them (lx, j), which this does not issue
    if HB == 1 and NJ > 1 and nbl * BW > 7 * 2**19:
        raise ValueError(
            f"flash_attn_bfp16: {rows} rows at head dim {hd} put a step's q heads "
            "past a shim buffer descriptor's stride range"
        )

    def nch(
        lx,
    ):  # chunks relayed in q pass lx, whole pairs (the K / V L1 buffers alternate in pairs); all without causality
        return (lx // 2 + 1) * 2 if causal else CPS

    def c_lo(lx):
        """The first chunk relayed in q pass lx: with a window, the pair holding the pass's first block in it
        (q block lx * NQ less WB; chunks of NS = NQ blocks), else 0."""
        return max(0, (lx - WB // NS) // 2 * 2) if WB else 0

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

    def q_puts(u, x):
        """qp's blocks of instance u's q heads for column x, in the order the herd takes them (step, q pass, head
        j): one transfer, or with SPLIT or STREAM one per step."""
        per_step = SPLIT or STREAM
        if HB == 1:
            # heads g*H*NJ + u*NJ + j, q block lx*NQ + x, walked (g, lx, j)
            v = qp.reshape(NG, H, NJ, NLXA, NQ, BW)
            gs = [slice(g, g + 1) for g in range(NG)] if per_step else [slice(None)]
            return [
                v[g, u : u + 1, :, LX0:LX1, x : x + 1, :].transpose(0, 1, 3, 2, 4, 5)
                for g in gs
            ]
        # instance u's heads (q_order), q block lx*NQ + x, walked (j, g, lx)
        v = qp.reshape(H, G, gqa, NLXA, NQ, QW)
        if not per_step:
            return [
                v[u : u + 1, :, :, LX0:LX1, x : x + 1, :].transpose(2, 1, 0, 3, 4, 5)
            ]
        return [
            v[u : u + 1, g : g + 1, j : j + 1, LX0:LX1, x : x + 1, :].transpose(
                2, 1, 0, 3, 4, 5
            )
            for j in range(gqa)
            for g in range(G)
        ]

    def kv_puts(u, s):
        """kvp's K|V blocks of stage s (blocks 4 c + 3 - s) for instance u, in the order its memtile takes them:
        per step (a kv head's), the stage's blocks [0, CPS) once, or with STREAM blocks [CL, CH) once per q pass
        (one transfer repeating them, a stride-0 axis). One transfer over every step unless SPLIT or STREAM.
        """
        ss = NS - 1 - s  # stage s takes blocks 4c + 3 - s (the diagonal on stage 0)
        a, b = (CL, CH) if STREAM else (0, CPS)
        if HB > 1:  # kv heads g * H + u, once per q head j
            v = kvp.reshape(G, H, CPSA, NS, 2, QW)
            if not (SPLIT or STREAM):
                return [v[:, u : u + 1, a:b, ss : ss + 1, :, :] for _j in range(gqa)]
            views = [
                v[g : g + 1, u : u + 1, a:b, ss : ss + 1, :, :]
                for _j in range(gqa)
                for g in range(G)
            ]
            shape = (1, 1, b - a, 1, 2, QW)
        else:
            if gqa > 1:  # every kv head
                v = kvp.reshape(NG, CPSA, NS, 2, BW)
                if not (SPLIT or STREAM):
                    return [v[:, a:b, ss : ss + 1, :, :]]
                views = [v[g : g + 1, a:b, ss : ss + 1, :, :] for g in range(NG)]
                shape = (1, b - a, 1, 2, BW)
            else:  # kv heads g * H + u
                v = kvp.reshape(NG, H, CPSA, NS, 2, BW)
                if not (SPLIT or STREAM):
                    return [v[:, u : u + 1, a:b, ss : ss + 1, :, :]]
                views = [
                    v[g : g + 1, u : u + 1, a:b, ss : ss + 1, :, :] for g in range(NG)
                ]
                shape = (1, 1, b - a, 1, 2, BW)
        if STREAM:
            views = [w.broadcast_to(LX1 - LX0, *shape) for w in views]
        return views

    def issue_transfers():
        """qp's and kvp's transfers, in the launch's sequence: per channel in turn, or with SPLIT or STREAM a step
        at a time across every channel (the sequence keeps a bounded number of transfers in flight and waits on the
        oldest before it starts another, so a transfer must not wait on blocks of one issued far after it).
        """
        if not (SPLIT or STREAM):
            for u in range(H):
                for x in range(NQ):
                    for q_u in q_puts(u, x):
                        qin[x].put(q_u, indices=[u])
                for s in range(NS):
                    for kv_u in kv_puts(u, s):
                        kvin[s].put(kv_u, indices=[u])
            return
        qs = {(u, x): q_puts(u, x) for u in range(H) for x in range(NQ)}
        kvs = {(u, s): kv_puts(u, s) for u in range(H) for s in range(NS)}
        for g in range(NG):
            for u in range(H):
                for x in range(NQ):
                    qin[x].put(qs[u, x][g], indices=[u])
                for s in range(NS):
                    kvin[s].put(kvs[u, s][g], indices=[u])

    @launch.body
    def _():
        issue_transfers()

        with air.segment([range(H), range(1)], name="attn_seg") as seg:

            @seg.body
            def _(seg_x, seg_y):
                # a stage's K|V blocks, or with STREAM a window of them (two buffers when they alternate)
                kv_l2 = [
                    [
                        air.alloc(
                            [2 * KW * QW if STREAM else NB * QW],
                            i8,
                            scope=seg.private(),
                        )
                        for _ in range((2 if PING else 1) if STREAM else NBUF)
                    ]
                    for _ in range(NS)
                ]
                q_l2 = [air.alloc([QW], i8, scope=seg.private()) for _ in range(NQ)]
                gp_l2 = [
                    air.alloc([NJ * HB, 4608], i8, scope=seg.private())
                    for _ in range(NQ)
                ]

                qs = [air.alloc([QW], i8, scope=seg.per_core()) for _ in range(NJ)]
                # K and V^T (its HB operands) of a K|V block: two of each, alternating, at head dim 64; one at 128,
                # where two do not fit in L1
                nkv = 2 if HB == 1 else 1
                kv = [air.alloc([QW], i8, scope=seg.per_core()) for _ in range(nkv)]
                vb = [
                    [air.alloc([BW], i8, scope=seg.per_core()) for _ in range(HB)]
                    for _ in range(nkv)
                ]
                kv, vb = kv * (2 // nkv), vb * (2 // nkv)

                # K|V: a kv-head step's blocks of stage s are loaded once and relayed per q pass; steps 2 g2 and
                # 2 g2 + 1 ping-pong between the two memtile buffers
                def relay(s, kb):
                    for lx in range(LX0, LX1):
                        kv2l1[s].put(
                            kb[2 * c_lo(lx) * QW : 2 * nch(lx) * QW],
                            indices=[seg_x, 0, 0],
                        )

                for s in range(NS):
                    if (
                        STREAM
                    ):  # per step and q pass, the same windows of blocks [CL, CH), each loaded and relayed
                        nbuf = len(kv_l2[s])
                        for _i in air.sequential(0, NG * (LX1 - LX0) * NWIN // nbuf):
                            for kb in kv_l2[s]:
                                kvin[s].get(kb, indices=[seg_x])
                                kv2l1[s].put(kb, indices=[seg_x, 0, 0])
                        continue
                    if NBUF == 1:  # each step's blocks loaded, then relayed
                        for _g in air.sequential(0, NG):
                            kvin[s].get(kv_l2[s][0], indices=[seg_x])
                            relay(s, kv_l2[s][0])
                        continue
                    for _g2 in air.sequential(0, NG // 2):
                        for kb in kv_l2[s]:
                            kvin[s].get(kb, indices=[seg_x])
                            relay(s, kb)

                for x in range(NQ):
                    for _ in air.sequential(0, NG * (LX1 - LX0) * NJ):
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
                            [air.alloc([tq, 64], bf16, scope=p) for _ in range(HB)]
                            for _ in range(NJ)
                        ]  # O per head, as its 64-column halves
                        up = [
                            air.alloc([tq], bf16, scope=p, vector=32) for _ in range(NJ)
                        ]  # running max
                        sp = [
                            air.alloc([tq], bf16, scope=p, vector=32) for _ in range(NJ)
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
                        # the merge's per-row values (max and sum from the cascade, factors, sum)
                        up_c, sp_c, up_s, rc, rl, st, inv = (
                            air.alloc([tq], bf16, scope=p, vector=32) for _ in range(7)
                        )
                        f.init(cst)
                        # key blocks holding keys; the later ones are skipped
                        nkb = -(-keys // lkp)
                        if keys % lkp:
                            # added to the last key block's scores ([qb][cb][r][c] 8 x 8 tiles): -1e30 past the
                            # last key, which exp2 turns into 0
                            # (row t = qb * 8 + cb of km [64][64] is tile (qb, cb))
                            km = air.alloc([tq, lkp], bf16, scope=p)
                            ops.fill(km, 0.0)
                            kc = keys % lkp
                            for qb in air.sequential(0, tq // 8):
                                for cb in range(-(-kc // 8), lkp // 8):  # whole tiles
                                    km[qb * 8 + cb, :] = -1e30
                                # the tile the last key is in: its rows' ends
                                t8, c8 = qb * 8 + kc // 8, kc % 8
                                if c8:
                                    for r in air.sequential(0, 8):
                                        km[t8, r * 8 + c8 : r * 8 + 8] = -1e30

                        def get_kv(buf):
                            for s in range(NS):
                                with ops.branch(ty == s):
                                    kv2l1[s].get(buf, indices=[seg_x, ty, tx])

                        for _g in air.sequential(0, NG):
                            for lx in air.sequential(LX0, LX1):
                                for j in range(NJ):
                                    for g_h in gp[j]:
                                        f.zero_gp(g_h)
                                    ops.fill(sp[j], 0.0)
                                    ops.fill(up[j], NO_MAX if WB else LOWEST)
                                for j in range(NJ):
                                    q2l1.get(qs[j], indices=[seg_x, ty, tx])

                                def chunk_body(chunk, kbuf, vbuf):
                                    q_block = lx * NQ + tx
                                    kv_block = chunk * NS + (NS - 1) - ty
                                    get_kv(kbuf)  # K
                                    r_tmp = [
                                        air.alloc(
                                            [tq], bf16, scope=h.private(), vector=32
                                        )
                                        for _ in range(NJ)
                                    ]

                                    # the block is in the q block's view: not after its diagonal, not before its window
                                    seen = [q_block >= kv_block]
                                    if WB:
                                        seen.append(kv_block + WB >= q_block)

                                    def qk_sm(j):
                                        # S = Q K^T; the online softmax: up = max(up, row max), r = exp2(old up -
                                        # up), P = exp2(S - up) as the PV GEMM's A in ka, sp = sp * r + row sum
                                        # of P (r and its copy in cst)
                                        (f.qk if HB == 1 else f.qk128)(qs[j], kbuf, g_t)
                                        if causal:
                                            with ops.branch(q_block == kv_block):
                                                f.mask(g_t)
                                            if WB:
                                                with ops.branch(
                                                    kv_block + WB == q_block
                                                ):
                                                    f.maskw(g_t)
                                        elif keys % lkp:
                                            with ops.branch(kv_block == nkb - 1):
                                                g_t[:] = g_t[:] + km[:]
                                        f.smax(g_t, mt, up[j], r_tmp[j], rep, cst)
                                        f.smp(g_t, ka, rep, rsb, cst, sp[j])

                                    def pv(j):
                                        # O = O * r + P V, by halves; resc skips O * 1 when no row max moved
                                        for g_h, v_h in zip(gp[j], vbuf):
                                            f.resc(g_h, g_h, r_tmp[j], mt, rep)
                                            f.pv(ka, v_h, g_h)

                                    def heads():
                                        pv(0)  # P of head 0 is in ka
                                        for j in range(1, NJ):
                                            qk_sm(j)
                                            pv(j)

                                    if causal:
                                        with _when(*seen):
                                            qk_sm(0)
                                    elif nkb < lk // lkp:
                                        with ops.branch(kv_block < nkb):
                                            qk_sm(0)
                                    else:
                                        qk_sm(0)
                                    for v_h in vbuf:  # V^T
                                        get_kv(v_h)
                                    if causal:
                                        with _when(*seen):
                                            heads()
                                    elif nkb < lk // lkp:
                                        with ops.branch(kv_block < nkb):
                                            heads()
                                    else:
                                        heads()

                                if (
                                    STREAM
                                ):  # every block of [CL, CH); those out of view are skipped
                                    for c2 in air.sequential(CL // 2, CH // 2):
                                        chunk_body(c2 * 2, kv[0], vb[0])
                                        chunk_body(c2 * 2 + 1, kv[1], vb[1])
                                else:
                                    for c2 in air.sequential(0, CPS // 2):
                                        if causal:
                                            # the pairs memtile relays in this pass (c_lo, nch)
                                            rel = [c2 * 2 <= lx]
                                            if WB:
                                                rel.append(c2 * 2 + 1 + WB // NS >= lx)
                                            with _when(*rel):
                                                chunk_body(c2 * 2, kv[0], vb[0])
                                                chunk_body(c2 * 2 + 1, kv[1], vb[1])
                                        else:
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
                                        g_t, g_t, rc, mga, gp[j][0], rl
                                    )  # O_c * rc + O * rl
                                    return g_t, sp_c

                                def merge_halves(j):
                                    """Head j's (max, sum) merged with the north neighbour's first (head dim 128),
                                    then its O halves one by one into g_t; yields each merged half.
                                    """
                                    cascade_up.get(up_c, indices=[tx, ty])
                                    cascade_sp.get(sp_c, indices=[tx, ty])
                                    with ops.branch(ty == 0) as last:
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
                                    with last.otherwise():
                                        merge_factors(
                                            up_c, sp_c, up[j], sp[j], up_s, rc, rl, st
                                        )
                                        cascade_up.put(up[j], indices=[tx, ty - 1])
                                        cascade_sp.put(sp_c, indices=[tx, ty - 1])
                                    for g_h in gp[j]:
                                        f.casc_get(g_t)
                                        f.merge(g_t, g_t, rc, mga, g_h, rl)
                                        with ops.branch(ty == 0) as last:
                                            f.pk(g_t, ka)  # the packed O half
                                            gp2l2.put(ka, indices=[tx, 0])
                                        with last.otherwise():
                                            f.casc_put(g_t)

                                for j in range(NJ if HB > 1 else 0):
                                    with ops.branch(ty == NS - 1) as north:
                                        cascade_up.put(up[j], indices=[tx, ty - 1])
                                        cascade_sp.put(sp[j], indices=[tx, ty - 1])
                                        for g_h in gp[j]:
                                            f.casc_put(g_h)
                                    with north.otherwise():
                                        merge_halves(j)

                                for j in range(NJ if HB == 1 else 0):
                                    with ops.branch(ty == NS - 1) as north:
                                        f.casc_put(gp[j][0])
                                        cascade_up.put(up[j], indices=[tx, ty - 1])
                                        cascade_sp.put(sp[j], indices=[tx, ty - 1])
                                    with north.otherwise():
                                        with ops.branch(ty == 0) as south:
                                            gp_c, _ = merge(j, True)
                                            f.pk(gp_c, ka)  # the packed O
                                            gp2l2.put(ka, indices=[tx, 0])
                                        with south.otherwise():
                                            gp_c, sp_c = merge(j, False)
                                            f.casc_put(gp_c)
                                            cascade_up.put(up[j], indices=[tx, ty - 1])
                                            cascade_sp.put(sp_c, indices=[tx, ty - 1])

                for x in range(NQ):
                    for _ in air.sequential(0, NG * (LX1 - LX0)):
                        for j in range(NJ * HB):
                            gp2l2.get(gp_l2[x][j : j + 1, :], indices=[x, 0])
                        gpout[x].put(gp_l2[x], indices=[seg_x])

        for u in range(H):
            for x in range(NQ):
                if HB == 1:
                    # [q block lx*NQ + x][head g*H*NJ + u*NJ + j][4608 B]: (g, lx, NJ x 4608 contiguous)
                    pa_u = pa.reshape(NLXA, NQ, NG, H, NJ * 4608)[
                        LX0:LX1, x : x + 1, :, u : u + 1, :
                    ].transpose(2, 0, 1, 3, 4)
                else:
                    # [q block lx*NQ + x][head (u*G + g)*gqa + j (q_order)][half][4608 B]: (j, g, lx)
                    pa_u = pa.reshape(NLXA, NQ, H, G, gqa, HB * 4608)[
                        LX0:LX1, x : x + 1, u : u + 1, :, :, :
                    ].transpose(4, 3, 0, 1, 2, 5)
                gpout[x].get(pa_u, indices=[u])


def tensors(seq=2048, n_heads=32, n_kv=8, hd=64):
    """The kernel's tensors, in argument order: qp, kvp (inputs), pa (output)."""
    from types import SimpleNamespace

    QW, NBLK = 64 * 72 * hd // 64, seq // 64
    return SimpleNamespace(
        qp=air.tensor([n_heads * NBLK * QW], i8, name="qp"),
        kvp=air.tensor([n_kv * NBLK * 2 * QW], i8, name="kvp"),
        pa=air.tensor([seq * n_heads * hd * 9 // 8], i8, name="pa"),
    )


def build_flash_attn_bfp16(
    seq=2048, n_heads=32, n_kv=8, hd=64, window=None, q0=0, q1=None, rows=None
):
    """The kernel (an air.api launch) as an MLIR module; objects from bfp16_parts.kernel_objects."""
    from air_examples.llms.shared.builders.bfp16_parts import externs

    k = externs()
    t = tensors(rows or seq, n_heads, n_kv, hd)
    with air.launch(name="flash_attn") as launch:
        bodies(
            launch, t, k, seq, n_heads, n_kv, hd,
            window=window, q0=q0, q1=q1, rows=rows,
        )  # fmt: skip
    return launch.build(target="npu2")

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

The cores' kernels are generated assembly in fa_bfp16.o (air.generators.fa): the 64 x 64 x 64 bfp16 GEMMs, the
softmax sweeps, the O rescale, merge, pack and zero fill, the causal mask and the cascade copies; the per-row
arithmetic between them is air.api code.

Each kv-head step's K|V blocks of a stage are loaded into a memtile once and relayed to every q pass, while they
fit a memtile buffer (head dim 128: up to 6144 keys); past that each q pass streams them from DDR again, in windows
through two memtile buffers (bodies: STREAM), as in a run-time build (the first q pass a run-time argument) of
that many keys. Tensors laid out for many rows (rows) take a transfer per head where a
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
    runtime=None,
    segment="attn_seg",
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

    runtime (causal only): (NLX, LX0, KC, QX0, SPAN, CL, NR), NLX q passes from the first, LX0, a rank-0 i32 tensor
    read at run time, on tensors of rows rows: the queries of rows [256 LX0, 256 (LX0 + NLX)) over the keys up to
    their last row, so that one build serves every placement of NLX passes, a prompt's continuation after keys
    already in kvp included. QX0 is the first pass's place in qp and pa (LX0 when they hold every row). The data
    moved is the fixed kernel's: q pass i is relayed (and its cores take) the key blocks [c_lo, nch) of its view, a
    transfer of its own whose bounds come from the scalars; KC is the key blocks a stage loads per step (the last
    pass's nch). Past what a memtile buffer holds (seq keys past it) the blocks [0, KC) stream through it once per q
    pass, in windows of rt_window blocks, as a fixed kernel's do. With a window a stage loads only the blocks from
    pass 0's c_lo (CL[0]), SPAN of them, so the held keys are the window's whatever the pass: CL holds the later
    passes' c_lo from it and NR each pass's blocks nch - c_lo (runtime_args: a run-time length or offset is a
    function of one sequence argument, which the host computes and bounds); else SPAN is None and both are empty.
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
    RT = runtime is not None
    if RT:
        # keys up to seq (the build's cap: its memtile buffers'), on tensors of rows rows
        assert causal and q0 == 0 and q1 == lq
        NLX, lx0_t, kc_t, qx0_t, span_t, cl_t, nr_t = runtime
        assert (
            len(cl_t) == len(nr_t) == (NLX if window else 0)
        ), "a c_lo and a block count per pass with a window, and only then"
        # the run-time first q pass and passes: the scalar tensors read (air.rtp) at the launch body's start, each
        # use reading them back in its own region
        rtp = {}
        LX0 = lambda: rtp["lx0"].as_index()  # noqa: E731
        LX1 = lambda: rtp["lx0"].as_index() + NLX  # noqa: E731
        QX0 = lambda: rtp["qx0"].as_index()  # noqa: E731

        def nch_rt(i):  # blocks up to pass i's diagonal (nch)
            return lambda: ((LX0() + i) // 2 + 1) * 2

        def clo_rt(
            i,
        ):  # pass i's first block (c_lo), from pass 0's (the first block loaded)
            return (lambda: rtp[f"cl{i}"].as_index()) if window and i else 0

        def nrel_rt(i):  # pass i's blocks [c_lo, nch)
            return (lambda: rtp[f"nr{i}"].as_index()) if window else nch_rt(i)

    def V(x):
        """A bound: a run-time one read here, or a constant."""
        return x() if callable(x) else x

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
        if 2 * 2 * (lk // lkp // NS) * QW <= 7 * 64 * 1024
        and 2 * ((NLX if RT else LX1 - LX0) + 1) <= 24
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
    if STREAM and RT and window:
        raise NotImplementedError(
            "flash_attn_bfp16: a run-time query range with a window on more keys than a memtile buffer holds"
        )
    if RT:
        # the key blocks loaded per step: the pairs up to the last pass's diagonal (KC)
        RCH = lambda: rtp["kc"].as_index()  # noqa: E731
    if STREAM and RT:
        # the blocks [0, KC) streamed, KC known at run time in whole windows of KW blocks (rt_window; the host
        # rounds it up, runtime_args: the blocks past the last pass's diagonal are skipped, as a fixed kernel's
        # are); steps alternate the two buffers
        KW = rt_window(lk, hd)
        NWIN = lambda: RCH() // KW  # noqa: E731
        CL, CH, PING = 0, RCH, True
    elif STREAM:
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

    # a run-time build's two instances are two herds of one segment (bodies' launch_body), each with its own
    def per_inst(make):
        return [make(f"_{u}") for u in range(H)] if RT else make("")

    cascade_up = per_inst(
        lambda sfx: air.channel(
            f"cascade_up{sfx}", size=[NQ, NS - 1], channel_type="npu_cascade"
        )
    )
    cascade_sp = per_inst(
        lambda sfx: air.channel(
            f"cascade_sp{sfx}", size=[NQ, NS - 1], channel_type="npu_cascade"
        )
    )
    gp2l2 = per_inst(lambda sfx: air.channel(f"Gp2L2{sfx}", size=[NQ, 1]))
    gpout = [air.channel(f"GpOut_{x}", size=[H]) for x in range(NQ)]

    qp, kvp, pa = t.qp, t.kvp, t.pa

    def lxs():
        """The q passes run, as a slice: a run-time build's LX0 read once, so that its size is NLX."""
        if not RT:
            return slice(LX0, LX1)
        a = QX0()
        return slice(a, a + NLX)

    def sel(v, idx, perm):
        """v[idx].transpose(perm) (a run-time build's q range has a run-time offset, a static size)."""
        return v[idx].transpose(*perm)

    def q_puts(u, x):
        """qp's blocks of instance u's q heads for column x, in the order the herd takes them (step, q pass, head
        j): one transfer, or with SPLIT or STREAM one per step."""
        # a run-time build's transfers go a step at a time, so that a run-time size is a transfer's outermost axis
        per_step = SPLIT or STREAM or RT
        if HB == 1:
            # heads g*H*NJ + u*NJ + j, q block lx*NQ + x, walked (g, lx, j)
            v = qp.reshape(NG, H, NJ, NLXA, NQ, BW)
            gs = [slice(g, g + 1) for g in range(NG)] if per_step else [slice(None)]
            return [
                sel(v, (g, slice(u, u + 1), slice(None), lxs(), slice(x, x + 1), slice(None)),
                    (0, 1, 3, 2, 4, 5))
                for g in gs
            ]  # fmt: skip
        # instance u's heads (q_order), q block lx*NQ + x, walked (j, g, lx)
        v = qp.reshape(H, G, gqa, NLXA, NQ, QW)
        if not per_step:
            return [
                sel(v, (slice(u, u + 1), slice(None), slice(None), lxs(), slice(x, x + 1),
                        slice(None)), (2, 1, 0, 3, 4, 5))
            ]  # fmt: skip
        return [
            sel(v, (slice(u, u + 1), slice(g, g + 1), slice(j, j + 1), lxs(), slice(x, x + 1),
                    slice(None)), (2, 1, 0, 3, 4, 5))  # fmt: skip
            for j in range(gqa)
            for g in range(G)
        ]

    def kv_puts(u, s):
        """kvp's K|V blocks of stage s (blocks 4 c + 3 - s) for instance u, in the order its memtile takes them:
        per step (a kv head's), the stage's blocks [0, CPS) once, or with STREAM blocks [CL, CH) once per q pass
        (one transfer repeating them, a stride-0 axis). One transfer over every step unless SPLIT or STREAM.
        """
        ss = NS - 1 - s  # stage s takes blocks 4c + 3 - s (the diagonal on stage 0)
        a, b = (CL, V(CH)) if STREAM else (0, V(RCH) if RT else CPS)
        if RT and window:  # the blocks from pass 0's c_lo, SPAN of them
            a = rtp["cl0"].as_index()
            b = a + rtp["span"].as_index()
        if RT:
            # a step's blocks [0, RCH) of the stage, [blocks][K | V^T bytes]: the run-time size the outermost axis
            # (kv head and instance one axis: a run-time size's leading unit axes stay, and the shim takes 4)
            # (with STREAM repeated once per q pass: a stride-0 axis outside it)
            if HB > 1:  # kv heads g * H + u, once per q head j
                v = kvp.reshape(G * H, CPSA, NS, 2 * QW)
                views = [
                    v[g * H + u, a:b, ss, :] for _j in range(gqa) for g in range(G)
                ]
            elif gqa > 1:  # every kv head
                v = kvp.reshape(NG, CPSA, NS, 2 * BW)
                views = [v[g, a:b, ss, :] for g in range(NG)]
            else:
                v = kvp.reshape(NG * H, CPSA, NS, 2 * BW)  # kv heads g * H + u
                views = [v[g * H + u, a:b, ss, :] for g in range(NG)]
            return [w.broadcast_to(NLX, *w.sizes) for w in views] if STREAM else views
        if HB > 1:  # kv heads g * H + u, once per q head j
            v = kvp.reshape(G, H, CPSA, NS, 2, QW)
            if not (SPLIT or STREAM or RT):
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
                if not (SPLIT or STREAM or RT):
                    return [v[:, a:b, ss : ss + 1, :, :]]
                views = [v[g : g + 1, a:b, ss : ss + 1, :, :] for g in range(NG)]
                shape = (1, b - a, 1, 2, BW)
            else:  # kv heads g * H + u
                v = kvp.reshape(NG, H, CPSA, NS, 2, BW)
                if not (SPLIT or STREAM or RT):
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
        if not (SPLIT or STREAM or RT):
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

    def launch_body():
        if RT:
            rtp["lx0"] = air.rtp(lx0_t.value)
            rtp["kc"] = air.rtp(kc_t.value)
            rtp["qx0"] = air.rtp(qx0_t.value)
            if span_t is not None:
                rtp["span"] = air.rtp(span_t.value)
            for i, v in enumerate(cl_t):
                rtp[f"cl{i}"] = air.rtp(v.value)
            for i, v in enumerate(nr_t):
                rtp[f"nr{i}"] = air.rtp(v.value)
        issue_transfers()

        prm = {"params": list(rtp.values())} if RT else {}
        # the two instances u: a segment unrolled over them, or in a run-time build two herds of one segment (the
        # host chains of its run-time lengths are written once per dispatch, not per instance)
        grid = () if RT else ([range(H), range(1)],)
        with air.segment(*grid, name=segment, **prm) as seg:

            def instance(seg_x):
                cup, csp, g2l = (
                    (cascade_up[seg_x], cascade_sp[seg_x], gp2l2[seg_x])
                    if RT
                    else (cascade_up, cascade_sp, gp2l2)
                )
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
                    if (
                        RT
                    ):  # pass i: blocks [c_lo, nch), a transfer each, its bounds read at run time
                        for lo, n in relay_bounds:
                            kv2l1[s].put(kb[lo : lo + n], indices=[seg_x, 0, 0])
                        return
                    for lx in range(LX0, LX1):
                        kv2l1[s].put(
                            kb[2 * c_lo(lx) * QW : 2 * nch(lx) * QW],
                            indices=[seg_x, 0, 0],
                        )

                def load(s, kb):
                    kvin[s].get(kb[0:load_bytes] if RT else kb, indices=[seg_x])

                if RT:
                    # a host chain is written once per dispatch: its run-time bounds are computed here, before the
                    # loops (bytes: blocks times K and V^T)
                    from air.api._index import coerce_index, materialize_index

                    def here(e):  # e emitted here, as an index leaf (or a constant)
                        return coerce_index(materialize_index(e))

                if RT and STREAM:  # the windows a stage streams per step and q pass
                    wins = here(V(NWIN))
                elif RT:
                    relay_bounds = [
                        (
                            here(V(clo_rt(i)) * (2 * QW)),
                            here(V(nrel_rt(i)) * (2 * QW)),
                        )
                        for i in range(NLX)
                    ]
                    load_bytes = here(
                        (rtp["span"].as_index() if window else V(RCH)) * (2 * QW)
                    )

                for s in range(NS):
                    if (
                        STREAM
                    ):  # per step and q pass, the same windows of blocks [CL, CH), each loaded and relayed
                        nbuf = len(kv_l2[s])
                        trips = (
                            NG * NLX // nbuf * wins
                            if RT
                            else NG * (LX1 - LX0) * NWIN // nbuf
                        )
                        for _i in air.sequential(0, trips):
                            for kb in kv_l2[s]:
                                kvin[s].get(kb, indices=[seg_x])
                                kv2l1[s].put(kb, indices=[seg_x, 0, 0])
                        continue
                    if NBUF == 1:  # each step's blocks loaded, then relayed
                        for _g in air.sequential(0, NG):
                            load(s, kv_l2[s][0])
                            relay(s, kv_l2[s][0])
                        continue
                    for _g2 in air.sequential(0, NG // 2):
                        for kb in kv_l2[s]:
                            load(s, kb)
                            relay(s, kb)

                for x in range(NQ):
                    for _ in air.sequential(
                        NG * NLX * NJ if RT else NG * (LX1 - LX0) * NJ
                    ):
                        qin[x].get(q_l2[x], indices=[seg_x])
                        q2l1.put(q_l2[x], indices=[seg_x, 0, x])

                with air.herd(
                    [range(NQ), range(NS)],
                    name=f"herd_{seg_x}" if RT else "herd_0",
                    shape=(NQ, NS),
                    **prm,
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
                            for lxi in (
                                air.sequential(NLX) if RT else air.sequential(LX0, LX1)
                            ):
                                lx = V(LX0) + lxi if RT else lxi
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
                                    c2s = (
                                        air.sequential(RCH() // 2)
                                        if RT
                                        else air.sequential(CL // 2, CH // 2)
                                    )
                                    for c2 in c2s:
                                        chunk_body(c2 * 2, kv[0], vb[0])
                                        chunk_body(c2 * 2 + 1, kv[1], vb[1])
                                elif (
                                    RT
                                ):  # the pairs up to the diagonal; with a window those the memtile relays
                                    # with a window only the pairs in view, the last P up to the diagonal (pairs before
                                    # the first are skipped), so a pass far into the keys does not walk the rest
                                    P = (WB // NS + 1) // 2 + 1 if WB else None
                                    for c2r in air.sequential(P if WB else lx // 2 + 1):
                                        c2 = lx // 2 + 1 - P + c2r if WB else c2r
                                        rel = (
                                            [c2 >= 0, c2 * 2 + 1 + WB // NS >= lx]
                                            if WB
                                            else []
                                        )
                                        with _when(*rel):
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
                                    cup.get(up_c, indices=[tx, ty])
                                    csp.get(sp_c, indices=[tx, ty])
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
                                    cup.get(up_c, indices=[tx, ty])
                                    csp.get(sp_c, indices=[tx, ty])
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
                                        cup.put(up[j], indices=[tx, ty - 1])
                                        csp.put(sp_c, indices=[tx, ty - 1])
                                    for g_h in gp[j]:
                                        f.casc_get(g_t)
                                        f.merge(g_t, g_t, rc, mga, g_h, rl)
                                        with ops.branch(ty == 0) as last:
                                            f.pk(g_t, ka)  # the packed O half
                                            g2l.put(ka, indices=[tx, 0])
                                        with last.otherwise():
                                            f.casc_put(g_t)

                                for j in range(NJ if HB > 1 else 0):
                                    with ops.branch(ty == NS - 1) as north:
                                        cup.put(up[j], indices=[tx, ty - 1])
                                        csp.put(sp[j], indices=[tx, ty - 1])
                                        for g_h in gp[j]:
                                            f.casc_put(g_h)
                                    with north.otherwise():
                                        merge_halves(j)

                                for j in range(NJ if HB == 1 else 0):
                                    with ops.branch(ty == NS - 1) as north:
                                        f.casc_put(gp[j][0])
                                        cup.put(up[j], indices=[tx, ty - 1])
                                        csp.put(sp[j], indices=[tx, ty - 1])
                                    with north.otherwise():
                                        with ops.branch(ty == 0) as south:
                                            gp_c, _ = merge(j, True)
                                            f.pk(gp_c, ka)  # the packed O
                                            g2l.put(ka, indices=[tx, 0])
                                        with south.otherwise():
                                            gp_c, sp_c = merge(j, False)
                                            f.casc_put(gp_c)
                                            cup.put(up[j], indices=[tx, ty - 1])
                                            csp.put(sp_c, indices=[tx, ty - 1])

                for x in range(NQ):
                    for _ in air.sequential(NG * NLX if RT else NG * (LX1 - LX0)):
                        for j in range(NJ * HB):
                            g2l.get(gp_l2[x][j : j + 1, :], indices=[x, 0])
                        gpout[x].put(gp_l2[x], indices=[seg_x])

            if RT:
                seg.body(lambda: [instance(u) for u in range(H)] and None)
            else:
                seg.body(lambda seg_x, seg_y: instance(seg_x))

        for u in range(H):
            for x in range(NQ):
                if HB == 1:
                    # [q block lx*NQ + x][head g*H*NJ + u*NJ + j][4608 B]: (g, lx, NJ x 4608 contiguous)
                    pa_u = sel(
                        pa.reshape(NLXA, NQ, NG, H, NJ * 4608),
                        (lxs(), slice(x, x + 1), slice(None), slice(u, u + 1), slice(None)),
                        (2, 0, 1, 3, 4),
                    )  # fmt: skip
                else:
                    # [q block lx*NQ + x][head (u*G + g)*gqa + j (q_order)][half][4608 B]: (j, g, lx)
                    pa_u = sel(
                        pa.reshape(NLXA, NQ, H, G, gqa, HB * 4608),
                        (lxs(), slice(x, x + 1), slice(u, u + 1), slice(None), slice(None),
                         slice(None)),
                        (4, 3, 0, 1, 2, 5),
                    )  # fmt: skip
                gpout[x].get(pa_u, indices=[u])

    if (
        RT
    ):  # a run-time build's launch has a one-point grid, so its region is open for the rtps
        launch.body(lambda _gl: launch_body())
    else:
        launch.body(launch_body)


def rt_window(seq, hd):
    """The K|V blocks a window of a run-time build of seq keys takes when its keys stream (past one memtile buffer):
    the most two buffers hold that divide a stage's blocks, an even number; None when they are held.
    """
    qw, cps, mt = 72 * hd, seq // 256, 7 * 64 * 1024
    if 2 * cps * qw <= mt:
        return None
    return max(w for w in range(2, mt // (4 * qw) + 1, 2) if cps % w == 0)


def runtime_args(lx0, nlx, window=None, kw=None, qx0=None):
    """The scalar arguments of a runtime build (tensors' runtime) for q passes [lx0, lx0 + nlx): LX0, KC (the key
    blocks a stage loads: the last pass's nch, up to whole windows of kw blocks, rt_window, where they stream), QX0
    (the first q pass's place in qp and pa; None: LX0), then with a window SPAN (the blocks loaded, from pass 0's
    c_lo to KC), pass 0's c_lo (bodies' c_lo: the first key block its view reaches), each later pass's c_lo less
    pass 0's, and each pass's blocks from its c_lo to its nch."""
    kc = ((lx0 + nlx - 1) // 2 + 1) * 2
    if kw:
        kc = -(-kc // kw) * kw
    if qx0 is None:
        qx0 = lx0
    if not window:
        return [lx0, kc, qx0]
    w4 = window // 64 // 4
    clo = [max(0, (lx0 + i - w4) // 2 * 2) for i in range(nlx)]
    nr = [((lx0 + i) // 2 + 1) * 2 - c for i, c in enumerate(clo)]
    rel = [clo[0]] + [c - clo[0] for c in clo[1:]]
    return [lx0, kc, qx0, kc - clo[0]] + rel + nr


def tensors(seq=2048, n_heads=32, n_kv=8, hd=64, nlx=None, window=None):
    """The kernel's tensors, in argument order: qp, kvp (inputs), pa (output); for a runtime build of nlx q passes,
    then the scalars (runtime_args): LX0, KC, QX0, and with a window SPAN, CL0 .. CL<nlx - 1>, NR0 .. NR<nlx - 1>.
    """
    from types import SimpleNamespace

    from air.api.types import i32

    QW, NBLK = 64 * 72 * hd // 64, seq // 64
    t = SimpleNamespace(
        qp=air.tensor([n_heads * NBLK * QW], i8, name="qp"),
        kvp=air.tensor([n_kv * NBLK * 2 * QW], i8, name="kvp"),
        pa=air.tensor([seq * n_heads * hd * 9 // 8], i8, name="pa"),
    )
    if nlx:
        t.LX0 = air.tensor([], i32, name="LX0")
        t.KC = air.tensor([], i32, name="KC")
        t.QX0 = air.tensor([], i32, name="QX0")
        t.SPAN = air.tensor([], i32, name="SPAN") if window else None
        t.CL = [air.tensor([], i32, name=f"CL{i}") for i in range(nlx if window else 0)]
        t.NR = [air.tensor([], i32, name=f"NR{i}") for i in range(nlx if window else 0)]
    return t


def build_flash_attn_bfp16(seq=2048, n_heads=32, n_kv=8, hd=64, window=None, q0=0, q1=None, rows=None, nlx=None, name="flash_attn", segment="attn_seg",):  # fmt: skip
    """The kernel (an air.api launch) as an MLIR module; objects from bfp16_parts.kernel_objects. With nlx, a runtime
    build: nlx q passes from the scalar argument LX0 (bodies' runtime) on tensors of seq rows. name, segment: the
    launch's (its func's) and the segment's, to tell several kernels in one module apart.
    """
    from air_examples.llms.shared.builders.bfp16_parts import externs

    k = externs()
    t = tensors(rows or seq, n_heads, n_kv, hd, nlx, window)
    grid = ([range(1)],) if nlx else ()
    with air.launch(*grid, name=name) as launch:
        bodies(
            launch, t, k, seq, n_heads, n_kv, hd,
            window=window, q0=q0, q1=q1, rows=rows,
            runtime=(nlx, t.LX0, t.KC, t.QX0, t.SPAN, t.CL, t.NR) if nlx else None,
            segment=segment,
        )  # fmt: skip
    return launch.build(target="npu2")

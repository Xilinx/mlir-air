# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Fused prefill device: every op of a 128-token prefill chunk on one
configured device, laid out like FastFlowLM's fused_prefill.

  columns 1-6  GEMM, int4 (Q4NX) or bf16 weights
  other cols   attention (Config.attn); groups on one column share its cores

The herds loop forever and take their work from RTPs, and the memtile
channels are count-free rings, so one PDI serves every op and shape and the
ops differ only in their insts. build(own=True) emits one op's func, whose
segment holds only that op's herds; the funcs of all ops share segment @seg,
which aircc builds as one device with a runtime sequence per op. A dispatch
drives only its op's columns, so the other cores stay parked.

An op's rounds loop inside the cores and are the outer axis of its shim
patterns, so each op is a single launch.
"""

from typing import NamedTuple

from air import api as air
from air.api import ops
from air.api.types import bf16, f32, i8, i32

M = 128  # rows per chunk
KV_CAP = 1 << 16  # KV tokens an op with a run-time KV length can address
MM = 8  # aie2p mmul block

# GEMM: herd 6 x 4, core tile TM x TN, K step TK; a round is NR output columns
GCOL0, GNC = 1, 6
TM, TN, TK = 32, 64, 128
HR = M // TM
NR = TN * GNC
QB = TN * TK // 2 + 2 * 2 * (TK // 32) * TN  # bytes of one B packet
# bytes of the bfp16 A and B tiles of a K step (gemm_bfp16.cc)
A_BFP, B_BFP = TM * TK * 9 // 8, TN * TK * 9 // 8
MAX_N = 32 * NR  # widest GEMM op: more rounds no longer fit one shim BD


def k_pad(k):
    """A GEMM's depth on the device: whole groups of 4 K steps, which the
    cores take per loop trip (_gemm)."""
    return -(-k // (4 * TK)) * 4 * TK


def n_split(n):
    """[n0, n1) column ranges of a GEMM n wide, each at most MAX_N."""
    return [(n0, min(n, n0 + MAX_N)) for n0 in range(0, n, MAX_N)]


# a Q4_K block: 32 output columns by 256 k, as the bundle stores it and as the
# device reads it (hostops.q4k_prefill)
Q4K_COLS, Q4K_BYTES, Q4K_PF_BYTES = 256, 4736, 5120

MM_OBJ, MM_SUF = "mm_m32n64.o", "_m32n64"
GEMM_OBJ = "gemm_bfp16.o"

NQT = 4  # cores per attention column
# a device's host buffers (aiecc): the GEMM's three, then three per attention
# group (q, its KV records, o), until the groups are more than that fits
ARG_BUFS = 16


class Attn(NamedTuple):
    """One attention group, on column col, on attn_bfp16.cc: the host packs q,
    K and V as bfp16 and one call runs a K block. Groups on one column share
    its cores, so their per-core tiles must be the same size. lkp is both the
    K block and the q tile of a core. kv_heads > 1 is GQA: the op's heads are
    kv_heads groups of heads / kv_heads, and each KV head's records sit
    max_blocks blocks apart."""

    col: int
    dh: int
    lkp: int
    kv_heads: int = 1
    max_blocks: int = 0
    # take the running max off the scores before they are rounded to bf16,
    # for models whose q/k biases put scores far above the differences
    # between them (attn_bfp16.cc, ATTN_SPLIT_SCORES)
    split_scores: bool = False
    # every query sees every key before the op's run-time key count, which
    # the op takes as a fourth scalar (attn_bfp16.cc, ATTN_NONCAUSAL)
    noncausal: bool = False
    # each head's softmax has one more logit, with no value: the host writes
    # it after each core's q tile (SINK, attn_bfp16.cc ATTN_SINKS)
    sinks: bool = False


# a window no prompt reaches, which makes the window mask causal
NO_WINDOW = 1 << 20


class Config(NamedTuple):
    attn: dict  # group name -> Attn
    act: str = "gelu"  # the GEMM's activation drain, f32_to_bf16_<act>_mn
    # attention op name -> the groups one dispatch drives, splitting the
    # op's heads evenly; by default each group is its own op
    ops: dict = None
    windows: dict = None  # attention op -> sliding window in tokens
    # GEMMs whose weights are MXFP4 blocks as the gpt-oss bundle stores them
    # (wq=2, gemm_bfp16.cc dqmx_bfp16), read where they lie
    mxfp4: bool = False
    # every GEMM's weights are FastFlowLM's Q4_K blocks (wq=3, gemm_bfp16.cc
    # dq4k_bfp16) in the prefill's layout of them (hostops.q4k_prefill); a B
    # packet is then a k half of a block, so the device has no int4 or bf16
    # GEMMs
    q4k: bool = False
    # MoE expert GEMMs as one op over a run of blocks (Experts); see _gemm
    experts: "Experts" = None
    # the GEMM is the row-split one (_gemm_rs, op "r"): a core owns up to
    # RS_MG groups of 16 rows of a 64-column panel, Q4_K or native Q8_0
    # weights; the device then has no "g" or "x" ops
    rs: bool = False
    # the row-split GEMM's columns gcol0 .. gcol0 + gnc - 1 (the other GEMMs
    # take GCOL0, GNC): all eight with no attention on the device
    gcol0: int = GCOL0
    gnc: int = GNC


class Experts(NamedTuple):
    """An "x" op runs one GEMM shape on up to kmax blocks of an expert's rows,
    a block per launch wave. A block is a pair of chunks or one chunk, each
    from its own buffer of cap blocks; its weights are those of expert e of a
    layer, stride rows of B past expert e - 1 (a B row is one column block of
    four Q4_K blocks, or a pair of MXFP4 ones)."""

    kmax: int
    cap: int
    stride: int
    experts: int


def attn_ops(cfg):
    return cfg.ops or {a: (a,) for a in cfg.attn}


def attn_rows(g):
    """q rows of one attention round."""
    return NQT * g.lkp


def attn_qr(g):
    """rounds per head for one chunk."""
    return M // attn_rows(g)


def kv_rec(g):
    """bf16 elements of one K block's record: the K tile, then the V tile,
    both bfp16 (9 bytes per 8 values)."""
    return 2 * g.lkp * g.dh * 9 // 16


def attn_suffix(g):
    """The kernel symbols' and object's suffix of group g."""
    return f"_d{g.dh}" + ("n" if g.noncausal else "") + ("k" if g.sinks else "")


def sum_lanes(dh):
    """Floats the cores keep of each q row's running sum: the eight lanes the
    row sum fills, or one where L1 has no room for eight."""
    return 8 if dh <= 128 else 1


# bf16 elements after a core's q tile holding its head's sink: the logit as
# a score (bf16), then its weight against that score (f32), padded to 64 bytes
SINK = 32


def q_tile(g):
    """bf16 elements of one core's q tile, bfp16, and its sink if any."""
    return g.lkp * g.dh * 9 // 16 + (SINK if g.sinks else 0)


def _gemm(
    wave, A, B, C, k, act, wq, pair, rounds, kern, puts, rtps, mx, q4, ncb, blk=None
):
    """wq: 0 bf16 weights, 1 int4, 2 MXFP4 (a device built with mx), 3 Q4_K
    (a device built with q4). An MXFP4 weight is row groups of ncb blocks
    pairs: two 32-row blocks per K step make a packet, which is how the bundle
    lays out a 64-column panel's steps. A Q4_K weight is row groups of ncb
    column blocks of four 32-row blocks: a panel's two blocks of a column
    block are two packets, which cover two K steps.

    blk runs it on a run of expert blocks (Experts), one per launch wave:
    waves below blk["n1"] are pairs, A and C blocks i1 + wave of blk["A"][1]
    and blk["C"][1], the rest single chunks, blocks i0 + wave - n1 of
    blk["A"][0] and blk["C"][0]; the wave's B is blk["e"] rows into B. The
    pair RTPs are picked per wave, so the cores run both kinds."""
    ksteps = k // TK
    P = 1 + pair
    # a Q4_K packet is one k half of a block: a K step is a packet from each
    # of the panel's two blocks
    qb = Q4K_PF_BYTES // 2 if q4 else QB
    zero, mmul, mmul_pkt, cast, cast_act, dq, dqmx, dq4k = kern
    npk = 2 if wq == 0 else 1  # B packets per K step: bfp16 in K halves, else 1
    a_in = air.channel("gAIn", size=[HR])
    b_in = air.channel("gBIn", size=[GNC])
    a2l1 = air.channel("gA2L1", size=[1, HR], broadcast_shape=[GNC, HR])
    b2l1 = air.channel("gB2L1", size=[GNC, 1], broadcast_shape=[GNC, HR])
    c2l2 = air.channel("gC2L2", size=[GNC, HR])
    c_out = air.channel("gCOut", size=[GNC])

    def a_whole(ty, P):
        return (
            A[ty : ty + 1, 0:ksteps, 0:P, 0:A_BFP]
            .reshape(ksteps * P * A_BFP)
            .broadcast_to(rounds, ksteps * P * A_BFP)
        )

    def c_whole(tx, P):
        return C.reshape(P, M, rounds, GNC, TN)[0:P, 0:M, 0:rounds, tx, 0:TN].transpose(
            2, 0, 1, 3, 4
        )

    def blocks():
        """Block i of each kind's A and C buffers: {pair: (a_of, c_of)}."""
        n1, i1, i0 = blk["n1"], blk["i1"], blk["i0"]
        return {
            q: (
                lambda ty, P, Ab=blk["A"][q], ib=ib: Ab[
                    ib, ty : ty + 1, 0:ksteps, 0:P, 0:A_BFP
                ].broadcast_to(rounds, 1, 1, ksteps, P, A_BFP),
                lambda tx, P, Cb=blk["C"][q], ib=ib: Cb[
                    ib, 0:P, 0:M, 0:rounds, tx, 0:TN
                ].transpose(0, 3, 1, 2, 4, 5),
            )
            for q, ib in ((1, i1 + wave), (0, i0 + wave - n1))
        }

    def shim():
        if blk is None:
            feeds(a_whole, P, 0)
            return
        bl = blocks()
        with ops.branch(blk["pair"]) as arm:
            feeds(bl[1][0], 2, blk["e"])
        with arm.otherwise():
            feeds(bl[0][0], 1, blk["e"])

    def drain():
        """C, after the segment: a get waits for what the segment sends."""
        if blk is None:
            drains(c_whole, P)
            return
        bl = blocks()
        with ops.branch(blk["pair"]) as arm:
            drains(bl[1][1], 2)
        with arm.otherwise():
            drains(bl[0][1], 1)

    def drains(c_of, P):
        for tx in range(GNC):
            c_out.get(c_of(tx, P), indices=[tx])

    def feeds(a_of, P, b0):
        """A and B of one block: a_of(ty, P) is its A put, b0 its weights'
        first row of B."""
        L = ksteps * qb * npk
        for ty in range(HR):
            a_in.put(a_of(ty, P), indices=[ty])
        # One put per round and column, so a packet's start goes in the
        # buffer offset: as a BD stride, GNC packets of a long K overflow
        # the shim BD's stride field.
        if wq == 2:
            # panel p is half p % 2 of row group p // 2, its K steps a block
            # pair apart; the steps past ncb read the next group's, against
            # A's zero columns
            for r in range(rounds):
                for tx in range(GNC):
                    p = r * GNC + tx
                    g0 = b0 + p // 2 * ncb
                    h = p % 2
                    b_in.put(B[g0 : g0 + ksteps, h : h + 1, 0:QB], indices=[tx])
        elif wq == 3:
            # panel p is block pair p % 2 of row group p // 2, its K steps
            # (a k half of each block) one run of bytes
            for r in range(rounds):
                for tx in range(GNC):
                    p = r * GNC + tx
                    g0 = b0 + p // 2 * ncb
                    s = p % 2
                    b_in.put(
                        B[g0 : g0 + ksteps // 2, s : s + 1, 0:2, 0:2, 0:qb],
                        indices=[tx],
                    )
        else:
            assert blk is None, "expert blocks take Q4_K or MXFP4 weights"
            Bp = B.reshape(rounds * GNC, L)
            for r in range(rounds):
                for tx in range(GNC):
                    i = r * GNC + tx
                    b_in.put(Bp[i : i + 1, 0:L], indices=[tx])

    puts.append((shim, drain))
    # computed in the launch, so the segment body does not depend on the shape
    w4, wb, wm = (int(wq == v) for v in (1, 0, 2))

    def by_pair(f):
        """The RTP f(pair); with blk, f(1) on a pair's wave, f(0) on a single
        chunk's."""
        if blk is None:
            return air.rtp(wave * 0 + f(pair))
        from air.dialects import arith
        from air.ir import IntegerType

        i32_t = IntegerType.get_signless(32)
        v1, v0 = (arith.ConstantOp(i32_t, f(q)).result for q in (1, 0))
        return air.rtp(arith.select(blk["pair"].materialize(), v1, v0))

    kq = by_pair(lambda q: (ksteps // 4) * w4 * (1 - q))
    kp = by_pair(lambda q: (ksteps // 2) * w4 * q)
    kb = by_pair(lambda q: (ksteps // 4) * wb * (1 - q))
    kbp = by_pair(lambda q: (ksteps // 2) * wb * q)
    nr = air.rtp(wave * 0 + rounds)
    actp = air.rtp(wave * 0 + act)
    plain = air.rtp(wave * 0 + (1 - act))
    actp2 = by_pair(lambda q: act * q)
    plain2 = by_pair(lambda q: (1 - act) * q)
    rtps += [kq, kp, kb, kbp, nr, actp, plain, actp2, plain2]
    loops = [kq, kp, kb, kbp]
    if mx:
        kmx = by_pair(lambda q: (ksteps // 4) * wm * (1 - q))
        kmxp = by_pair(lambda q: (ksteps // 2) * wm * q)
        rtps += [kmx, kmxp]
        loops += [kmx, kmxp]
    if q4:
        w3 = int(wq == 3)
        k4k = by_pair(lambda q: (ksteps // 4) * w3 * (1 - q))
        k4kp = by_pair(lambda q: (ksteps // 2) * w3 * q)
        rtps += [k4k, k4kp]
        loops += [k4k, k4kp]
    # The memtile's transfers in a wave, each as many as its other ends move:
    # A in pairs of tiles (a K step's P per round), B in pairs of packets
    # (two per K step for bf16 and Q4_K weights, else one), C one chunk of
    # the column's core rows per round and chunk. Each is one loop on its
    # channels, which air-to-aie lowers to the circular BD chain of one trip.
    nbp = 2 if wq in (0, 3) else 1
    assert ksteps * nbp % 2 == 0 and (ksteps % 2 == 0 or pair), (ksteps, wq, pair)
    na = by_pair(lambda q: rounds * ksteps * (1 + q) // 2)
    nb = air.rtp(wave * 0 + rounds * ksteps * nbp // 2)
    nc = by_pair(lambda q: rounds * (1 + q))
    rtps += [na, nb, nc]

    def body(seg):
        a_l2 = [
            [
                air.alloc([A_BFP], i8, scope=seg.private(), column=GCOL0 + ty)
                for _ in range(2)
            ]
            for ty in range(HR)
        ]
        for ty in range(HR):
            for _t in air.sequential(na):
                for pp in range(2):
                    a_in.get(a_l2[ty][pp], indices=[ty])
                for pp in range(2):
                    a2l1.put(a_l2[ty][pp], indices=[0, ty])
        b_l2 = [
            [
                air.alloc([qb], i8, scope=seg.private(), column=GCOL0 + tx)
                for _ in range(2)
            ]
            for tx in range(GNC)
        ]
        c_l2 = [
            air.alloc(
                [HR, TM, TN], bf16, scope=seg.private(), column=GCOL0 + tx, split=False
            )
            for tx in range(GNC)
        ]
        for tx in range(GNC):
            for _t in air.sequential(nb):
                for pp in range(2):
                    b_in.get(b_l2[tx][pp], indices=[tx])
                for pp in range(2):
                    b2l1.put(b_l2[tx][pp], indices=[tx, 0])

        with air.herd(
            [range(GNC), range(HR)],
            name="gemm",
            shape=(GNC, HR),
            link_with=MM_OBJ,
            at=(GCOL0, 2),
            # in the segment's order
            params=[kq, kp, kb, kbp, nr, actp, plain, actp2, plain2, *loops[4:]],
        ) as hd:

            @hd.body
            def _(tx, ty):
                a_l1 = [air.alloc([A_BFP], i8, scope=hd.private()) for _ in range(4)]
                # Q4_K: two buffers of a K step's packets, so the next step's
                # arrive while one is dequantized
                b_l1 = [
                    air.alloc([qb], i8, scope=hd.private())
                    for _ in range(4 if q4 else 2)
                ]
                bdq = air.alloc([B_BFP], i8, scope=hd.private())
                acc = air.alloc([TN // MM, TM // MM, MM, MM], f32, scope=hd.private())
                acc2 = air.alloc([TN // MM, TM // MM, MM, MM], f32, scope=hd.private())
                out = air.alloc([TN // MM, TM // MM, MM, MM], bf16, scope=hd.private())
                for _r in air.sequential(nr):
                    zero(acc)
                    zero(acc2)
                    # int4 and MXFP4 packets are dequantized; bf16 weights
                    # come as bfp16 in two packets per K step; a Q4_K device
                    # has only Q4_K GEMMs. With pair, each K step takes two
                    # chunks' A tiles against one B. Of the loops all but one
                    # are zero-trip, and each trip gets the four A buffers in
                    # the same order, which is the BD chain air-to-aie builds
                    # (#2040).
                    if not q4:
                        for kn, dqf in ((kq, dq), (kmx, dqmx)) if mx else ((kq, dq),):
                            for _k in air.sequential(kn):
                                for i in range(4):
                                    a2l1.get(a_l1[i], indices=[tx, ty])
                                    b2l1.get(b_l1[i % 2], indices=[tx, ty])
                                    dqf(b_l1[i % 2], bdq)
                                    mmul(a_l1[i], bdq, acc)
                        for kn, dqf in ((kp, dq), (kmxp, dqmx)) if mx else ((kp, dq),):
                            for _k in air.sequential(kn):
                                for pp in range(2):
                                    b2l1.get(b_l1[pp], indices=[tx, ty])
                                    dqf(b_l1[pp], bdq)
                                    a2l1.get(a_l1[2 * pp], indices=[tx, ty])
                                    mmul(a_l1[2 * pp], bdq, acc)
                                    a2l1.get(a_l1[2 * pp + 1], indices=[tx, ty])
                                    mmul(a_l1[2 * pp + 1], bdq, acc2)
                    if q4:
                        # a K step's two packets in buffers 0, 1 or 2, 3 in
                        # turn, each trip taking all four in order
                        for _k in air.sequential(k4k):
                            for q in range(4):
                                i = 2 * (q % 2)
                                for pp in range(2):
                                    b2l1.get(b_l1[i + pp], indices=[tx, ty])
                                dq4k(b_l1[i], b_l1[i + 1], bdq)
                                a2l1.get(a_l1[q], indices=[tx, ty])
                                mmul(a_l1[q], bdq, acc)
                        for _k in air.sequential(k4kp):
                            for h in range(2):
                                for pp in range(2):
                                    b2l1.get(b_l1[2 * h + pp], indices=[tx, ty])
                                dq4k(b_l1[2 * h], b_l1[2 * h + 1], bdq)
                                a2l1.get(a_l1[2 * h], indices=[tx, ty])
                                mmul(a_l1[2 * h], bdq, acc)
                                a2l1.get(a_l1[2 * h + 1], indices=[tx, ty])
                                mmul(a_l1[2 * h + 1], bdq, acc2)
                    if not q4:
                        for _k in air.sequential(kb):
                            for i in range(4):
                                a2l1.get(a_l1[i], indices=[tx, ty])
                                for h in range(2):
                                    b2l1.get(b_l1[h], indices=[tx, ty])
                                    mmul_pkt(a_l1[i], b_l1[h], acc, h)
                        for _k in air.sequential(kbp):
                            for pp in range(2):
                                a2l1.get(a_l1[2 * pp], indices=[tx, ty])
                                a2l1.get(a_l1[2 * pp + 1], indices=[tx, ty])
                                for h in range(2):
                                    b2l1.get(b_l1[h], indices=[tx, ty])
                                    mmul_pkt(a_l1[2 * pp], b_l1[h], acc, h)
                                    mmul_pkt(a_l1[2 * pp + 1], b_l1[h], acc2, h)
                    # the activation in the drain when act is set
                    for _a in air.sequential(actp):
                        cast_act(acc, out)
                    for _p in air.sequential(plain):
                        cast(acc, out)
                    c2l2.put(out.transpose(1, 2, 0, 3), indices=[tx, ty])
                    for _a in air.sequential(actp2):
                        cast_act(acc2, out)
                        c2l2.put(out.transpose(1, 2, 0, 3), indices=[tx, ty])
                    for _p in air.sequential(plain2):
                        cast(acc2, out)
                        c2l2.put(out.transpose(1, 2, 0, 3), indices=[tx, ty])

        for tx in range(GNC):
            for _t in air.sequential(nc):
                for ty in range(HR):
                    c2l2.get(c_l2[tx][ty, 0:TM, 0:TN], indices=[tx, ty])
                c_out.put(c_l2[tx], indices=[tx])

    return body


# Row-split GEMM (Config.rs): herd GNC x HR on the GEMM columns (Config.gcol0,
# gnc). Core row ty reads its A from the memtile of column GCOL0 + ty,
# broadcast along the row;
# column tx's weights come through its memtile, broadcast down the column. A
# core owns mg groups of 16 rows (mg <= RS_MG, per runtime sequence) by a
# 64-column panel, so a job is 4 x 16 mg rows and a dequantized K step serves
# 16 mg rows. Every channel is one shim task per job (each further task per
# channel adds dispatch cost, and the runtime sequence's awaits can deadlock
# them):
#   A  [HR][K step][group][AT]: core row ty's rows 16 (ty mg + g) + i,
#      repeated per round
#   W  Q4_K: the prefill's layout of the blocks (hostops.q4k_prefill), column
#      tx reading row groups GNC / 2 r + tx // 2, pair tx % 2; Q8_0: [GNC][round]
#      [K step][4 column pairs][RS_QB] (rs_pack_q8)
#   C  [GNC][round][group][row][16][64] bf16, the memtile's tile order
#      (Engine untiles it)
RS_MG, RS_TG = 8, 16
RS_AT = RS_TG * TK * 9 // 8  # a 16-row bfp16 A tile
RS_QB = Q4K_PF_BYTES // 2  # a weight packet: Q4_K 32 columns or a Q8_0 column pair
RS_Q8P = 2176  # bytes of a Q8_0 column pair's K step
RS_HALF = 2 * 72 * (TK // 8) * 2  # a core's half of a dequantized K step (bfp16)
RS_OBJ = "gemm_rs.o"
FMT_Q4K, FMT_Q8 = 3, 4
# an op's C and A forms: RS_PLAIN C bf16 tiles, A tiles back to back;
# RS_GLU the gate | up GEMM's GLU (gemm_rs.cc rs_glu) written as the down
# GEMM's A, each 576-byte piece (16 rows x 32 k, bfp16) in a 2048-byte slot
# (the C put's size; the rest unread): [HR][K step][group][4 pieces][2048];
# RS_GLU_A the down GEMM reading that A
RS_PLAIN, RS_GLU, RS_GLU_A = 0, 1, 2
RS_SLOT, RS_PIECE = 2048, 576


def rs_nr(cfg):
    """Output columns of one round of cfg's row-split GEMM."""
    return TN * cfg.gnc


def rs_npad(n, cfg):
    return -(-n // rs_nr(cfg)) * rs_nr(cfg)


def _gemm_rs(wave, A, B, C, k, n, fmt, mg, kern, puts, rtps, cfg, form=RS_PLAIN):
    """The row-split GEMM with FastFlowLM's core-pair shared dequant: the
    cores of rows (0, 1) and (2, 3) of a column pair up, each dequantizes
    half of a K step's 64 columns (Q4_K: its packet; Q8_0: its two column
    pairs) into a shared L1 buffer of its own, and both multiply against
    both halves. One single-core herd per core, so each pair's buffers are
    distinct: a core is the only producer of its two buffers (one per step
    slot of a two-step trip) and the only consumer of its partner's, and
    each buffer has one call site per core, which AIR brackets with its
    producer / consumer locks per step (gemm_rs.cc rs_dq, rs_take, rs_mm).
    The column's weights are split by half on the way down (memtile slices
    to two broadcasts), so a core receives only its half. The herd is
    cfg.gnc columns from cfg.gcol0; core row ty's A comes through the memtile
    of column cfg.gcol0 + ty."""
    GCOL0, GNC = cfg.gcol0, cfg.gnc
    assert GNC % 2 == 0 and HR <= GNC and GCOL0 + GNC <= 8, (GCOL0, GNC)
    ks = k // TK
    assert ks % 2 == 0 and n % TN == 0 and 1 <= mg <= RS_MG, (k, n, mg)
    assert fmt == FMT_Q4K or mg % 2 == 0, "Q8_0 takes an even mg"
    assert form != RS_GLU or (n % rs_nr(cfg) == 0 and GNC % 4 == 0), (n, GNC)
    npd = rs_npad(n, cfg)
    rounds = npd // rs_nr(cfg)
    # column tx's panels r GNC + tx below n: its first rnd[tx] rounds; in the
    # rest it only takes the row's A (the row broadcast feeds every column)
    rnd = [len(range(tx, n // TN, GNC)) for tx in range(GNC)]
    zero, dqx, take, mm, cast, skip = kern
    a_in = air.channel("rAIn", size=[HR])
    a2l1 = air.channel("rA2L1", size=[1, HR], broadcast_shape=[GNC, HR])
    b_in = air.channel("rBIn", size=[GNC])
    # half h of a column's K step to its cores of rows h and h + 2
    b2l1 = [
        air.channel(f"rB2L1h{h}", size=[GNC, 1], broadcast_shape=[GNC, 2])
        for h in range(2)
    ]
    c2l2 = air.channel("rC2L2", size=[GNC, HR])
    c_out = air.channel("rCOut", size=[GNC])

    def shim():
        # weights, then A (C after the segment): each a single task per channel
        if fmt == FMT_Q4K:
            ncb = k // Q4K_COLS
            Bv = B.reshape(rounds, GNC // 2, ncb, 2, 2 * 2 * RS_QB)
            for tx in range(GNC):
                if not rnd[tx]:  # no panel in this column: its cores take only A
                    continue
                g, pr = tx // 2, tx % 2
                b_in.put(
                    Bv[0 : rnd[tx], g : g + 1, 0:ncb, pr : pr + 1, 0 : 4 * RS_QB],
                    indices=[tx],
                )
        else:
            L = ks * 4 * RS_QB
            for tx in range(GNC):
                if rnd[tx]:
                    b_in.put(B[tx : tx + 1, 0 : rnd[tx] * L], indices=[tx])
        L = ks * mg * RS_AT
        for ty in range(HR):
            if form == RS_GLU_A:  # the pieces of each A tile, in their slots
                q = ks * mg * 4
                v = A.reshape(HR, q, RS_SLOT)[ty : ty + 1, 0:q, 0:RS_PIECE]
                a_in.put(v.broadcast_to(rounds, q, RS_PIECE), indices=[ty])
            else:
                a_in.put(A[ty : ty + 1, 0:L].broadcast_to(rounds, L), indices=[ty])

    def drain():
        # after the segment: a get waits for what the segment sends
        L = mg * HR * RS_TG * TN
        for tx in range(GNC):
            if not rnd[tx]:
                continue
            if form == RS_GLU:
                # panel r GNC + tx: the down's K step r GNC / 4 + tx // 4,
                # piece tx % 4; the memtile sends [round][group][core row]
                sl = RS_SLOT // 2
                v = C.reshape(HR, rounds, GNC // 4, mg, 4, sl)
                v = v[0:HR, 0:rounds, tx // 4, 0:mg, tx % 4, 0:sl]
                # (HR, rounds, 1, mg, 1, sl) -> [round][group][core row]
                c_out.get(v.transpose(1, 3, 0, 2, 4, 5), indices=[tx])
            else:
                c_out.get(C[tx : tx + 1, 0 : rnd[tx] * L], indices=[tx])

    puts.append((shim, drain))
    q8 = int(fmt == FMT_Q8)
    # a trip takes two weight units: Q4_K two K steps, Q8_0 one
    ktr = air.rtp(wave * 0 + (ks if q8 else ks // 2))
    nrs = [air.rtp(wave * 0 + rnd[tx]) for tx in range(GNC)]
    nas = [air.rtp(wave * 0 + rounds - rnd[tx]) for tx in range(GNC)]
    mgh = air.rtp(wave * 0 + mg // 2)
    mgh1 = air.rtp(wave * 0 + (0 if q8 else mg // 2))
    mgp = air.rtp(wave * 0 + mg)
    mgl = air.rtp(wave * 0 + mg - 1)
    odd = air.rtp(wave * 0 + mg % 2)
    q8f = air.rtp(wave * 0 + q8)
    gluf = air.rtp(wave * 0 + int(form == RS_GLU))
    params = [mgh, mgh1, mgp, mgl, odd, ktr, q8f, gluf]
    rtps += params + nrs + nas

    def core(tx, ty, mine, theirs):
        h_ = ty % 2
        with air.herd(
            [range(1), range(1)],
            name=f"gemm{tx}_{ty}",
            shape=(1, 1),
            link_with=RS_OBJ,
            at=(GCOL0 + tx, 2 + ty),
            params=params + [nrs[tx], nas[tx]],
        ) as hd:

            @hd.body
            def _(_x, _y):
                a_l1 = [air.alloc([RS_AT], i8, scope=hd.private()) for _ in range(2)]
                b_l1 = [air.alloc([RS_QB], i8, scope=hd.private()) for _ in range(2)]
                acc = air.alloc([RS_MG * RS_TG * TN], f32, scope=hd.private())
                out = air.alloc(
                    [TN // MM, RS_TG // MM, MM, MM], bf16, scope=hd.private()
                )

                def half(slot):
                    dqx(b_l1[0], b_l1[1], mine[slot], slot, q8f)
                    # the partner's half, read in place by rs_mm (out: a
                    # last memref, so AIR counts the buffer as read)
                    take(theirs[slot], out, slot)

                def mul(buf, g, off, slot):
                    mm(buf, acc, g, off, h_, slot)

                nr, na = nrs[tx], nas[tx]
                for _r in air.sequential(nr):
                    zero(acc, mgp)
                    # Every get unconditional or alternating a0, a1 / b0,
                    # b1 in program order (the BD chain air-to-aie builds
                    # follows it, zero-trip loops included). Odd mg's tails
                    # are branches in the K loop, which moves both A
                    # buffers: they rotate for any mg and share one lock
                    # pair (a loop taking one of them alone would not). A
                    # Q8_0 trip's slot 1 is a no-op.
                    for _k in air.sequential(ktr):
                        for pp in range(2):
                            b2l1[h_].get(b_l1[pp], indices=[tx, ty // 2])
                        half(0)
                        for t in air.sequential(mgh):
                            for h in range(2):
                                a2l1.get(a_l1[h], indices=[tx, ty])
                                mul(a_l1[h], t * 2 + h, 0, 0)
                        with air.ops.branch(odd.as_index() == 1):
                            a2l1.get(a_l1[0], indices=[tx, ty])
                            mul(a_l1[0], 0, mgl, 0)
                        half(1)
                        with air.ops.branch(odd.as_index() == 1):
                            a2l1.get(a_l1[1], indices=[tx, ty])
                            mul(a_l1[1], 0, 0, 1)
                        for t in air.sequential(mgh1):
                            for h in range(2):
                                a2l1.get(a_l1[h], indices=[tx, ty])
                                mul(a_l1[h], t * 2 + h, odd, 1)
                    for g in air.sequential(mgp):
                        cast(acc, out, g, gluf)
                        c2l2.put(out.transpose(1, 2, 0, 3), indices=[tx, ty])
                # rounds with no panel of this column: the row's A only, its
                # gets in the full rounds' order (the BD chain), each used
                for _r in air.sequential(na):
                    for _k in air.sequential(ktr):
                        for t in air.sequential(mgh):
                            for h in range(2):
                                a2l1.get(a_l1[h], indices=[tx, ty])
                                skip(a_l1[h])
                        with air.ops.branch(odd.as_index() == 1):
                            a2l1.get(a_l1[0], indices=[tx, ty])
                            skip(a_l1[0])
                        with air.ops.branch(odd.as_index() == 1):
                            a2l1.get(a_l1[1], indices=[tx, ty])
                            skip(a_l1[1])
                        for t in air.sequential(mgh1):
                            for h in range(2):
                                a2l1.get(a_l1[h], indices=[tx, ty])
                                skip(a_l1[h])

    def body(seg):
        for ty in range(HR):
            a_l2 = [
                air.alloc([RS_AT], i8, scope=seg.private(), column=GCOL0 + ty)
                for _ in range(2)
            ]
            for pp in range(2):
                a_in.get(a_l2[pp], indices=[ty])
            for pp in range(2):
                a2l1.put(a_l2[pp], indices=[0, ty])
        for tx in range(GNC):
            b_l2 = [
                air.alloc(
                    [2 * RS_QB], i8, scope=seg.private(), column=GCOL0 + tx, split=False
                )
                for _ in range(2)
            ]
            for pp in range(2):
                b_in.get(b_l2[pp], indices=[tx])
            for pp in range(2):
                for h in range(2):
                    b2l1[h].put(b_l2[pp][h * RS_QB : (h + 1) * RS_QB], indices=[tx, 0])
            c_l2 = air.alloc(
                [HR, RS_TG * TN],
                bf16,
                scope=seg.private(),
                column=GCOL0 + tx,
                split=False,
            )
            for ty in range(HR):
                c2l2.get(c_l2[ty : ty + 1, 0 : RS_TG * TN], indices=[tx, ty])
            c_out.put(c_l2, indices=[tx])
        # [column][row][step slot]: a core's half; the owner tile of a pair's
        # four is one of its cores (air-to-aie)
        sh = [
            [
                [air.alloc([RS_HALF], i8, scope=seg.shared()) for _ in range(2)]
                for _ in range(HR)
            ]
            for _ in range(GNC)
        ]
        for tx in range(GNC):
            for ty in range(HR):
                core(tx, ty, sh[tx][ty], sh[tx][ty ^ 1])

    return body


def rs_tensors(k, npd, fmt, mg, cfg, form=RS_PLAIN):
    """A, weights and C of a row-split op, made in the kernel's argument
    order (a tensor is a func argument in the order it is made)."""
    GNC = cfg.gnc
    ks, rounds = k // TK, npd // rs_nr(cfg)
    if fmt == FMT_Q4K:
        bshape = [rounds * GNC // 2 * (k // Q4K_COLS), 2, 4 * RS_QB]
    else:
        bshape = [GNC, rounds * ks * 4 * RS_QB]
    if form == RS_GLU_A:
        a = air.tensor([HR, ks * mg * 4 * RS_SLOT], i8)
    else:
        a = air.tensor([HR, ks * mg * RS_AT], i8)
    b = air.tensor(bshape, i8)
    if form == RS_GLU:  # the down's A: K steps of 4 pieces, 128 channels
        c = air.tensor([HR * rounds * GNC // 4 * mg * 4 * RS_SLOT // 2], bf16)
    else:
        c = air.tensor([GNC, rounds * mg * HR * RS_TG * TN], bf16)
    return a, b, c


def _rtp(wave, v):
    """An RTP from a build-time int, or from a run-time scalar argument."""
    return air.rtp(wave * 0 + v if isinstance(v, int) else v.value)


def _kv_put(kvin, KV, g, nkv, rounds):
    """nkv: an int, or a run-time scalar."""
    if not isinstance(nkv, int):
        return _kv_put_runtime(kvin, KV, g, nkv, rounds)
    n = nkv * kv_rec(g)
    if g.kv_heads == 1:
        kvin.put(KV[0:n].broadcast_to(rounds, n))
    else:
        # rounds walk the heads kv-head-major: each KV head's records
        # repeat for its group's rounds. Each head is its own put, so its
        # start goes in the buffer offset: as a BD stride, max_blocks
        # records overflow the shim BD's stride field at long max_len.
        h, span = g.kv_heads, g.max_blocks * kv_rec(g)
        for i in range(h):
            kvin.put(KV[i * span : i * span + n].broadcast_to(rounds // h, n))


def _kv_put_runtime(kvin, KV, g, nkv, rounds):
    """KV put where nkv is a run-time scalar: one shim transfer of nkv records
    per KV head, repeated `rounds` times. Built with ChannelPut directly since
    air.api slices only take static sizes."""
    from air.dialects.air import ChannelPut
    from air.dialects.arith import ConstantOp, IndexCastOp, MulIOp
    from air.ir import IndexType, IntegerAttr

    idx = IndexType.get()
    c = lambda v: ConstantOp(idx, IntegerAttr.get(idx, v)).result  # noqa: E731
    n = MulIOp(IndexCastOp(idx, nkv.value).result, c(kv_rec(g))).result
    h = g.kv_heads
    span = g.max_blocks * kv_rec(g)
    kvin._declare()
    if rounds // h > 1:
        ChannelPut(
            kvin.name,
            KV.value,
            offsets=[c(0), c(0), c(0)],
            sizes=[c(h), c(rounds // h), n],
            strides=[c(span), c(0), c(1)],
            indices=kvin._indices(None, "put"),
        )
        return
    # Without GQA each head is read once. A run-time size needs a contiguous
    # transfer or a repeat around it (airrt-to-npu), so a put per head.
    for i in range(h):
        ChannelPut(
            kvin.name,
            KV.value,
            offsets=[c(i * span)],
            sizes=[n],
            strides=[c(1)],
            indices=kvin._indices(None, "put"),
        )


def _attention(name, gs, wave, puts, externs, rtps):
    """Attention on one column, one head per round, the column's cores
    splitting the round's q rows. gs: per group on the column (g, Q, KV, O,
    nkv, q0, k0, win, rounds); the cores run each group's rounds in turn, so
    groups of different ops share the column. The cores read nkv K blocks
    starting at block k0, two at a time; the chunk's first q block is q0 and
    the window win // lkp blocks. All are RTPs, nkv, q0 and k0 taken from the
    groups that have rounds. q, K and V arrive as bfp16 and the output goes
    back in the cores' 8x8 tile order, so the column's data movement is the
    same for every group on it."""
    g0 = gs[0][0]
    col = g0.col
    qt, kt, ot = q_tile(g0), kv_rec(g0) // 2, g0.lkp * g0.dh
    for g, *_ in gs:
        assert (q_tile(g), kv_rec(g) // 2, g.lkp * g.dh) == (qt, kt, ot), gs
    tqm = max(g.lkp for g, *_ in gs)
    lanes = max(sum_lanes(g.dh) for g, *_ in gs)
    lead = next((a for a in gs if a[-1]), gs[0])
    nkv, q0, k0 = lead[4:7]

    qin = air.channel(f"{name}QIn", size=[1])
    q2l1 = air.channel(f"{name}Q2L1", size=[NQT])
    kvin = air.channel(f"{name}KVIn", size=[1])
    kv2l1 = air.channel(f"{name}KV2L1", size=[1, 1], broadcast_shape=[1, NQT])
    gp2l2 = air.channel(f"{name}Gp2L2", size=[NQT])
    gpout = air.channel(f"{name}GpOut", size=[1])

    def shim(g, Q, KV, nkv, rounds):
        # Q, O: a group's own tensor, or (shared tensor, its offset)
        Q, qo = Q if isinstance(Q, tuple) else (Q, 0)
        qin.put(Q[qo : qo + rounds * NQT * qt])
        _kv_put(kvin, KV, g, nkv, rounds)

    def drain(O, rounds):
        O, oo = O if isinstance(O, tuple) else (O, 0)
        # after the segment: a get waits for what the segment sends
        gpout.get(O[oo : oo + rounds * NQT * ot])

    for g, Q, KV, O, n, _, _, _, rounds in gs:
        if rounds:
            puts.append(
                (
                    lambda a=(g, Q, KV, n, rounds): shim(*a),
                    lambda a=(O, rounds): drain(*a),
                )
            )
    if isinstance(nkv, int):
        assert nkv % 2 == 0, nkv
        nk2 = air.rtp(wave * 0 + nkv // 2)
    else:  # the host passes an even nkv
        from air.dialects.arith import ConstantOp, ShRUIOp
        from air.ir import IntegerAttr, IntegerType

        one = ConstantOp(
            IntegerType.get_signless(32),
            IntegerAttr.get(IntegerType.get_signless(32), 1),
        ).result
        nk2 = air.rtp(ShRUIOp(nkv.value, one).result)
    qb0 = _rtp(wave, q0)
    kb0 = _rtp(wave, k0)
    params = [nk2, qb0, kb0]
    loops = []
    for g, *_, win, rounds in gs:
        nr = air.rtp(wave * 0 + rounds)
        # noncausal: the key count in tokens, else the window in blocks
        wb = _rtp(wave, win) if g.noncausal else air.rtp(wave * 0 + win // g.lkp)
        params += [nr, wb]
        suf = attn_suffix(g)
        obj = f"attn_bfp16{suf}.o"

        def ext(f, suf=suf, obj=obj, **kw):
            # groups sharing a head_dim share the kernel symbols
            if f + suf not in externs:
                externs[f + suf] = air.extern(f + suf, link_with=obj, **kw)
            return externs[f + suf]

        fns = (
            ext("attn_init"),
            ext("attn_blk", scalars=[i32, i32, i32]),
            ext("attn_fin"),
        )
        loops.append((g, nr, wb, fns))
    rtps += params

    def body(seg):
        q_l2 = air.alloc([NQT * qt], bf16, scope=seg.private(), column=col, split=False)
        k_l2 = air.alloc([kt], bf16, scope=seg.private(), column=col)
        v_l2 = air.alloc([kt], bf16, scope=seg.private(), column=col)
        gp_l2 = air.alloc(
            [NQT * ot], bf16, scope=seg.private(), column=col, split=False
        )
        qin.get(q_l2)
        for r in range(NQT):
            q2l1.put(q_l2[r * qt : r * qt + qt], indices=[r])
        for t in (k_l2, v_l2):
            kvin.get(t)
            kv2l1.put(t, indices=[0, 0])

        with air.herd(
            [range(1), range(NQT)],
            name=f"{name}attn",
            shape=(1, NQT),
            at=(col, 2),
            params=params,
        ) as h:

            @h.body
            def _(tx, ty):
                q_bfp = air.alloc([qt], bf16, scope=h.private())
                # two K/V buffers, so a block's DMA overlaps the previous
                # block's compute
                k_l1 = [air.alloc([kt], bf16, scope=h.private()) for _ in "01"]
                v_l1 = [air.alloc([kt], bf16, scope=h.private()) for _ in "01"]
                gp = air.alloc([ot], bf16, scope=h.private())
                # the running max, padded to 64 bytes, then the running sums
                ml = air.alloc(
                    [-(-tqm // 32) * 16 + tqm * lanes], f32, scope=h.private()
                )
                for g, nr, wb, (init, blk_fn, fin) in loops:
                    QR = attn_qr(g)
                    # q block from the round index: a per-core counter updated
                    # in this loop crashes air-fuse-alloc-dealloc (#2041)
                    for r in air.sequential(nr):
                        if g.sinks:
                            # the sink comes with q and starts the softmax
                            q2l1.get(q_bfp, indices=[ty])
                            init(gp, ml, q_bfp)
                            qb = qb0 + (r % QR) * NQT + ty
                        else:
                            init(gp, ml)
                            qb = qb0 + (r % QR) * NQT + ty
                            q2l1.get(q_bfp, indices=[ty])
                        for blk in air.sequential(nk2):
                            for pp in range(2):
                                kv2l1.get(k_l1[pp], indices=[tx, ty])
                                kv2l1.get(v_l1[pp], indices=[tx, ty])
                                kb = kb0 + blk * 2 + pp
                                blk_fn(q_bfp, k_l1[pp], v_l1[pp], gp, ml, qb, kb, wb)
                        fin(gp, ml)
                        gp2l2.put(gp, indices=[ty])

        for r in range(NQT):
            gp2l2.get(gp_l2[r * ot : (r + 1) * ot], indices=[r])
        gpout.put(gp_l2)

    return body


def attn_shared(cfg):
    """Whether cfg's attention groups share one q and one o buffer (each its
    slice of them, in config order) and keep a KV buffer each: when three
    buffers a group do not fit the device's ARG_BUFS."""
    return 3 + 3 * len(cfg.attn) > ARG_BUFS


def attn_slots(cfg):
    """Per attention group its (q, KV, o) host-buffer argument, after the
    GEMM's three: three of its own, or with attn_shared the shared q, its KV
    and the shared o."""
    names = list(cfg.attn)
    if not attn_shared(cfg):
        return {a: (3 + 3 * i, 4 + 3 * i, 5 + 3 * i) for i, a in enumerate(names)}
    n = len(names)
    return {a: (3, 4 + i, 4 + n) for i, a in enumerate(names)}


def _kv_tensor(g, nkv):
    if g.kv_heads == 1:
        return air.tensor([nkv * kv_rec(g)], bf16)
    return air.tensor([g.kv_heads * g.max_blocks * kv_rec(g)], bf16)


def build(cfg, op, *shape, name="fused_prefill", own=False):
    """The module for one op; the other groups get minimal shapes.

    op 'r': (k, n, fmt, mg, form), the row-split GEMM (Config.rs, _gemm_rs)
            of width n (padded to rs_nr(cfg)) on 64 mg rows, fmt FMT_Q4K or
            FMT_Q8, its A and C in form (RS_PLAIN, RS_GLU, RS_GLU_A)
    op 'g': (k, n, act, wq, pair), C[128 p, n] = A[128 p, k] @ W for p chunks
            (2 with pair, else 1), with the activation drain if act and int4
            weight packets if wq is 1, MXFP4 row groups of k / 128 block
            pairs if 2 (cfg.mxfp4), bf16 if 0
    op 'x': (k, n, act, wq), the 'g' GEMM on a run of up to
            cfg.experts.kmax expert blocks, its block count and choice at
            run time: scalars nb (blocks), n1 (of them pairs, first), i1
            and i0 (the first pair's and single chunk's block in their
            buffers) and e0 ... (each block's expert); wq is 2 or 3
    op <attention op>: (heads, nkv, q0, k0), attention for one chunk; a
            noncausal op's keys are its nkv blocks, and with own it takes
            the key count as a fourth run-time scalar nk

    With own, the segment holds only the op's own groups: the device is then
    the union of every op's segment @seg (see air-to-aie), and the op's func
    drives only its groups' columns.
    """
    xb = op == "x"
    if xb:
        op = "g"
        shape = (*shape, 0)
    # the row-split GEMM: op "r" (k, n_pad, fmt, mg); a device with it has
    # no "g" ops
    assert (op != "g") or not cfg.rs, "a Config.rs device takes op 'r'"
    assert cfg.rs or (cfg.gcol0, cfg.gnc) == (GCOL0, GNC), "only 'r' moves"
    rs = dict(k=2 * TK, n=NR, fmt=FMT_Q4K, mg=1, form=RS_PLAIN)
    if op == "r":
        assert cfg.rs and cfg.q4k
        rs.update(zip(("k", "n", "fmt", "mg", "form"), shape))
        op = "g"
        shape = (rs["k"], -(-rs["n"] // NR) * NR, 0, 3, 0)
    drive = ({"g"} if op == "g" else set(attn_ops(cfg)[op])) if own else None
    # with own, an attention op takes (nkv, q0, k0) at run time
    runtime = own and op != "g"
    g = dict(k=4 * TK, n=NR, act=0, wq=3 if cfg.q4k else 1, pair=0, rounds=1, ncb=0)
    at = {
        a: dict(
            nkv=2,
            q0=0,
            k0=0,
            win=NO_WINDOW,
            rounds=0,
        )
        for a, ga in cfg.attn.items()
    }
    if op == "g":
        k, n, act, wq, pair = shape
        assert n % NR == 0, n
        assert wq != 2 or (cfg.mxfp4 and k % TK == 0), (k, wq)
        assert (wq == 3) == cfg.q4k and (wq != 3 or k % Q4K_COLS == 0), (k, wq)
        ncb = k // (Q4K_COLS if wq == 3 else TK)
        g.update(k=k_pad(k), n=n, act=act, wq=wq, pair=pair, rounds=n // NR, ncb=ncb)
    else:
        heads, nkv, q0, k0 = shape
        groups = attn_ops(cfg)[op]
        hg = heads // len(groups)
        for a in groups:
            ga = cfg.attn[a]
            assert hg * len(groups) == heads and hg % ga.kv_heads == 0, (heads, ga)
            win = (cfg.windows or {}).get(op) or NO_WINDOW
            if ga.noncausal:
                win = nkv * ga.lkp
            at[a].update(nkv=nkv, q0=q0, k0=k0, win=win, rounds=hg * attn_qr(ga))

    if cfg.rs:
        kern_rs = (
            air.extern("rs_zero", link_with=RS_OBJ, scalars=[i32]),
            air.extern("rs_dq", link_with=RS_OBJ, scalars=[i32, i32]),
            air.extern("rs_take", link_with=RS_OBJ, scalars=[i32]),
            air.extern("rs_mm", link_with=RS_OBJ, scalars=[i32, i32, i32, i32]),
            air.extern("rs_cast", link_with=RS_OBJ, scalars=[i32, i32]),
            air.extern("rs_skip", link_with=RS_OBJ),
        )
        gt = rs_tensors(
            rs["k"], rs_npad(rs["n"], cfg), rs["fmt"], rs["mg"], cfg, rs["form"]
        )
    mm = [
        air.extern(f"{f}{MM_SUF}", link_with=MM_OBJ)
        for f in ("zero_f32_mn", "f32_to_bf16_mn", f"f32_to_bf16_{cfg.act}_mn")
    ]
    kern = (
        mm[0],
        air.extern("mm_bfp16", link_with=GEMM_OBJ),
        air.extern("mm_bfp16_pkt", link_with=GEMM_OBJ, scalars=[i32]),
        mm[1],
        mm[2],
        air.extern("dq4_bfp16", link_with=GEMM_OBJ),
        air.extern("dqmx_bfp16", link_with=GEMM_OBJ) if cfg.mxfp4 else None,
        (air.extern("dq4k_bfp16", link_with=GEMM_OBJ) if cfg.q4k else None),
    )
    if g["wq"] == 2:
        assert QB == 2 * 2560, QB  # a packet is two MXFP4 blocks of 32 x 128
        # block pairs [group * ncb + step][2 halves], up to the last group's
        # K steps, which read past its ncb
        bshape = [(g["n"] // (2 * TN) - 1) * g["ncb"] + g["k"] // TK, 2, QB]
    elif g["wq"] == 3:
        # [group * ncb + column block][4 blocks], up to the last panel's
        # column blocks, which read past its group when k was padded
        bshape = [(g["n"] // (2 * TN) - 1) * g["ncb"] + g["k"] // (2 * TK)]
        bshape += [2, 2, 2, Q4K_PF_BYTES // 2]  # [pair][k half][block][packet]
    else:
        bshape = [g["n"] // TN, g["k"] // TK * (2 if g["wq"] == 0 else 1), QB]
    # declared in the kernel's argument order
    if xb:
        # pair and single blocks [cap] each, B a layer's experts
        ex = cfg.experts
        assert ex and g["wq"] in (2, 3), (ex, g["wq"])
        bshape[0] += (ex.experts - 1) * ex.stride

        def a_blocks(q):
            return air.tensor([ex.cap, HR, g["k"] // TK, 1 + q, A_BFP], i8)

        def c_blocks(q):
            return air.tensor([ex.cap, 1 + q, M, g["rounds"], GNC, TN], bf16)

        # in argument order: the pairs' A, B, the pairs' C, then the singles'
        gt = (a_blocks(1), air.tensor(bshape, i8), c_blocks(1))
        ab, cb = [a_blocks(0), gt[0]], [c_blocks(0), gt[2]]
    elif not cfg.rs:
        gt = (
            air.tensor([HR, g["k"] // TK, 1 + g["pair"], A_BFP], i8),
            air.tensor(bshape, i8),
            air.tensor([(1 + g["pair"]) * M, g["n"]], bf16),
        )
    att = {}
    sizes = {}
    for a, ga in cfg.attn.items():
        nr = max(1, at[a]["rounds"])
        sizes[a] = (nr * NQT * q_tile(ga), nr * attn_rows(ga) * ga.dh)
    if attn_shared(cfg):
        # one q and one o for every group (its slice), declared in argument
        # order around the groups' KV buffers (attn_slots)
        qs, os_ = set(v[0] for v in sizes.values()), set(v[1] for v in sizes.values())
        assert len(qs) == 1 and len(os_) == 1, sizes
        (q,), (o,) = qs, os_
        Qs = air.tensor([len(sizes) * q], bf16)
        kvs = {
            a: _kv_tensor(ga, KV_CAP // ga.lkp if runtime else at[a]["nkv"])
            for a, ga in cfg.attn.items()
        }
        Os = air.tensor([len(sizes) * o], bf16)
        for i, a in enumerate(cfg.attn):
            att[a] = ((Qs, i * q), kvs[a], (Os, i * o))
    for a, ga in cfg.attn.items():
        if a in att:
            continue
        q, o = sizes[a]
        att[a] = (
            air.tensor([q], bf16),
            _kv_tensor(ga, KV_CAP // ga.lkp if runtime else at[a]["nkv"]),
            air.tensor([o], bf16),
        )
    cols = {}
    for a, ga in cfg.attn.items():
        cols.setdefault(ga.col, []).append(a)
    if runtime:
        names = ("nkv", "q0", "k0")
        if any(cfg.attn[a].noncausal for a in drive):
            names += ("nk",)
        scalars = {n: air.tensor([], i32, name=n) for n in names}
        for a in drive:
            at[a].update({k: scalars[k] for k in ("nkv", "q0", "k0")})
            if cfg.attn[a].noncausal:
                at[a]["win"] = scalars["nk"]

    if xb:
        sc = {
            v: air.tensor([], i32, name=v)
            for v in ("nb", "n1", "i1", "i0", *(f"e{i}" for i in range(ex.kmax)))
        }
    with air.launch(
        repeat=sc["nb"] if xb else 1,
        name=name,
        attrs=["air.preserve_shim_dma_order"],
    ) as lch:

        @lch.body
        def _(wave):
            puts, externs, rtps = [], {}, []
            bodies = []
            blk = None
            if xb:
                from air.api._index import coerce_index

                es = [sc[f"e{i}"] for i in range(ex.kmax)]
                blk = dict(
                    A=ab,
                    C=cb,
                    n1=coerce_index(sc["n1"]),
                    i1=coerce_index(sc["i1"]),
                    i0=coerce_index(sc["i0"]),
                    pair=wave < coerce_index(sc["n1"]),
                    e=ops.switch(
                        wave,
                        [lambda t=t: coerce_index(t) * ex.stride for t in es],
                    ).as_index(),
                )
            if cfg.rs and (drive is None or "g" in drive):
                bodies.append(
                    _gemm_rs(
                        wave,
                        *gt,
                        rs["k"],
                        rs["n"],
                        rs["fmt"],
                        rs["mg"],
                        kern_rs,
                        puts,
                        rtps,
                        cfg,
                        rs["form"],
                    )
                )
            elif drive is None or "g" in drive:
                bodies.append(
                    _gemm(
                        wave,
                        *gt,
                        g["k"],
                        g["act"],
                        g["wq"],
                        g["pair"],
                        g["rounds"],
                        kern,
                        puts,
                        rtps,
                        cfg.mxfp4,
                        cfg.q4k,
                        g["ncb"],
                        blk,
                    )
                )
            for names in cols.values():
                if drive is not None and not drive & set(names):
                    continue
                gs = [
                    (cfg.attn[a], *att[a])
                    + tuple(at[a][k] for k in ("nkv", "q0", "k0", "win", "rounds"))
                    for a in names
                ]
                bodies.append(_attention("".join(names), gs, wave, puts, externs, rtps))
            # Each op's puts, its segment, then its gets: the ops run in
            # order, so a get before the segment would wait for data the
            # segment has not started to send.
            for feed, _ in puts:
                feed()
            with air.segment(name="seg", params=rtps) as seg:

                @seg.body
                def _():
                    for b in bodies:
                        b(seg)

            for _, drain in puts:
                drain()

    return lch

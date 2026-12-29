# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""bfp16 x bfp16 -> bf16 GEMM whose K and N are run-time arguments, M and N runs of dispatches: one build, one
instruction stream, every shape up to the buffers'.

The design is bfp16_generated_asm's (a 4 x 8 herd, B held in the memtiles per column group, columns staggered, the
generated microkernel), built once for a chunk of M rows, the largest K, and a chunk of N columns. Each dispatch passes
the K steps KS (K / 64), its column groups GN (N / (8 tn), at most the chunk's), and where its piece of the problem
starts: the first row group MR (in 4 tm rows) and the first column group NB. An M or N of several chunks is that many
dispatches:

  - the cores loop over (KS // 2) * 2 K steps: even by construction, so AIR still double-buffers A and B in L1;
  - a memtile's held B chunks take run-time lengths (KS split in nch chunks). Their DMA channels are host chains:
    the host writes each channel's chain in every dispatch, with its lengths and repeat counts, and starts it;
  - the DDR side is one run-time loop over the dispatch's column groups, each trip moving what that window of passes
    needs: the next B group of every column, the window's A tiles, its C.

A dispatch's A is A[:KS, 4 MR:4 MR + M / tm] of the A buffer ([K / 64][M max / tm][strip], K step first, so a K prefix
is one region), its B B[:KS, NB:NB + GN] of [K / 64][N max / (8 tn)][8][tile], its C C[NB:NB + GN, :, MR:MR + M / (4
tm)] of [N max / (8 tn)][8][M max / (4 tm)][4 tm tn]. A dispatch takes GN >= 2 column groups: the host splits an N
into pieces of at least two (an N of one column group is padded).

  python rt_gemm.py --M 2048 --M-max 4096 --K 2048 --N 3584 --N-max 8960 --kernel-o kernel.o \
      --shapes 2048x8960x4096,1024x1792x2048
"""

import argparse
import os
import sys

import numpy as np
from ml_dtypes import bfloat16

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "bfp16_generated_asm"
    ),
)
import gemm as G  # noqa: E402  (Config, kernels, pack_a, pack_b)

from air import api as air  # noqa: E402
from air.api.types import i8, i16, i32  # noqa: E402


def tensors(c, m_max, n_max):
    """A [K / tk][M max / tm][strip] and B [K / tk][N max / (hn tn)][hn][tile], K step first; C [N max / (hn tn)][hn][M
    max / (hm tm)][hm tm tn] bf16 (as i16); the scalars KS, GN, MR, NB."""
    gn_max = n_max // (c.hn * c.tn)
    A = air.tensor([c.kt, m_max // c.tm, c.a_strip], i8, name="A")
    B = air.tensor([c.kt, gn_max, c.hn, c.b_tile], i8, name="B")
    C = air.tensor(
        [gn_max, c.hn, m_max // (c.hm * c.tm), c.hm * c.c_tile], i16, name="C"
    )
    KS = air.tensor([], i32, name="KS")
    GN = air.tensor([], i32, name="GN")
    MR = air.tensor([], i32, name="MR")
    NB = air.tensor([], i32, name="NB")
    return A, B, C, KS, GN, MR, NB


def emit(c, A, B, C, k, ks, gn, mr, nb):
    """The GEMM of one chunk of c.M rows and up to c.N columns as one segment of the current launch body; ks, gn, mr,
    nb: the dispatch's K steps, column groups, first row group and first column group (air.rtp).
    """
    stripe, cast = k
    assert c.order == "b" and c.na == 2 and c.kt % 2 == 0
    bch = air.channel("Bin", size=[c.hn, 1], broadcast_shape=[c.hn, c.hm])
    ach = air.channel("Ain", size=[1, c.hm], broadcast_shape=[c.hn, c.hm])
    co = air.channel("Cout", size=[c.hn, c.hm])
    al2 = air.channel("AinL2", size=[c.hm])
    bl2 = air.channel("BinL2", size=[c.hn])
    cl3 = air.channel("CoutL3", size=[c.hn])
    a_len = c.a_strip  # A bytes per K step
    offs = [c.col_offset(x) for x in range(c.hn)]

    def ext():  # the dispatch's K steps, an outermost run-time extent
        return {"extent": ks.as_index()}

    def qext(q):  # held B chunk q, in K steps: KS // nch, + 1 for the first KS % nch
        return {"extent": (ks.as_index() + (c.nch - 1 - q)) // c.nch}

    def npass():  # passes of the dispatch: its column groups times the row groups
        return gn.as_index() * c.gm

    def c_pass(g, x, r):  # C of the chunk's row group r of its N tile (g, x)
        rr = mr.as_index() + r
        gg = nb.as_index() + g
        return C[gg : gg + 1, x : x + 1, rr : rr + 1, :]

    def b_group(g, x):  # B of the chunk's column group g, column x
        gg = nb.as_index() + g
        return B[:, gg : gg + 1, x : x + 1, :]

    def a_row(r):  # A of the chunk's row tile r
        rr = mr.as_index() * c.hm + r
        return A[:, rr : rr + 1, :]

    with air.segment(name="seg", params=[ks, gn, mr, nb]) as seg:

        @seg.body
        def _():
            l2_a = [
                [
                    air.alloc([a_len], i8, scope=seg.private(), column=y)
                    for _ in range(c.na)
                ]
                for y in range(c.hm)
            ]
            l2_b = [
                [
                    air.alloc([c.chks[q], c.b_tile], i8, scope=seg.private(), column=x)
                    for q in range(c.nch)
                ]
                for x in range(c.hn)
            ]
            l2_c = [
                air.alloc([1, c.hm, c.c_tile], i16, scope=seg.private(), column=x)
                for x in range(c.hn)
            ]

            # Memtile side. C: the core's tile is [m1][m2][n2 n1 m0 n0]; the memtile writes it as [m2][m1][n2 n1 m0
            # n0] and reads it out row-major.
            for _p in air.sequential(npass()):
                for x in range(c.hn):
                    for y in range(c.hm):
                        co.get(
                            l2_c[x][0, y, :]
                            .reshape(1, c.m2, 2, c.c_tile // (c.m2 * 2))
                            .transpose(2, 0, 1, 3),
                            indices=[x, y],
                        )
                for x in range(c.hn):
                    cl3.put(
                        l2_c[x]
                        .reshape(c.hm * c.tm // 8, c.n2 * 2, 8, 8)
                        .transpose(0, 2, 1, 3),
                        indices=[x],
                    )
            # B: a column loads each column group once and sends it to every pass of the group. A column without
            # offset loads the groups in order; an offset column, part of group 0 (gm - offset passes), the other
            # groups, then the rest of group 0 (offset passes).
            for off in sorted(set(offs)):
                cols = [x for x in range(c.hn) if offs[x] == off]

                def load(n, cols=cols):
                    for x in cols:
                        for q in range(c.nch):
                            bl2.get(l2_b[x][q], indices=[x], **qext(q))
                    for _i in air.sequential(n):
                        for x in cols:
                            for q in range(c.nch):
                                bch.put(l2_b[x][q], indices=[x, 0], **qext(q))

                if off == 0:
                    for _g in air.sequential(gn.as_index()):
                        load(c.gm)
                else:
                    load(c.gm - off)
                    for _g in air.sequential(gn.as_index() - 1):
                        load(c.gm)
                    load(off)
            # A: streamed in K steps through a ring of na buffers
            for _p in air.sequential(npass()):
                for _kk in air.sequential(0, ks.as_index() // 2):
                    for u in range(c.na):
                        for y in range(c.hm):
                            al2.get(l2_a[y][u], indices=[y])
                            ach.put(l2_a[y][u], indices=[0, y])

            # DDR side: every column's first group, then one trip per window of gm passes (the same passes in every
            # column), moving what the window needs. A trip's drains come first, as the host arms them; then each
            # column's next group (an offset column needs it within the window); then the window's A. The last
            # window is its own trip: there an offset column wraps to group 0.
            for x in range(c.hn):
                bl2.put(b_group(0, x), indices=[x], **ext())

            def window(w, nxt, last=False):
                for x in range(c.hn):
                    for v in air.sequential(c.gm - offs[x]):
                        cl3.get(c_pass(w, x, v), indices=[x])
                    if offs[x]:
                        for v in air.sequential(offs[x]):
                            cl3.get(c_pass(nxt, x, c.gm - offs[x] + v), indices=[x])
                for x in range(c.hn):
                    if offs[x] or not last:
                        bl2.put(b_group(nxt, x), indices=[x], **ext())
                for i in air.sequential(c.gm):
                    for y in range(c.hm):
                        al2.put(a_row(i * c.hm + y), indices=[y], **ext())

            for w in air.sequential(gn.as_index() - 1):
                window(w, w + 1)
            window(gn.as_index() - 1, 0, last=True)

            with air.herd(
                [range(c.hn), range(c.hm)],
                name="herd",
                shape=(c.hn, c.hm),
                params=[ks, gn],
            ) as h:

                @h.body
                def _(tx, ty):
                    # the f32 C tile: written by the first K step, cast to bf16 in place (its first half) once per pass
                    acc = air.alloc([c.c_tile * 4], i8, scope=h.private())
                    for _p in air.sequential(npass()):
                        # one A and one B buffer per K step; (KS // 2) * 2 K steps, an even run-time trip count, so
                        # AIR's ping-pong transform still doubles them
                        for kk in air.sequential(0, (ks.as_index() // 2) * 2):
                            b1 = air.alloc([c.b_tile], i8, scope=h.private())
                            a1 = air.alloc([a_len], i8, scope=h.private())
                            bch.get(b1, indices=[tx, ty])
                            ach.get(a1, indices=[tx, ty])
                            stripe(a1, b1, acc, 0, c.m2 * c.n2 * 128, kk == 0)
                        cast(acc, acc, c.c_tile)
                        co.put(
                            acc[0 : c.c_tile * 2], indices=[tx, ty]
                        )  # bytes of 16-bit C


def build(c, kernel_o, m_max, n_max):
    k = G.kernels(kernel_o)
    A, B, C, KS, GN, MR, NB = tensors(c, m_max, n_max)
    with air.launch([range(1)], name="gemm") as launch:

        @launch.body
        def _(gl):
            rtp = [air.rtp(t.value) for t in (KS, GN, MR, NB)]
            emit(c, A, B, C, k, *rtp)

    return launch


def pack(c, m_max, n_max, A, W):
    """Host buffers of the build for an M x K x N problem A [M][K], W [K][N]: its rows, K prefix and column groups."""
    M, K = A.shape
    N = W.shape[1]
    kt, gn = K // c.tk, N // (c.hn * c.tn)
    ck = G.Config(M, K, N, tm=c.tm, tn=c.tn, nch=c.nch)
    pa = G.pack_a(ck, A).view(np.int8).reshape(M // c.tm, kt, c.a_strip)
    pb = G.pack_b(ck, W).view(np.int8).reshape(gn, c.hn, kt, c.b_tile)
    Ab = np.zeros((c.kt, m_max // c.tm, c.a_strip), np.int8)
    Ab[:kt, : M // c.tm] = pa.transpose(1, 0, 2)
    Bb = np.zeros((c.kt, n_max // (c.hn * c.tn), c.hn, c.b_tile), np.int8)
    Bb[:kt, :gn] = pb.transpose(2, 0, 1, 3)
    return Ab, Bb


def n_pieces(groups, chunk):
    """An N of `groups` column groups in pieces of at most `chunk` groups and at least two: (first group, groups)."""
    assert groups >= 2, "an N of one column group: pad it to two"
    out, g = [], 0
    while g < groups:
        n = min(chunk, groups - g)
        if groups - g - n == 1:  # leave no piece of one group
            n -= 1
        out.append((g, n))
        g += n
    return out


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--M", type=int, default=2048, help="the rows of a dispatch (a chunk)"
    )
    p.add_argument(
        "--M-max", type=int, default=4096, help="the largest M, chunks of --M"
    )
    p.add_argument("--K", type=int, default=2048, help="the largest K of a dispatch")
    p.add_argument(
        "--N",
        type=int,
        default=3584,
        help="the most columns a dispatch takes (a chunk)",
    )
    p.add_argument(
        "--N-max",
        type=int,
        default=8960,
        help="the largest N, in chunks of at most --N",
    )
    p.add_argument(
        "--shapes",
        default="2048x8960x4096,1024x3584x2048,2048x1792x2048,1024x6272x4096",
        help="KxNxM of each problem to check, each within the build's (M a multiple of --M)",
    )
    p.add_argument(
        "--tile", action="store_true", help="print the C tile (tm tn) and exit"
    )
    p.add_argument("--kernel-o", help="object with gemm_stripe")
    p.add_argument(
        "--compile-mode",
        default="compile-and-run",
        choices=["compile-and-run", "compile-only"],
    )
    p.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args()
    c = G.Config(a.M, a.K, a.N)
    if a.tile:
        print(c.tm, c.tn)
        return
    assert a.kernel_o, "--kernel-o is required"
    shapes = [tuple(int(v) for v in s.split("x")) for s in a.shapes.split(",")]
    assert a.M_max % a.M == 0, "--M-max is a number of chunks of --M rows"
    for K, N, M in shapes:
        assert K <= a.K and K % (2 * c.tk) == 0 and K // c.tk >= c.nch, f"K = {K}"
        assert (
            N <= a.N_max and N % (c.hn * c.tn) == 0 and N // (c.hn * c.tn) >= 2
        ), f"N = {N}"
        assert M <= a.M_max and M % a.M == 0, f"M = {M}"
    module = build(c, os.path.abspath(a.kernel_o), a.M_max, a.N_max).build(
        target="npu2"
    )
    from air.backend.xrt import XRTBackend

    backend = XRTBackend(
        verbose=a.verbose,
        output_format="xclbin",
        emit_txn_cpp=True,
        omit_while_true_loop=False,
        omit_pingpong="L2",
        instance_name="gemm",
    )
    art = backend.compile(module)
    if a.compile_mode == "compile-only":
        print("Compilation completed successfully!")
        return
    # Integer inputs in [-4, 3] are exact in bfp16 and every partial sum is exact in f32 (|C| < 2^24), so the
    # device result equals the bf16 rounding of the exact product.
    rng = np.random.default_rng(0)
    run = backend.load(art)
    ok = True
    gm_max = a.M_max // (c.hm * c.tm)
    for K, N, M in shapes:
        A = rng.integers(-4, 4, (M, K)).astype(np.float32)
        W = rng.integers(-4, 4, (K, N)).astype(np.float32)
        ref = (
            (A.astype(np.float64) @ W.astype(np.float64))
            .astype(np.float32)
            .astype(bfloat16)
        )
        ref = ref.reshape(M, N // c.tn, c.tn).transpose(1, 0, 2).copy().view(np.int16)
        Ab, Bb = pack(c, a.M_max, a.N_max, A, W)
        gn_max = a.N_max // (c.hn * c.tn)
        Cb = np.zeros((gn_max, c.hn, gm_max, c.hm * c.c_tile), np.int16)
        # one dispatch per chunk of M rows and piece of N; each writes its part of C
        for d in range(M // a.M):
            for nb, gn in n_pieces(N // (c.hn * c.tn), c.gn):
                Cb = (
                    np.asarray(run(Ab, Bb, Cb, K // c.tk, gn, d * c.gm, nb)[2])
                    .view(np.int16)
                    .reshape(Cb.shape)
                )
        got = Cb.reshape(gn_max * c.hn, a.M_max, c.tn)[: N // c.tn, :M]
        bad = int((got != ref).sum())
        ok &= bad == 0
        print(f"K={K} N={N} M={M}: {'ok' if bad == 0 else f'{bad} elements differ'}")
    backend.unload()
    print("PASS!" if ok else "failed.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

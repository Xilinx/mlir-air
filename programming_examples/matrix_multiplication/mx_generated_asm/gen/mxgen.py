#!/usr/bin/env python3
# (c) Copyright 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Generator of gemm_mx, the per-core AIE4 (NPU3) microkernel of ../gemm.py, as standalone assembler functions.

One call: C[64 mt, 64 nt] = A[64 mt, 64 nk] B[64 nk, 64 nt], A and B in an OCP MX format with one E8M0 exponent per
32 values along K (--fmt mxi: MXINT8, mxf: MXFP8 E4M3), C written as bf16. Operands are sequences of 132-byte
vectors, 4 blocks of (exponent byte, 32 elements):
  A  [mt][nk][32 vectors]: vector k holds rows 2k and 2k + 1 of a 64-wide K chunk
  B  [nt][nk][32 vectors]: vector j holds columns 2j and 2j + 1 of a K chunk
  C  [mt][nt][64][64] bf16
gemm_mx(a, b, c): pointers in p0, p1, p2. With --split (mt = 1): gemm_mx(a0, b, c, a1), A's K chunks [0, nk / 2)
at a0 and the rest at a1, so that a caller can bring each half on its own DMA channel.
With --prefetch the kernel expects B's first K chunk in the staging register when it is called and leaves it there
for the next call (B stays in L1 over many calls); gemm_mx_prime(b) stages it before the first call.
With --seg S (with --prefetch, mt = nt = 1), K is split into S segments and one function is written per segment,
gemm_mx_s0 ... gemm_mx_s<S-1>, each taking the segment's half-chunks of A and B's whole panel. The first zeroes the
accumulators, the last writes C, and the accumulators keep their values in between. --load-b also writes
gemm_mx_load_b (gemm_mx_load_b_s<s> per segment), which copies B's panel out of A's input buffers.

With --kpass (MXINT8, --seg, --prefetch; ../gemm.py's K passes) a segment function takes (a0, b, c, a1, skip,
restart): B's next chunk at b + skip, and B restarts at b + restart after the call that ends a block. Besides the
segment functions it writes gemm_mx_s0a (starts from the accumulators instead of zeroing them), gemm_mx_s<S-1>x
(writes the block as MXINT8 partial sums, 64 rows of 8 x (exponent, 8 int8), instead of bf16), gemm_mx_s0[a]l[x]
(a pass of one segment), gemm_mx_inj (the accumulators = a block of partial sums times the identity matrix that B's
buffer holds in front of the panel), gemm_mx_s0i (gemm_mx_inj and gemm_mx_s0a in one call) and gemm_mx_prime_o
(stages the chunk at b + offset). --glu-fuse adds gemm_mx_s<s>[a]e (see glu_rows).

Schedule: a C block (64 rows x 64 columns) lives in the 64 accumulators for all of K, its rows alternating between
the dma and dmb banks. Each K chunk is 64 MMACs (one per row) against the 64 x 64 matrix in mxi_zb (mxf_zb); while
they run, the next chunk's B is popped into the staging register and A's next row pairs into the two y registers,
and the staging register is swapped in as the next chunk's first MMAC reads the matrix. The last chunk of a block
stores each row (bf16) as soon as its MMAC has written it; the next block's first chunk, whose MMACs zero the
accumulator they read, overwrites the row 64 cycles later.

Timing is llvm-aie's AIE4 scheduling model: an operand of cycle u is read at issue + u - 1, a result of cycle d is
visible from issue + d. The resource rules are measured on NPU3:
  - a pop moves one 128-byte line and consumes 132 bytes, so each operand needs a fill every 32 pops: a chunk is 66
    loads, which fit its 64 cycles only if both fills share a cycle with a pop of the other operand (two pops in
    one cycle stall);
  - an accumulator store addresses its bank in its issue cycle, the MMAC one (MXINT8) or two (MXFP8) cycles after
    issue: a store never shares that cycle with an MMAC on the same bank.
Every schedule is checked before it is written out: each register read must see the write it is meant to.
"""

import argparse
import collections
import re

POP_Y = 6  # vlda.pop into a y register: result cycle
POP_Z = 7  # vldb.pop into a staging row: result cycle
SWAP = 7  # vmov zb, za: za read, zb written
MM_X, MM_Z = 1, 2  # mmac: x and matrix operand cycles
# per format: mmac accumulator read / written cycle, and the cycle it addresses the accumulator bank
MM_ACC = {"mxi": (2, 4, 1), "mxf": (3, 5, 2)}
ST_R = 1  # vst.conv: accumulator read
# mmac configuration: accumulate / zero the accumulator first (MXINT8: signed x and y, 8x8 mode)
CONF = {"mxi": (776, 777), "mxf": (0, 1)}
ROW_BYTES = 128  # a bf16 C row of 64
EBS = 0  # crF2BConvEBS of an MX output: 0 = one exponent per 8 values (2: per 32, written once per 8)
CHUNK_BYTES = 32 * 132  # one K chunk of A (64 rows) or of B (64 columns)
BIG = 10**9


def R(u):
    """the cycle after issue in which an operand of cycle u is read"""
    return u - 1


def dm(r):
    """the accumulator of row r of a C block: the banks alternate"""
    return ("dma%d" if r % 2 == 0 else "dmb%d") % (r // 2)


class Prog:
    """Ops at absolute cycles, one per slot; the register reads and writes for the check."""

    def __init__(self):
        self.at = collections.defaultdict(dict)  # cycle -> slot -> text
        self.kind = collections.defaultdict(
            dict
        )  # cycle -> load slot -> "pop" / "fill"
        self.rd = []  # (cycle read, register, the write it must see)
        self.wr = []  # (cycle visible, register, tag)

    def ld_free(self, t, unit, kind):
        b = self.kind[t]
        if unit in b or unit in self.at[t]:
            return False
        other = "ldb" if unit == "lda" else "lda"
        return other not in b or "fill" in (kind, b[other])

    def free(self, t, slot):
        return slot not in self.at[t]

    def put(self, t, slot, text, kind=None):
        assert slot not in self.at[t], (t, slot, text, self.at[t])
        self.at[t][slot] = text
        if kind:
            self.kind[t][slot] = kind

    def check(self):
        writes = collections.defaultdict(list)
        for tv, reg, tag in self.wr:
            writes[reg].append((tv, tag))
        for reg in writes:
            writes[reg].sort(key=lambda w: w[0])
        errs = []
        for tr, reg, want in self.rd:
            seen = [tag for tv, tag in writes[reg] if tv <= tr]
            got = seen[-1] if seen else None
            if want is not None and got != want:
                errs.append(
                    "cycle %d %s: reads %s, should read %s" % (tr, reg, got, want)
                )
        return errs


def generate(
    fmt,
    mt,
    nk,
    nt,
    prefetch,
    split,
    first=True,
    last=True,
    ebs8=False,
    out="bf16",
    pieces=None,
):
    acc_r, acc_w, acc_bank = MM_ACC[fmt]
    # chunk g = ((t nt) + j) nk + kc: row tile t, column block j, K chunk kc
    G = mt * nt * nk
    assert not split or (mt == 1 and nk % 2 == 0), "--split: mt 1, even nk"
    # A chunk that starts a new block, or (with --split) A's second half, has to move a pointer between two pops
    # of the same stream. That costs two extra cycles; an even number keeps the accumulator bank parity.
    # pieces: A of chunk kc of a block comes from the buffer pieces[kc] names (the pointer moves at each change)
    jump = lambda g: (
        g % nk == 0
        or (split and g % nk == nk // 2)
        or (pieces and pieces[g % nk] != pieces[g % nk - 1])
    )
    pg = Prog()
    starts = [1000]  # absolute cycles; shifted when written out
    for g in range(1, G):
        starts.append(starts[-1] + 64 + (2 if jump(g) else 0))
    base = lambda g: starts[g]
    F = fmt
    for g in range(G):
        kc = g % nk
        for r in range(64):
            t = base(g) + r
            x = "%s_x%d" % (F, 2 * ((r // 2) % 2) + r % 2)
            conf = "r9" if kc == 0 and first else "r8"
            pg.put(
                t, "vec", "mmac.f %s, %s, %s, %s_zb, %s" % (dm(r), dm(r), x, F, conf)
            )
            pg.rd.append((t + R(MM_X), "y%d" % ((r // 2) % 2), ("A", g, r // 2)))
            pg.rd.append((t + R(MM_Z), "zb", ("swap", g)))
            # a segment after the first adds to what the previous call left in the accumulators
            want = (g - 1, r) if kc else None if first else ("prev", r)
            pg.rd.append((t + R(acc_r), dm(r), want))
            pg.wr.append((t + acc_w, dm(r), (g, r)))
    if not first:
        for r in range(64):
            pg.wr.append((-BIG, dm(r), ("prev", r)))
    swap = {}
    for g in range(G):
        s = base(g) + R(MM_Z) - SWAP
        assert not g or s + SWAP > base(g - 1) + 63 + R(MM_Z)
        pg.put(s, "mv", "vmov %s_zb, %s_za" % (F, F))
        swap[g] = s
        pg.wr.append((s + SWAP, "zb", ("swap", g)))
        for j in range(32):
            pg.rd.append((s + R(SWAP), "za%d" % j, ("B", g, j)))
    lt = {}
    # A: each row pair as late as its first row allows
    for g in range(G):
        for k in range(32):
            t = base(g) + 2 * k + R(MM_X) - POP_Y
            while not pg.ld_free(t, "lda", "pop"):
                t -= 1
            pop = "vlda.pop.ebs8" if ebs8 else "vlda.pop"
            pg.put(t, "lda", "%s %s_y%d, [p0, lf0, r24]" % (pop, F, k % 2), "pop")
            pg.wr.append((t + POP_Y, "y%d" % (k % 2), ("A", g, k)))
            lt["A", g, k] = t
    for g in range(G):
        t = lt["A", g, 0] - 1
        while not pg.ld_free(t, "lda", "fill"):
            t -= 1
        assert not g or t > lt["A", g - 1, 31], ("A fill", g)
        pg.put(t, "lda", "vlda.fill [p0, lf0, r24]", "fill")
        for k in range(8, 32, 8) if ebs8 else ():
            u = lt["A", g, k] - 1
            while not pg.ld_free(u, "lda", "fill"):
                u -= 1
            assert u > lt["A", g, k - 1], ("A fill", g, k)
            pg.put(u, "lda", "vlda.fill [p0, lf0, r24]", "fill")
        if g and jump(g) and (split or (g // nk) % nt or pieces):
            # A starts again: at its second half (p3), or at its start for the next column block (p5 with split,
            # else back by one A tile, m1)
            u = t - 1
            if pieces:
                while not pg.free(u, "mv"):
                    u -= 1
                pg.put(u, "mv", "mov p0, %s" % pieces[g % nk])
            elif split:
                while not pg.free(u, "mv"):
                    u -= 1
                pg.put(u, "mv", "mov p0, %s" % ("p3" if g % nk else "p5"))
            else:
                while not pg.free(u, "lda"):
                    u -= 1
                pg.put(u, "lda", "padda [p0], m1")
            assert u > lt["A", g - 1, 31], ("A pointer", g)
    # B: one job per chunk loads that chunk's matrix; with --prefetch, chunk 0 is replaced by the next call's first
    # chunk. A job places its 32 pops backwards from its deadline in cycles without an A pop, and its fill before
    # them. A job that restarts B moves the pointer between the previous job's last pop and its own fill.
    jobs = [
        (g, swap[g] + R(SWAP) - POP_Z, swap[g - 1] + R(SWAP) - POP_Z + 1 if g else None)
        for g in range(G)
    ]
    if prefetch:
        jobs = jobs[1:] + [
            (
                "next",
                base(G - 1) + 63 + (acc_w - R(ST_R) if last else 0),
                swap[G - 1] + R(SWAP) - POP_Z + 1,
            )
        ]
        for j in range(32):
            pg.wr.append((-BIG, "za%d" % j, ("B", 0, j)))
    prev = None
    for g, late, early in jobs:
        # The next call continues reading B from here, except after the last segment of a C block.
        restart = (g == "next" and last) or (g != "next" and g and g % (nk * nt) == 0)
        lo = -BIG if early is None else early
        if prev is not None:
            lo = max(lo, prev + (3 if restart else 2))
        t = late
        for j in range(31, -1, -1):
            while not pg.ld_free(t, "ldb", "pop"):
                t -= 1
            assert t >= lo, ("B pop", g, j)
            pg.put(t, "ldb", "vldb.pop %s_za%d, [p1, lf1, r25]" % (F, j), "pop")
            if g != "next":
                pg.wr.append((t + POP_Z, "za%d" % j, ("B", g, j)))
            lt["B", g, j] = t
            t -= 1
        t = lt["B", g, 0] - 1
        while not pg.ld_free(t, "ldb", "fill"):
            t -= 1
        assert t >= lo - 1, ("B fill", g)
        pg.put(t, "ldb", "vldb.fill [p1, lf1, r25]", "fill")
        if restart:
            assert pg.free(t - 1, "mv") and (prev is None or t - 1 > prev), (
                "B pointer",
                g,
            )
            pg.put(t - 1, "mv", "mov p1, r4")
        prev = lt["B", g, 31]
    # stores: each row of a block's last chunk as soon as its MMAC has written it
    for blk in range(mt * nt if last else 0):
        g = blk * nk + nk - 1
        for r in range(64):
            t = base(g) + r + acc_w - R(ST_R)
            if out == "mx":
                st = "vst.push.576.conv.mxint8.fp32 %s, r1:r0, [p2, sf, r26]" % dm(r)
            else:
                st = "vst.conv.bf16.fp32 %s, [p2], #%d" % (dm(r), ROW_BYTES)
            pg.put(t, "st", st)
            pg.rd.append((t + R(ST_R), dm(r), (g, r)))
            other = pg.at[t - acc_bank].get("vec", "")
            assert not other or other.split()[1].rstrip(",")[:3] != dm(r)[:3], (
                "store bank",
                blk,
                r,
            )
    errs = pg.check()
    assert not errs, "\n".join(errs[:20])
    return pg


def kernel(
    pg,
    fmt,
    nk,
    nt,
    prefetch,
    split,
    name="gemm_mx",
    b_skip=0,
    skip_arg=False,
    out="bf16",
    ebs=EBS,
    inj_args=False,
    epi=None,
):
    at = collections.defaultdict(dict, {t: dict(b) for t, b in pg.at.items() if b})
    t0 = min(at)
    first_mmac = min(t for t in at if "vec" in at[t])
    # Setup registers:
    #   r8 / r9  mmac configurations (callee-saved, so the old values are kept in r6 / r7)
    #   r4       start of B
    #   p5       A's first half
    #   m0       offset to this segment's second B chunk (b_skip chunks of earlier segments, plus the chunk that
    #            --prefetch already staged); with skip_arg the caller passes it in r0
    #   m1       step back by one A tile
    #   r1:r0    0, r26 0: the store FIFO of an MX output
    # With skip_arg, B restarts at p1 + r1 (the caller's B buffer may hold more in front of the panel). With
    # inj_args (gemm_mx_inj), r0 = 0 makes the call do nothing and A starts at p0 + r1.
    if prefetch:
        hd = t0 - 2
        at[hd]["lda"] = "mova r24, #0"
        if skip_arg:
            at[hd]["mv"] = "mov m0, r0"
        else:
            at[hd]["alu"] = "movxm m0, #%d" % ((b_skip + 1) * CHUNK_BYTES)
        at[hd + 1].update(
            {"ldb": "paddb [p1], m0", "alu": "movx r25, #0", "mv": "mov r4, p1"}
        )
    else:
        assert not b_skip, "segments need --prefetch"
        hd = t0 - 1
        at[hd].update(
            {"lda": "mova r24, #0", "alu": "movx r25, #0", "mv": "mov r4, p1"}
        )
    if split:
        at[hd]["st"] = "movs p5, p0"

    def place(slots, text, lo, hi=BIG):
        t = lo
        while any(s in at[t] for s in slots):
            t += 1
        assert t <= hi, ("no slot for", text)
        at[t][slots[0]] = text
        for s in slots[1:]:
            at[t][s] = None
        return t

    zero_lo = hd + 1
    if skip_arg:
        zero_lo = place(["alu"], "add r4, r4, r1", hd + 2) + 1
    if inj_args:
        at[hd - 2]["mv"] = "mov m1, r1"
        at[hd - 1]["lda"] = "padda [p0], m1"
        hd -= 2
    a = place(["mv"], "mov r6, r8", t0)
    place(["alu"], "movx r8, #%d" % CONF[fmt][0], a, first_mmac + 63)
    b = place(["mv"], "mov r7, r9", t0)
    place(["alu"], "movx r9, #%d" % CONF[fmt][1], b, first_mmac - 1)
    pushes = [t for t in at if (at[t].get("st") or "").startswith("vst.push")]
    if pushes:
        for op in ("movx crf2bconvebs, #%d" % ebs, "movx r0, #0", "movx r1, #0"):
            place(["alu"], op, zero_lo, min(pushes) - 4)
        # 64 rows of 72 bytes fill whole 128-byte lines: no flush (one right after the last pushes loses a row)
        place(["alu"], "movx r26, #0", zero_lo, min(pushes) - 2)
    if nt > 1 and not split:
        resets = [t for t in at if (at[t].get("lda") or "").startswith("padda")]
        place(["alu", "mv"], "movxm m1, #%d" % (-nk * CHUNK_BYTES), t0, min(resets) - 1)
    if epi is not None:
        glu_rows(at, pg.kind, epi, place, t0)
    order = ("lda", "ldb", "st", "alu", "mv", "vec", "vec1")
    body = []
    for t in range(hd, max(at) + 1):
        parts = [at[t][s] for s in order if at[t].get(s)]
        body.append("; ".join(parts) if parts else "nop")
    while len(body) < 8:
        body.append("nop")

    # ret has 5 delay slots, the body's last 5 bundles. They also restore r8 / r9, each in a bundle after the last
    # MMAC that reads it as its configuration (a moved configuration is seen by the next bundle).
    def last_read(reg):
        reads = [
            i
            for i, b in enumerate(body)
            for op in b.split("; ")
            if op.startswith("mmac") and op.endswith(reg)
        ]
        return max(reads, default=-1)

    after = {"r8": last_read("r8") + 1, "r9": last_read("r9") + 1}
    while True:
        lo = len(body) - 5
        at8 = max(lo, after["r8"])
        at9 = max(lo, after["r9"])
        if at9 == at8:
            at9 += 1
        if max(at8, at9) < len(body):
            break
        body.append("nop")
    body[len(body) - 6] = _add(body[len(body) - 6], "ret lr")
    body[at8] = _add(body[at8], "mov r8, r6")
    body[at9] = _add(body[at9], "mov r9, r7")
    if inj_args:
        skip = ".L%s_skip" % name
        body = ["jz r0, #" + skip] + ["nop"] * 5 + body
        body += [skip + ":", "ret lr"] + ["nop"] * 5
    return _function(name, body)


def prime(fmt, name="gemm_mx_prime"):
    """gemm_mx_prime(b): B's first K chunk into the staging register"""
    body = ["mova r24, #0", "vldb.fill [p0, lf0, r24]"]
    body += ["vldb.pop %s_za%d, [p0, lf0, r24]" % (fmt, j) for j in range(32)]
    body += ["ret lr"] + ["nop"] * 5
    return _function(name, body)


def prime_o(fmt, name="gemm_mx_prime_o"):
    """gemm_mx_prime_o(b, soff): the K chunk at b + soff into the staging register"""
    body = ["mov m0, r0"] + ["nop"] * 5 + ["padda [p0], m0"] + ["nop"] * 5
    body += ["mova r24, #0", "vldb.fill [p0, lf0, r24]"]
    body += ["vldb.pop %s_za%d, [p0, lf0, r24]" % (fmt, j) for j in range(32)]
    body += ["ret lr"] + ["nop"] * 5
    return _function(name, body)


LD_Y = 5  # vlda / vldb of a y register: result cycle
ST_Y = 2  # vst of a y register: source cycle


def load_b(fmt, nk, name="gemm_mx_load_b", seg=0, nseg=1):
    """gemm_mx_load_b(b0, b1, b, take): B's panel arrives as two halves (K chunks [0, nk / 2) at b0, the rest at
    b1) in buffers that A uses next; if take is not 0, copy them into b, which stays, and stage b's first K chunk as
    gemm_mx_prime does (cores that share the stream skip the other cores' panels). One 128-byte line a cycle: each
    line is loaded into one of y0..y7 and stored eight cycles later.
    """
    lines = nk * CHUNK_BYTES // nseg // 128  # one segment of the panel
    half = lines // 2
    assert half * 2 == lines and half * 128 * 2 * nseg == nk * CHUNK_BYTES
    at = collections.defaultdict(list)
    for j in range(lines):
        ld = ("vlda y%d, [p0], #128" if j < half else "vldb y%d, [p1], #128") % (j % 8)
        at[j].append(ld)
        t = j + 8
        assert t + R(ST_Y) >= j + LD_Y and (j + 8) + LD_Y > t + R(ST_Y)
        at[t].append("vst y%d, [p2], #128" % (j % 8))
    # b's start, kept in p4 while the stores move p2 (to segment seg); the staging pops read b once the last store
    # of the last segment has landed
    last = lines - 1 + 8
    body = ["; ".join(at[t]) if at[t] else "nop" for t in range(last + 1)]
    if seg:
        head = ["movs p4, p2; movxm m0, #%d" % (seg * lines * 128)] + ["nop"] * 5
        body = head + ["padds [p2], m0"] + ["nop"] * 5 + body
    else:
        body[0] += "; movs p4, p2"
    if seg == nseg - 1:
        body += ["mov p0, p4", "mova r24, #0"] + ["nop"] * 4
        body += ["vldb.fill [p0, lf0, r24]"]
        body += ["vldb.pop %s_za%d, [p0, lf0, r24]" % (fmt, j) for j in range(32)]
    body += ["ret lr"] + ["nop"] * 5
    skip = ".L%s_skip" % name
    body = (
        ["jz r0, #" + skip] + ["nop"] * 5 + body + [skip + ":", "ret lr"] + ["nop"] * 5
    )
    return _function(name, body)


# --glu-fuse: gemm_mx_s<s>[a]e(a0, b, c, a1, g, skip, restart) also runs half of the GLU epilogue (rows 0..31 in
# segments 0 and 1, rows 32..63 in segments 2 and 3) on the previous tile's C block g (bf16 [64][gate 32 | up 32]),
# in place: h row r (32 values, 64 bytes) at g + 64 r. h = silu(gate) up, silu(x) = x / 2 (1 + tanh(x / 2)), the
# same steps as gemm_mx_glu (kernels/glu.cc). Its ops go in the slots the MMAC schedule leaves free (vec1, mv, st
# and the B load unit), on x8..x13 and y2, y3, y7 (y0 / y1 are the MMAC's A rows), config r10 (saved in r2), the
# bf16 0.5 in r3, reading through p4 and writing through p6 (saved in r5). Its loads are on the B unit: a plain
# vlda between the A pops makes vlda.pop.ebs8 read wrong rows; a vldb between the B pops does not.
GLU_ROWS = 32  # a call's rows
GLU_SETS = [  # two register sets, alternating rows
    dict(y="y2", a="x8", h="x9", u="x10"),
    dict(y="y3", a="x11", h="x12", u="x13"),
]
GLU_OUT = "y7"  # h before its store, shared by the two sets
GLU_CONF = 0x36A  # vmul.f / vmac.f bf16 x bf16 -> fp32


def glu_rows(at, kind, r0, place, t0):
    """epilogue rows r0 .. r0 + GLU_ROWS - 1 into at (cycle -> slot -> op), after its setup. A row's gate half is
    loaded through p4 (post-increment past the row); its up half late, at an offset from wherever p4 is by then.
    """
    t = place(["mv"], "mov r2, r10", t0)
    t = place(["alu"], "movx r10, #%d" % GLU_CONF, t + 1)
    t = max(t, place(["alu", "mv"], "movxm r3, #0x3f00", t0))
    t = max(t, place(["alu"], "movx crrnd, #0xc", t0))
    u = place(["mv"], "mov r5, p6", t0)
    u = place(["mv"], "mov p6, p4", u + 1)
    if r0:
        u = max(u, place(["alu", "mv"], "movxm m2, #%d" % (64 * r0), t0))
        for op in ("padds [p6], m2", "padds [p4], m2", "padds [p4], m2"):
            u = place(["st"], op, u + 2)
    lo = max(t, u) + 3
    hi = max(at) - 8
    vis, last_rd, tag = {}, collections.defaultdict(lambda: -BIG), {}
    rd, wr = [], []
    order = {"g": lo, "sto": lo, "m2": lo}
    last = {"vec1": lo, "sto": lo}
    g_at, u_at = [], []  # cycles of the gate loads; (cycle, row) of the up loads
    for r in range(GLU_ROWS):
        e = dict(GLU_SETS[r % 2], o=GLU_OUT)
        ops = [
            ("ldb", "g", "vldb {a}, [p4], #128", [], [("a", 5)]),
            ("vec1", None, "vmul.f {y}, {a}, r3, r10", [("a", 2)], [("y", 6)]),
            ("mv", None, "vtanh {a}, {y}", [("y", 1)], [("a", 2)]),
            ("st", None, "vconv.bf16.fp32 {h}, {y}", [("y", 2)], [("h", 4)]),
            (
                "vec1",
                None,
                "vmac.f {y}, {y}, {h}, {a}, r10",
                [("y", 3), ("h", 2), ("a", 2)],
                [("y", 6)],
            ),
            ("st", None, "vconv.bf16.fp32 {h}, {y}", [("y", 2)], [("h", 4)]),
            ("ldb", "u", "vldb {u}, [p4, #%d]", [], [("u", 5)]),
            (
                "vec1",
                "m2",
                "vmul.f {o}, {h}, {u}, r10",
                [("h", 2), ("u", 2)],
                [("o", 6)],
            ),
            ("st", "sto", "vst.conv.bf16.fp32 {o}, [p6], #64", [("o", 2)], []),
        ]
        for slot, seq, text, reads, writes in ops:
            reads = [(e[k], u_) for k, u_ in reads]
            writes = [(e[k], d) for k, d in writes]
            t = order.get(seq, lo)
            for reg, u_ in reads:
                t = max(t, vis[reg] - R(u_))
            for reg, d in writes:
                t = max(t, last_rd[reg] - d + 1, vis.get(reg, -BIG) - d + 1)
            while slot in at[t]:
                t += 1
            assert t <= hi, ("GLU epilogue does not fit", r0, r, text)
            at[t][slot] = text.format(**e).replace("%d", "{}")
            if seq == "g":
                g_at.append(t)
            if seq == "u":
                u_at.append((t, r))
            for reg, u_ in reads:
                rd.append((t + R(u_), reg, tag[reg]))
                last_rd[reg] = max(last_rd[reg], t + R(u_))
            for reg, d in writes:
                vis[reg] = t + d
                tag[reg] = (r, text, t)
                wr.append((t + d, reg, tag[reg]))
            if seq in order:
                order[seq] = t + 1
            if slot == "vec1" or seq == "sto":
                last[slot if slot == "vec1" else "sto"] = t
    # an up load reads p4 as the gate loads before its cycle left it (a post-increment is seen the next cycle)
    for t, r in u_at:
        off = 128 * r + 64 - 128 * sum(1 for g in g_at if g < t)
        assert -512 <= off <= 511, ("up load out of reach", r, off)
        at[t]["ldb"] = at[t]["ldb"].format(off)
    errs = Prog.check(type("P", (), {"rd": rd, "wr": wr})())
    assert not errs, errs[:5]
    # restore r10 after the last op that reads it as its configuration, p6 after the last store
    place(["mv"], "mov r10, r2", last["vec1"] + 2)
    place(["mv"], "mov p6, r5", last["sto"] + 2)


def _add(bundle, op):
    return op if bundle == "nop" else bundle + "; " + op


def _function(name, body):
    head = [
        # a section per function: the linker drops the ones a core does not call (aiecc links with --gc-sections)
        '\t.section .text.%s,"ax",@progbits' % name,
        "\t.p2align 4",
        "\t.globl " + name,
        "\t.type " + name + ",@function",
        name + ":",
    ]
    return "\n".join(head + body + ["\t.p2align 4", ""])


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--fmt", choices=("mxi", "mxf"), default="mxf", help="MXINT8 or MXFP8 (E4M3)"
    )
    ap.add_argument("--mt", type=int, default=1, help="64-row tiles of C per call")
    ap.add_argument("--nk", type=int, default=4, help="64-wide K chunks")
    ap.add_argument(
        "--nt",
        type=int,
        default=2,
        help="64-column blocks of C per call (A is read once for each)",
    )
    ap.add_argument(
        "--prefetch",
        action="store_true",
        help="B's first chunk is staged by the previous call",
    )
    ap.add_argument("--split", action="store_true", help="A in two buffers (see above)")
    ap.add_argument(
        "--load-b",
        action="store_true",
        help="also write gemm_mx_load_b (B's panel from two buffers of A's size)",
    )
    ap.add_argument(
        "--seg",
        type=int,
        default=1,
        help="K in this many segments, one call each (gemm_mx_s0 ...; the accumulators stay between calls)",
    )
    ap.add_argument(
        "--a-ebs8",
        action="store_true",
        help="A in the layout MX stores write (one exponent per 8 values, 144 bytes a row pair): vlda.pop.ebs8",
    )
    ap.add_argument(
        "--kpass",
        action="store_true",
        help="the K-pass functions (see above)",
    )
    ap.add_argument(
        "--glu-fuse",
        action="store_true",
        help="with --kpass: also write gemm_mx_s0ae, gemm_mx_s<s>e, which run a quarter of the GLU epilogue on "
        "the previous C block each (see glu_rows)",
    )
    ap.add_argument("-o", required=True, help="the assembler file")
    a = ap.parse_args()
    S = a.seg
    assert a.nk % S == 0 and (S == 1 or (a.prefetch and a.mt == 1 and a.nt == 1))
    sfx = lambda s: "" if S == 1 else "_s%d" % s
    text, nb, nrd = "", 0, 0
    if a.kpass:
        assert a.fmt == "mxi" and a.prefetch and a.mt == 1 and a.nt == 1
        # (name, first, out) for each segment: the first segment also comes in a version that adds to the
        # accumulators (after gemm_mx_inj), the last in a version that writes MXINT8
        jobs = []
        for s in range(S):
            for first in (True, False) if s == 0 else (False,):
                for out in ("bf16", "mx") if s == S - 1 else ("bf16",):
                    name = "gemm_mx_s%d%s%s" % (
                        s,
                        "a" if s == 0 and not first else "",
                        "x" if out == "mx" else "",
                    )
                    jobs.append((name, first, out, s == S - 1))
        # a K pass of one segment (gemm.py: a pass of 256): the call that starts the block (zeroing the
        # accumulators, or after gemm_mx_inj) also ends it (bf16 C, or MXINT8 partial sums)
        jobs += [
            (
                "gemm_mx_s0%sl%s" % ("" if first else "a", "x" if out == "mx" else ""),
                first,
                out,
                True,
            )
            for first in (True, False)
            for out in ("bf16", "mx")
        ]
        if a.glu_fuse:
            assert S == 4
            jobs += [
                (
                    "gemm_mx_s%d%se" % (s, "a" if s == 0 else ""),
                    False,
                    "bf16",
                    s == S - 1,
                )
                for s in range(S)
            ]
    else:
        jobs = [("gemm_mx" + sfx(s), s == 0, "bf16", s == S - 1) for s in range(S)]
    for name, first, out, last in jobs:
        s = int(re.match(r"gemm_mx_s(\d+)", name).group(1)) if S > 1 or a.kpass else 0
        pg = generate(
            a.fmt,
            a.mt,
            a.nk // S,
            a.nt,
            a.prefetch,
            a.split,
            first,
            last,
            ebs8=a.a_ebs8,
            out=out,
        )
        t = kernel(
            pg,
            a.fmt,
            a.nk // S,
            a.nt,
            a.prefetch,
            a.split,
            name,
            s * a.nk // S,
            skip_arg=a.kpass,
            out=out,
            epi=s // 2 * GLU_ROWS if name.endswith("e") else None,
        )
        nb += t.count("\n") - 6
        nrd += len(pg.rd)
        text += t
    if a.kpass:
        # gemm_mx_inj(p, b): the accumulators = p, a 64 x 64 block in MXINT8 as gemm_mx_s<S-1>x stores it, times
        # the identity matrix that B's buffer holds in front of the panel
        pg = generate(a.fmt, 1, 1, 1, True, False, True, False, ebs8=True)
        text += kernel(pg, a.fmt, 1, 1, True, False, "gemm_mx_inj", inj_args=True)
        nrd += len(pg.rd)
        # gemm_mx_s0i(p, b, c, a1, a0, skip, restart): gemm_mx_inj and gemm_mx_s0a in one call. Chunk 0 is p times
        # the identity (staged by the call before), chunks 1..4 the segment's A from a0 (half 0) and a1 (half 1).
        nk = a.nk // S
        pg = generate(
            a.fmt,
            1,
            nk + 1,
            1,
            True,
            False,
            True,
            False,
            ebs8=True,
            pieces=["p0"] + ["p4"] * (nk // 2) + ["p3"] * (nk // 2),
        )
        text += kernel(pg, a.fmt, nk + 1, 1, True, False, "gemm_mx_s0i", skip_arg=True)
        nrd += len(pg.rd)
    if a.prefetch:
        text += prime(a.fmt)
        if a.kpass:
            text += prime_o(a.fmt)
    if a.load_b:
        for s in range(S):
            text += load_b(a.fmt, a.nk, "gemm_mx_load_b" + sfx(s), s, S)
    with open(a.o, "w") as f:
        f.write(text)
    macs = 64 * a.mt * a.nk * a.nt
    print(
        "gemm_mx %s %dx%dx%d: %d bundles, %d MMACs, schedule check: %d reads, 0 errors"
        % (a.fmt, 64 * a.mt, 64 * a.nk, 64 * a.nt, nb, macs, nrd)
    )


if __name__ == "__main__":
    main()

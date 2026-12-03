# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# The attention half of one GPT-OSS layer for 8 token rows in one dispatch:
# QKV projection -> front (biases, RoPE on K, the 8 rows into the DDR cache)
# -> attention over the cache with sinks and the sliding window -> O
# projection. One ELF for every layer and every position up to CAP keys: the
# position, the window and the block range are run-time scalars.
#
# Tile map
#   (2..5, 2..5)  the 16-core Q4_1 array (dense16's): column i takes row
#                 groups [q of KV heads 2i, 2i+1 (8)] [k rg i] [v rg i] of
#                 QKV, then o_proj's rg i + 4j (j < 6); column block
#                 outermost (each x chunk once, 10 / 6 sums per core)
#   memtiles 2..5 per column two shim weight streams in, one block to each
#                 core; each row group's four row blocks gathered: QKV groups
#                 to the column's pre core, o_proj groups out
#   memtiles 1, 0, 6, 7  the x memtile of array column 0..3: x1 (broadcast
#                 from one shim channel) and o_proj's input (each pair's 8
#                 chunks broadcast from its row-2 core), down the column
#                 once; and the KV stream of the pair above it
#   pair p        (column 0, 1, 6, 7 for p = 0..3) KV heads 2p, 2p + 1:
#     (c, 4)      pre core (attn16pre.cc): the pair's QKV rows (40 pieces of
#                 [8 tokens][32] float32), the blob; per head att_q's q tiles
#                 and the 8 new K (+ bk, RoPE at P + t) and V (+ bv) rows
#     (c, 2|3)    attention cores (attn16.cc over attn_b8), head 2p | 2p + 1:
#                 att_blk over blocks b0 .. bt + 1 of its stream; the blocks
#                 bt = P // 16 and bt + 1 get the 8 new rows merged in on the
#                 core (so the attention never waits on its own cache write)
#                 and go back to DDR whole; att_fin; row 3's tiles reach row
#                 2 on the cascade, row 2 sends both
# KV stream of a pair: one shim channel into its memtile: the blob unit, then
# count-free 8 KB units [head][K block | V block], each head's half to its
# core.
#
# KV cache, one tensor per layer: [4 pairs][CAPB blocks][2 heads][K block
# bf16 [8 dim tiles][16 keys][8] | V block [2 key halves][8 dim tiles][8
# keys][8]], head 2p + j; keys after bias (and RoPE, K). seed_kv / read_kv.
# Output: float32 [8][2880] without bo.
#
# AIR notes: a memtile buffer filled by several producers (slices) and then
# sent on hangs, so each pair's o_proj chunks land in a buffer of their own;
# a re-feed loop costs one BD per pass (24 per memtile channel pool), hence
# column block outermost.
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import model_b8 as M  # noqa: E402
from air import api as air  # noqa: E402
from air.api import bf16, f32, i32, ui8  # noqa: E402

g = M.g
R, RB, BB, TOK, NCB, NCB_O = M.R, M.RB, M.BB, M.TOK, M.NCB, M.NCB_O
C = 4
COL0, ROW0 = 2, 2
XCOL = (1, 0, 6, 7)  # the x memtile of each array column
PCOL = (0, 1, 6, 7)  # the column of each attention pair
CW = M.CHUNK2 // 4  # an x chunk, int32 words
YW = TOK * RB  # one row block of y
NRG_A, NRG_B = 10, 6  # row groups per column: QKV, o_proj
NB_A, NB_B = NRG_A * NCB, NRG_B * NCB_O  # blocks per core: 230, 192
NBLK = NB_A + NB_B
CAP = 4096  # keys
CAPB = CAP // 16 + 1  # blocks per head: and one past the last
UNIT = 2 * 2048  # bf16: a pair's block, [head][K | V]
NPIECE = NRG_A * R  # QKV pieces a pair takes
RING = 1 << 20
QB = TOK * 2 * 8 * 72  # a head's q tiles, two limbs
KN = 1024 + 32  # new K, V rows, then the sinks


def compile_kernels():
    from q41_b8 import compile_kernel

    compile_kernel()
    peano = os.environ["PEANO_INSTALL_DIR"]
    inc = Path(os.environ["MLIR_AIE_INSTALL_DIR"]) / "include"
    for name in ("attn16", "attn16pre"):
        subprocess.run(
            [
                f"{peano}/bin/clang++",
                "-O2",
                "-std=c++20",
                "--target=aie2p-none-unknown-elf",
                "-DNDEBUG",
                "-D__AIE_API_AIE_ADF_HPP__",
                "-Wno-deprecated-declarations",
                "-Wno-unused-function",
                f"-I{inc}",
                f"-I{HERE.parent / 'kernels'}",
                "-c",
                str(HERE.parent / "kernels" / f"{name}.cc"),
                "-o",
                f"{name}.o",
            ],
            check=True,
        )


class Array:
    """The projection array's channels, memtiles and herd."""

    def __init__(self):
        ch = air.channel
        self.x_l2 = ch("XL2", size=[1], broadcast_shape=[C])
        self.w_ex = ch("WEx", size=[C, 2])
        self.w_l1 = ch("WL1", size=[C, R])
        self.x_b = ch("XB", size=[C, 1], broadcast_shape=[C, R])
        self.y_a = ch("YA", size=[C, R])
        self.y_o = ch("YO", size=[C])
        kq = lambda s: air.extern(s, link_with="q41_b8.o")  # noqa: E731
        self.ops = kq("q41_b8_zero"), kq("q41_b8_block"), kq("q41_b8_flush")

    def host(self, X1, WD, Y):
        self.x_l2.put(X1, indices=[0])
        for i in range(C):
            for h in range(2):
                self.w_ex.put(WD[i, h, :, :], indices=[i, h])
            self.y_o.get(Y[:, i, :, :], indices=[i])

    def column(self, l2, i, qkv_out):
        """Column memtile i: weights in; QKV row groups to qkv_out(grp),
        o_proj's out."""
        col = COL0 + i
        lw = [l2([2, BB], col) for _ in range(2)]
        for _ in air.sequential(0, NBLK):
            for h in range(2):
                self.w_ex.get(lw[h], indices=[i, h])
            for r in range(R):
                self.w_l1.put(lw[r // 2][r % 2, :], indices=[i, r])
        for _ in air.sequential(0, NRG_A):
            grp = l2([R, YW], col, f32)
            for r in range(R):
                self.y_a.get(grp[r, :], indices=[i, r])
            qkv_out(grp)
            air.dealloc(grp)
        for _ in air.sequential(0, NRG_B):
            grp = l2([R, YW], col, f32)
            for r in range(R):
                self.y_a.get(grp[r, :], indices=[i, r])
            self.y_o.put(grp, indices=[i])
            air.dealloc(grp)

    def xmem(self, l2, i, xo_get):
        """x memtile of column i: x1, then per pair k its 8 chunks of
        o_proj's input (xo_get(k, buffer)), each sent down the column once."""
        mt = XCOL[i]
        lx1 = l2([NCB, CW], mt, i32)
        self.x_l2.get(lx1, indices=[i])
        self.x_b.put(lx1, indices=[i, 0])
        for k in range(4):
            lxo = l2([8, CW], mt, i32)
            xo_get(k, lxo)
            self.x_b.put(lxo, indices=[i, 0])

    def herd(self):
        zero, block, flush = self.ops
        w_l1, x_b, y_a = self.w_l1, self.x_b, self.y_a
        with air.herd(
            [range(C), range(R)], name="mm", shape=(C, R), at=(COL0, ROW0), params=[]
        ) as h:

            @h.body
            def _(tx, ty):
                p = h.private()
                ws = [air.alloc([BB], ui8, scope=p) for _ in range(2)]
                xs = air.alloc([CW], i32, scope=p)
                yb = air.alloc([YW], f32, scope=p)
                accs = [air.alloc([YW], f32, scope=p) for _ in range(NRG_A)]
                # column block outermost: each x chunk once, then its block
                # of each row group into the group's sum
                for nrg, ncb in ((NRG_A, NCB), (NRG_B, NCB_O)):
                    for j in range(nrg):
                        zero(accs[j])
                    for cb in air.sequential(0, ncb):
                        x_b.get(xs, indices=[tx, ty])
                        for j in range(nrg):
                            w_l1.get(ws[j % 2], indices=[tx, ty])
                            block(xs, ws[j % 2], accs[j])
                        for j in range(nrg):
                            with air.ops.branch(cb == ncb - 1):
                                flush(accs[j], yb)
                                y_a.put(yb, indices=[tx, ty])


def build_module(debug_proj=False):
    """The dispatch; debug_proj: the array alone, QKV's row groups out (YQ)
    and o_proj's input from the host (XO)."""
    arr = Array()
    ka = lambda s, sc=(), o="attn16.o": air.extern(  # noqa: E731
        s, link_with=o, scalars=list(sc)
    )
    setup = ka("att16_setup", [i32, i32, i32])
    init, tail, mark = ka("att16_init"), ka("att16_tail"), ka("att16_mark")
    blk, fin, skip = ka("att16_blk"), ka("att16_fin"), ka("att16_skip")
    pre_init, pre_feed, pre_head = (
        ka(n, o="attn16pre.o") for n in ("pre_init", "pre_feed", "pre_head")
    )
    pre_blob = ka("pre_blob", [i32], o="attn16pre.o")

    X1 = air.tensor([NCB, CW], i32)
    WD = air.tensor([C, 2, NBLK, 2 * BB], ui8)
    if debug_proj:
        XO = air.tensor([4, 8, CW], i32)
        YQ = air.tensor([NRG_A, C, R, YW], f32)
    else:
        BLOB = air.tensor([4, UNIT], bf16)
        KVC = air.tensor([4, CAPB, 2, 2048], bf16, inout=True)
    Y = air.tensor([NRG_B, C, R, YW], f32)
    tap = bool(os.environ.get("ATT16_TAP")) and not debug_proj
    if tap:
        XOD = air.tensor([C, 4, 8, CW], i32)  # debug: o_proj's input
        xo_tap = ch_tap = air.channel("XoTap", size=[C])
    if not debug_proj:
        scal = [air.tensor([], i32, name=n) for n in ("P", "win", "b0", "bt", "n")]

    ch = air.channel
    # per pair
    ot = [ch(f"Ot{p}", size=[1], broadcast_shape=[C]) for p in range(4)]
    if debug_proj:
        y_q = ch("YQ", size=[C])
    else:
        feed = [ch(f"Feed{p}") for p in range(4)]
        pb = ch("Pb", size=[1], broadcast_shape=[4])
        pre = [ch(f"Pre{p}", size=[2]) for p in range(4)]
        kvin = [ch(f"KvIn{p}") for p in range(4)]
        kvc = [ch(f"Kv{p}", size=[2]) for p in range(4)]
        wb = [ch(f"Wb{p}", size=[2]) for p in range(4)]
        casc = [
            ch(f"Casc{p}", size=[1, 1], channel_type="npu_cascade") for p in range(4)
        ]

    # ATT16_DBG=1: att_blk skipped (wrong results; times the rest)
    dbg = int(os.environ.get("ATT16_DBG", "0"))

    def pair(p, rt):
        Pp, Wp, B0p, NNp = rt[0], rt[1], rt[2], rt[4]
        with air.herd(
            [range(1)], name=f"pre{p}", shape=(1,), at=(PCOL[p], 4), params=[]
        ) as hp:

            @hp.body
            def _(tx):
                p_ = hp.private()
                bu = air.alloc([1024], bf16, scope=p_)
                stp = air.alloc([3136], bf16, scope=p_)
                cnt = air.alloc([16], i32, scope=p_)
                fb = air.alloc([YW], f32, scope=p_)
                qr = air.alloc([2 * 4096], bf16, scope=p_)
                kv = air.alloc([2 * 1024], f32, scope=p_)
                # a buffer per head: one a DMA still sends is not rewritten
                qbs = [air.alloc([QB], ui8, scope=p_) for _ in range(2)]
                kns = [air.alloc([KN], bf16, scope=p_) for _ in range(2)]
                pre_init(cnt)
                # every pair's blob passes by; the core keeps its own
                for _ in air.sequential(0, 16):
                    pb.get(bu, indices=[p])
                    pre_blob(bu, stp, cnt, p)
                for _ in air.sequential(0, NPIECE):
                    feed[p].get(fb)
                    pre_feed(fb, qr, kv, cnt)
                for j in range(2):
                    pre_head(qr, kv, stp, qbs[j], kns[j], cnt)
                    pre[p].put(qbs[j], indices=[j])
                    pre[p].put(kns[j], indices=[j])

        with air.herd(
            [range(1), range(2)],
            name=f"att{p}",
            shape=(1, 2),
            at=(PCOL[p], ROW0),
            params=[Pp, Wp, B0p, NNp],
        ) as ha:

            @ha.body
            def _(tx, ty):
                p_ = ha.private()
                qb = air.alloc([QB], ui8, scope=p_)
                kf = air.alloc([4 * 8 * 72], ui8, scope=p_)
                vf = air.alloc([4 * 8 * 72], ui8, scope=p_)
                m = air.alloc([TOK * 16], bf16, scope=p_)
                sm = air.alloc([160], bf16, scope=p_)
                y = air.alloc([TOK * 9 * 64], f32, scope=p_)
                kvb = air.alloc([2048], bf16, scope=p_)
                kn = air.alloc([KN], bf16, scope=p_)
                ob = air.alloc([CW * 4], i32, scope=p_)
                wbuf = air.alloc([2048], bf16, scope=p_)
                st = air.alloc([16], i32, scope=p_)
                setup(st, Pp, Wp, B0p)
                pre[p].get(qb, indices=[ty])
                pre[p].get(kn, indices=[ty])
                init(kn, m, y)
                # one get site: blocks b0 .. bt + 1; the last two take the
                # new rows and go back to the cache
                for _ in air.sequential(0, NNp.as_index()):
                    kvc[p].get(kvb, indices=[ty])
                    mark(st)
                    with air.ops.branch(st[3] > 0):
                        tail(kvb, st, kn, wbuf)
                        wb[p].put(wbuf, indices=[ty])
                    if dbg & 1:
                        skip(st)
                    else:
                        blk(qb, kvb, kf, vf, m, sm, y, st)
                # row 2 sends row 3's tiles (from the cascade), then its
                # own: AIR does not count a cascade get as a writer, so the
                # cascade must not write a buffer a DMA may still be sending
                with air.ops.branch(ty == 0) as lo:
                    casc[p].get(ob, indices=[tx, ty])
                    ot[p].put(ob, indices=[0])
                    fin(y, m, kn, ob)
                    ot[p].put(ob, indices=[0])
                with lo.otherwise():
                    fin(y, m, kn, ob)
                    casc[p].put(ob, indices=[tx, ty - 1])

    with air.launch(name="attn16", repeat=1) as launch:

        @launch.body
        def _(w):
            if debug_proj:
                rt = []
            else:
                rt = [air.rtp(t.value) for t in scal]
            with air.segment(name="seg", params=rt) as seg:

                @seg.body
                def _():
                    def l2(shape, col, dt=ui8):
                        return air.alloc(shape, dt, scope=seg.private(), column=col)

                    # ---- host side
                    arr.host(X1, WD, Y)
                    if tap:
                        for i in range(C):
                            for k in range(4):
                                xo_tap.get(XOD[i, k, :, :], indices=[i])
                    if debug_proj:
                        for p in range(4):
                            ot[p].put(XO[p, :, :], indices=[0])
                        for i in range(C):
                            y_q.get(YQ[:, i, :, :], indices=[i])
                    else:
                        Pp, Wp, B0p, BTp, NNp = rt
                        b0, bt, n = B0p.as_index(), BTp.as_index(), NNp.as_index()
                        pb.put(BLOB, indices=[0])
                        # each pair's KV blocks b0 .. b0 + n - 1 in, its two
                        # tail blocks bt, bt + 1 back (run-time offsets and
                        # length: scratchpad parameters)
                        # all four streams before any write-back: a get
                        # issued between two puts makes the second wait on
                        # it, which would run the pairs one after another
                        for p in range(4):
                            kvin[p].put(KVC[p, b0 : b0 + n, :, :])
                        for p in range(4):
                            for j in range(2):
                                wb[p].get(KVC[p, bt : bt + 2, j, :], indices=[j])

                    # ---- memtiles
                    for i in range(C):
                        if debug_proj:
                            arr.column(
                                l2, i, lambda grp, i=i: y_q.put(grp, indices=[i])
                            )
                        else:
                            arr.column(l2, i, lambda grp, i=i: feed[i].put(grp))

                        def xo_get(k, buf, i=i):
                            ot[k].get(buf, indices=[i])
                            if tap:
                                xo_tap.put(buf, indices=[i])

                        arr.xmem(l2, i, xo_get)
                    if not debug_proj:
                        for p in range(4):
                            # the pair's KV stream: a count-free ring of blocks
                            lu = l2([2, 2048], PCOL[p], bf16)
                            for _ in air.sequential(0, RING):
                                kvin[p].get(lu)
                                for j in range(2):
                                    kvc[p].put(lu[j, :], indices=[j])
                        for p in range(4):
                            pair(p, rt)
                    arr.herd()

    return launch.build(target="npu2")


def run_proj(w, L):
    """Debug run of build_proj against the float64 projections."""
    from air.backend.xrt import XRTBackend

    be = XRTBackend(instance_name="attn16", output_format="elf", stack_size=4096)
    run = be.load(be.compile(build_module(debug_proj=True)))
    rng = np.random.default_rng(0)
    x = rng.standard_normal((TOK, M.D)).astype(np.float32)
    xo = rng.standard_normal((TOK, M.DQ)).astype(np.float32)
    xt = np.ascontiguousarray(M.to_tiles2(x).view(np.int32).reshape(NCB, CW))
    xot = np.ascontiguousarray(M.to_tiles2(xo).view(np.int32).reshape(4, 8, CW))
    wd = pack_wd(w, L)
    r = run(
        xt,
        wd,
        xot,
        np.zeros((NRG_A, C, R, YW), np.float32),
        np.zeros((NRG_B, C, R, YW), np.float32),
    )
    be.unload()
    a = w.attn(L)
    yq = np.asarray(r[3], np.float64).reshape(NRG_A, C, R, TOK, RB)
    want = (
        sum(M.two_limbs(x)).astype(np.float64)
        @ np.concatenate(
            [
                a["wq"].double().numpy(),
                a["wk"].double().numpy(),
                a["wv"].double().numpy(),
            ]
        ).T
    )
    # column c: q rg 8c..8c+7, k rg c, v rg c
    got = np.zeros((TOK, M.DQ + 2 * M.DK))
    for c in range(C):
        rgs = list(range(8 * c, 8 * c + 8)) + [32 + c, 36 + c]
        for k, rg in enumerate(rgs):
            got[:, rg * 128 : rg * 128 + 128] = (
                yq[k, c].transpose(1, 0, 2).reshape(TOK, 128)
            )
    _, rq = M.compare(got, want)
    o = from_device(r[4])
    wo = sum(M.two_limbs(xo)).astype(np.float64) @ a["wo"].double().numpy().T
    _, ro = M.compare(o, wo)
    print(f"debug proj: qkv rel {rq:.2e}, o rel {ro:.2e}")


# ------------------------------------------------------------------ host


def raw(w, L, name):
    return w.raw(f"model.layers.{L}.self_attn.{name}.weight").view(torch.uint8).numpy()


def pack_wd(w, L):
    """The layer's q, k, v, o Q4_1 blocks as the columns stream them:
    [column][shim channel h][422 steps][row blocks 2h, 2h + 1][BB], column
    block outermost: QKV's 23 x its 10 row groups, then o_proj's 32 x 6."""
    q, k, v, o = (raw(w, L, n) for n in ("q_proj", "k_proj", "v_proj", "o_proj"))
    wd = np.empty((C, 2, NBLK, 2, BB), np.uint8)
    for c in range(C):
        a = np.concatenate([q[8 * c : 8 * c + 8], k[c : c + 1], v[c : c + 1]])
        a = a.transpose(1, 0, 2, 3)  # [cb][rg][rb][BB]
        # each pair's 8 column blocks arrive as head 2k + 1's 4, then 2k's
        perm = [
            8 * k + 4 * (1 - hh) + i
            for k in range(4)
            for hh in range(2)
            for i in range(4)
        ]
        b = o[c::4][:, perm].transpose(1, 0, 2, 3)
        for h in range(2):
            wd[c, h, :NB_A] = a[:, :, 2 * h : 2 * h + 2].reshape(NB_A, 2, BB)
            wd[c, h, NB_A:] = b[:, :, 2 * h : 2 * h + 2].reshape(NB_B, 2, BB)
    return wd.reshape(C, 2, NBLK, 2 * BB)


def limbs16(x):
    x = np.asarray(x, np.float64)
    hi = x.astype(np.float32).astype(bfloat16)
    lo = (x - hi.astype(np.float64)).astype(np.float32).astype(bfloat16)
    return hi, lo


def pack_lb(w, L):
    """Per KV head: q bias bf16 [8][64] | k bias hi, lo | v bias hi, lo [64]
    | sinks [8] and 8 zeros, bf16 [1024]."""
    a = w.attn(L)
    bq, bk, bv, sk = (a[n].double().numpy() for n in ("bq", "bk", "bv", "sinks"))
    lb = np.zeros((8, 1024), bfloat16)
    for h in range(8):
        kh, kl = limbs16(bk[64 * h : 64 * h + 64])
        vh, vl = limbs16(bv[64 * h : 64 * h + 64])
        lb[h, :512] = bq[512 * h : 512 * h + 512].astype(np.float32).astype(bfloat16)
        lb[h, 512:768] = np.concatenate([kh, kl, vh, vl])
        lb[h, 768:776] = sk[8 * h : 8 * h + 8].astype(np.float32).astype(bfloat16)
    return lb


def pack_rws(P):
    """cos hi | sin hi | cos lo | sin lo, bf16 [8 tokens][32] each."""
    cos, sin = M.rope_rows(P)
    ch, cl = limbs16(cos)
    sh, sl = limbs16(sin)
    return np.concatenate([a.ravel() for a in (ch, sh, cl, sl)])


def pack_blob(lb, P):
    """The dispatch's blob: per pair p and head j, RWS (the RoPE rows of P ..
    P + 7) then LB[2 p + j] (the layer's per-head biases and sinks),
    bf16 [4][2 * 2048]."""
    rws = pack_rws(P)
    b = np.empty((4, 2, 2, 1024), bfloat16)
    b[:, :, 0] = rws
    b[:, :, 1] = lb.reshape(4, 2, 1024)
    return b.reshape(4, UNIT)


def scalars(P, L):
    """The run-time scalars: (P, window (128 or 0), first block b0 =
    max(0, P - 127) // 16 on sliding layers else 0, the first tail block
    bt = P // 16, blocks streamed n = bt + 2 - b0)."""
    assert 0 <= P and P + TOK <= CAP
    win = M.WINDOW if M.is_sliding(L) else 0
    b0 = max(0, P - (M.WINDOW - 1)) // 16 if win else 0
    bt = P // 16
    return P, win, b0, bt, bt + 2 - b0


def tile_blocks(k, v):
    """k, v [nb * 16][64] -> [nb][2048]: K tiled, then V tiled."""
    nb = k.shape[0] // 16
    kb = k.reshape(nb, 16, 8, 8).transpose(0, 2, 1, 3).reshape(nb, -1)
    vb = v.reshape(nb, 2, 8, 8, 8).transpose(0, 1, 3, 2, 4).reshape(nb, -1)
    return np.concatenate([kb, vb], 1)


def seed_kv(k, v, kvc=None):
    """A layer's cache tensor holding k, v [n, 8 heads, 64] (post bias, k post
    RoPE) at positions 0 .. n - 1; the rest zero."""
    if kvc is None:
        kvc = np.zeros((4, CAPB, 2, 2048), bfloat16)
    n = k.shape[0]
    nb = -(-n // 16)
    for h in range(8):
        kk = np.zeros((nb * 16, 64), np.float32)
        vv = np.zeros((nb * 16, 64), np.float32)
        kk[:n], vv[:n] = k[:, h], v[:, h]
        kvc[h // 2, :nb, h % 2] = tile_blocks(kk, vv).astype(bfloat16)
    return kvc


def read_kv(kvc, n):
    """(k, v) [n, 8, 64] float32 from a cache tensor."""
    nb = -(-n // 16)
    t = np.asarray(kvc).reshape(4, CAPB, 2, 2048)[:, :nb].astype(np.float32)
    k = t[..., :1024].reshape(4, nb, 2, 8, 16, 8).transpose(1, 4, 0, 2, 3, 5)
    v = t[..., 1024:].reshape(4, nb, 2, 2, 8, 8, 8).transpose(1, 3, 5, 0, 2, 4, 6)
    k = k.reshape(nb * 16, 8, 64)[:n]
    v = v.reshape(nb * 16, 8, 64)[:n]
    return k, v


def from_device(y):
    """[6 k][4 c][4 rb][8 tok][32] -> [8, 2880]: rg c + 4 k."""
    y = np.asarray(y, np.float64).reshape(NRG_B, C, R, TOK, RB)
    return y.transpose(3, 0, 1, 2, 4).reshape(TOK, -1)[:, : M.D]


# ------------------------------------------------------------- reference


def ref_states(w, ids, P, layers):
    """The CPU model (g's float32 functions) on a prompt of P tokens and 16
    more, through the layers up to max(layers): per layer the prompt's (k, v)
    [P, 8, 64] float64 and the 16 rows' input hidden state [16, D]."""
    kv = [
        [torch.zeros(8, 0, 64), torch.zeros(8, 0, 64)] for _ in range(max(layers) + 1)
    ]
    out = {}
    for new, part, pos in (
        (False, ids[:P], range(P)),
        (True, ids[P : P + 16], range(P, P + 16)),
    ):
        x = w.embed(torch.as_tensor(part))
        for L in range(max(layers) + 1):
            if new and L in layers:
                out[L] = (
                    kv[L][0].transpose(0, 1).double().numpy(),
                    kv[L][1].transpose(0, 1).double().numpy(),
                    x.double().numpy(),
                )
            n1, n2 = w.norms(L)
            x = x + g.attention(w.attn(L), L, g.rmsnorm(x, n1), kv[L], list(pos))
            m, _ = g.moe(w, L, g.rmsnorm(x, n2))
            x = x + m
    return out


def prompt(w, n):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(w.path.parent / "tokenizer.json"))
    text = " ".join(
        ["Speculative decoding verifies a block of drafted tokens in one pass."]
        * (n // 8 + 8)
    )
    ids = tok.encode(text).ids[:n]
    assert len(ids) == n
    return ids


# ------------------------------------------------------------------ test


class Dispatch:
    def __init__(self):
        from air.backend.xrt import XRTBackend

        self.be = XRTBackend(
            instance_name="attn16", output_format="elf", stack_size=4096
        )
        self.run_ = self.be.load(self.be.compile(build_module()))

    def args(self, x1, wd, lb, P, L, kvc):
        xt = np.ascontiguousarray(M.to_tiles2(x1).view(np.int32).reshape(NCB, CW))
        out = np.zeros((NRG_B, C, R, YW), np.float32)
        return (xt, wd, pack_blob(lb, P), kvc, out, *scalars(P, L))

    def __call__(self, *a):
        r = self.run_(*a)
        return np.asarray(r[4]), np.asarray(r[3]).reshape(4, CAPB, 2, 2048)

    def device_ms(self, a, perf):
        self.be.n_perf_iters, self.be.n_warmup_iters = perf, 5
        dev = []
        for _ in range(3):
            self.run_(*a)
            dev.append(self.be.last_latency_us)
        self.be.n_perf_iters = 0
        return min(dev) * 1e-3


def check(d, w, L, P, st, wd, lb, kvc, rows, label):
    """One dispatch at P of layer L on rows `rows` of the 16; kvc the cache
    tensor holding 0 .. P - 1. Returns (passed, new kvc, the float64 rows'
    (k, v), result row)."""
    kp, vp, hs = st
    a = w.attn(L)
    n1, _ = w.norms(L)
    x1 = M.rmsnorm(hs[rows], n1.double().numpy())
    args = d.args(x1, wd, lb, P, L, kvc)
    t0 = time.perf_counter()
    y, kvc_out = d(*args)
    t_call = time.perf_counter() - t0
    o_dev = from_device(y) + a["bo"].double().numpy()
    o_ref, (kr, vr) = M.attention_reference(a, L, x1, (kp, vp), P)
    _, rel = M.compare(o_dev, o_ref)
    kd, vd = read_kv(kvc_out, P + TOK)
    _, rk = M.compare(kd[P:], kr)
    _, rv = M.compare(vd[P:], vr)
    # the prefix is untouched
    k0, v0 = read_kv(kvc, P)
    same = bool(np.array_equal(kd[:P], k0) and np.array_equal(vd[:P], v0))
    ok = rel < 1e-2 and rk < 1e-2 and rv < 1e-2 and same
    res = dict(
        label=label,
        layer=L,
        P=P,
        scalars=[int(v) for v in scalars(P, L)],
        rel_out=float(rel),
        rel_k=float(rk),
        rel_v=float(rv),
        prefix_intact=same,
        call_ms=t_call * 1e3,
        passed=bool(ok),
    )
    print(
        f"layer {L} P={P:5d} {label}: out vs float64 rel L2 {rel:.2e}, cache k "
        f"{rk:.2e} v {rv:.2e}, prefix intact {same}: {'PASS' if ok else 'FAIL'}",
        flush=True,
    )
    return ok, kvc_out, (kr, vr), res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-p", "--print-module-only", action="store_true")
    ap.add_argument("--compile-only", action="store_true")
    ap.add_argument("--layers", default="0,1")
    ap.add_argument("--positions", default="20,140,600,1100")
    ap.add_argument("--time-at", default="140,1100")
    ap.add_argument("--sweep", default="", help="extra P values to time (full layer)")
    ap.add_argument("--perf", type=int, default=20)
    ap.add_argument("--output")
    ap.add_argument("--debug-proj", action="store_true")
    a = ap.parse_args()
    if a.print_module_only:
        print(build_module())
        return
    compile_kernels()
    if a.compile_only:
        from air.backend.xrt import XRTBackend

        be = XRTBackend(instance_name="attn16", output_format="elf", stack_size=4096)
        be.compile(build_module())
        print("compiled")
        return
    if a.debug_proj:
        run_proj(g.GptOssQ4nx(), 0)
        return
    layers = [int(v) for v in a.layers.split(",")]
    positions = [int(v) for v in a.positions.split(",")]
    w = g.GptOssQ4nx()
    t0 = time.perf_counter()
    d = Dispatch()
    print(f"compiled and loaded in {time.perf_counter() - t0:.1f} s", flush=True)
    packed = {L: (pack_wd(w, L), pack_lb(w, L)) for L in layers}
    ids = prompt(w, max(positions) + 16)
    results, ok = [], True
    for P in positions:
        t0 = time.perf_counter()
        sts = ref_states(w, ids[: P + 16], P, layers)
        print(
            f"reference states at P={P}: {time.perf_counter() - t0:.1f} s", flush=True
        )
        for L in layers:
            kp, vp, hs = sts[L]
            wd, lb = packed[L]
            kvc = seed_kv(kp, vp)
            ok1, kvc1, (kr, vr), r1 = check(
                d, w, L, P, (kp, vp, hs), wd, lb, kvc, slice(0, 8), "rows 0-7"
            )
            # the second dispatch reads the first one's appended rows
            k2 = np.concatenate([kp, kr])
            v2 = np.concatenate([vp, vr])
            ok2, _, _, r2 = check(
                d,
                w,
                L,
                P + 8,
                (k2, v2, hs),
                wd,
                lb,
                kvc1,
                slice(8, 16),
                "rows 8-15, the cache of the first dispatch",
            )
            results += [r1, r2]
            ok &= ok1 and ok2
            if P in [int(v) for v in a.time_at.split(",") if v]:
                args = d.args(
                    M.rmsnorm(hs[:8], w.norms(L)[0].double().numpy()), wd, lb, P, L, kvc
                )
                ms = d.device_ms(args, a.perf)
                n = scalars(P, L)[4]
                print(
                    f"layer {L} P={P}: device {ms:.3f} ms (start+wait, mean of "
                    f"{a.perf}, best of 3), {n} KV blocks per head",
                    flush=True,
                )
                results.append(dict(layer=L, P=P, device_ms=ms, blocks=n))
    if a.sweep:
        L = 1
        wd, lb = packed[L]
        x1 = np.random.default_rng(0).standard_normal((TOK, M.D))
        kvc = np.zeros((4, CAPB, 2, 2048), bfloat16)
        pts = []
        for P in [int(v) for v in a.sweep.split(",")]:
            ms = d.device_ms(d.args(x1, wd, lb, P, L, kvc), a.perf)
            n = scalars(P, L)[4]
            pts.append((n, ms))
            print(
                f"sweep full layer P={P}: {n} blocks per head, device {ms:.3f} ms",
                flush=True,
            )
            results.append(dict(sweep_P=P, blocks=n, device_ms=ms))
        if len(pts) > 1:
            n_, m_ = np.array(pts).T
            slope, floor = np.polyfit(n_, m_, 1)
            print(
                f"sweep fit: {slope * 1e3:.2f} us per block per head, floor {floor:.3f} ms"
            )
            results.append(dict(us_per_block=slope * 1e3, floor_ms=floor))
    d.be.unload()
    if a.output:
        Path(a.output).write_text(json.dumps(results, indent=2, default=float) + "\n")
    print("PASS!" if ok else "failed.")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()

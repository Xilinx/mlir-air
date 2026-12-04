# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The target's Q4_1 LM head (201088 x 2880) for 8 rows in ONE dispatch on
all 32 cores, for the drafters (drafter_npu*.py); verify_b8's head is 7
dispatches of dense16 on 4 columns (8 shim channels).

Core (c, r) (columns 0-7, rows 2-5; k = 4 c + r) owns row blocks k 198 ..
k 198 + 197 (6336 >= 6284, the rest zero), in 9 chunks of 22: per chunk the
23 x chunks once, each against the chunk's 22 blocks of that column block.
Column c's memtile takes the weights on both of the column's shim MM2S
channels (channel h: cores 2h, 2h + 1, a block each per step); x comes once
per dispatch on channel 0 ahead of the weights, stays in the memtile and is
broadcast down the column 9 times (the weights then a counted loop of
11-pair gets: a one-off get ahead of a ring on one channel lowers to a
repeat-count task, at most 255 repeats); each core's 22 row blocks per chunk
gather in the memtile and leave on the column's shim S2MM.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "kernel_tests"))

import model_b8 as M  # noqa: E402
import verify_b8 as V  # noqa: E402
from air import api as air  # noqa: E402
from air.api import f32, i32, ui8  # noqa: E402
from air.api._index import coerce_index  # noqa: E402

g = M.g
R, RB, BB, TOK, NCB = M.R, M.RB, M.BB, M.TOK, M.NCB
NC = 8  # columns
ROW0 = 2
NCH, NJ = 9, 22  # chunks per core, row blocks per chunk
RBC = NCH * NJ  # 198 row blocks per core
NRB = NC * R * RBC  # 6336
CH = M.CHUNK2
YW = TOK * RB
NSTEP = NCH * NCB * NJ  # block pairs per shim channel: 4554
KU = 11  # block pairs per memtile get (4554 = 414 x 11)
VOCAB = g.VOCAB
LM_RB = VOCAB // RB  # 6284
XP, WP, K9, K22, K23 = 0, 1, 8, 9, 10


def compile_kernel():
    peano = os.environ["PEANO_INSTALL_DIR"]
    inc = Path(os.environ["MLIR_AIE_INSTALL_DIR"]) / "include"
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
            f"-I{HERE / 'kernels'}",
            "-c",
            str(HERE / "kernels" / "draft_head.cc"),
            "-o",
            "draft_head.o",
        ],
        check=True,
    )


def build_module():
    k_ = lambda n, s=(): air.extern(
        n, link_with="draft_head.o", scalars=list(s)
    )  # noqa: E731
    hd_init, hd_zero, hd_x = k_("hd_init"), k_("hd_zero"), k_("hd_x")
    hd_blk, hd_flush = k_("hd_blk", [i32]), k_("hd_flush", [i32])
    X = air.tensor([NCB, CH], ui8)
    WL = air.tensor([NC, 2, NCH * NCB * NJ, 2 * BB], ui8)
    Y = air.tensor([NC, NCH, R, NJ * YW], f32)
    w_ex = air.channel("WEx", size=[NC, 2])
    w_l1 = air.channel("WL1", size=[NC, R])
    x_b = air.channel("XB", size=[NC, 1], broadcast_shape=[NC, R])
    y_a = air.channel("YA", size=[NC, R])
    y_o = air.channel("YO", size=[NC])

    with air.launch(name="head32") as launch:

        @launch.body
        def _():
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    def l2(shape, col, dt=ui8):
                        return air.alloc(shape, dt, scope=seg.private(), column=col)

                    for c in range(NC):
                        w_ex.put(X, indices=[c, 0])
                    for c in range(NC):
                        for h in range(2):
                            w_ex.put(WL[c, h, :, :], indices=[c, h])
                    for c in range(NC):
                        y_o.get(Y[c, :, :, :], indices=[c])
                    for c in range(NC):
                        lx = l2([NCB, CH], c)
                        w_ex.get(lx, indices=[c, 0])
                        # a counted loop (a one-off get ahead of a ring on
                        # one channel becomes a repeat-count task, at most
                        # 255): KU block pairs per get
                        lw = [l2([KU, 2, BB], c) for _ in range(2)]
                        for _ in air.sequential(0, NSTEP // KU):
                            for h in range(2):
                                w_ex.get(lw[h], indices=[c, h])
                            for r in range(R):
                                w_l1.put(lw[r // 2][:, r % 2, :], indices=[c, r])
                        for _ in air.sequential(0, NCH):
                            x_b.put(lx, indices=[c, 0])
                        for _ in air.sequential(0, NCH):
                            grp = l2([R, NJ * YW], c, f32)
                            for r in range(R):
                                y_a.get(grp[r, :], indices=[c, r])
                            y_o.put(grp, indices=[c])
                            air.dealloc(grp)

                    with air.herd(
                        [range(NC), range(R)], name="hd", shape=(NC, R), at=(0, ROW0)
                    ) as he:

                        @he.body
                        def _(tx, ty):
                            p = he.private()
                            ws = [air.alloc([BB], ui8, scope=p) for _ in range(2)]
                            xs = [air.alloc([CH], ui8, scope=p) for _ in range(2)]
                            xc = air.alloc([CH], ui8, scope=p)
                            acc = air.alloc([NJ * 256], f32, scope=p)
                            yb = air.alloc([YW], f32, scope=p)
                            cnt = air.alloc([16], i32, scope=p)

                            def rt(k):
                                return coerce_index(cnt[k])

                            hd_init(cnt)
                            for _c in air.sequential(0, rt(K9)):
                                hd_zero(acc)
                                for _cb in air.sequential(0, rt(K23)):
                                    with air.ops.branch(cnt[XP] < 1) as b:
                                        x_b.get(xs[0], indices=[tx, ty])
                                        hd_x(xs[0], xc, cnt)
                                    with b.otherwise():
                                        x_b.get(xs[1], indices=[tx, ty])
                                        hd_x(xs[1], xc, cnt)
                                    for j in air.sequential(0, rt(K22)):
                                        with air.ops.branch(cnt[WP] < 1) as b:
                                            w_l1.get(ws[0], indices=[tx, ty])
                                            hd_blk(xc, ws[0], acc, cnt, j)
                                        with b.otherwise():
                                            w_l1.get(ws[1], indices=[tx, ty])
                                            hd_blk(xc, ws[1], acc, cnt, j)
                                for j in air.sequential(0, rt(K22)):
                                    hd_flush(acc, yb, j)
                                    y_a.put(yb, indices=[tx, ty])

    return launch.build(target="npu2")


def head_blocks(w):
    """The bundle's head as row blocks [6284, 23, BB]."""
    t = w.raw("lm_head.weight").view(torch.uint8).numpy()  # [3142, 23, 2, BB]
    rb = t.transpose(0, 2, 1, 3).reshape(-1, NCB, BB)
    assert rb.shape[0] == LM_RB
    return rb


def pack_head(w):
    """WL [8 col][2 ch][9 chunks * 23 cb * 22 j][2 BB]: core k = 4 c + r owns
    row blocks k 198 + 22 chunk + j; channel h carries cores 2h, 2h + 1."""
    rb = head_blocks(w)
    full = np.zeros((NRB, NCB, BB), np.uint8)
    full[:LM_RB] = rb
    # [c][r][chunk][j][cb][BB] -> [c][h][chunk][cb][j][r%2][BB]
    t = full.reshape(NC, 2, 2, NCH, NJ, NCB, BB)  # c, h, r%2, chunk, j, cb
    t = t.transpose(0, 1, 3, 5, 4, 2, 6)  # c, h, chunk, cb, j, r%2, BB
    return np.ascontiguousarray(t).reshape(NC, 2, NCH * NCB * NJ, 2 * BB)


def from_device(y):
    """Y [8 c][9 chunk][4 r][22 j][8 tok][32] -> logits [8, vocab]."""
    y = np.asarray(y, np.float32).reshape(NC, NCH, R, NJ, TOK, RB)
    y = y.transpose(4, 0, 2, 1, 3, 5).reshape(TOK, -1)  # c, r, chunk, j = rb order
    return y[:, :VOCAB]


def packed_head(w, cache, log=print):
    """pack_head(w) as cache/head32.npy, repacked when the target bundle or
    the packer changes."""
    import layers24 as L

    identity = L.cache_identity(w, (pack_head, head_blocks))
    made = L.weight_cache(
        Path(cache), identity, {"head32": lambda: pack_head(w)}, "head32", log
    )
    return made["head32"]


class Head32:
    """drafter_npu.Head's interface: logits [8, vocab] of x [8, D] (normed)."""

    def __init__(self, w, dev=None, root=None, cache=None, spin=True, log=print):
        import pyxrt as xrt

        import drafter_npu as DN

        self.spin = spin
        root = Path(root or DN.BUILD)
        art = V.compile_program(root, "head32", compile_kernel, build_module, "head32")
        self.dev = dev or xrt.device(0)
        b = self.b = V.Bufs(self.dev)
        self.prog = V.Program(self.dev, art)
        cache = cache or os.environ.get("GPT_OSS_DRAFT_CACHE", str(M.CACHE / "draft"))
        self.WL, wl = b.new(NC * 2 * NCH * NCB * NJ * 2 * BB)
        wl[:] = packed_head(w, cache, log).view(np.uint8).ravel()
        self.WL.sync(b.TO)
        self.X, self.xm = b.new(NCB * CH)
        self.Y, self.ym = b.new(NC * NCH * R * NJ * YW * 4)
        self.run, _ = self.prog.run([self.X, self.WL, self.Y])
        self.t = dict(put=0.0, go=0.0, get=0.0)

    def __call__(self, x):
        c = time.perf_counter
        t0 = c()
        xt = V.to_tiles2(x)
        self.xm[: xt.nbytes] = xt.view(np.uint8)
        self.X.sync(self.b.TO, xt.nbytes, 0)
        t1 = c()
        self.prog.go(self.run, self.spin)
        t2 = c()
        self.Y.sync(self.b.FROM)
        lg = from_device(self.ym.view(np.float32))
        self.t["put"] += t1 - t0
        self.t["go"] += t2 - t1
        self.t["get"] += c() - t2
        return lg


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-p", "--print-module-only", action="store_true")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--output")
    a = ap.parse_args()
    if a.print_module_only:
        print(build_module())
        return
    import drafter_npu as DN

    w = g.GptOssQ4nx()
    h32 = Head32(w)
    old = DN.Head(w, h32.dev)
    rng = np.random.default_rng(0)
    x = rng.standard_normal((TOK, M.D)) * rng.uniform(0.3, 3, M.D)
    got = h32(x)
    want = old(x)
    _, rel = M.compare(got, want)
    agree = int((got.argmax(-1) == want.argmax(-1)).sum())
    ts = []
    for _ in range(a.n):
        t0 = h32.t["go"]
        h32(x)
        ts.append(h32.t["go"] - t0)
    to = []
    for _ in range(a.n):
        t0 = time.perf_counter()
        old(x)
        to.append(time.perf_counter() - t0)
    tc = []
    for _ in range(a.n):
        t0 = time.perf_counter()
        h32(x)
        tc.append(time.perf_counter() - t0)
    ok = rel < 1e-5 and agree == TOK
    res = dict(
        rel_vs_verify_b8_head=float(rel),
        argmax_agree=agree,
        dispatch_ms_median=float(np.median(ts) * 1e3),
        call_ms_median=float(np.median(tc) * 1e3),
        verify_b8_head_call_ms_median=float(np.median(to) * 1e3),
        passed=bool(ok),
    )
    print(json.dumps(res))
    if a.output:
        Path(a.output).write_text(json.dumps(res, indent=1) + "\n")
    print("PASS!" if ok else "failed.")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()

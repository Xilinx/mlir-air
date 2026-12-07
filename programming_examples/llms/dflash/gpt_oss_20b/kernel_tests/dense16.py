# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# A Q4_1 projection of the GPT-OSS bundle against 8 token rows through
# q41_b8_* on 4 columns of 4 cores: row group g goes to column g % 4, core row
# r of a column takes row block r. Each column's shim streams its own row
# groups' blocks, as the bundle stores them, on two channels (row blocks 0-1
# and 2-3) into the column memtile, which hands one block to each core. x goes
# once per column into a spare memtile (columns 1, 0, 6, 7) and is broadcast
# down the column one column block at a time, with its block. A column's four
# row blocks of a row group gather in its memtile and leave on one shim
# channel.
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import model_b8 as M  # noqa: E402
from air import api as air  # noqa: E402
from air.api import f32, ui8  # noqa: E402
from q41_b8 import bench, compile_kernel  # noqa: E402

g = M.g
R, RB, BB, TOK = M.R, M.RB, M.BB, M.TOK
C = 4  # columns
COL0, ROW0 = 2, 2
YW = TOK * RB  # one row block of y: 8 tokens x 32 rows
XCOL = (1, 0, 6, 7)  # the memtile holding x for each array column


def build_module(nrg, ncb):
    assert nrg % C == 0, "pad the row groups to a multiple of the columns"
    n = nrg // C  # row groups per column
    nblk = n * ncb  # blocks per core
    assert nblk % 2 == 0, "the cores take their blocks two at a time"
    k_ = lambda s: air.extern(s, link_with="q41_b8.o")  # noqa: E731
    zero, block, flush = k_("q41_b8_zero"), k_("q41_b8_block"), k_("q41_b8_flush")
    # the bundle's [nrg, ncb, R, BB] seen as [n, C, ncb, R, BB]: column i owns
    # [:, i]; the same bytes, no host retile
    Wt = air.tensor([n, C, ncb, R, BB], ui8)
    X = air.tensor([ncb, M.CHUNK2], ui8)
    Y = air.tensor([n, C, R, YW], f32)  # = [nrg, R, YW]
    w_ex = air.channel("WEx", size=[C, 2])
    w_l1 = air.channel("WL1", size=[C, R])
    x_b = air.channel("XB", size=[C, 1], broadcast_shape=[C, R])
    y_a = air.channel("YA", size=[C, R])
    y_o = air.channel("YO", size=[C])
    x_l2c = air.channel("XL2", size=[C])

    with air.launch(name="dense16") as launch:

        @launch.body
        def _():
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    for i in range(C):
                        x_l2c.put(X, indices=[i])
                        for h in range(2):
                            w_ex.put(Wt[:, i, :, 2 * h : 2 * h + 2, :], indices=[i, h])
                        y_o.get(Y[:, i, :, :], indices=[i])
                    col = lambda i: COL0 + i  # noqa: E731
                    # weights: one block pair per shim channel per round
                    for i in range(C):
                        lw = [
                            air.alloc([2, BB], ui8, scope=seg.private(), column=col(i))
                            for _ in range(2)
                        ]
                        # x stays in a spare memtile (the column's own has no
                        # S2MM channel left) and goes down the column with
                        # each block; its own loop, so AIR counts the reuse
                        lx = air.alloc(
                            [ncb, M.CHUNK2], ui8, scope=seg.private(), column=XCOL[i]
                        )
                        x_l2c.get(lx, indices=[i])
                        for _ in air.sequential(0, n):
                            for cb in air.sequential(0, ncb):
                                x_b.put(lx[cb, :], indices=[i, 0])
                        # one flat loop, which AIR double-buffers in L2
                        for _ in air.sequential(0, nblk):
                            for h in range(2):
                                w_ex.get(lw[h], indices=[i, h])
                            for r in range(R):
                                w_l1.put(lw[r // 2][r % 2, :], indices=[i, r])
                    # y: a column's four row blocks of a row group, then out
                    for i in range(C):
                        for _ in air.sequential(0, n):
                            grp = air.alloc(
                                [R, YW], f32, scope=seg.private(), column=col(i)
                            )
                            for r in range(R):
                                y_a.get(grp[r, :], indices=[i, r])
                            y_o.put(grp, indices=[i])
                            air.dealloc(grp)

                    with air.herd(
                        [range(C), range(R)], name="mm", shape=(C, R), at=(COL0, ROW0)
                    ) as h:

                        @h.body
                        def _(tx, ty):
                            p = h.private()
                            # two weight and x buffers, filled alternately
                            ws = [air.alloc([BB], ui8, scope=p) for _ in range(2)]
                            xs = [air.alloc([M.CHUNK2], ui8, scope=p) for _ in range(2)]
                            acc = air.alloc([YW], f32, scope=p)
                            y = air.alloc([YW], f32, scope=p)
                            for k in air.sequential(0, nblk // 2):
                                for half in range(2):
                                    cb = (k * 2 + half) % ncb
                                    with air.ops.branch(cb == 0):
                                        zero(acc)
                                    w_l1.get(ws[half], indices=[tx, ty])
                                    x_b.get(xs[half], indices=[tx, ty])
                                    block(xs[half], ws[half], acc)
                                    with air.ops.branch(cb == ncb - 1):
                                        flush(acc, y)
                                        y_a.put(y, indices=[tx, ty])

    return launch.build(target="npu2")


def by_core(y, nrg):
    """y [TOK, nrg * R * RB] -> [nrg, R, TOK * RB], as the cores write it."""
    return y.reshape(TOK, nrg, R, RB).transpose(1, 2, 0, 3).reshape(nrg, R, YW)


def load_part(w, layer, parts):
    import torch

    raws = [
        w.raw(f"model.layers.{layer}.self_attn.{p}.weight").view(torch.uint8).numpy()
        for p in parts
    ]
    raw = np.concatenate(raws, 0)  # [nrg, ncb, R, BB]
    pad = -raw.shape[0] % C
    if pad:
        raw = np.concatenate([raw, np.zeros((pad,) + raw.shape[1:], raw.dtype)], 0)
    return np.ascontiguousarray(raw)


def run_one(name, raw, seed, repeat):
    import torch
    from air.backend.xrt import XRTBackend

    nrg, ncb = raw.shape[:2]
    K = ncb * M.CB
    x = np.random.default_rng(seed).standard_normal((TOK, K)).astype(np.float32)
    x = x.astype(bfloat16).astype(np.float32)
    xt = np.ascontiguousarray(M.to_tiles2(x).reshape(ncb, M.CHUNK2))
    blocks = raw.transpose(0, 2, 1, 3).reshape(nrg * R, ncb, BB)
    emul = M.emulate_q41(blocks, x).astype(np.float64)
    wf = g.dequant_q4_1(torch.from_numpy(np.ascontiguousarray(blocks))).numpy()
    exact = x.astype(np.float64) @ wf.astype(np.float64).T

    be = XRTBackend(instance_name="dense16", output_format="elf", stack_size=4096)
    run = be.load(be.compile(build_module(nrg, ncb)))
    out = np.zeros((nrg, R, YW), np.float32)
    times = []
    got = None
    for _ in range(repeat):
        t0 = time.perf_counter()
        got = run(raw, xt, out)[2]
        times.append(time.perf_counter() - t0)
    # the device alone: run.start() + wait2() averaged over 20 runs, without
    # the invoker's per-call BO allocation, copies and syncs
    be.n_perf_iters, be.n_warmup_iters = 20, 5
    dev = []
    for _ in range(3):
        run(raw, xt, out)
        dev.append(be.last_latency_us)
    be.n_perf_iters = 0
    be.unload()
    got = np.asarray(got, np.float64).reshape(nrg, R, YW)
    res = dict(part=name, nrg=nrg, ncb=ncb, blocks_per_core=nrg * ncb // C)
    ok = True
    for what, ref, limit in (("emulation", emul, 1e-4), ("exact", exact, 1e-3)):
        cos, rel = M.compare(got, by_core(ref, nrg))
        res[what] = dict(cos=float(cos), rel=float(rel))
        print(f"{name} vs {what}: cos {cos:.7f} rel L2 {rel:.2e}")
        ok &= rel < limit
    best = min(times)
    wbytes = raw.nbytes
    dbest = min(dev) * 1e-6
    res.update(
        device_ms=dbest * 1e3,
        device_gbps=wbytes / dbest / 1e9,
        device_us_per_block=dbest * 1e6 / res["blocks_per_core"],
        dispatch_ms=best * 1e3,
        times_ms=[t * 1e3 for t in times],
        weight_bytes=wbytes,
        gbps=wbytes / best / 1e9,
        us_per_block=best * 1e6 / res["blocks_per_core"],
        passed=bool(ok),
    )
    print(
        f"{name}: {'PASS' if ok else 'FAIL'} dispatch {best * 1e3:.3f} ms "
        f"(all {', '.join(f'{t * 1e3:.3f}' for t in times)}), "
        f"{wbytes / 1e6:.2f} MB -> {res['gbps']:.1f} GB/s, "
        f"{res['us_per_block']:.2f} us per block per core"
    )
    print(
        f"{name}: device (start+wait, mean of 20, best of 3) {dbest * 1e3:.3f} ms, "
        f"{res['device_gbps']:.1f} GB/s, "
        f"{res['device_us_per_block']:.2f} us per block per core"
    )
    return res, xt


PARTS = {"qkv": ("q_proj", "k_proj", "v_proj"), "o": ("o_proj",)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-p", "--print-module-only", action="store_true")
    ap.add_argument("--parts", default="qkv,o")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repeat", type=int, default=10)
    ap.add_argument("--bench", action="store_true", help="also time the kernel alone")
    ap.add_argument(
        "--nrg", type=int, help="keep only the first NRG row groups (a sweep)"
    )
    ap.add_argument("--output")
    a = ap.parse_args()
    if a.print_module_only:
        print(build_module(M.NRG_QKV, M.NCB))
        return
    compile_kernel()
    w = g.GptOssQ4nx()
    results, ok = [], True
    for name in a.parts.split(","):
        raw = load_part(w, a.layer, PARTS[name])
        if a.nrg:
            raw = np.ascontiguousarray(raw[: a.nrg])
        res, xt = run_one(name, raw, a.seed, a.repeat)
        results.append(res)
        ok &= res["passed"]
    if a.bench:
        us = bench(raw, xt)
        print(f"kernel alone: {us:.3f} us per block")
        results.append(dict(kernel_us_per_block=us))
    if a.output:
        Path(a.output).write_text(json.dumps(results, indent=2) + "\n")
    print("PASS!" if ok else "failed.")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()

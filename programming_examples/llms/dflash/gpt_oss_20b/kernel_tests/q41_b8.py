# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# A Q4_1 projection of the GPT-OSS bundle against 8 token rows through
# q41_b8_* on one column of four cores: each core takes one 32-row block of a
# row group of four, the blocks as the bundle stores them, and x as bfp16 tiles
# per column block alongside.
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import model_b8 as M  # noqa: E402
from air import api as air  # noqa: E402
from air.api import bf16, f32, ui8  # noqa: E402

g = M.g
R, RB, BB, TOK = M.R, M.RB, M.BB, M.TOK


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
            f"-I{inc}",
            "-c",
            str(HERE.parent / "kernels" / "q41_b8.cc"),
            "-o",
            "q41_b8.o",
        ],
        check=True,
    )


def build_module(nrg, ncb):
    k_ = lambda n: air.extern(n, link_with="q41_b8.o")  # noqa: E731
    zero, block, flush = k_("q41_b8_zero"), k_("q41_b8_block"), k_("q41_b8_flush")
    Wt = air.tensor([nrg, ncb, R, BB], ui8)
    X = air.tensor([ncb, M.CHUNK], ui8)
    Y = air.tensor([nrg, R, TOK * RB], bf16)
    w_l2 = air.channel("WL2")
    w_l1 = air.channel("WL1", size=[1, R])
    x_l2 = air.channel("XL2")
    x_l1 = air.channel("XL1", size=[1, 1], broadcast_shape=[1, R])
    y_out = air.channel("YOut", size=[1, R])

    with air.launch(name="q41_b8") as launch:

        @launch.body
        def _():
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    x_l2.put(X)
                    l2x = air.alloc([ncb, M.CHUNK], ui8, scope=seg.private())
                    x_l2.get(l2x)
                    l2w = air.alloc([R, BB], ui8, scope=seg.private())
                    for rg in air.sequential(0, nrg):
                        for cb in air.sequential(0, ncb):
                            w_l2.put(Wt[rg, cb, :, :])
                            w_l2.get(l2w)
                            for r in range(R):
                                w_l1.put(l2w[r, :], indices=[0, r])
                            x_l1.put(l2x[cb, :], indices=[0, 0])
                    for r in range(R):
                        y_out.get(Y[:, r, :], indices=[0, r])

                    with air.herd([range(1), range(R)], name="mm", shape=(1, R)) as h:

                        @h.body
                        def _(tx, ty):
                            p = h.private()
                            w = air.alloc([BB], ui8, scope=p)
                            x = air.alloc([M.CHUNK], ui8, scope=p)
                            acc = air.alloc([TOK * RB], f32, scope=p)
                            y = air.alloc([TOK * RB], bf16, scope=p)
                            for rg in air.sequential(0, nrg):
                                zero(acc)
                                for cb in air.sequential(0, ncb):
                                    w_l1.get(w, indices=[tx, ty])
                                    x_l1.get(x, indices=[tx, ty])
                                    block(x, w, acc)
                                flush(acc, y)
                                y_out.put(y, indices=[tx, ty])

    return launch.build(target="npu2")


def build_bench(reps):
    """One core: the block kernel `reps` times on a block already in L1, to
    time the kernel without its DMA."""
    k_ = lambda n: air.extern(n, link_with="q41_b8.o")  # noqa: E731
    zero, block, flush = k_("q41_b8_zero"), k_("q41_b8_block"), k_("q41_b8_flush")
    Wt = air.tensor([BB], ui8)
    X = air.tensor([M.CHUNK], ui8)
    Y = air.tensor([TOK * RB], bf16)
    w_in, x_in, y_out = air.channel("WIn"), air.channel("XIn"), air.channel("YOut")

    with air.launch(name="q41_bench") as launch:

        @launch.body
        def _():
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    w_in.put(Wt)
                    x_in.put(X)
                    y_out.get(Y)
                    with air.herd([range(1)], name="b", shape=(1,)) as h:

                        @h.body
                        def _(tx):
                            p = h.private()
                            w = air.alloc([BB], ui8, scope=p)
                            x = air.alloc([M.CHUNK], ui8, scope=p)
                            acc = air.alloc([TOK * RB], f32, scope=p)
                            y = air.alloc([TOK * RB], bf16, scope=p)
                            w_in.get(w)
                            x_in.get(x)
                            zero(acc)
                            for _ in air.sequential(0, reps):
                                block(x, w, acc)
                            flush(acc, y)
                            y_out.put(y)

    return launch.build(target="npu2")


def bench(raw, xt, reps=20000):
    """Microseconds per block call, from two dispatch lengths (the difference
    removes the dispatch overhead)."""
    from air.backend.xrt import XRTBackend

    per = {}
    for n in (reps, 3 * reps):
        be = XRTBackend(instance_name="q41_bench", output_format="elf", stack_size=4096)
        run = be.load(be.compile(build_bench(n)))
        y = np.zeros(TOK * RB, bfloat16)
        ts = []
        for _ in range(5):
            t0 = time.perf_counter()
            run(np.ascontiguousarray(raw[0, 0, 0]), np.ascontiguousarray(xt[0]), y)
            ts.append(time.perf_counter() - t0)
        be.unload()
        per[n] = min(ts)
    return (per[3 * reps] - per[reps]) * 1e6 / (2 * reps)


def by_core(y, nrg):
    """y [TOK, nrg * R * RB] -> [nrg, R, TOK * RB], as the cores write it."""
    return y.reshape(TOK, nrg, R, RB).transpose(1, 2, 0, 3).reshape(nrg, R, TOK * RB)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-p", "--print-module-only", action="store_true")
    ap.add_argument("--part", default="q_proj")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--output")
    a = ap.parse_args()
    w = g.GptOssQ4nx()
    name = f"model.layers.{a.layer}.self_attn.{a.part}.weight"
    raw = w.raw(name).view(__import__("torch").uint8).numpy()  # [nrg, ncb, 4, BB]
    nrg, ncb = raw.shape[:2]
    module = build_module(nrg, ncb)
    if a.print_module_only:
        print(module)
        return
    compile_kernel()
    K = ncb * M.CB
    x = np.random.default_rng(a.seed).standard_normal((TOK, K)).astype(np.float32)
    x = x.astype(bfloat16).astype(np.float32)
    xt = M.to_tiles(x).reshape(ncb, M.CHUNK)
    # blocks in row order: row group, then the 4 row blocks of a group
    blocks = raw.transpose(0, 2, 1, 3).reshape(nrg * R, ncb, BB)
    # the cores write bf16
    emul = M.emulate_q41(blocks, x).astype(bfloat16).astype(np.float64)
    wf = g.dequant_q4_1(__import__("torch").from_numpy(blocks)).numpy()
    exact = x.astype(np.float64) @ wf.astype(np.float64).T
    from air.backend.xrt import XRTBackend

    be = XRTBackend(instance_name="q41_b8", output_format="elf", stack_size=4096)
    art = be.compile(module)
    run = be.load(art)
    out = np.zeros((nrg, R, TOK * RB), bfloat16)
    times = []
    for _ in range(a.repeat):
        t0 = time.perf_counter()
        got = run(np.ascontiguousarray(raw), xt, out)[2]
        times.append(time.perf_counter() - t0)
    be.unload()
    got = got.astype(np.float64)
    result = dict(part=a.part, layer=a.layer, blocks_per_core=nrg * ncb)
    ok = True
    for what, ref, limit in (("emulation", emul, 1e-3), ("exact", exact, 1.5e-2)):
        cos, rel = M.compare(got, by_core(ref, nrg))
        result[what] = dict(cos=cos, rel=rel)
        print(f"vs {what}: cos {cos:.7f} rel L2 {rel:.2e}")
        ok &= rel < limit
    best = min(times)
    kernel_us = bench(raw, xt)
    result["kernel_us_per_block"] = kernel_us
    print(
        f"kernel alone: {kernel_us:.3f} us per block ({kernel_us * 1.8e3:.0f} cycles at 1.8 GHz)"
    )
    result.update(
        dispatch_ms=best * 1e3, us_per_block=best * 1e6 / (nrg * ncb), passed=bool(ok)
    )
    print(
        f"dispatch {best * 1e3:.2f} ms, {result['us_per_block']:.2f} us per block per core"
    )
    if a.output:
        Path(a.output).write_text(json.dumps(result, indent=2) + "\n")
    print("PASS!" if ok else "failed.")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()

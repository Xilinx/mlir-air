# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# One MXFP4 expert of the GPT-OSS bundle against 8 token rows through mx_b8_*
# on one column of four cores, each taking one 32-row block of a row group of
# four as the bundle stores them:
#   gate/up: both row groups of a pair per column block, then the clamped
#            SwiGLU of the pair into h;
#   down:    the device's h through the down row groups.
# Checked against model_b8's emulation of the kernel arithmetic and the exact
# expert, plus the block kernel's time on its own.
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

import model_b8 as M  # noqa: E402
from air import api as air  # noqa: E402
from air.api import bf16, f32, i32, ui8  # noqa: E402

g = M.g
R, RB, BB, TOK, NCB = M.R, M.RB, M.BB, M.TOK, M.NCB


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
            str(HERE.parent / "kernels" / "mx_b8.cc"),
            "-o",
            "mx_b8.o",
        ],
        check=True,
    )


def kernels():
    k_ = lambda n, s=(): air.extern(
        n, link_with="mx_b8.o", scalars=list(s)
    )  # noqa: E731
    return (
        k_("mx_b8_zero"),
        k_("mx_b8_block", [i32]),
        k_("mx_b8_flush"),
        k_("mx_b8_glu"),
        k_("mx_b8_block2", [i32]),
    )


def build_module(nrg, parts, name):
    """parts = 2: row groups in gate/up pairs, each pair's SwiGLU out;
    parts = 1: each row group's product out."""
    zero, block, flush, glu, block2 = kernels()
    Wt = air.tensor([nrg, parts, NCB, R, BB], ui8)
    X = air.tensor([NCB, M.CHUNK2], ui8)
    Y = air.tensor([nrg, R, TOK * RB], bf16 if parts == 2 else f32)
    w_l2 = air.channel("WL2")
    w_l1 = air.channel("WL1", size=[1, R])
    x_l2 = air.channel("XL2")
    x_l1 = air.channel("XL1", size=[1, 1], broadcast_shape=[1, R])
    y_out = air.channel("YOut", size=[1, R])

    with air.launch(name=name) as launch:

        @launch.body
        def _():
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    x_l2.put(X)
                    l2x = air.alloc([NCB, M.CHUNK2], ui8, scope=seg.private())
                    x_l2.get(l2x)
                    # a column block's parts in one transfer per core
                    l2w = air.alloc([parts, R, BB], ui8, scope=seg.private())
                    for rg in air.sequential(0, nrg):
                        for cb in air.sequential(0, NCB):
                            w_l2.put(Wt[rg, :, cb, :, :])
                            w_l2.get(l2w)
                            for r in range(R):
                                w_l1.put(l2w[:, r, :], indices=[0, r])
                            x_l1.put(l2x[cb, :], indices=[0, 0])
                    for r in range(R):
                        y_out.get(Y[:, r, :], indices=[0, r])

                    with air.herd([range(1), range(R)], name="mm", shape=(1, R)) as h:

                        @h.body
                        def _(tx, ty):
                            p = h.private()
                            wp = air.alloc([parts * BB], ui8, scope=p)
                            x = air.alloc([M.CHUNK2], ui8, scope=p)
                            accs = [
                                air.alloc([TOK * RB], f32, scope=p)
                                for _ in range(parts)
                            ]
                            y = air.alloc(
                                [TOK * RB], bf16 if parts == 2 else f32, scope=p
                            )
                            for rg in air.sequential(0, nrg):
                                for acc in accs:
                                    zero(acc)
                                for cb in air.sequential(0, NCB):
                                    w_l1.get(wp, indices=[tx, ty])
                                    x_l1.get(x, indices=[tx, ty])
                                    if parts == 2:
                                        block2(x, wp, accs[0], accs[1], cb)
                                    else:
                                        block(x, wp, accs[0], cb)
                                if parts == 2:
                                    glu(accs[0], accs[1], y)
                                else:
                                    flush(accs[0], y)
                                y_out.put(y, indices=[tx, ty])

    return launch.build(target="npu2")


def build_bench(reps, name):
    """One core: the block kernel `reps` times on a block already in L1."""
    zero, block, flush, _, _ = kernels()
    Wt, X = air.tensor([BB], ui8), air.tensor([M.CHUNK2], ui8)
    Y = air.tensor([TOK * RB], f32)
    w_in, x_in, y_out = air.channel("WIn"), air.channel("XIn"), air.channel("YOut")

    with air.launch(name=name) as launch:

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
                            x = air.alloc([M.CHUNK2], ui8, scope=p)
                            acc = air.alloc([TOK * RB], f32, scope=p)
                            y = air.alloc([TOK * RB], f32, scope=p)
                            w_in.get(w)
                            x_in.get(x)
                            zero(acc)
                            for _ in air.sequential(0, reps):
                                block(x, w, acc, 1)
                            flush(acc, y)
                            y_out.put(y)

    return launch.build(target="npu2")


def run(module, name, *args):
    from air.backend.xrt import XRTBackend

    be = XRTBackend(instance_name=name, output_format="elf", stack_size=4096)
    loaded = be.load(be.compile(module))
    best, out = None, None
    for _ in range(3):
        t0 = time.perf_counter()
        out = loaded(*args)
        dt = time.perf_counter() - t0
        best = dt if best is None else min(best, dt)
    be.unload()
    return out, best


def by_core(y, nrg):
    return y.reshape(TOK, nrg, R, RB).transpose(1, 2, 0, 3).reshape(nrg, R, TOK * RB)


def from_core(y, nrg):
    return np.asarray(y).reshape(nrg, R, TOK, RB).transpose(2, 0, 1, 3).reshape(TOK, -1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--expert", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output")
    a = ap.parse_args()
    w = g.GptOssQ4nx()
    name = f"model.layers.{a.layer}.ffn_gate_up_down_exps.weight"
    t = w._f.get_slice(name)[a.expert].view(torch.uint8).numpy()  # [69, 23, 4, BB]
    gu = np.ascontiguousarray(t[:46].reshape(23, 2, NCB, R, BB))
    dn = np.ascontiguousarray(t[46:].reshape(23, 1, NCB, R, BB))
    compile_kernel()
    # x: a post-norm activation scale, rounded to bf16
    x = np.random.default_rng(a.seed).standard_normal((TOK, M.D)).astype(np.float32)
    x = x.astype(bfloat16).astype(np.float32)
    gate, up, down, gb, ub, db = (
        t_.double().numpy() for t_ in w.expert(a.layer, a.expert)
    )

    # gate/up + SwiGLU
    out = np.zeros((23, R, TOK * RB), bfloat16)
    res, dt_gu = run(
        build_module(23, 2, "mx_gu"),
        "mx_gu",
        gu,
        M.to_tiles2(x).reshape(NCB, M.CHUNK2),
        out,
    )
    h_dev = from_core(res[2].astype(np.float32), 23)[:, : M.D]
    rows = lambda blk: blk.transpose(0, 2, 1, 3).reshape(-1, NCB, BB)  # noqa: E731
    x_pad = np.pad(x, ((0, 0), (0, M.D_PAD - M.D)))
    eg = M.emulate_mxfp4(rows(gu[:, 0]), x_pad)[:, : M.D]
    eu = M.emulate_mxfp4(rows(gu[:, 1]), x_pad)[:, : M.D]
    h_emul = M.swiglu(eg.astype(np.float64), eu.astype(np.float64))
    xd = x.astype(np.float64)
    h_exact = M.swiglu(xd @ gate.T + gb, xd @ up.T + ub)

    # down on the device's h
    out = np.zeros((23, R, TOK * RB), np.float32)
    res, dt_dn = run(
        build_module(23, 1, "mx_dn"),
        "mx_dn",
        dn,
        M.to_tiles2(h_dev).reshape(NCB, M.CHUNK2),
        out,
    )
    y_dev = from_core(res[2].astype(np.float32), 23)[:, : M.D]
    h_pad = np.pad(h_dev, ((0, 0), (0, M.D_PAD - M.D)))
    y_emul = M.emulate_mxfp4(rows(dn[:, 0]), h_pad)[:, : M.D].astype(np.float64)
    y_exact = h_exact @ down.T + db
    result, ok = dict(layer=a.layer, expert=a.expert), True
    for what, got, ref, limit in (
        ("h vs emulation", h_dev, h_emul, 2e-2),
        ("h vs exact", h_dev, h_exact, 3e-2),
        ("down vs emulation", y_dev, y_emul, 1e-4),
        ("expert vs exact", y_dev, y_exact, 4e-2),
    ):
        cos, rel = M.compare(got, ref)
        result[what] = dict(cos=cos, rel=rel)
        print(f"{what}: cos {cos:.7f} rel L2 {rel:.2e}")
        ok &= rel < limit

    # the block kernel alone, from dispatches of two lengths
    per = {}
    one = np.ascontiguousarray(gu[0, 0, 1, 0])
    for n in (20000, 60000):
        _, per[n] = run(
            build_bench(n, "mx_bench"),
            "mx_bench",
            one,
            M.to_tiles2(x).reshape(NCB, M.CHUNK2)[1].copy(),
            np.zeros(TOK * RB, bfloat16),
        )
    us = (per[60000] - per[20000]) * 1e6 / 40000
    result.update(kernel_us_per_block=us, passed=bool(ok))
    print(f"kernel alone: {us:.3f} us per block")
    if a.output:
        Path(a.output).write_text(json.dumps(result, indent=2) + "\n")
    print("PASS!" if ok else "failed.")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()

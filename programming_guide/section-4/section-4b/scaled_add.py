# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Section 4b: calling an external C++ kernel. Computes C = alpha * A + B
with a kernel written against the AIE API and compiled by Peano."""

import argparse

import numpy as np
from ml_dtypes import bfloat16

from air import api as air
from air.api import bf16, f32, i32
from air.backend.xrt_runner import XRTRunner

N = 65536
TILE = 2048
ALPHA = 0.5

scaled_add = air.extern("scaled_add_bf16", link_with="scaled_add.o", scalars=[f32, i32])


def build(cores):
    A = air.tensor([N], bf16)
    B = air.tensor([N], bf16)
    C = air.tensor([N], bf16)

    with air.launch(name="scaled_add") as launch:

        @launch.body
        def _():
            with air.segment(name="segment_0") as seg:

                @seg.body
                def _():
                    with air.herd(
                        [range(0, N, TILE)], name="herd_0", shape=(cores,)
                    ) as h:

                        @h.body
                        def _(tx):
                            tile = slice(tx * TILE, (tx + 1) * TILE)
                            a = air.alloc([TILE], bf16, scope=h.private())
                            b = air.alloc([TILE], bf16, scope=h.private())
                            c = air.alloc([TILE], bf16, scope=h.private())
                            air.ops.load(a, A[tile])
                            air.ops.load(b, B[tile])
                            scaled_add(a, b, c, ALPHA, TILE)
                            air.ops.store(c, C[tile])

    return launch


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cores", type=int, default=4, choices=[1, 2, 4])
    parser.add_argument("--iters", type=int, default=0)
    parser.add_argument("--trace-size", type=int, default=0)
    parser.add_argument("--target", default="auto", choices=["auto", "npu1", "npu2"])
    parser.add_argument("-p", "--print-module-only", action="store_true")
    args = parser.parse_args()

    launch = build(args.cores)
    if args.print_module_only:
        print(launch.mlir(target=args.target))
        raise SystemExit(0)

    module = launch.build(target=args.target)
    runner = XRTRunner(
        target_device=launch.target,
        omit_while_true_loop=False,
        instance_name="scaled_add",
        runtime_loop_tiling_sizes=[4, 4],
        n_perf_iters=args.iters,
        trace_size=args.trace_size,
        trace_offset=N * 2,
    )
    rng = np.random.default_rng(0)
    a = rng.standard_normal(N, dtype=np.float32).astype(bfloat16)
    b = rng.standard_normal(N, dtype=np.float32).astype(bfloat16)
    ref = (ALPHA * a.astype(np.float32) + b.astype(np.float32)).astype(bfloat16)
    raise SystemExit(
        runner.run_test(
            module, inputs=[a, b], expected_outputs=[ref], rtol=1e-2, atol=1e-2
        )
    )

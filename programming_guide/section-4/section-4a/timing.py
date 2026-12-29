# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Section 4a: measuring a design. Times C = A + B for a choice of core count
and vector width, and reports latency and effective bandwidth."""

import argparse

import numpy as np
from ml_dtypes import bfloat16

from air import api as air
from air.api import bf16
from air.backend.xrt_runner import XRTRunner

N = 4194304
TILE = 2048


def build(n, cores, vector):
    A = air.tensor([n], bf16)
    B = air.tensor([n], bf16)
    C = air.tensor([n], bf16)

    with air.launch(name="vector_add") as launch:

        @launch.body
        def _():
            with air.segment(name="segment_0") as seg:

                @seg.body
                def _():
                    with air.herd(
                        [range(0, n, TILE)], name="herd_0", shape=(cores,)
                    ) as h:

                        @h.body
                        def _(tx):
                            tile = slice(tx * TILE, (tx + 1) * TILE)
                            a = air.alloc(
                                [TILE], bf16, scope=h.private(), vector=vector
                            )
                            b = air.alloc(
                                [TILE], bf16, scope=h.private(), vector=vector
                            )
                            c = air.alloc(
                                [TILE], bf16, scope=h.private(), vector=vector
                            )
                            air.ops.load(a, A[tile])
                            air.ops.load(b, B[tile])
                            c[:] = a[:] + b[:]
                            air.ops.store(c, C[tile])

    return launch


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=N, help="vector length")
    parser.add_argument("--cores", type=int, default=4, choices=[1, 2, 4, 8])
    parser.add_argument(
        "--vector",
        type=int,
        default=None,
        help="vector width in lanes; 0 emits a scalar loop (default: per dtype)",
    )
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--target", default="auto", choices=["auto", "npu1", "npu2"])
    parser.add_argument("-p", "--print-module-only", action="store_true")
    args = parser.parse_args()

    launch = build(args.n, args.cores, args.vector)
    if args.print_module_only:
        print(launch.mlir(target=args.target))
        raise SystemExit(0)

    module = launch.build(target=args.target)
    runner = XRTRunner(
        target_device=launch.target,
        omit_while_true_loop=False,
        instance_name="vector_add",
        runtime_loop_tiling_sizes=[4, 4],
        n_perf_iters=args.iters,
    )
    rng = np.random.default_rng(0)
    a = rng.standard_normal(args.n, dtype=np.float32).astype(bfloat16)
    b = rng.standard_normal(args.n, dtype=np.float32).astype(bfloat16)
    ref = (a.astype(np.float32) + b.astype(np.float32)).astype(bfloat16)
    rc = runner.run_test(
        module, inputs=[a, b], expected_outputs=[ref], rtol=1e-2, atol=1e-2
    )
    if runner.last_latency_us:
        moved = 3 * args.n * 2  # bytes read and written in L3
        print(
            f"n={args.n} cores={args.cores} vector={args.vector}: "
            f"{runner.last_latency_us:.1f} us, "
            f"{moved / runner.last_latency_us / 1e3:.2f} GB/s"
        )
    raise SystemExit(rc)

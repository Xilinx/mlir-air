# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Section 5: what aircc does to a design. Computes C[i] = A[i] + B[i % TILE].

Every core reads the same B and streams its own part of A through a loop. The
program states neither a broadcast nor double buffering; aircc derives both.
"""

import argparse

import numpy as np

from air import api as air
from air.api import i32
from air.backend.xrt_runner import XRTRunner

N = 16384
CORES = 4
TILE = 512
SPAN = N // CORES


def build():
    A = air.tensor([N], i32)
    B = air.tensor([TILE], i32)
    C = air.tensor([N], i32)

    with air.launch(name="pipeline") as launch:

        @launch.body
        def _():
            with air.segment(name="segment_0") as seg:

                @seg.body
                def _():
                    with air.herd([range(CORES)], name="herd_0", shape=(CORES,)) as h:

                        @h.body
                        def _(tx):
                            a = air.alloc([TILE], i32, scope=h.private())
                            b = air.alloc([TILE], i32, scope=h.private())
                            c = air.alloc([TILE], i32, scope=h.private())
                            air.ops.load(b, B)
                            for i in air.sequential(0, SPAN, TILE):
                                base = tx * SPAN + i
                                air.ops.load(a, A[base : base + TILE])
                                c[:] = a[:] + b[:]
                                air.ops.store(c, C[base : base + TILE])

    return launch


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--debug-ir", action="store_true", help="keep the IR after every pass"
    )
    parser.add_argument("--omit-pingpong", default="", choices=["", "L1", "L2", "all"])
    parser.add_argument("--omit-auto-broadcast", action="store_true")
    parser.add_argument("--iters", type=int, default=0)
    parser.add_argument("--target", default="auto", choices=["auto", "npu1", "npu2"])
    parser.add_argument("-p", "--print-module-only", action="store_true")
    args = parser.parse_args()

    launch = build()
    if args.print_module_only:
        print(launch.mlir(target=args.target))
        raise SystemExit(0)

    module = launch.build(target=args.target)
    runner = XRTRunner(
        target_device=launch.target,
        omit_while_true_loop=False,
        instance_name="pipeline",
        runtime_loop_tiling_sizes=[4, 4],
        debug_ir=args.debug_ir,
        omit_pingpong=args.omit_pingpong,
        omit_auto_broadcast=args.omit_auto_broadcast,
        n_perf_iters=args.iters,
    )
    a = np.arange(N, dtype=np.int32)
    b = np.arange(TILE, dtype=np.int32) * 1000
    ref = a + np.tile(b, N // TILE)
    raise SystemExit(runner.run_test(module, inputs=[a, b], expected_outputs=[ref]))

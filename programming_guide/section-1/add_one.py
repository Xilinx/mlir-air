# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Section 1: the AIR hierarchy. Adds 1 to every element of a vector."""

import argparse

import numpy as np

from air import api as air
from air.api import i32

N = 4096
TILE = 1024


def build(cores):
    A = air.tensor([N], i32)
    C = air.tensor([N], i32)

    with air.launch(name="add_one") as launch:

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
                            a = air.alloc([TILE], i32, scope=h.private())
                            c = air.alloc([TILE], i32, scope=h.private())
                            air.ops.load(a, A[tx * TILE : (tx + 1) * TILE])
                            c[:] = a[:] + 1
                            air.ops.store(c, C[tx * TILE : (tx + 1) * TILE])

    return launch


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cores", type=int, default=1, choices=[1, 2, 4])
    parser.add_argument("--target", default="auto", choices=["auto", "npu1", "npu2"])
    parser.add_argument("-p", "--print-module-only", action="store_true")
    args = parser.parse_args()

    launch = build(args.cores)
    if args.print_module_only:
        print(launch.mlir(target=args.target))
        raise SystemExit(0)

    kernel = launch.compile(target=args.target)
    a = np.arange(N, dtype=np.int32)
    c = kernel(a)
    if np.array_equal(c, a + 1):
        print("PASS!")
    else:
        print("failed.")
        raise SystemExit(1)

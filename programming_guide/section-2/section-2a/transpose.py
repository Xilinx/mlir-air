# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Section 2a: DMA access patterns. Transposes a matrix in the data movers."""

import argparse

import numpy as np

from air import api as air
from air.api import i32

M = 64
T = 32


def build():
    A = air.tensor([M, M], i32)
    B = air.tensor([M, M], i32)

    with air.launch(name="transpose") as launch:

        @launch.body
        def _():
            with air.segment(name="segment_0") as seg:

                @seg.body
                def _():
                    with air.herd(
                        [range(0, M, T), range(0, M, T)], name="herd_0", shape=(2, 2)
                    ) as h:

                        @h.body
                        def _(tx, ty):
                            t = air.alloc([T, T], i32, scope=h.private())
                            # A two-dimensional window of A: T rows of T
                            # contiguous elements, row stride M.
                            air.ops.load(
                                t, A[tx * T : (tx + 1) * T, ty * T : (ty + 1) * T]
                            )
                            # The same tile walked with its axes swapped, written
                            # to the mirrored window of B.
                            air.ops.store(
                                t.transpose(1, 0),
                                B[ty * T : (ty + 1) * T, tx * T : (tx + 1) * T],
                            )

    return launch


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="auto", choices=["auto", "npu1", "npu2"])
    parser.add_argument("-p", "--print-module-only", action="store_true")
    args = parser.parse_args()

    launch = build()
    if args.print_module_only:
        print(launch.mlir(target=args.target))
        raise SystemExit(0)

    kernel = launch.compile(target=args.target)
    a = np.arange(M * M, dtype=np.int32).reshape(M, M)
    b = kernel(a)
    if np.array_equal(b, a.T):
        print("PASS!")
    else:
        print("failed.")
        raise SystemExit(1)

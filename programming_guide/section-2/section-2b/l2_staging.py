# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Section 2b: L3 -> L2 -> L1 staging through a segment. Computes C = A + 100."""

import argparse

import numpy as np

from air import api as air
from air.api import i32

N = 4096
TILE = 1024
CORES = 4


def build():
    A = air.tensor([N], i32)
    C = air.tensor([N], i32)

    with air.launch(name="l2_staging") as launch:

        @launch.body
        def _():
            with air.segment(name="segment_0") as seg:

                @seg.body
                def _():
                    # L2 buffers: allocated in the segment, held in mem tiles.
                    a_l2 = air.alloc([N], i32, scope=seg.private())
                    c_l2 = air.alloc([N], i32, scope=seg.private())

                    air.ops.load(a_l2, A)  # L3 -> L2

                    with air.herd(
                        [range(0, N, TILE)], name="herd_0", shape=(CORES,)
                    ) as h:

                        @h.body
                        def _(tx):
                            a = air.alloc([TILE], i32, scope=h.private())
                            c = air.alloc([TILE], i32, scope=h.private())
                            air.ops.load(
                                a, a_l2[tx * TILE : (tx + 1) * TILE]
                            )  # L2 -> L1
                            c[:] = a[:] + 100
                            air.ops.store(
                                c, c_l2[tx * TILE : (tx + 1) * TILE]
                            )  # L1 -> L2

                    air.ops.store(c_l2, C)  # L2 -> L3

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
    a = np.arange(N, dtype=np.int32)
    c = kernel(a)
    if np.array_equal(c, a + 100):
        print("PASS!")
    else:
        print("failed.")
        raise SystemExit(1)

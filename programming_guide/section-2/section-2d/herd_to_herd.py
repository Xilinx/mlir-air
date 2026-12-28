# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Section 2d: dataflow between herds. Computes C = 2 * (A + 1) in two stages.

The first herd computes T = A + 1 and sends each tile to the second herd over
an L1-to-L1 channel; the second computes C = T + T. T never leaves the array.
"""

import argparse

import numpy as np

from air import api as air
from air.api import i32

N = 8192
CORES = 4
TILE = 512
TRIPS = N // (CORES * TILE)

chan_in = air.channel("ChanIn", size=[CORES])
chan_mid = air.channel("ChanMid", size=[CORES])
chan_out = air.channel("ChanOut", size=[CORES])


def build():
    A = air.tensor([N], i32)
    C = air.tensor([N], i32)
    span = N // CORES

    with air.launch(name="herd_to_herd") as launch:

        @launch.body
        def _():
            with air.segment(name="segment_0") as seg:

                @seg.body
                def _():
                    for i in air.parallel(0, CORES):
                        chan_in.put(A[i * span : (i + 1) * span], indices=[i])

                    with air.herd([range(CORES)], name="producer", shape=(CORES,)) as p:

                        @p.body
                        def _(tx):
                            a = air.alloc([TILE], i32, scope=p.private())
                            t = air.alloc([TILE], i32, scope=p.private())
                            for _ in air.sequential(0, TRIPS):
                                chan_in.get(a, indices=[tx])
                                t[:] = a[:] + 1
                                chan_mid.put(t, indices=[tx])

                    with air.herd([range(CORES)], name="consumer", shape=(CORES,)) as q:

                        @q.body
                        def _(tx):
                            t = air.alloc([TILE], i32, scope=q.private())
                            c = air.alloc([TILE], i32, scope=q.private())
                            for _ in air.sequential(0, TRIPS):
                                chan_mid.get(t, indices=[tx])
                                c[:] = t[:] + t[:]
                                chan_out.put(c, indices=[tx])

                    for i in air.parallel(0, CORES):
                        chan_out.get(C[i * span : (i + 1) * span], indices=[i])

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
    if np.array_equal(c, 2 * (a + 1)):
        print("PASS!")
    else:
        print("failed.")
        raise SystemExit(1)

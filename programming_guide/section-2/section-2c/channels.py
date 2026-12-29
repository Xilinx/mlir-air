# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Section 2c: channels. Computes C[i] = A[i] + B[i % TILE] on CORES cores.

A is distributed over a channel bundle, one channel per core, and each core
consumes its quarter of A as a stream of tiles. B is broadcast: one put,
received by every core.
"""

import argparse

import numpy as np

from air import api as air
from air.api import i32

N = 8192
CORES = 4
QUARTER = N // CORES
TILE = 512

chan_a = air.channel("ChanA", size=[CORES])
chan_b = air.channel("ChanB", size=[1], broadcast_shape=[CORES])
chan_c = air.channel("ChanC", size=[CORES])


def build():
    A = air.tensor([N], i32)
    B = air.tensor([TILE], i32)
    C = air.tensor([N], i32)

    with air.launch(name="channels") as launch:

        @launch.body
        def _():
            with air.segment(name="segment_0") as seg:

                @seg.body
                def _():
                    # One put per channel of the bundle: QUARTER elements each.
                    for i in air.parallel(0, CORES):
                        chan_a.put(A[i * QUARTER : (i + 1) * QUARTER], indices=[i])
                    # One put, fanned out to all CORES receivers.
                    chan_b.put(B)

                    with air.herd([range(CORES)], name="herd_0", shape=(CORES,)) as h:

                        @h.body
                        def _(tx):
                            a = air.alloc([TILE], i32, scope=h.private())
                            b = air.alloc([TILE], i32, scope=h.private())
                            c = air.alloc([TILE], i32, scope=h.private())
                            chan_b.get(b, indices=[tx])
                            for _ in air.sequential(0, QUARTER // TILE):
                                # Each get takes the next TILE elements of the
                                # QUARTER-element put.
                                chan_a.get(a, indices=[tx])
                                c[:] = a[:] + b[:]
                                chan_c.put(c, indices=[tx])

                    for i in air.parallel(0, CORES):
                        chan_c.get(C[i * QUARTER : (i + 1) * QUARTER], indices=[i])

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
    b = np.arange(TILE, dtype=np.int32) * 1000
    c = kernel(a, b)
    if np.array_equal(c, a + np.tile(b, N // TILE)):
        print("PASS!")
    else:
        print("failed.")
        raise SystemExit(1)

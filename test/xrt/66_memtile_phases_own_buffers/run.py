# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# One memtile channel read in two loops, each loop into a buffer of its own.
#
# The memtile takes N1 blocks into a, sending each to cores A and B, then N2
# blocks into b, sending each to B alone. Both buffers are ping-ponged, so the
# DMA sees four buffers on its receive channel and two or four on each send
# channel. The stream delivers the blocks in program order, so a must take the
# first N1 and b the rest; a chain cycling over all four would hand A only
# some of the first N1. Each core sends every block it gets on to the host.

import argparse

import numpy as np

from air import api as air
from air.api.types import i32
from air.backend.xrt_runner import XRTRunner

N1, N2, B = 6, 10, 256


def build_module():
    X = air.tensor([N1 + N2, B], i32)
    YA = air.tensor([N1, B], i32)
    YB = air.tensor([N1 + N2, B], i32)
    rd, to_a, to_b, out_a, out_b = (
        air.channel(n) for n in ("Rd", "ToA", "ToB", "OutA", "OutB")
    )

    with air.launch(name="phases") as launch:

        @launch.body
        def _():
            rd.put(X)
            out_a.get(YA)
            out_b.get(YB)
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    a = air.alloc([B], i32, scope=seg.private())
                    b = air.alloc([B], i32, scope=seg.private())
                    for _i in air.sequential(0, N1):
                        rd.get(a)
                        to_a.put(a)
                        to_b.put(a)
                    for _i in air.sequential(0, N2):
                        rd.get(b)
                        to_b.put(b)

                    def forward(name, at, inp, out, n):
                        with air.herd([range(1)], name=name, shape=(1,), at=at) as h:

                            @h.body
                            def _(tx):
                                blk = air.alloc([B], i32, scope=h.private())
                                o = air.alloc([B], i32, scope=h.private())
                                for _j in air.sequential(0, n):
                                    inp.get(blk)
                                    o[:] = blk[:]
                                    out.put(o)

                    forward("a", (0, 2), to_a, out_a, N1)
                    forward("b", (1, 2), to_b, out_b, N1 + N2)

    return launch.build(target="npu2")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="run.py")
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("-p", "--print-module-only", action="store_true")
    parser.add_argument(
        "--output-format",
        type=str,
        choices=["xclbin", "elf"],
        default="xclbin",
        dest="output_format",
    )
    args = parser.parse_args()

    mlir_module = build_module()
    if args.print_module_only:
        print(mlir_module)
        exit(0)

    x = np.arange((N1 + N2) * B, dtype=np.int32).reshape(N1 + N2, B)
    runner = XRTRunner(
        verbose=args.verbose,
        output_format=args.output_format,
        instance_name="phases",
    )
    exit(runner.run_test(mlir_module, inputs=[x], expected_outputs=[x[:N1], x]))

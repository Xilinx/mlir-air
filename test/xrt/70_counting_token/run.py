# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Counting tokens bound to a shared L1 buffer (D90, formal/docs/SEMANTICS.md).
#
# handoff.mlir: two neighbouring cores hand a buffer to each other for two
# rounds. One writes x + 1 into it, the other reads it and sends back twice
# that, so y = (x + 1) * 2.
#
# two_writers.mlir: two cores write a half of a buffer each, with a pair of
# tokens each, and one core's DMA sends each half between its writer's
# tokens. Round k: the first half k * 1000 + i, the second k * 1000 + 100 + i.

import argparse
import os

import numpy as np

from air.backend.xrt_runner import XRTRunner
from air.ir import Context, Location, Module

HERE = os.path.dirname(os.path.abspath(__file__))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="run.py")
    parser.add_argument("test", choices=["handoff", "two_writers"])
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    with Context(), Location.unknown():
        module = Module.parse(open(os.path.join(HERE, args.test + ".mlir")).read())
        if args.test == "handoff":
            x = np.arange(32, dtype=np.int32).reshape(2, 16) * 3 - 7
            inputs, expected = [x], [(x + 1) * 2]
        else:
            y = np.array(
                [
                    [k * 1000 + (i if i < 8 else 100 + i) for i in range(16)]
                    for k in range(2)
                ],
                dtype=np.int32,
            )
            inputs, expected = [], [y]
        runner = XRTRunner(verbose=args.verbose, instance_name=args.test)
        exit(runner.run_test(module, inputs=inputs, expected_outputs=expected))

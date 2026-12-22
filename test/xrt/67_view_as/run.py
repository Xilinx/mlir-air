# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# One piece of L1 serves as an f32 accumulator and, once that is dead, as the
# bfp16ebs8 blocks sent out; the next round writes the accumulator again. The
# blocks of every round must reach the host intact: the core may not overwrite
# them while their transfer is still reading. A second path does the same in
# separate buffers and is the reference, bit for bit.

import argparse
import os
import tempfile

import filelock
import numpy as np

from air import api as air
from air.api import ops
from air.api.types import bf16, bfp16ebs8, f32, i8
from air.backend.xrt import XRTBackend

R, T = 6, 8  # rounds, 8x8 tiles per round


def build_module():
    X = air.tensor([R, T * 64], f32)
    out = air.tensor([R, T], bfp16ebs8)
    ref = air.tensor([R, T], bfp16ebs8)

    with air.launch(name="view_as", target="npu2") as launch:

        @launch.body
        def _():
            with air.herd([range(1)], name="h") as h:

                @h.body
                def _(tx):
                    p = h.private()
                    x = air.alloc([T * 64], f32, scope=p)
                    o = air.alloc([T * 64], bf16, scope=p)
                    raw = air.alloc([T * 64 * 4], i8, scope=p)
                    y = raw.view_as(f32, [T * 64])
                    blocks = raw.view_as(bfp16ebs8, [T])
                    y_ref = air.alloc([T * 64], f32, scope=p)
                    blocks_ref = air.alloc([T], bfp16ebs8, scope=p)
                    for r in air.sequential(0, R):
                        ops.load(x, X[r : r + 1, :])
                        y[:] = x[:] * 2.0
                        o[:] = ops.cast(y[:], bf16)
                        ops.encode_bfp16(o.reshape(T, 8, 8), blocks)
                        ops.store(blocks, out[r : r + 1, :])
                        y_ref[:] = x[:] * 2.0
                        o[:] = ops.cast(y_ref[:], bf16)
                        ops.encode_bfp16(o.reshape(T, 8, 8), blocks_ref)
                        ops.store(blocks_ref, ref[r : r + 1, :])

    return launch.build(target="npu2")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="run.py")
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

    rng = np.random.default_rng(0)
    x = rng.normal(size=(R, T * 64)).astype(np.float32)
    backend = XRTBackend(output_format=args.output_format, instance_name="view_as")
    art = backend.compile(mlir_module)
    with filelock.FileLock(os.path.join(tempfile.gettempdir(), "npu.lock")):
        run = backend.load(art)
        blank = np.zeros((R, T, 72), np.int8)
        res = run(x, blank, blank.copy())
        backend.unload()
    got, want = res[1].reshape(R, T, 72), res[2].reshape(R, T, 72)
    rounds = [np.array_equal(got[r], want[r]) for r in range(R)]
    print("rounds equal:", rounds)
    # the blocks are not trivially empty
    ok = all(rounds) and np.count_nonzero(want) > R * T * 36
    print("PASS!" if ok else "failed.")
    exit(0 if ok else -1)

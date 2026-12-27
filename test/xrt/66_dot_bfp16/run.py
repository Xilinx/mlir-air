# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# ops.dot on a bfp16ebs8 buffer filled by ops.encode_bfp16 computes, bit for bit, what
# the bf16 contraction computes: the bf16 one converts its a blocks to bfp16
# the same way. One core contracts the same x and w both ways; x is 16 rows
# by 256 columns as [k/8][row group][8][8], w is 256 x 32 as [n/8][k/8][8][8].
# encode_bfp16(transpose=True) of x with every tile transposed (xt) must give
# the same blocks as encode_bfp16 of x, so its contraction matches bit for bit.

import argparse
import os
import tempfile

import filelock
import numpy as np
from ml_dtypes import bfloat16

from air import api as air
from air.api import ops
from air.api.types import bf16, bfp16ebs8, f32
from air.backend.xrt import XRTBackend

KB, MB, NB = 32, 2, 4  # K/8, M/8, N/8


def build_module():
    X = air.tensor([KB, MB, 8, 8], bf16)
    W = air.tensor([NB, KB, 8, 8], bf16)
    Y = air.tensor([NB, MB, 8, 8], f32)  # bf16 contraction
    # bfp16 blocks of x, then of xt (transposed back); one tensor, as an xclbin
    # kernel takes at most 5 arguments
    Q = air.tensor([2, NB, MB, 8, 8], f32)
    XT = air.tensor([KB, MB, 8, 8], bf16)  # x, each tile transposed

    with air.launch(name="dot_bfp16", target="npu2") as launch:

        @launch.body
        def _():
            with air.herd([range(1)], name="h") as h:

                @h.body
                def _(tx):
                    p = h.private()
                    x = air.alloc([KB, MB, 8, 8], bf16, scope=p)
                    w = air.alloc([NB, KB, 8, 8], bf16, scope=p)
                    xq = air.alloc([KB, MB], bfp16ebs8, scope=p)
                    y = air.alloc([NB, MB, 8, 8], f32, scope=p)
                    q = air.alloc([NB, MB, 8, 8], f32, scope=p)
                    xt = air.alloc([KB, MB, 8, 8], bf16, scope=p)
                    xtq = air.alloc([KB, MB], bfp16ebs8, scope=p)
                    qt = air.alloc([NB, MB, 8, 8], f32, scope=p)
                    ops.load(x, X)
                    ops.load(xt, XT)
                    ops.fill(qt, 0.0)
                    ops.load(w, W)
                    ops.fill(y, 0.0)
                    ops.fill(q, 0.0)
                    ops.dot(x, w, acc=y, inline=True)
                    ops.encode_bfp16(x, xq)
                    ops.dot(xq, w, acc=q, inline=True)
                    ops.encode_bfp16(xt, xtq, transpose=True)
                    ops.dot(xtq, w, acc=qt, inline=True)
                    ops.store(y, Y)
                    ops.store(q, Q[0:1, :, :, :, :])
                    ops.store(qt, Q[1:2, :, :, :, :])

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
    # Rows of very different magnitudes, so a block's shared exponent rounds
    # its small values.
    x = rng.normal(size=(KB, MB, 8, 8)) * np.exp2(rng.integers(-6, 6, (1, 1, 8, 1)))
    x = x.astype(bfloat16)
    w = rng.normal(size=(NB, KB, 8, 8)).astype(bfloat16)
    backend = XRTBackend(output_format=args.output_format, instance_name="dot_bfp16")
    art = backend.compile(mlir_module)
    with filelock.FileLock(os.path.join(tempfile.gettempdir(), "npu.lock")):
        run = backend.load(art)
        out = np.zeros((NB, MB, 8, 8), np.float32)
        xt = np.ascontiguousarray(x.transpose(0, 1, 3, 2))
        res = run(x, w, out, np.zeros((2,) + out.shape, np.float32), xt)
        backend.unload()
    q = res[3].reshape((2,) + out.shape)
    y = np.stack([res[2].reshape(out.shape), q[0]])
    same = np.array_equal(y[0].view(np.uint32), y[1].view(np.uint32))
    same_t = np.array_equal(q[0].view(np.uint32), q[1].view(np.uint32))
    # block (n, m) += a block (k, m) @ b block (n, k): [m, k] @ [k, n]
    want = np.einsum("kmia,nkaj->nmij", x.astype(np.float32), w.astype(np.float32))
    close = np.allclose(y[0], want, rtol=0, atol=0.02 * np.abs(want).max())
    print("bfp16 blocks == bf16 contraction:", "yes" if same else "NO")
    print("bf16 contraction ~ float reference:", "yes" if close else "NO")
    print("transposed encode == encode:", "yes" if same_t else "NO")
    ok = same and close and same_t
    print("PASS!" if ok else "failed.")
    exit(0 if ok else -1)

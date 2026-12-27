# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Section 3: a complete design. Computes C = A + B on bf16 vectors.

The launch iterates over CHUNK-element chunks. Each iteration stages one chunk
of A and B into L2, four cores add one TILE each, and the sum is staged back
through L2 to C.
"""

import argparse
import os
import tempfile

import filelock

import numpy as np
from ml_dtypes import bfloat16

from air import api as air
from air.api import bf16

N = 65536
CHUNK = 8192
TILE = 2048
CORES = CHUNK // TILE


def build():
    A = air.tensor([N], bf16)
    B = air.tensor([N], bf16)
    C = air.tensor([N], bf16)

    with air.launch([range(0, N, CHUNK)], name="vector_add") as launch:

        @launch.body
        def _(lx):
            with air.segment(name="segment_0") as seg:

                @seg.body
                def _():
                    chunk = slice(lx * CHUNK, (lx + 1) * CHUNK)
                    a_l2 = air.alloc([CHUNK], bf16, scope=seg.private())
                    b_l2 = air.alloc([CHUNK], bf16, scope=seg.private())
                    c_l2 = air.alloc([CHUNK], bf16, scope=seg.private())
                    air.ops.load(a_l2, A[chunk])
                    air.ops.load(b_l2, B[chunk])

                    with air.herd(
                        [range(0, CHUNK, TILE)], name="herd_0", shape=(CORES,)
                    ) as h:

                        @h.body
                        def _(tx):
                            tile = slice(tx * TILE, (tx + 1) * TILE)
                            a = air.alloc([TILE], bf16, scope=h.private())
                            b = air.alloc([TILE], bf16, scope=h.private())
                            c = air.alloc([TILE], bf16, scope=h.private())
                            air.ops.load(a, a_l2[tile])
                            air.ops.load(b, b_l2[tile])
                            c[:] = a[:] + b[:]
                            air.ops.store(c, c_l2[tile])

                    air.ops.store(c_l2, C[chunk])

    return launch


def reference(a, b):
    return (a.astype(np.float32) + b.astype(np.float32)).astype(bfloat16)


def inputs():
    rng = np.random.default_rng(0)
    a = rng.standard_normal(N, dtype=np.float32).astype(bfloat16)
    b = rng.standard_normal(N, dtype=np.float32).astype(bfloat16)
    return a, b


def run_kernel(launch, target, output_format):
    """Compile, then call the result like a function."""
    kernel = launch.compile(target=target, output_format=output_format)
    a, b = inputs()
    c = kernel(a, b)
    ok = np.allclose(
        c.astype(np.float32), reference(a, b).astype(np.float32), rtol=1e-2, atol=1e-2
    )
    print("PASS!" if ok else "failed.")
    return 0 if ok else 1


def run_runner(launch, target, output_format):
    """Compile, run and compare against a reference with XRTRunner."""
    from air.backend.xrt_runner import XRTRunner

    module = launch.build(target=target)
    runner = XRTRunner(
        target_device=launch.target,
        omit_while_true_loop=False,
        output_format=output_format,
        instance_name="vector_add",
        runtime_loop_tiling_sizes=[4, 4],
    )
    a, b = inputs()
    return runner.run_test(
        module, inputs=[a, b], expected_outputs=[reference(a, b)], rtol=1e-2, atol=1e-2
    )


def run_backend(launch, target, output_format):
    """Drive XRTBackend directly: compile to files, load them, invoke."""
    from air.backend.xrt import XRTBackend

    module = launch.build(target=target)
    backend = XRTBackend(
        target_device=launch.target,
        omit_while_true_loop=False,
        output_format=output_format,
        instance_name="vector_add",
        runtime_loop_tiling_sizes=[4, 4],
    )
    artifact = backend.compile(module)
    print("binary:", artifact.output_binary)
    print("instructions:", artifact.insts)
    a, b = inputs()
    c = np.zeros(N, dtype=bfloat16)
    # Serialize NPU use with the other host interfaces, which take this lock.
    with filelock.FileLock(os.path.join(tempfile.gettempdir(), "npu.lock")):
        invoke = backend.load(artifact)
        results = invoke(a, b, c)
        backend.unload()
    ok = np.allclose(
        results[2].astype(np.float32),
        reference(a, b).astype(np.float32),
        rtol=1e-2,
        atol=1e-2,
    )
    print("PASS!" if ok else "failed.")
    return 0 if ok else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--host", default="kernel", choices=["kernel", "runner", "backend"]
    )
    parser.add_argument("--target", default="auto", choices=["auto", "npu1", "npu2"])
    parser.add_argument("--output-format", default="xclbin", choices=["xclbin", "elf"])
    parser.add_argument("-p", "--print-module-only", action="store_true")
    args = parser.parse_args()

    launch = build()
    if args.print_module_only:
        print(launch.mlir(target=args.target))
        raise SystemExit(0)

    host = {"kernel": run_kernel, "runner": run_runner, "backend": run_backend}
    raise SystemExit(host[args.host](launch, args.target, args.output_format))

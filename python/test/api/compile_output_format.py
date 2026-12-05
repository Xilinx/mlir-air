# ./python/test/api/compile_output_format.py -*- Python -*-

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# RUN: %PYTHON %s | FileCheck %s

"""launch.compile() leaves the output format to the target unless given one.

npu3 only has the full-ELF flow, so compile(target="npu3") with no
output_format must not ask the backend for an xclbin. aircc is stubbed out:
the backend picks and checks the format before it looks for the tool, so the
stub's error is what a compile that got past the check raises.

A backend left to choose the format chooses again on every compile, and the
L1 hint on an out-of-memory failure quotes the launch's target, not the host's.
"""

import os
import tempfile

import air.backend.xrt as xrt
from air import api as air
from air.api._compile import _annotate_l1_failure
from air.api.types import bf16


def _no_aircc(name):
    raise RuntimeError(f"{name} stubbed out")


xrt.resolve_tool = _no_aircc


def build(target):
    A = air.tensor([64, 64], bf16)
    B = air.tensor([64, 64], bf16)
    with air.launch(name="copy", target=target) as launch:

        @launch.body
        def _():
            with air.herd([range(0, 64, 64), range(0, 64, 64)]) as h:

                @h.body
                def _(tx, ty):
                    a = air.alloc([64, 64], bf16, scope=h.private())
                    air.ops.load(a, A[0:64, 0:64])
                    air.ops.store(a, B[0:64, 0:64])

    return launch


os.chdir(tempfile.mkdtemp())
for target, kwargs in [
    ("npu3", {}),
    ("npu3", {"output_format": "xclbin"}),
]:
    print("\nTEST:", target, kwargs)
    try:
        build(target).compile(target=target, **kwargs)
    except Exception as e:
        print(f"{type(e).__name__}: {e}")

# One backend, no format given, reused as the detected device changes.
backend = xrt.XRTBackend()
for target in ["npu2", "npu3"]:
    print("\nTEST: reused backend on", target)
    os.environ["AIR_TARGET_DEVICE"] = target
    try:
        backend.compile(build(target).build(target=target))
    except Exception as e:
        print(f"{type(e).__name__}: {e}")
    print("output_format:", backend.output_format)

print("\nTEST: L1 hint")
for target in ["npu2", "npu3"]:
    print(_annotate_l1_failure(RuntimeError("exceeded available memory"), 1024, target))

# CHECK-LABEL: TEST: npu3 {}
# CHECK: AirBackendError: aircc stubbed out

# CHECK-LABEL: TEST: npu3 {'output_format': 'xclbin'}
# CHECK: AirBackendError: output_format='xclbin' is not supported for npu3

# CHECK-LABEL: TEST: reused backend on npu2
# CHECK: AirBackendError: aircc stubbed out
# CHECK: output_format: xclbin
# CHECK-LABEL: TEST: reused backend on npu3
# CHECK: AirBackendError: aircc stubbed out
# CHECK: output_format: elf

# CHECK-LABEL: TEST: L1 hint
# CHECK: against 64 KB available
# CHECK: against 128 KB available

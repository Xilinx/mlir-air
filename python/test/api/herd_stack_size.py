# ./python/test/api/herd_stack_size.py -*- Python -*-

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# RUN: %PYTHON %s | FileCheck %s

"""air.herd(stack_size=...) stamps the herd's stack_size, which air-to-aie
gives each of its cores (test/Conversion/AIRToAIE/air_herd_stack_size.mlir).
Without the argument the herd has none and takes the design's.
"""

from air import api as air
from air.api import ops
from air.api.types import f32


def build(**herd_kwargs):
    x = air.tensor([16], f32)
    y = air.tensor([16], f32)
    with air.launch(name="ss", target="npu2") as launch:

        @launch.body
        def _():
            with air.herd([range(1), range(1)], name="h", **herd_kwargs) as h:

                @h.body
                def _(tx, ty):
                    a = air.alloc([16], f32, scope=h.private(), vector=16)
                    ops.load(a, x[:])
                    a[:] = a[:] * 2.0
                    ops.store(a, y[:])

    return str(launch.build())


def herd_line(text):
    return [l.strip() for l in text.splitlines() if "air.herd @" in l][0]


print("set:", "stack_size = 2048 : i32" in herd_line(build(stack_size=2048)))
# CHECK: set: True

print("default:", "stack_size" in build())
# CHECK: default: False

# The attribute is on the herd, beside the placement it was given with.
print(
    "with at:",
    all(
        a in herd_line(build(stack_size=1024, at=(2, 2)))
        for a in ("stack_size = 1024 : i32", "x_loc = 2", "y_loc = 2")
    ),
)
# CHECK: with at: True

for bad in (0, -16, 1.5, True, "2k"):
    try:
        build(stack_size=bad)
    except ValueError as e:
        print("error:", e)
# CHECK: error: herd 'h': stack_size=0 is not a positive number of bytes
# CHECK: error: herd 'h': stack_size=-16 is not a positive number of bytes
# CHECK: error: herd 'h': stack_size=1.5 is not a positive number of bytes
# CHECK: error: herd 'h': stack_size=True is not a positive number of bytes
# CHECK: error: herd 'h': stack_size='2k' is not a positive number of bytes

for big in (2**31, 2**32):
    try:
        build(stack_size=big)
    except ValueError as e:
        print("error:", e)
# CHECK: error: herd 'h': stack_size=2147483648 does not fit the i32 stack_size attribute
# CHECK: error: herd 'h': stack_size=4294967296 does not fit the i32 stack_size attribute

print(
    "largest:",
    "stack_size = 2147483647 : i32" in herd_line(build(stack_size=2**31 - 1)),
)
# CHECK: largest: True

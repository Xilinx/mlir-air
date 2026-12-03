# ./python/test/api/herd_rounding_mode.py -*- Python -*-

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# RUN: %PYTHON %s | FileCheck %s

"""air.herd(rounding_mode=...) sets the rounding mode the herd's cores use.

The name is an aie::rounding_mode and the attribute carries its encoding;
without the argument the herd has no attribute and the compiler chooses.
"""

from air import api as air
from air.api.types import bf16


def build(**herd_kwargs):
    x = air.tensor([16], bf16)
    y = air.tensor([16], bf16)
    with air.launch(name="rm", target="npu2") as launch:

        @launch.body
        def _():
            with air.herd([range(1), range(1)], name="h", **herd_kwargs) as h:

                @h.body
                def _(tx, ty):
                    a = air.alloc([16], bf16, scope=h.private())
                    air.ops.load(a, x[:])
                    a[:] = a[:] * a[:]
                    air.ops.store(a, y[:])

    return str(launch.build())


for mode in ("floor", "conv_even", "positive_inf"):
    text = build(rounding_mode=mode)
    herd = next(l for l in text.splitlines() if "air.herd @h" in l)
    print(mode, "->", herd[herd.index("rounding_mode") :].split(",")[0].rstrip("}"))
# CHECK: floor -> rounding_mode = 0 : i32
# CHECK: conv_even -> rounding_mode = 12 : i32
# CHECK: positive_inf -> rounding_mode = 9 : i32

print("default:", "rounding_mode" in build())
# CHECK: default: False

try:
    build(rounding_mode="nearest")
except ValueError as e:
    print("error:", e)
# CHECK: error: herd 'h': rounding_mode='nearest' is not an aie::rounding_mode

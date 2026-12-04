# ./python/test/api/herd_rounding_mode.py -*- Python -*-

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# RUN: %PYTHON %s | FileCheck %s

"""air.herd(rounding_mode=...) gives the herd's vector results that round to
bf16 the arith roundingmode of that name. Scalar math and f32 results keep
none, and without the argument nothing does.
"""

from air import api as air
from air.api import ops
from air.api.types import bf16, f32


def build(**herd_kwargs):
    x = air.tensor([16], f32)
    y = air.tensor([16], bf16)
    s = air.tensor([1], f32)
    with air.launch(name="rm", target="npu2") as launch:

        @launch.body
        def _():
            with air.herd([range(1), range(1)], name="h", **herd_kwargs) as h:

                @h.body
                def _(tx, ty):
                    a = air.alloc([16], f32, scope=h.private(), vector=16)
                    b = air.alloc([16], bf16, scope=h.private(), vector=16)
                    r = air.alloc([1], f32, scope=h.private())
                    ops.load(a, x[:])
                    ops.load(r, s[:])
                    r[:] = r[:] * 2.0
                    b[:] = ops.cast(a[:], bf16)
                    b[:] = b[:] * b[:]
                    ops.store(b, y[:])

    return str(launch.build())


def ops_of(text, name):
    return [l.strip() for l in text.splitlines() if name in l]


for mode in ("downward", "to_nearest_even", "upward"):
    text = build(rounding_mode=mode)
    print(mode, "truncf:", ops_of(text, "arith.truncf")[0].split("=", 1)[1])
# CHECK: downward truncf: arith.truncf {{.*}} downward : vector<16xf32> to vector<16xbf16>
# CHECK: to_nearest_even truncf: arith.truncf {{.*}} to_nearest_even : vector<16xf32> to vector<16xbf16>
# CHECK: upward truncf: arith.truncf {{.*}} upward : vector<16xf32> to vector<16xbf16>

text = build(rounding_mode="downward")
print("bf16 mulf:", [l for l in ops_of(text, "arith.mulf") if "bf16" in l])
print("f32 mulf:", [l for l in ops_of(text, "arith.mulf") if "bf16" not in l])
print("herd attr:", "rounding_mode" in text)
# CHECK: bf16 mulf: ['{{.*}} = arith.mulf {{.*}} downward : vector<16xbf16>']
# CHECK: f32 mulf: ['{{[^w]*}} = arith.mulf {{[^w]*}} : f32']
# CHECK: herd attr: False

print("default:", "downward" in build() or "to_nearest" in build())
# CHECK: default: False

try:
    build(rounding_mode="floor")
except ValueError as e:
    print("error:", e)
# CHECK: error: herd 'h': rounding_mode='floor' is not an arith rounding mode

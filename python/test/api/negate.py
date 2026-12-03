# ./python/test/api/negate.py -*- Python -*-

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# RUN: %PYTHON %s | FileCheck %s

"""Unary minus on a float buffer is arith.negf: 0 - x differs from -x at x = +0.
On an integer buffer it is 0 - x, as there is no integer negate op."""

from air import api as air
from air.api.types import bf16, i32


def build(dtype):
    x = air.tensor([256], dtype)
    y = air.tensor([256], dtype)
    with air.launch(name="neg") as launch:

        @launch.body
        def _():
            with air.herd(range(0, 256, 64), shape=(1,)) as h:

                @h.body
                def _(tx):
                    (tn,) = h.tile_sizes
                    a = air.alloc([tn], dtype, scope=h.private(), vector=16)
                    air.ops.load(a, x[tx * tn : tx * tn + tn])
                    a[:] = -a[:]
                    air.ops.store(a, y[tx * tn : tx * tn + tn])

    return launch.mlir()


print("TEST: float")
print(build(bf16))
# CHECK-LABEL: TEST: float
# CHECK: arith.negf {{.*}} : vector<16xbf16>
# CHECK-NOT: arith.subf

print("TEST: int")
print(build(i32))
# CHECK-LABEL: TEST: int
# CHECK: %[[ZERO:.*]] = vector.broadcast {{.*}} : i32 to vector<16xi32>
# CHECK: arith.subi %[[ZERO]], {{.*}} : vector<16xi32>

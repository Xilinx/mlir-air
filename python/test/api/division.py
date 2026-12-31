# ./python/test/api/division.py -*- Python -*-

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# RUN: %PYTHON %s | FileCheck %s

"""Float division carries fastmath<afn> on npu3 and no flags on npu2. Only
afn is added, not arcp, and integer division is untouched."""

from air import api as air
from air.api.types import f32, i32


def build(body, dtype=f32, target="npu3"):
    N, tile = 4096, 1024
    x = air.tensor([N], dtype)
    y = air.tensor([N], dtype)
    out = air.tensor([N], dtype)

    with air.launch(name="dv", target=target) as launch:

        @launch.body
        def _():
            with air.herd(range(0, N, tile)) as h:

                @h.body
                def _(tx):
                    (tn,) = h.tile_sizes
                    col = tx * tn
                    xb = air.alloc([tn], dtype, scope=h.private(), vector=32)
                    yb = air.alloc([tn], dtype, scope=h.private(), vector=32)
                    ob = air.alloc([tn], dtype, scope=h.private(), vector=32)
                    air.ops.load(xb, x[col : col + tn])
                    air.ops.load(yb, y[col : col + tn])
                    ob[:] = body(xb, yb)
                    air.ops.store(ob, out[col : col + tn])

    return launch.mlir(target=target)


def run(f):
    print("\nTEST:", f.__name__)
    f()
    return f


# CHECK-LABEL: TEST: npu3_reciprocal_afn
# CHECK: %[[C1:.*]] = arith.constant 1.000000e+00 : f32
# CHECK: %[[ONE:.*]] = vector.broadcast %[[C1]] : f32 to vector<32xf32>
# CHECK: arith.divf %[[ONE]], %{{[0-9a-z_]+}} fastmath<afn> : vector<32xf32>
@run
def npu3_reciprocal_afn():
    print(build(lambda x, y: 1.0 / x[:]))


# CHECK-LABEL: TEST: npu3_division_afn
# CHECK: arith.divf %{{[0-9a-z_]+}}, %{{[0-9a-z_]+}} fastmath<afn> : vector<32xf32>
# CHECK-NOT: arcp
@run
def npu3_division_afn():
    print(build(lambda x, y: x[:] / y[:]))


# CHECK-LABEL: TEST: npu2_division
# CHECK: arith.divf %{{[0-9a-z_]+}}, %{{[0-9a-z_]+}} : vector<{{[0-9]+}}xf32>
# CHECK-NOT: fastmath
@run
def npu2_division():
    print(build(lambda x, y: x[:] / y[:], target="npu2"))


# CHECK-LABEL: TEST: npu3_integer_division
# CHECK: arith.divsi %{{[0-9a-z_]+}}, %{{[0-9a-z_]+}} : vector<{{[0-9]+}}xi32>
# CHECK-NOT: fastmath
@run
def npu3_integer_division():
    print(build(lambda x, y: x[:] / y[:], dtype=i32))

# ./python/test/api/linear_approx.py -*- Python -*-

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# RUN: %PYTHON %s | FileCheck %s

"""air.api lowers ops.linear_approx to aievec.linear_approx over an ops.Lut.

The table is two private constant L1 globals, declared once however many
herds read it; each read is 16 lanes, rounded back to bf16 in the herd's
rounding mode.
"""

from air import api as air
from air.api import ops
from air.api.types import bf16, f32, i32

TABLE = ops.Lut([float(i) for i in range(16)], step_bits=-2, bias=2, name="tab")


def build(body, dtype=bf16, vector=None, target="npu2", herds=1):
    x = air.tensor([2048], dtype)
    out = air.tensor([2048], dtype)

    with air.launch(name="la", target=target) as launch:

        @launch.body
        def _():
            for k in range(herds):
                with air.herd(
                    range(0, 1024, 512), rounding_mode="to_nearest_even"
                ) as h:

                    @h.body
                    def _(tx):
                        (tn,) = h.tile_sizes
                        col = k * 1024 + tx * tn
                        x_buf = air.alloc([tn], dtype, scope=h.private(), vector=vector)
                        o_buf = air.alloc([tn], dtype, scope=h.private(), vector=vector)
                        air.ops.load(x_buf, x[col : col + tn])
                        o_buf[:] = body(x_buf)
                        air.ops.store(o_buf, out[col : col + tn])

    return launch.mlir(target=target)


def run(f):
    print("\nTEST:", f.__name__)
    try:
        f()
    except Exception as e:
        print(f"{type(e).__name__}: {e}")
    return f


# CHECK-LABEL: TEST: lookup
# CHECK: memref.global "private" constant @tab_ab : memref<16xf32, 2 : i32> = dense<{{.*}}> alignment = 64
# CHECK-NEXT: memref.global "private" constant @tab_cd : memref<16xf32, 2 : i32> = dense<{{.*}}> alignment = 64
# CHECK: %[[X:.*]] = vector.transfer_read {{.*}} vector<16xbf16>
# CHECK: %[[AB:.*]] = memref.get_global @tab_ab : memref<16xf32, 2 : i32>
# CHECK: %[[CD:.*]] = memref.get_global @tab_cd : memref<16xf32, 2 : i32>
# CHECK: %[[F:.*]] = aievec.linear_approx %[[X]], %[[AB]], %[[CD]] {bias = 2 : i32, step_bits = -2 : i32} : vector<16xbf16>, memref<16xf32, 2 : i32>, memref<16xf32, 2 : i32> -> vector<16xf32>
# CHECK: arith.truncf %[[F]] to_nearest_even : vector<16xf32> to vector<16xbf16>
@run
def lookup():
    print(build(lambda b: ops.linear_approx(b[:], TABLE)))


# CHECK-LABEL: TEST: held_to_16_lanes
# A wider default narrows to the 16 lanes of one lookup, for the whole
# expression.
# CHECK: aievec.linear_approx {{.*}} -> vector<16xf32>
# CHECK: arith.mulf {{.*}} : vector<16xbf16>
# CHECK-NOT: vector<32xbf16>
@run
def held_to_16_lanes():
    print(build(lambda b: ops.linear_approx(b[:], TABLE) * b[:], vector=32))


# CHECK-LABEL: TEST: f32_result
# dtype=f32 keeps the lookup's own f32 result: it feeds the f32 product
# unrounded, and only the cast back to bf16 rounds.
# CHECK: %[[F:.*]] = aievec.linear_approx {{.*}} -> vector<16xf32>
# CHECK-NOT: arith.truncf
# CHECK: %[[M:.*]] = arith.mulf %[[F]], {{.*}} : vector<16xf32>
# CHECK: arith.truncf %[[M]] to_nearest_even : vector<16xf32> to vector<16xbf16>
@run
def f32_result():
    print(
        build(
            lambda b: ops.cast(ops.linear_approx(b[:], TABLE, f32) * 2.0, bf16),
            vector=16,
        )
    )


# CHECK-LABEL: TEST: f32_untyped_operand
# The lookup reads bf16 even where its operand names no type.
# CHECK: %[[S:.*]] = arith.select {{.*}} : vector<16xi1>, vector<16xbf16>
# CHECK: aievec.linear_approx %[[S]], {{.*}} -> vector<16xf32>
@run
def f32_untyped_operand():
    print(
        build(
            lambda b: ops.cast(
                ops.linear_approx(ops.select(b[:] > 0.0, 0.25, 0.5), TABLE, f32),
                bf16,
            ),
            vector=16,
        )
    )


# CHECK-LABEL: TEST: f32_needs_a_cast
# CHECK: TypeError: air.api.ops.linear_approx with dtype=f32 gives f32 but is computed in a bf16 expression; wrap it in ops.cast to bf16
@run
def f32_needs_a_cast():
    build(lambda b: ops.linear_approx(b[:], TABLE, f32), vector=16)


# CHECK-LABEL: TEST: bf16_or_f32
# CHECK: TypeError: air.api.ops.linear_approx gives bf16 or f32, got i32
@run
def bf16_or_f32():
    ops.linear_approx(air.tensor([16], bf16)[:], TABLE, i32)


# CHECK-LABEL: TEST: one_table_per_module
# Two herds read the table; it is declared once.
# CHECK: memref.global "private" constant @tab_ab
# CHECK-NEXT: memref.global "private" constant @tab_cd
# CHECK-NOT: memref.global
# CHECK: aievec.linear_approx
# CHECK: aievec.linear_approx
@run
def one_table_per_module():
    print(build(lambda b: ops.linear_approx(b[:], TABLE), herds=2))


# CHECK-LABEL: TEST: not_npu1
# CHECK: NotImplementedError: air.api.ops.linear_approx is an npu2 lookup; the target is npu1
@run
def not_npu1():
    build(lambda b: ops.linear_approx(b[:], TABLE), target="npu1")


# CHECK-LABEL: TEST: bf16_only
# CHECK: TypeError: air.api.ops.linear_approx reads bf16, got f32
@run
def bf16_only():
    build(lambda b: ops.linear_approx(b[:], TABLE), dtype=f32, vector=16)


# CHECK-LABEL: TEST: needs_a_table
# CHECK: TypeError: air.api.ops.linear_approx needs an air.api.ops.Lut, got list
@run
def needs_a_table():
    ops.linear_approx(air.tensor([16], bf16)[:], [0.0] * 16)


# CHECK-LABEL: TEST: whole_segments
# CHECK: ValueError: air.api.ops.Lut needs four words per segment, got 6
@run
def whole_segments():
    ops.Lut([0.0] * 6, step_bits=-2, bias=0)


# CHECK-LABEL: TEST: bias_in_the_table
# CHECK: ValueError: air.api.ops.Lut bias 4 is not a segment of the 4-segment table
@run
def bias_in_the_table():
    ops.Lut([0.0] * 16, step_bits=-2, bias=4)

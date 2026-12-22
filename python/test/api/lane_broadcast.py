# ./python/test/api/lane_broadcast.py -*- Python -*-

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# RUN: %PYTHON %s | FileCheck %s

"""A one-element operand broadcast across a vector.

When its column is known when emitting, the element is a lane of the aligned
vector around it: that vector is read and the lane broadcast, so elements of
one row share a read. Otherwise it is a scalar load and a broadcast.
"""

from air import api as air
from air.api import types as T


def build(body, dtype=T.bf16, src_shape=(64,), width=32):
    out = air.tensor([64], dtype)

    with air.launch(name="v", target="npu2") as launch:

        @launch.body
        def _():
            with air.herd([range(2)], name="h") as h:

                @h.body
                def _(tx):
                    p = h.private()
                    d = air.alloc([64], dtype, scope=p, vector=width)
                    s = air.alloc(list(src_shape), dtype, scope=p, vector=width)
                    body(d, s, tx)
                    air.ops.store(d, out)

    return launch.mlir(target="npu2")


def run(f):
    print("\nTEST:", f.__name__)
    f()
    return f


# CHECK-LABEL: TEST: known_column
# Column 37 is lane 5 of the 32-lane vector at 32.
# CHECK: scf.for
# CHECK: %[[C32:.*]] = arith.constant 32 : index
# CHECK-NEXT: %[[ROW:.*]] = vector.transfer_read %{{.*}}[%[[C32]]], %{{.*}} : memref<64xbf16, 2 : i32>, vector<32xbf16>
# CHECK: %[[E:.*]] = vector.extract %[[ROW]][5] : bf16 from vector<32xbf16>
# CHECK: vector.broadcast %[[E]] : bf16 to vector<32xbf16>
# CHECK-NOT: memref.load
@run
def known_column():
    def body(d, s, tx):
        d[:] = s[37:38] * 2.0

    print(build(body))


# CHECK-LABEL: TEST: f32_lane
# A 512-bit read is 16 f32 lanes: column 20 is lane 4 of the vector at 16.
# CHECK: vector.transfer_read {{.*}} vector<16xf32>
# CHECK: vector.extract %{{.*}}[4] : f32 from vector<16xf32>
@run
def f32_lane():
    def body(d, s, tx):
        d[:] = s[20:21] * 2.0

    print(build(body, dtype=T.f32, width=16))


# CHECK-LABEL: TEST: column_at_run_time
# CHECK: memref.load
# CHECK: vector.broadcast {{.*}} : bf16 to vector<32xbf16>
# CHECK-NOT: vector.extract
@run
def column_at_run_time():
    def body(d, s, tx):
        d[:] = s[tx : tx + 1] * 2.0

    print(build(body))


# CHECK-LABEL: TEST: row_of_one
# A row of one element has no vector around it.
# CHECK: memref.load
# CHECK-NOT: vector.extract
@run
def row_of_one():
    def body(d, s, tx):
        d[:] = s[3, 0:1] * 2.0

    print(build(body, src_shape=(64, 1)))


# CHECK-LABEL: TEST: unaligned_rows
# Rows of 24 bf16 are 48 bytes: no power-of-two read covers one, and the
# second starts off a 32-byte boundary.
# CHECK: memref.load
# CHECK-NOT: vector.extract
@run
def unaligned_rows():
    def body(d, s, tx):
        d[:] = s[1, 0:1] * 2.0

    print(build(body, src_shape=(2, 24)))


# CHECK-LABEL: TEST: view_known_column
# An assignment into a view reads it the same way.
# CHECK: %[[ROW:.*]] = vector.transfer_read {{.*}} : memref<64xbf16, 2 : i32>, vector<32xbf16>
# CHECK: %[[E:.*]] = vector.extract %[[ROW]][5] : bf16 from vector<32xbf16>
# CHECK: vector.broadcast %[[E]] : bf16 to vector<32xbf16>
# CHECK-NOT: memref.load
@run
def view_known_column():
    def body(d, s, tx):
        d.reshape(2, 32).transpose(1, 0)[...] = s[37:38] * 2.0

    print(build(body))


# CHECK-LABEL: TEST: view_column_at_run_time
# CHECK: memref.load
# CHECK-NOT: vector.extract
@run
def view_column_at_run_time():
    def body(d, s, tx):
        d.reshape(2, 32).transpose(1, 0)[...] = s[tx : tx + 1] * 2.0

    print(build(body))

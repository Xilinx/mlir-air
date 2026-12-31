# ./python/test/api/view_assign.py -*- Python -*-

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# RUN: %PYTHON %s | FileCheck %s

"""Assignment into a view, and views read by one.

A view takes the value's elements in its own row-major order. The value is
computed a vector (the buffer's width) at a time; its lanes go to memory as
runs of consecutive addresses, each one store, picked out with a vector.shuffle
unless already adjacent. A view read the same way gives each distinct run of
addresses one read.
"""

from air import api as air
from air.api import ops
from air.api.types import bf16, f16, f32, i4, i16, ui8


def build(body, widths=(32, 32), dtypes=(bf16, bf16)):
    out = air.tensor([256], dtypes[0])

    with air.launch(name="v", target="npu2") as launch:

        @launch.body
        def _():
            with air.herd([range(1)], name="h") as h:

                @h.body
                def _(tx):
                    p = h.private()
                    dst = air.alloc([256], dtypes[0], scope=p, vector=widths[0])
                    src = air.alloc([256], dtypes[1], scope=p, vector=widths[1])
                    body(dst, src)
                    air.ops.store(dst, out)

    return launch.mlir(target="npu2")


def run(f):
    print("\nTEST:", f.__name__)
    try:
        f()
    except Exception as e:
        print(f"{type(e).__name__}: {e}")
    return f


# CHECK-LABEL: TEST: split_rows
# 32 lanes as [2][2][8] into two row tiles: the 8-element rows of one tile are
# lanes 0-7 and 16-23, so each tile is one shuffled run of 16.
# CHECK: vector.transfer_read {{.*}} vector<32xbf16>
# CHECK: vector.shuffle {{.*}} [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, {{.*}}, 23]
# CHECK: vector.transfer_write {{.*}} vector<16xbf16>
# CHECK: vector.shuffle {{.*}} [8, 9, 10, 11, 12, 13, 14, 15, 24, 25, {{.*}}, 31]
# CHECK: vector.transfer_write {{.*}} vector<16xbf16>
@run
def split_rows():
    def body(d, s):
        d.reshape(2, 8, 2, 8)[0:2, 0:1, 0:2, :].transpose(1, 2, 0, 3)[...] = s[0:32]

    print(build(body))


# CHECK-LABEL: TEST: broadcast_read
# 16 values read once and repeated to 32 lanes.
# CHECK: vector.transfer_read {{.*}} vector<16xbf16>
# CHECK-NOT: vector.transfer_read
# CHECK: vector.shuffle {{.*}} : vector<16xbf16>, vector<16xbf16>
@run
def broadcast_read():
    def body(d, s):
        d.reshape(2, 8, 2, 8)[0:2, 0:1, 0:2, :].transpose(1, 2, 0, 3)[...] = (
            s[0:16].broadcast_to(2, 16) * 2.0
        )

    print(build(body))


# CHECK-LABEL: TEST: strided_rows_into_a_run
# Four 8-element rows of an f32 accumulator, one bf16 vector out.
# CHECK-COUNT-4: vector.transfer_read {{.*}} vector<8xf32>
# CHECK: arith.truncf {{.*}} vector<32xf32> to vector<32xbf16>
# CHECK: vector.transfer_write {{.*}} vector<32xbf16>
@run
def strided_rows_into_a_run():
    def body(d, s):
        d[0:32] = ops.cast(s.reshape(4, 8, 8)[:, 3:4, :], bf16)

    print(build(body, widths=(32, 16), dtypes=(bf16, f32)))


# CHECK-LABEL: TEST: misaligned_store
# A 64-byte store 32 bytes in would land on the 64-byte boundary below.
# CHECK: NotImplementedError: a 32-lane store into a view at element 16 is not aligned to 64 bytes
@run
def misaligned_store():
    def body(d, s):
        d[16:48] = ops.cast(s.reshape(4, 8, 8)[:, 3:4, :], bf16)

    build(body, widths=(32, 16), dtypes=(bf16, f32))


# CHECK-LABEL: TEST: aligned_halves
# The same rows 16 elements in, into a 16-wide buffer: two 32-byte stores.
# CHECK-COUNT-2: vector.transfer_write {{.*}} vector<16xbf16>
@run
def aligned_halves():
    def body(d, s):
        d[16:48] = ops.cast(s.reshape(4, 8, 8)[:, 3:4, :], bf16)

    print(build(body, widths=(16, 16), dtypes=(bf16, f32)))


# CHECK-LABEL: TEST: nibbles_at_half_width
# 64 nibbles (16 bf16 words) into a 64-element view of a 32-wide buffer: the
# words are read once and each 32-lane vector takes its half; the two vectors
# are joined and stored as two aligned 32-element runs.
# CHECK: vector.transfer_read {{.*}} vector<16xbf16>
# CHECK-NOT: vector.transfer_read
# CHECK: vector.shuffle {{.*}} [0, 1, 2, 3, 4, 5, 6, 7] : vector<16xbf16>
# CHECK: vector.bitcast {{.*}} vector<8xbf16> to vector<32xi4>
# CHECK: vector.shuffle {{.*}} [8, 9, 10, 11, 12, 13, 14, 15] : vector<16xbf16>
# CHECK: vector.shuffle {{.*}} : vector<32xbf16>, vector<32xbf16>
# CHECK-COUNT-2: vector.transfer_write {{.*}} vector<32xbf16>
@run
def nibbles_at_half_width():
    def body(d, s):
        q = ops.bitcast(
            ops.cast(ops.bitcast(s[0:16], i4), i16, signed=False) | 0x4300, bf16
        )
        d.reshape(4, 64)[0:2, 0:32].reshape(2, 4, 8).transpose(1, 0, 2)[...] = q

    print(build(body, widths=(32, 16)))


# CHECK-LABEL: TEST: views_with_one_base
# Two views from the same element but of different sizes are different reads.
# CHECK-COUNT-2: vector.transfer_read {{.*}} vector<4xbf16>
# CHECK: vector.shuffle {{.*}} : vector<4xbf16>, vector<4xbf16>
# CHECK-COUNT-4: vector.transfer_read {{.*}} vector<2xbf16>
# CHECK: vector.shuffle {{.*}} : vector<4xbf16>, vector<4xbf16>
# CHECK: arith.addf {{.*}} : vector<8xbf16>
@run
def views_with_one_base():
    def body(d, s):
        d.reshape(16, 16)[0:2, 0:4].transpose(1, 0)[...] = (
            s.reshape(32, 8)[0:2, 0:4] + s.reshape(32, 8)[0:4, 0:2]
        )

    print(build(body, widths=(8, 8)))


# CHECK-LABEL: TEST: broadcast_element
# A one-element operand is read once, as a lane of its row, and splat.
# CHECK: vector.transfer_read {{.*}} vector<32xbf16>
# CHECK: vector.extract %{{.*}}[0] : bf16 from vector<32xbf16>
# CHECK: vector.broadcast {{.*}} : bf16 to vector<16xbf16>
@run
def broadcast_element():
    def body(d, s):
        d.reshape(16, 16)[0:2, 0:8].transpose(1, 0)[...] = s[0:1]

    print(build(body, widths=(16, 16)))


# CHECK-LABEL: TEST: every_other_lane
# Each half of the pairs is one read of the two vectors it lies in and one
# shuffle, not a lane at a time.
# CHECK: vector.transfer_read {{.*}} : memref<256xf32, 2 : i32>, vector<64xf32>
# CHECK-NEXT: vector.shuffle {{.*}} [0, 2, 4, {{.*}}, 60, 62] : vector<64xf32>, vector<64xf32>
# CHECK: vector.transfer_read {{.*}} : memref<256xf32, 2 : i32>, vector<64xf32>
# CHECK: vector.shuffle {{.*}} [1, 3, 5, {{.*}}, 61, 63] : vector<64xf32>, vector<64xf32>
# CHECK-NEXT: arith.addf {{.*}} : vector<32xf32>
# CHECK-NOT: vector.extract
@run
def every_other_lane():
    def body(d, s):
        pairs = s.reshape(128, 2)
        d[0:32] = pairs[0:32, 0] + pairs[0:32, 1]

    print(build(body, dtypes=(f32, f32)))


# CHECK-LABEL: TEST: f16_view_copy
# CHECK-COUNT-2: vector.transfer_write {{.*}} vector<8xf16>
@run
def f16_view_copy():
    def body(d, s):
        d.reshape(16, 16)[0:2, 0:8].transpose(1, 0)[...] = s[0:16]

    print(build(body, widths=(16, 16), dtypes=(f16, f16)))


# CHECK-LABEL: TEST: f16_view_arithmetic
# CHECK: NotImplementedError: an elementwise operator or broadcast scalar {{.*}} is not supported for air.api.f16
@run
def f16_view_arithmetic():
    def body(d, s):
        d.reshape(16, 16)[0:2, 0:8].transpose(1, 0)[...] = s[0:16] + 1.0

    build(body, widths=(16, 16), dtypes=(f16, f16))


# CHECK-LABEL: TEST: unsigned_view
# CHECK: NotImplementedError: an assignment into a view is not supported for air.api.ui8
@run
def unsigned_view():
    def body(d, s):
        d.reshape(16, 16)[0:2, 0:8].transpose(1, 0)[...] = s[0:16]

    build(body, widths=(16, 16), dtypes=(ui8, ui8))


# CHECK-LABEL: TEST: row_starts_one_shuffle
# The first lane of each of eight 8-lane f32 rows: 64 lanes, one 2048-bit read
# and one shuffle, rather than a read per lane.
# CHECK: vector.transfer_read {{.*}} vector<64xf32>
# CHECK-NOT: vector.transfer_read
# CHECK: vector.shuffle {{.*}} [0, 8, 16, 24, 32, 40, 48, 56] : vector<64xf32>, vector<64xf32>
@run
def row_starts_one_shuffle():
    def body(d, s):
        d[0:8] = s[0:64].reshape(8, 8)[:, 0]

    print(build(body, widths=(8, 32), dtypes=(f32, f32)))

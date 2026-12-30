# ./python/test/api/lookup.py -*- Python -*-

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# RUN: %PYTHON %s | FileCheck %s

"""air.api lowers ops.lookup to aievec.parallel_lookup over an ops.Lut of
bf16 entries, by bf16 value or by i16 index, or of i32 entries by i8 index.

The table is two private constant L1 globals, each entry block of 16 stored
twice; each lookup is 16 lanes.
"""

from air import api as air
from air.api import ops
from air.api._trace import current_herd
from air.api.types import bf16, f32, i8, i16, i32

TABLE = ops.Lut([float(i) for i in range(32)], step_bits=4, dtype=bf16, name="tab")
SEGMENTS = ops.Lut([0.0] * 16, step_bits=-2, bias=2, name="seg")


def build(body, dtype=bf16, vector=None, target="npu2", out_dtype=None):
    out_dtype = out_dtype or dtype
    x = air.tensor([2048], dtype)
    out = air.tensor([2048], out_dtype)

    with air.launch(name="pl", target=target) as launch:

        @launch.body
        def _():
            with air.herd(range(0, 1024, 512), rounding_mode="to_nearest_even") as h:

                @h.body
                def _(tx):
                    (tn,) = h.tile_sizes
                    x_buf = air.alloc([tn], dtype, scope=h.private(), vector=vector)
                    o_buf = air.alloc([tn], out_dtype, scope=h.private(), vector=vector)
                    air.ops.load(x_buf, x[tx * tn : tx * tn + tn])
                    o_buf[:] = body(x_buf)
                    air.ops.store(o_buf, out[tx * tn : tx * tn + tn])

    return launch.mlir(target=target)


def run(f):
    print("\nTEST:", f.__name__)
    try:
        f()
    except Exception as e:
        print(f"{type(e).__name__}: {e}")
    return f


# CHECK-LABEL: TEST: lookup
# Each block of 16 entries is stored twice.
# CHECK: memref.global "private" constant @tab_ab : memref<64xbf16, 2 : i32> = dense<[0.000000e+00, {{.*}}, 1.500000e+01, 0.000000e+00, {{.*}}, 1.500000e+01, 1.600000e+01, {{.*}}]> alignment = 64
# CHECK-NEXT: memref.global "private" constant @tab_cd : memref<64xbf16, 2 : i32>
# CHECK: %[[X:.*]] = vector.transfer_read {{.*}} vector<16xbf16>
# CHECK: %[[AB:.*]] = memref.get_global @tab_ab : memref<64xbf16, 2 : i32>
# CHECK: %[[CD:.*]] = memref.get_global @tab_cd : memref<64xbf16, 2 : i32>
# CHECK: aievec.parallel_lookup %[[X]], %[[AB]], %[[CD]] {fixed_bits = 8 : i32, step_bits = 4 : i32} : vector<16xbf16>, memref<64xbf16, 2 : i32>, memref<64xbf16, 2 : i32> -> vector<16xbf16>
@run
def lookup():
    print(build(lambda b: ops.lookup(b[:], TABLE, 8)))


# CHECK-LABEL: TEST: held_to_16_lanes
# A wider default narrows to the 16 lanes of one lookup, for the whole
# expression.
# CHECK: aievec.parallel_lookup {{.*}} -> vector<16xbf16>
# CHECK: arith.mulf {{.*}} : vector<16xbf16>
# CHECK-NOT: vector<32xbf16>
@run
def held_to_16_lanes():
    print(build(lambda b: ops.lookup(b[:], TABLE, 8) * b[:], vector=32))


# CHECK-LABEL: TEST: not_npu1
# CHECK: NotImplementedError: air.api.ops.lookup is an npu2 lookup; the target is npu1
@run
def not_npu1():
    build(lambda b: ops.lookup(b[:], TABLE, 8), target="npu1")


# CHECK-LABEL: TEST: by_index
# An i16 index is read as it is, in a region of its own.
# CHECK: %[[I:.*]] = vector.transfer_read {{.*}} vector<16xi16>
# CHECK: %[[S:.*]] = arith.addi %[[I]], {{.*}} : vector<16xi16>
# CHECK: aievec.parallel_lookup %[[S]], {{.*}} {fixed_bits = 0 : i32, step_bits = 4 : i32} : vector<16xi16>, memref<64xbf16, 2 : i32>, memref<64xbf16, 2 : i32> -> vector<16xbf16>
@run
def by_index():
    print(build(lambda b: ops.lookup(b[:] + 1, TABLE), dtype=i16, out_dtype=bf16))


WORDS = ops.Lut(list(range(256)), step_bits=0, dtype=i32, name="words")


# CHECK-LABEL: TEST: words_by_byte
# An i8 index is the byte zero-extended to 16 bits, looking up 32-bit entries.
# CHECK: memref.global "private" constant @words_ab : memref<512xi32, 2 : i32>
# CHECK-NEXT: memref.global "private" constant @words_cd : memref<512xi32, 2 : i32>
# CHECK: %[[B:.*]] = vector.transfer_read {{.*}} vector<16xi8>
# CHECK: %[[I:.*]] = arith.extui %[[B]] : vector<16xi8> to vector<16xi16>
# CHECK: aievec.parallel_lookup %[[I]], {{.*}} : vector<16xi16>, memref<512xi32, 2 : i32>, memref<512xi32, 2 : i32> -> vector<16xi32>
@run
def words_by_byte():
    print(build(lambda b: ops.lookup(b[:], WORDS), dtype=i8, out_dtype=i32))


@air.function
def look_up(o, b, table):
    o[:] = ops.lookup(b[:], table)


# CHECK-LABEL: TEST: table_argument
# A function takes a table as the calling core's two copies, which its
# lookups read.
# CHECK: %[[AB:.*]] = memref.get_global @words_ab : memref<512xi32, 2 : i32>
# CHECK: %[[CD:.*]] = memref.get_global @words_cd : memref<512xi32, 2 : i32>
# CHECK: call @look_up(%{{.*}}, %{{.*}}, %[[AB]], %[[CD]])
# CHECK: func.func private @look_up(%{{.*}}: memref<512xi32, 2 : i32> {llvm.noalias}, %{{.*}}: memref<512xi8, 2 : i32> {llvm.noalias}, %[[TAB:.*]]: memref<512xi32, 2 : i32> {llvm.noalias}, %[[TCD:.*]]: memref<512xi32, 2 : i32> {llvm.noalias})
# CHECK-NOT: memref.get_global
# CHECK: aievec.parallel_lookup %{{.*}}, %[[TAB]], %[[TCD]]
@run
def table_argument():
    def body(b):
        o = air.alloc([512], i32, scope=current_herd().private())
        look_up(o, b, WORDS)
        return o[:]

    print(build(body, dtype=i8, out_dtype=i32))


WORDS_STEP = ops.Lut(list(range(256)), step_bits=4, dtype=i32, name="words_step")


# CHECK-LABEL: TEST: table_arguments_apart
# Tables of one shape that index apart get bodies of their own.
# CHECK: func.func private @look_up(
# CHECK: step_bits = 0 : i32
# CHECK: func.func private @look_up_1(
# CHECK: step_bits = 4 : i32
@run
def table_arguments_apart():
    def body(b):
        o = air.alloc([512], i32, scope=current_herd().private())
        look_up(o, b, WORDS)
        look_up(o, b, WORDS_STEP)
        return o[:]

    print(build(body, dtype=i8, out_dtype=i32))


# CHECK-LABEL: TEST: gives_bf16
# An index with no buffer to type it is a bf16 lookup: into i16, refused.
# CHECK: TypeError: air.api.ops.lookup reads bf16, got i16
@run
def gives_bf16():
    build(lambda b: ops.lookup(ops.select(b[:] < 0, 1, 2), TABLE), dtype=i16)


# CHECK-LABEL: TEST: no_predicate
# CHECK: TypeError: air.api.ops.lookup got a comparison
@run
def no_predicate():
    build(lambda b: ops.lookup(b[:] < 0, TABLE), dtype=i16, out_dtype=bf16)


# CHECK-LABEL: TEST: index_takes_no_fixed_bits
# CHECK: ValueError: air.api.ops.lookup by an i16 index takes no fixed_bits, got 8
@run
def index_takes_no_fixed_bits():
    build(lambda b: ops.lookup(b[:], TABLE, 8), dtype=i16, out_dtype=bf16)


def build_reduce(body):
    x = air.tensor([64], bf16)
    out = air.tensor([2], bf16)

    with air.launch(name="pr", target="npu2") as launch:

        @launch.body
        def _():
            with air.herd(range(1), rounding_mode="to_nearest_even") as h:

                @h.body
                def _(tx):
                    x_buf = air.alloc([2, 32], bf16, scope=h.private(), vector=32)
                    o_buf = air.alloc([2], bf16, scope=h.private())
                    air.ops.load(x_buf, x.reshape(2, 32)[:, :])
                    o_buf[:] = body(x_buf)
                    air.ops.store(o_buf, out[:])

    return launch.mlir(target="npu2")


# CHECK-LABEL: TEST: reduce_by_index
# In a reduction too a lookup is 16 lanes, and a same-width bitcast is a
# region of its own: the bf16 row read as i16 indices.
# CHECK: %[[X:.*]] = vector.transfer_read {{.*}} vector<16xbf16>
# CHECK: %[[I:.*]] = vector.bitcast %[[X]] : vector<16xbf16> to vector<16xi16>
# CHECK: aievec.parallel_lookup %[[I]], {{.*}} : vector<16xi16>, {{.*}} -> vector<16xbf16>
# CHECK: vector.reduction <maximumf>
@run
def reduce_by_index():
    print(
        build_reduce(
            lambda b: ops.reduce_max(ops.lookup(ops.bitcast(b[:], i16), TABLE))
        )
    )


# CHECK-LABEL: TEST: bf16_only
# CHECK: TypeError: air.api.ops.lookup reads bf16, got f32
@run
def bf16_only():
    build(lambda b: ops.lookup(b[:], TABLE, 8), dtype=f32, vector=16)


# CHECK-LABEL: TEST: needs_entries
# CHECK: TypeError: air.api.ops.lookup needs an air.api.ops.Lut of bf16 or i32 entries, got Lut
@run
def needs_entries():
    ops.lookup(air.tensor([16], bf16)[:], SEGMENTS, 8)


# CHECK-LABEL: TEST: segments_not_entries
# CHECK: TypeError: air.api.ops.linear_approx needs a table of segments; a bf16 ops.Lut is for ops.lookup
@run
def segments_not_entries():
    ops.linear_approx(air.tensor([16], bf16)[:], TABLE)


# CHECK-LABEL: TEST: power_of_two
# CHECK: ValueError: air.api.ops.Lut of bf16 needs a power of two of entries, at least 16, got 24
@run
def power_of_two():
    ops.Lut([0.0] * 24, step_bits=0, dtype=bf16)


# CHECK-LABEL: TEST: no_bias
# CHECK: ValueError: air.api.ops.Lut of bf16 entries takes no bias
@run
def no_bias():
    ops.Lut([0.0] * 16, step_bits=0, bias=1, dtype=bf16)


# CHECK-LABEL: TEST: step_in_range
# CHECK: ValueError: air.api.ops.Lut step_bits 16 is not a shift of a 16-bit index
@run
def step_in_range():
    ops.Lut([0.0] * 16, step_bits=16, dtype=bf16)

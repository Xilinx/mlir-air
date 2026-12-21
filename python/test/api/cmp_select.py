# ./python/test/api/cmp_select.py -*- Python -*-

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# RUN: %PYTHON %s | FileCheck %s

"""air.api lowers comparisons and select.

Named cmp_select.py, not select.py: lit puts the test's own directory on
sys.path, and `select` is a stdlib module. On a Python built with select as a
shared extension rather than statically -- which is what GitHub's hosted
runners ship -- a file named select.py here wins the import, so `subprocess`
(reached via numpy -> platform) picks up this file instead. It then imports
air.api.types while air.api.types is still importing numpy, and every test in
this directory dies on a circular import. Do not name a test after a stdlib
module.

A comparison is the first expression node whose result type is *not* the element
type -- it yields i1, or vector<Wxi1> when vectorised. That is why it gets its
own node kind and why nothing but `ops.select` can consume one: every other node
in the tree feeds an arith builder that infers its result type from operand 0.

Float comparisons use the ordered predicates (OGE, not UGE), which is what the
hand-written vector_select kernel named and what C's `>=` means: false when
either operand is NaN.
"""

from air import api as air
from air.api.types import bf16, f16, f32, i16, i32, ui32


def build(dtype, body, N=65536, tile=1024, vector=16, herd_shape=(2,)):
    a = air.tensor([N], dtype)
    b = air.tensor([N], dtype)
    out = air.tensor([N], dtype)

    with air.launch(name="sel") as launch:

        @launch.body
        def _():
            with air.herd([range(0, N, tile)], shape=herd_shape) as h:

                @h.body
                def _(tx):
                    col = tx * tile
                    a_buf = air.alloc([tile], dtype, scope=h.private(), vector=vector)
                    b_buf = air.alloc([tile], dtype, scope=h.private(), vector=vector)
                    o_buf = air.alloc([tile], dtype, scope=h.private(), vector=vector)
                    air.ops.load(a_buf, a[col : col + tile])
                    air.ops.load(b_buf, b[col : col + tile])
                    o_buf[:] = body(a_buf, b_buf)
                    air.ops.store(o_buf, out[col : col + tile])

    return launch


def run(f):
    print("\nTEST:", f.__name__)
    f()
    return f


# CHECK-LABEL: TEST: select_ge_float
# The vector_select kernel's expression: cmpf OGE feeding a select, both on
# vector<16xf32>, with the predicate result typed vector<16xi1>.
# CHECK: vector.transfer_read {{.*}} vector<16xf32>
# CHECK: vector.transfer_read {{.*}} vector<16xf32>
# CHECK: arith.cmpf oge, {{.*}} : vector<16xf32>
# CHECK: arith.select {{.*}} vector<16xi1>, vector<16xf32>
# CHECK: vector.transfer_write {{.*}} vector<16xf32>
@run
def select_ge_float():
    print(
        build(f32, lambda a, b: air.ops.select(a[:] >= b[:], a[:], b[:])).mlir(
            target="npu1"
        )
    )


# CHECK-LABEL: TEST: ordering_operators_are_ordered_predicates
# All four ordering operators, and each maps to the *ordered* float predicate.
# CHECK-DAG: arith.cmpf olt
# CHECK-DAG: arith.cmpf ole
# CHECK-DAG: arith.cmpf ogt
# CHECK-DAG: arith.cmpf oge
@run
def ordering_operators_are_ordered_predicates():
    def body(a, b):
        return (
            air.ops.select(a[:] < b[:], a[:], b[:])
            + air.ops.select(a[:] <= b[:], a[:], b[:])
            + air.ops.select(a[:] > b[:], a[:], b[:])
            + air.ops.select(a[:] >= b[:], a[:], b[:])
        )

    print(build(f32, body).mlir(target="npu1"))


# CHECK-LABEL: TEST: equal_and_not_equal_are_functions
# `==` on a buffer expression is Python identity, so equality is spelled as a
# function. Both map to the ordered float predicates.
# CHECK-DAG: arith.cmpf oeq
# CHECK-DAG: arith.cmpf one
@run
def equal_and_not_equal_are_functions():
    def body(a, b):
        return air.ops.select(air.ops.equal(a[:], b[:]), a[:], b[:]) + air.ops.select(
            air.ops.not_equal(a[:], b[:]), a[:], b[:]
        )

    print(build(f32, body).mlir(target="npu1"))


# CHECK-LABEL: TEST: select_integer_uses_signed_cmpi
# Integer buffers take arith.cmpi with the *signed* predicates -- an unsigned
# dtype never reaches the emitter's arith path at all (see unsigned.py).
# CHECK: arith.cmpi sgt, {{.*}} : vector<16xi32>
# CHECK: arith.select {{.*}} vector<16xi1>, vector<16xi32>
@run
def select_integer_uses_signed_cmpi():
    print(
        build(i32, lambda a, b: air.ops.select(a[:] > b[:], a[:], b[:])).mlir(
            target="npu1"
        )
    )


# CHECK-LABEL: TEST: select_against_a_scalar_broadcasts
# A scalar arm broadcasts to the vector width, same as any other scalar in an
# elementwise tree -- this is relu spelled the long way round.
# CHECK: arith.constant 0.0{{.*}} : f32
# CHECK: vector.broadcast {{.*}} : f32 to vector<16xf32>
# CHECK: arith.cmpf ogt, {{.*}} : vector<16xf32>
# CHECK: arith.select
@run
def select_against_a_scalar_broadcasts():
    print(
        build(f32, lambda a, b: air.ops.select(a[:] > 0.0, a[:], 0.0)).mlir(
            target="npu1"
        )
    )


# CHECK-LABEL: TEST: select_composes_inside_a_larger_tree
# A select is an ordinary value node: it can be an operand of the arithmetic
# operators, and the whole tree still lowers as one loop with one transfer_write.
# CHECK: arith.cmpf oge
# CHECK: arith.select
# CHECK: arith.mulf {{.*}} : vector<16xbf16>
# CHECK: arith.addf {{.*}} : vector<16xbf16>
# CHECK: vector.transfer_write
# CHECK-NOT: vector.transfer_write
@run
def select_composes_inside_a_larger_tree():
    print(
        build(
            bf16,
            lambda a, b: 2.0 * air.ops.select(a[:] >= b[:], a[:], b[:]) + b[:],
        ).mlir(target="npu1")
    )


# The emitter vectorises only when
#     bool(shape) and width > 0 and shape[-1] % width == 0
# so there are *two* independent ways to land on the scalar loop. Both are
# pinned, because a test that exercises one while claiming the other is worse
# than no test: it reads as coverage.


# CHECK-LABEL: TEST: scalar_fallback_no_vector_width
# Route 1: the caller asked for no vectorisation at all (width == 0). The
# comparison survives as a scalar i1 -- no vector type anywhere -- which is what
# makes select usable on the narrow tiles the vector path cannot take.
# CHECK-NOT: vector.transfer_read
# CHECK: arith.cmpf oge, {{.*}} : f32
# CHECK: arith.select
# CHECK: memref.store
@run
def scalar_fallback_no_vector_width():
    print(
        build(
            f32,
            lambda a, b: air.ops.select(a[:] >= b[:], a[:], b[:]),
            N=192,
            tile=24,
            vector=0,
            herd_shape=(2,),
        ).mlir(target="npu1")
    )


# CHECK-LABEL: TEST: scalar_fallback_tile_not_a_multiple
# Route 2: a non-zero width that does not divide the tile -- 24 % 16 = 8. This
# is the remainder condition, and it is the one a user hits by accident.
# CHECK-NOT: vector.transfer_read
# CHECK: arith.cmpf oge, {{.*}} : f32
# CHECK: arith.select
# CHECK: memref.store
@run
def scalar_fallback_tile_not_a_multiple():
    print(
        build(
            f32,
            lambda a, b: air.ops.select(a[:] >= b[:], a[:], b[:]),
            N=192,
            tile=24,
            vector=16,
            herd_shape=(2,),
        ).mlir(target="npu1")
    )


# CHECK-LABEL: TEST: a_comparison_can_name_one_element_of_a_buffer
# ops.equal and ops.select took a whole buffer or an expression but not a
# *region*, so `ops.equal(ctr[1:2], 0)` was refused -- with a diagnostic reading
# "expects a buffer slice ... got BufferSlice", since the message named the type
# the guard had left out and the next line coerced it anyway.
#
# It matters beyond the wording: a conditional update of one counter in a tile
# is a predicated write, and predicated writes are what make ops.select cover
# the state machines that otherwise look like they need branching on memory.
# flash_attention/kernel_fusion_based keeps its causal q-block counter this way.
# CHECK: memref.load
# CHECK: arith.cmpi eq
# CHECK: arith.select
# CHECK: memref.store
@run
def a_comparison_can_name_one_element_of_a_buffer():
    from air.api.types import i32

    A = air.tensor([64], bf16)
    OUT = air.tensor([64], bf16)

    with air.launch(name="ctr") as launch:

        @launch.body
        def _():
            with air.herd(range(1), shape=(1,)) as h:

                @h.body
                def _(tx):
                    a = air.alloc([64], bf16, scope=h.private())
                    ctr = air.alloc([4], i32, scope=h.private())
                    air.ops.load(a, A)
                    first = air.ops.equal(ctr[1:2], 0)
                    ctr[0:1] = air.ops.select(first, 0, ctr[0:1])
                    ctr[1:2] = air.ops.select(first, 1, ctr[1:2])
                    air.ops.store(a, OUT)

    print(launch.mlir())


# A region narrower than the whole buffer takes a different path in
# Buffer.__getitem__: `b[:]` short-circuits to a BufferExpr, anything else
# builds a BufferSlice. Every test above subscripts the whole buffer, so all of
# them exercise BufferExpr and none of them exercise BufferSlice -- which is how
# BufferSlice came to answer `+` but not `>=`, and how attn_npu2's
# `ctr[3:4] >= dv_chunks - 1` reached a TypeError at trace time. The two
# spellings name the same read and must answer the same operators.


# CHECK-LABEL: TEST: a_partial_region_compares
# CHECK: arith.cmpi sgt
# CHECK: arith.select
@run
def a_partial_region_compares():
    def body(a, b):
        # Rank stays 1 and the extent is the tile, so this is a plain region of
        # the buffer rather than a view -- the case _as_leaf admits.
        return air.ops.select(a[0:1024] > b[0:1024], a[0:1024], b[0:1024])

    print(build(i32, body).mlir())


# CHECK-LABEL: TEST: a_partial_region_compares_against_a_scalar
# The spelling that failed: a region on the left, a plain Python int on the
# right, with no arithmetic in between to promote it first.
# CHECK: arith.cmpi sge
# CHECK: arith.select
@run
def a_partial_region_compares_against_a_scalar():
    print(
        build(i32, lambda a, b: air.ops.select(a[0:1024] >= 1, a[0:1024], b[:])).mlir()
    )


# CHECK-LABEL: TEST: a_partial_region_compares_reflected
# Python answers `1 <= region` by swapping the operands and calling the
# region's __ge__, so the reflected form needs no separate dunder -- but it
# does need pinning, because that is a language rule and not an obvious one.
# CHECK: arith.cmpi sge
@run
def a_partial_region_compares_reflected():
    print(
        build(i32, lambda a, b: air.ops.select(1 <= a[0:1024], a[0:1024], b[:])).mlir()
    )


# CHECK-LABEL: TEST: a_partial_region_is_bitwise
# Same gap, same fix: `&` was on BufferExpr only.
# CHECK: arith.andi
@run
def a_partial_region_is_bitwise():
    print(build(i32, lambda a, b: a[0:1024] & b[0:1024]).mlir())


# CHECK-LABEL: TEST: a_comparison_is_of_its_own_operands_type
# The predicate need not share the select's type: here f32 values choose
# between i32 lanes, so the comparison is a cmpf on f32 under an i32 select.
# CHECK: vector.bitcast {{.*}} : vector<16xi32> to vector<16xf32>
# CHECK: arith.cmpf olt, {{.*}} : vector<16xf32>
# CHECK: arith.select {{.*}} vector<16xi1>, vector<16xi32>
@run
def a_comparison_is_of_its_own_operands_type():
    def body(a, b):
        return air.ops.select(air.ops.bitcast(a[:], f32) < 0.0, a[:], b[:])

    print(build(i32, body).mlir(target="npu2"))


# CHECK-LABEL: TEST: a_comparison_after_a_cast_is_of_the_cast_type
# A cast inside the comparison starts a region of its own: the f32 sum is
# rounded to bf16 and compared as bf16, still under an i32 select.
# CHECK: arith.addf {{.*}} : vector<16xf32>
# CHECK: arith.truncf {{.*}} : vector<16xf32> to vector<16xbf16>
# CHECK: arith.cmpf olt, {{.*}} : vector<16xbf16>
# CHECK: arith.select {{.*}} vector<16xi1>, vector<16xi32>
@run
def a_comparison_after_a_cast_is_of_the_cast_type():
    def body(a, b):
        x = air.ops.cast(air.ops.bitcast(a[:], f32) + 126.0, bf16)
        return air.ops.select(x < 0.0, b[:], a[:])

    print(build(i32, body).mlir(target="npu2"))


# CHECK-LABEL: TEST: a_comparison_scalar_takes_the_comparison_type
# The literal is an f32 constant broadcast to the comparison, not an i32 one.
# CHECK: arith.constant 2.500000e-01 : f32
# CHECK: vector.broadcast {{.*}} : f32 to vector<16xf32>
# CHECK: arith.cmpf oge
@run
def a_comparison_scalar_takes_the_comparison_type():
    def body(a, b):
        return air.ops.select(air.ops.bitcast(a[:], f32) >= 0.25, a[:], b[:])

    print(build(i32, body).mlir(target="npu2"))


# CHECK-LABEL: TEST: a_comparison_of_two_types_is_refused
# An f32 view compared with an i32 buffer has no type to compare in.
# CHECK: ValueError: dtype mismatch in elementwise assignment: the comparison is of air.api.f32 but operand is air.api.i32
@run
def a_comparison_of_two_types_is_refused():
    try:
        build(
            i32,
            lambda a, b: air.ops.select(air.ops.bitcast(a[:], f32) < b[:], a[:], b[:]),
        ).mlir(target="npu2")
    except ValueError as e:
        print(f"ValueError: {e}")
    else:
        print("ERROR: no exception raised")


# CHECK-LABEL: TEST: scalar_first_equal_and_not_equal
# A scalar on the left takes its type from the buffer on the right.
# CHECK-DAG: arith.cmpi eq, {{.*}} : vector<16xi32>
# CHECK-DAG: arith.cmpi ne, {{.*}} : vector<16xi32>
@run
def scalar_first_equal_and_not_equal():
    def body(a, b):
        keep = air.ops.select(air.ops.equal(0, a[:]), a[:], b[:])
        return air.ops.select(air.ops.not_equal(1, b[:]), keep, a[:])

    print(build(i32, body).mlir(target="npu2"))


# CHECK-LABEL: TEST: scalar_first_comparison_of_another_type
# The same when the comparison's type is not the select's: an f32 compare.
# CHECK: arith.cmpf oeq, {{.*}} : vector<16xf32>
# CHECK: arith.select {{.*}} vector<16xi1>, vector<16xi32>
@run
def scalar_first_comparison_of_another_type():
    def body(a, b):
        return air.ops.select(
            air.ops.equal(0.5, air.ops.bitcast(a[:], f32)), a[:], b[:]
        )

    print(build(i32, body).mlir(target="npu2"))


# CHECK-LABEL: TEST: a_comparison_in_f16_is_refused
# CHECK: NotImplementedError: a comparison is not supported for air.api.f16
@run
def a_comparison_in_f16_is_refused():
    try:
        build(
            i16,
            lambda a, b: air.ops.select(air.ops.bitcast(a[:], f16) < 0.0, a[:], b[:]),
        ).mlir(target="npu2")
    except NotImplementedError as e:
        print(f"NotImplementedError: {e}")
    else:
        print("ERROR: no exception raised")


def build_compared(dtype, cmp_dtype, body, N=4096, tile=1024):
    """build, with a third input of cmp_dtype for the comparison."""
    a, b, c = air.tensor([N], dtype), air.tensor([N], dtype), air.tensor([N], cmp_dtype)
    out = air.tensor([N], dtype)

    with air.launch(name="selc") as launch:

        @launch.body
        def _():
            with air.herd([range(0, N, tile)], shape=(2,)) as h:

                @h.body
                def _(tx):
                    col = tx * tile
                    p = h.private()
                    bufs = [
                        air.alloc([tile], t, scope=p, vector=16)
                        for t in (dtype, dtype, cmp_dtype, dtype)
                    ]
                    for buf, src in zip(bufs, (a, b, c)):
                        air.ops.load(buf, src[col : col + tile])
                    bufs[3][:] = body(*bufs[:3])
                    air.ops.store(bufs[3], out[col : col + tile])

    return launch


# CHECK-LABEL: TEST: an_unsigned_comparison_is_refused
# CHECK: NotImplementedError: a comparison is not supported for air.api.ui32
@run
def an_unsigned_comparison_is_refused():
    try:
        build_compared(
            i32, ui32, lambda a, b, c: air.ops.select(c[:] > 1, a[:], b[:])
        ).mlir(target="npu2")
    except NotImplementedError as e:
        print(f"NotImplementedError: {e}")
    else:
        print("ERROR: no exception raised")

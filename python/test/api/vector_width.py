# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# The default lane count is a property of the target, and of the widest element
# in the assignment. Both halves are asserted here, because both are load-
# bearing and neither is visible in a test that pins `vector=` itself.
#
# RUN: %PYTHON %s | FileCheck %s

from air import api as air
from air.api import bf16, f32, ops

N, TILE = 4096, 1024


def build(body, dtype=bf16, target="npu2", vector=None):
    x = air.tensor([N], dtype)
    out = air.tensor([N], dtype)

    with air.launch(name="w", target=target) as launch:

        @launch.body
        def _():
            with air.herd(range(0, N, TILE), shape=(4,)) as h:

                @h.body
                def _(tx):
                    (tn,) = h.tile_sizes
                    col = tx * tn
                    a = air.alloc([tn], dtype, scope=h.private(), vector=vector)
                    o = air.alloc([tn], dtype, scope=h.private(), vector=vector)
                    ops.load(a, x[col : col + tn])
                    body(a, o)
                    ops.store(o, out[col : col + tn])

    return launch.mlir()


def run(f):
    print("\nTEST:", f.__name__)
    f()
    return f


# CHECK-LABEL: TEST: bf16_is_512_bit_on_npu2
# npu2's backend legalizes a 512-bit bf16 vector, so that is what a bf16 tile
# gets by default. npu1's does not; it stays at 256.
# CHECK: arith.addf {{.*}} : vector<32xbf16>
@run
def bf16_is_512_bit_on_npu2():
    print(build(lambda a, o: o.__setitem__(slice(None), a[:] + a[:])))


# CHECK-LABEL: TEST: bf16_is_256_bit_on_npu1
# CHECK: arith.addf {{.*}} : vector<16xbf16>
@run
def bf16_is_256_bit_on_npu1():
    print(build(lambda a, o: o.__setitem__(slice(None), a[:] + a[:]), target="npu1"))


# CHECK-LABEL: TEST: an_f32_region_caps_the_whole_nest
# One assignment carries one lane count across every region in it, so a 32-lane
# bf16 destination with an f32 region inside would ask for a 1024-bit f32
# vector, which does not legalize. The nest drops to what the widest element
# allows -- 16 -- rather than the assignment having to spell `vector=` itself.
# CHECK: arith.addf {{.*}} : vector<16xf32>
# CHECK: arith.truncf {{.*}} : vector<16xf32> to vector<16xbf16>
@run
def an_f32_region_caps_the_whole_nest():
    print(
        build(
            lambda a, o: o.__setitem__(
                slice(None), ops.cast(ops.cast(a[:], f32) + 1.0, bf16)
            )
        )
    )


# CHECK-LABEL: TEST: an_explicit_width_still_wins
# `vector=` is an override, not a hint: it survives the target default.
# CHECK: arith.addf {{.*}} : vector<16xbf16>
@run
def an_explicit_width_still_wins():
    print(build(lambda a, o: o.__setitem__(slice(None), a[:] + a[:]), vector=16))


# CHECK-LABEL: TEST: fill_vectorises
# ops.fill is the elementwise store loop, not linalg.fill, so it moves a vector
# per trip rather than an element. linalg.fill lowers to the scalar loop here,
# which is what made an 8192-element bf16 fill 8192 stores.
# CHECK: vector.transfer_write {{.*}} vector<32xbf16>
# CHECK-NOT: linalg.fill
@run
def fill_vectorises():
    print(build(lambda a, o: ops.fill(o, 0.0)))


# CHECK-LABEL: TEST: a_transcendental_holds_the_narrow_width
# Only the arithmetic widths were measured for the wide default, so an
# expression containing an unmeasured transcendental stays at the narrow width.
# CHECK: math.exp {{.*}} : vector<16xbf16>
@run
def a_transcendental_holds_the_narrow_width():
    print(build(lambda a, o: o.__setitem__(slice(None), ops.exp(a[:]))))


# CHECK-LABEL: TEST: a_measured_transcendental_takes_the_wide_width
# tanh on npu2 gives the same bits at 32 lanes as at 16.
# CHECK: math.tanh {{.*}} : vector<32xbf16>
@run
def a_measured_transcendental_takes_the_wide_width():
    print(build(lambda a, o: o.__setitem__(slice(None), ops.tanh(a[:]))))


# CHECK-LABEL: TEST: arithmetic_beside_it_is_not_penalised
# The cap is per assignment, not per buffer: the same tile written by a plain
# arithmetic expression still gets the wide width.
# CHECK: arith.mulf {{.*}} : vector<32xbf16>
@run
def arithmetic_beside_it_is_not_penalised():
    print(build(lambda a, o: o.__setitem__(slice(None), a[:] * a[:])))


# CHECK-LABEL: TEST: an_l2_fill_still_lowers_as_linalg
# The elementwise store loop needs a core, and a memtile has none -- `buf[:] =`
# refuses an L2 buffer outright. So L2 keeps the linalg.fill it always had;
# taking the fast path unconditionally turned an L2 fill into a TypeError.
# CHECK: linalg.fill
@run
def an_l2_fill_still_lowers_as_linalg():
    x = air.tensor([N], bf16)
    out = air.tensor([N], bf16)

    with air.launch(name="l2", target="npu2") as launch:

        @launch.body
        def _():
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    staged = air.alloc([TILE], bf16, scope=seg.private())
                    ops.fill(staged, 0.0)
                    with air.herd(range(0, N, TILE), shape=(4,)) as h:

                        @h.body
                        def _(tx):
                            (tn,) = h.tile_sizes
                            col = tx * tn
                            b = air.alloc([tn], bf16, scope=h.private())
                            ops.load(b, x[col : col + tn])
                            ops.store(b, out[col : col + tn])

    print(launch.mlir())


# CHECK-LABEL: TEST: f32_max_takes_the_scalar_loop_by_default
# No vector f32 maximumf / minimumf in the AIEVec conversion: a derived width
# takes the scalar loop.
# CHECK-NOT: vector<{{.*}}xf32>
# CHECK: arith.maximumf {{.*}} : f32
@run
def f32_max_takes_the_scalar_loop_by_default():
    print(build(lambda a, o: o.__setitem__(slice(None), ops.maximum(a[:], a[:])), f32))


# CHECK-LABEL: TEST: f32_max_keeps_a_named_width
# A named width is kept (a --bf16-emulation build compiles it vectorized).
# CHECK: arith.maximumf {{.*}} : vector<16xf32>
@run
def f32_max_keeps_a_named_width():
    print(
        build(
            lambda a, o: o.__setitem__(slice(None), ops.maximum(a[:], a[:])),
            f32,
            vector=16,
        )
    )


# CHECK-LABEL: TEST: bf16_max_stays_vectorized
# CHECK: arith.maximumf {{.*}} : vector<32xbf16>
@run
def bf16_max_stays_vectorized():
    print(build(lambda a, o: o.__setitem__(slice(None), ops.maximum(a[:], a[:]))))


# CHECK-LABEL: TEST: f32_max_under_a_bf16_destination_is_scalar
# The refusal follows the arithmetic's element type, not the destination's.
# CHECK-NOT: vector<{{.*}}xf32>
# CHECK: arith.maximumf {{.*}} : f32
@run
def f32_max_under_a_bf16_destination_is_scalar():
    def body(a, o):
        x = ops.cast(a[:], f32)
        o[:] = ops.cast(ops.maximum(x, x), bf16)

    print(build(body))


# CHECK-LABEL: TEST: bf16_max_under_an_f32_destination_stays_vectorized
# CHECK: arith.maximumf {{.*}} : vector<{{[0-9]+}}xbf16>
@run
def bf16_max_under_an_f32_destination_stays_vectorized():
    def body(a, o):
        x = ops.cast(a[:], bf16)
        o[:] = ops.cast(ops.maximum(x, x), f32)

    print(build(body, f32))


# ---------------------------------------------------------------------------
# npu3: a width is a property of the operation, not only of the element type
# ---------------------------------------------------------------------------


# CHECK-LABEL: TEST: f32_max_is_scalar_on_npu2_and_vector_on_npu3
# The same op at the same element type is scalar on npu2, where mlir-aie's
# conversion refuses a vector f32 maximumf, and a vector on npu3.
# CHECK: arith.maximumf {{.*}} : f32
# CHECK-NOT: arith.maximumf {{.*}} : vector
# CHECK: NPU3
# CHECK: arith.maximumf {{.*}} : vector<32xf32>
@run
def f32_max_is_scalar_on_npu2_and_vector_on_npu3():
    relu = lambda a, o: o.__setitem__(slice(None), ops.maximum(a[:], 0.0))
    print(build(relu, dtype=f32, target="npu2"))
    print("NPU3")
    print(build(relu, dtype=f32, target="npu3"))

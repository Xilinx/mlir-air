# ./python/test/api/function.py -*- Python -*-

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# RUN: %PYTHON %s | FileCheck %s

"""air.function: one body, called from herd bodies with its values as
arguments.

What it is for is what a kernel object gives a core: a call site's constant
is an argument, not folded into a copy of the body, so however many places
call it there is one body.
"""

from air import api as air
from air.api import ops
from air.api.types import bf16, f32


def run(f):
    print("\nTEST:", f.__name__)
    f()
    return f


@air.function
def scale(src, dst, at):
    for k in air.sequential(0, 2):
        dst[16 * k : 16 * k + 16] = src[at + 16 * k : at + 16 * k + 16] * 2.0


# CHECK-LABEL: TEST: call_sites_share_one_body
# Three calls, two of them with constant offsets: each passes its offset, and
# the body reads it as an argument.
# CHECK: scf.for
# CHECK:   func.call @scale(%{{.*}}, %{{.*}}, %{{.*}}) : (memref<128xf32, 2 : i32>, memref<32xf32, 2 : i32>, index) -> ()
# CHECK: %[[Z:.*]] = arith.constant 0 : index
# CHECK: func.call @scale(%{{.*}}, %{{.*}}, %[[Z]])
# CHECK: %[[S:.*]] = arith.constant 64 : index
# CHECK: func.call @scale(%{{.*}}, %{{.*}}, %[[S]])
# Buffer arguments are its own memory, it is internal (the backend may bind an
# argument every call passes the same buffer), and a core that calls it twice
# keeps it out of line.
# CHECK: func.func private @scale(%[[SRC:.*]]: memref<128xf32, 2 : i32> {llvm.noalias}, %{{.*}}: memref<32xf32, 2 : i32> {llvm.noalias}, %[[AT:.*]]: index)
# CHECK-SAME: llvm.linkage = #llvm.linkage<internal>
# CHECK-SAME: llvm.no_inline
# CHECK: scf.for
# CHECK: vector.transfer_read %[[SRC]]
# CHECK: arith.mulf
# CHECK-NOT: func.func private @scale
@run
def call_sites_share_one_body():
    S = air.tensor([128], f32)
    D = air.tensor([32], f32)
    with air.launch(name="fn") as launch:

        @launch.body
        def _():
            with air.herd(range(1), shape=(1,)) as h:

                @h.body
                def _(tx):
                    p = h.private()
                    a = air.alloc([128], f32, scope=p, vector=16)
                    b = air.alloc([32], f32, scope=p, vector=16)
                    ops.load(a, S)
                    for i in air.sequential(0, 2):
                        scale(a, b, 32 * i)
                    scale(a, b, 0)
                    scale(a, b, 64)
                    ops.store(b, D)

    print(launch.mlir())


# CHECK-LABEL: TEST: a_type_of_its_own_per_signature
# Another size of source is another function; one call each is inlined back.
# CHECK-DAG: func.func private @scale({{.*}}memref<128xf32{{.*}}llvm.always_inline
# CHECK-DAG: func.func private @scale_1({{.*}}memref<64xf32{{.*}}llvm.always_inline
@run
def a_type_of_its_own_per_signature():
    S = air.tensor([128], f32)
    D = air.tensor([32], f32)
    with air.launch(name="fn2") as launch:

        @launch.body
        def _():
            with air.herd(range(1), shape=(1,)) as h:

                @h.body
                def _(tx):
                    p = h.private()
                    a = air.alloc([128], f32, scope=p, vector=16)
                    c = air.alloc([64], f32, scope=p, vector=16)
                    b = air.alloc([32], f32, scope=p, vector=16)
                    ops.load(a, S)
                    scale(a, b, 0)
                    scale(c, b, 0)
                    ops.store(b, D)

    print(launch.mlir())


@air.function(minsize=True)
def small(src, dst):
    dst[:] = src[0:32] * 2.0


# CHECK-LABEL: TEST: minsize_stays_out_of_line
# Built for size, and out of line even from a single call, where inlining
# would give it the core's optimization.
# CHECK: func.func private @small(
# CHECK-SAME: llvm.no_inline
# CHECK-SAME: llvm.passthrough = ["minsize", "optsize"]
@run
def minsize_stays_out_of_line():
    S = air.tensor([128], f32)
    D = air.tensor([32], f32)
    with air.launch(name="fn5") as launch:

        @launch.body
        def _():
            with air.herd(range(1), shape=(1,)) as h:

                @h.body
                def _(tx):
                    p = h.private()
                    a = air.alloc([128], f32, scope=p, vector=16)
                    b = air.alloc([32], f32, scope=p, vector=16)
                    ops.load(a, S)
                    small(a, b)
                    ops.store(b, D)

    print(launch.mlir())


@air.function(rounding_mode="to_nearest_even")
def to_bf16(src, dst):
    dst[:] = ops.cast(src[0:32], bf16)


# CHECK-LABEL: TEST: a_rounding_mode_of_its_own
# The herd's cast rounds toward -inf, the function's to nearest even; the
# backend sets the function's mode at its entry.
# CHECK: arith.truncf {{.*}} downward
# CHECK: func.func private @to_bf16(
# CHECK-NOT: ctrl.reg
# CHECK: arith.truncf {{.*}} to_nearest_even
# CHECK-NEXT: vector.transfer_write
@run
def a_rounding_mode_of_its_own():
    S = air.tensor([128], f32)
    D = air.tensor([32], bf16)
    with air.launch(name="fn7") as launch:

        @launch.body
        def _():
            with air.herd(range(1), shape=(1,), rounding_mode="downward") as h:

                @h.body
                def _(tx):
                    p = h.private()
                    a = air.alloc([128], f32, scope=p, vector=16)
                    b = air.alloc([32], bf16, scope=p, vector=16)
                    ops.load(a, S)
                    b[:] = ops.cast(a[32:64], bf16)
                    to_bf16(a, b)
                    ops.store(b, D)

    print(launch.mlir(target="npu2"))


@air.function(rounding_mode="to_nearest_even")
def fma_only(a, b):
    b[:] = ops.fma(a[:], a[:], b[:])


# CHECK-LABEL: TEST: a_mode_no_op_carries
# A body whose only rounding is ops.fma carries no mode for the backend.
# CHECK: fma_only: rounding_mode= reaches the backend through the ops that carry it
@run
def a_mode_no_op_carries():
    S = air.tensor([32], bf16)
    with air.launch(name="fn9") as launch:

        @launch.body
        def _():
            with air.herd(range(1), shape=(1,), rounding_mode="downward") as h:

                @h.body
                def _(tx):
                    p = h.private()
                    a = air.alloc([32], bf16, scope=p, vector=16)
                    b = air.alloc([32], bf16, scope=p, vector=16)
                    ops.load(a, S)
                    try:
                        fma_only(a, b)
                    except ValueError as e:
                        print(e)
                    ops.store(b, S)

    launch.mlir(target="npu2")


@air.function
def plain_cast(src, dst):
    dst[:] = ops.cast(src[0:32], bf16)


@air.function(rounding_mode="to_nearest_even")
def calls_plain(src, dst):
    plain_cast(src, dst)


# CHECK-LABEL: TEST: a_body_per_caller_mode
# A function without a mode of its own takes its caller's: called inside one
# with a mode and directly from a downward herd, it is two bodies, one cast
# rounding to nearest even and the other downward.
# CHECK: func.func private @plain_cast(
# CHECK: arith.truncf {{.*}} to_nearest_even
# CHECK: func.func private @plain_cast_1(
# CHECK: arith.truncf {{.*}} downward
@run
def a_body_per_caller_mode():
    S = air.tensor([128], f32)
    D = air.tensor([32], bf16)
    with air.launch(name="fn8") as launch:

        @launch.body
        def _():
            with air.herd(range(1), shape=(1,), rounding_mode="downward") as h:

                @h.body
                def _(tx):
                    p = h.private()
                    a = air.alloc([128], f32, scope=p, vector=16)
                    b = air.alloc([32], bf16, scope=p, vector=16)
                    ops.load(a, S)
                    calls_plain(a, b)
                    plain_cast(a, b)
                    ops.store(b, D)

    print(launch.mlir(target="npu2"))


@air.function
def double(t):
    t[:] = t[:] * 2.0


@air.function
def scale_twice(src, dst):
    dst[:] = src[:] * 2.0
    double(dst)


# CHECK-LABEL: TEST: a_shared_buffer_arrives_as_the_cores_slab
# The call passes this core's slab of the segment's [2, 32] buffer; inside, it
# is the core's own, so the nested call passes it as it is.
# CHECK: memref.subview
# CHECK: func.call @scale_twice(
# CHECK: func.func private @scale_twice(%{{.*}}: memref<32xf32{{.*}}, %[[DST:[^:]*]]: memref<1x32xf32
# CHECK: call @double(%[[DST]])
@run
def a_shared_buffer_arrives_as_the_cores_slab():
    S = air.tensor([32], f32)
    D = air.tensor([2, 32], f32)
    with air.launch(name="fn3") as launch:

        @launch.body
        def _():
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    acc = air.alloc([2, 32], f32, scope=seg.shared(), vector=16)
                    with air.herd([range(2)], shape=(2,)) as h:

                        @h.body
                        def _(tx):
                            a = air.alloc([32], f32, scope=h.private(), vector=16)
                            ops.load(a, S)
                            scale_twice(a, acc)

                    ops.store(acc, D)

    module = launch.build(target="npu2")
    module.operation.verify()
    print(module)


@air.function
def total(src, dst):
    dst[:] = ops.reduce_add(src[:])


# CHECK-LABEL: TEST: a_reduction_that_needs_scratch_is_refused
# A reduction longer than one vector accumulates through a scratch vector the
# herd allocates, which the function's body cannot reach.
# CHECK: needs a buffer allocated in the herd body, which the body of air.function 'total' cannot reach
@run
def a_reduction_that_needs_scratch_is_refused():
    S = air.tensor([64], f32)
    with air.launch(name="fn4") as launch:

        @launch.body
        def _():
            with air.herd(range(1), shape=(1,)) as h:

                @h.body
                def _(tx):
                    a = air.alloc([64], f32, scope=h.private(), vector=16)
                    b = air.alloc([1], f32, scope=h.private())
                    ops.load(a, S)
                    try:
                        total(a, b)
                    except TypeError as e:
                        print(e)

    launch.mlir()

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
from air.api.types import f32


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

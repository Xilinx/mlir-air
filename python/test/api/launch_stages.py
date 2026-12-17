# ./python/test/api/launch_stages.py -*- Python -*-

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# RUN: %PYTHON %s | FileCheck %s

"""A launch with several bodies: each body is its own air.launch, in the order
the bodies were registered, inside the one func and on the same tensors."""

from air import api as air
from air.api import ops
from air.api.types import f32


def run(f):
    print("\nTEST:", f.__name__)
    f()
    return f


def stage(name, src, dst, step):
    with air.segment(name=name) as seg:

        @seg.body
        def _():
            with air.herd([range(1)], name=name + "_cores") as h:

                @h.body
                def _(tx):
                    t = air.alloc([64], f32, scope=h.private())
                    ops.load(t, src)
                    t[:] = t[:] + step
                    ops.store(t, dst)


# CHECK-LABEL: TEST: two_stages
# One func, two launches; the second reads what the first stores.
# CHECK: func.func @stages(%[[A:.*]]: memref<64xf32>, %[[B:.*]]: memref<64xf32>, %[[C:.*]]: memref<64xf32>)
# CHECK: air.launch {{.*}} args({{.*}}=%[[A]], {{.*}}=%[[B]], {{.*}}=%[[C]])
# CHECK: air.segment @first
# CHECK: air.launch {{.*}} args({{.*}}=%[[A]], {{.*}}=%[[B]], {{.*}}=%[[C]])
# CHECK: air.segment @second
# CHECK-NOT: air.launch
@run
def two_stages():
    A = air.tensor([64], f32)
    B = air.tensor([64], f32)
    C = air.tensor([64], f32)
    with air.launch(name="stages") as lch:

        @lch.body
        def _():
            stage("first", A, B, 1.0)

        @lch.body
        def _():
            stage("second", B, C, 2.0)

    print(lch.mlir(target="npu2"))


# CHECK-LABEL: TEST: stages_need_elf
# CHECK: has 2 bodies, which run as one dispatch only from an ELF
@run
def stages_need_elf():
    A = air.tensor([64], f32)
    B = air.tensor([64], f32)
    with air.launch(name="stages_xclbin") as lch:

        @lch.body
        def _():
            stage("first", A, B, 1.0)

        @lch.body
        def _():
            stage("second", B, B, 1.0)

    try:
        lch.compile(target="npu2")
    except ValueError as e:
        print(e)

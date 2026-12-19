# ./python/test/api/core_view_reads.py -*- Python -*-

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# RUN: %PYTHON %s | FileCheck %s

"""How a core reads a view in an elementwise statement: each run of
consecutive addresses is one vector read, and each run of one address repeated
-- an axis broadcast_to repeats -- one element read and splat; the pieces are
put together with vector.shuffle."""

from air import api as air
from air.api import bf16, ops


def build(body):
    out = air.tensor([64], bf16)
    with air.launch(name="v", target="npu2") as launch:

        @launch.body
        def _():
            with air.herd([range(1)], name="h", shape=(1,)) as h:

                @h.body
                def _(tx):
                    a = air.alloc([64], bf16, scope=h.private(), vector=32)
                    o = air.alloc([64], bf16, scope=h.private(), vector=32)
                    body(a, o)
                    ops.store(o, out)

    return launch.mlir()


def run(f):
    print("\nTEST:", f.__name__)
    try:
        f()
    except Exception as e:
        print(f"{type(e).__name__}: {e}")
    return f


# CHECK-LABEL: TEST: repeated_element
# Four elements, each repeated over 8 lanes: four reads of one element, each
# splat to its 8 lanes.
# CHECK-COUNT-4: memref.load
# CHECK-NOT: vector.transfer_read {{.*}} vector<8xbf16>
# CHECK: vector.broadcast {{.*}} : bf16 to vector<8xbf16>
# CHECK: vector.shuffle
# CHECK: vector.transfer_read {{.*}} vector<32xbf16>
# CHECK: arith.addf {{.*}} : vector<32xbf16>
@run
def repeated_element():
    print(
        build(
            lambda a, o: o.__setitem__(
                slice(0, 32), a[0:4].reshape(4, 1).broadcast_to(4, 8) + a[32:64]
            )
        )
    )


# CHECK-LABEL: TEST: repeated_row
# One row of 8 repeated 4 times: read once, no element reads.
# CHECK-NOT: memref.load
# CHECK: vector.transfer_read {{.*}} vector<8xbf16>
# CHECK-NOT: vector.transfer_read {{.*}} vector<8xbf16>
# CHECK: vector.transfer_read {{.*}} vector<32xbf16>
# CHECK: arith.addf {{.*}} : vector<32xbf16>
@run
def repeated_row():
    print(
        build(
            lambda a, o: o.__setitem__(
                slice(0, 32), a[0:8].reshape(1, 8).broadcast_to(4, 8) + a[32:64]
            )
        )
    )


# CHECK-LABEL: TEST: maximum_of_slices
# ops.maximum takes slices as ops.minimum and the arithmetic operators do.
# CHECK-NOT: TypeError
# CHECK: arith.maximumf {{.*}} : vector<32xbf16>
@run
def maximum_of_slices():
    print(
        build(lambda a, o: o.__setitem__(slice(0, 32), ops.maximum(a[0:32], a[32:64])))
    )

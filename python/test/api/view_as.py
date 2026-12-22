# ./python/test/api/view_as.py -*- Python -*-

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# RUN: %PYTHON %s | FileCheck %s

"""Buffer.view_as reads the bytes of an i8 L1 buffer as another type.

A view of a scalar type is a memref.view of the buffer: it costs no L1, is not
released on its own, and keeps the buffer live until its last use. A view of
bfp16ebs8 blocks is a region of the bytes.
"""

from air import api as air
from air.api import ops
from air.api.types import bf16, bfp16ebs8, f32, i8, i32


def run(f):
    print("\nTEST:", f.__name__)
    try:
        f()
    except Exception as e:
        print(f"{type(e).__name__}: {e}")
    return f


def in_herd(body):
    out = air.tensor([64], i8)
    with air.launch(name="views", target="npu2") as launch:

        @launch.body
        def _():
            with air.herd([range(1)], name="h") as h:

                @h.body
                def _(tx):
                    body(h.private())
                    done = air.alloc([64], i8, scope=h.private())
                    ops.fill(done, 0)
                    ops.store(done, out)

    return launch.mlir(target="npu2")


# CHECK-LABEL: TEST: scalar_views
# CHECK: %[[RAW:.*]] = memref.alloc() : memref<16384xi8, 2 : i32>
# CHECK: %[[C0:.*]] = arith.constant 0 : index
# CHECK: %[[Y:.*]] = memref.view %[[RAW]][%[[C0]]][] : memref<16384xi8, 2 : i32> to memref<2048xf32, 2 : i32>
# CHECK: %[[C8K:.*]] = arith.constant 8192 : index
# CHECK: %[[Y2:.*]] = memref.view %[[RAW]][%[[C8K]]][] : memref<16384xi8, 2 : i32> to memref<2048xf32, 2 : i32>
# CHECK: vector.transfer_write {{.*}}, %[[Y]]
# CHECK: vector.transfer_write {{.*}}, %[[Y2]]
# CHECK-NOT: memref.dealloc %[[Y]]
# CHECK: memref.dealloc %[[RAW]]
@run
def scalar_views():
    def body(scope):
        raw = air.alloc([16384], i8, scope=scope)
        y = raw.view_as(f32, [2048])
        y2 = raw.view_as(f32, [2048], at=8192)
        y[:] = 1.0
        y2[:] = 2.0

    print(in_herd(body))


# CHECK-LABEL: TEST: block_view
# CHECK: Blocks(bfp16ebs8, shape=(8, 16)) offsets ['0', '0', '9216'] sizes [8, 16, 72] strides [1152, 72, 1]
@run
def block_view():
    def body(scope):
        raw = air.alloc([18432], i8, scope=scope)
        t = raw.view_as(bfp16ebs8, [8, 16], at=9216)
        print(
            t,
            "offsets",
            [str(o) for o in t.storage.offsets],
            "sizes",
            list(t.storage.sizes),
            "strides",
            list(t.storage.strides),
        )

    in_herd(body)


def product_into_view(vector):
    # An f32 product written to a bf16 view: its lane count follows the view.
    def body(scope):
        raw = air.alloc([2048], i8, scope=scope)
        x = air.alloc([1024], bf16, scope=scope)
        ops.fill(x, 1.0)
        kw = {} if vector is None else {"vector": vector}
        y = raw.view_as(bf16, [1024], **kw)
        y[:] = ops.cast(ops.cast(x[:], f32) * ops.cast(x[:], f32), bf16)

    print(in_herd(body))


# A derived width is capped by the f32 in the expression.
# CHECK-LABEL: TEST: derived_lanes
# CHECK: arith.mulf {{.*}} : vector<16xf32>
@run
def derived_lanes():
    product_into_view(None)


# A named width is kept, as for air.alloc(vector=).
# CHECK-LABEL: TEST: named_lanes
# CHECK: arith.mulf {{.*}} : vector<32xf32>
@run
def named_lanes():
    product_into_view(32)


# CHECK-LABEL: TEST: lifetime
# CHECK: %[[RAW:.*]] = memref.alloc() : memref<4096xi8, 2 : i32>
# CHECK: %[[V:.*]] = memref.view %[[RAW]]
# CHECK: scf.for
# CHECK: vector.transfer_write {{.*}}, %[[V]]
# CHECK-NEXT: {{^ *}$}}
# CHECK-NEXT: {{^ *}$}}
# CHECK-NEXT: memref.dealloc %[[RAW]]
@run
def lifetime():
    # The buffer itself is never touched after the view is made: its release
    # still waits for the view's last use, inside the loop.
    def body(scope):
        raw = air.alloc([4096], i8, scope=scope)
        v = raw.view_as(f32, [1024])
        for _ in air.sequential(0, 4):
            v[:] = 3.0

    print(in_herd(body))


# CHECK-LABEL: TEST: no_l1_charge
# CHECK: no error
@run
def no_l1_charge():
    # 56 KB of bytes and two views of all of them: only the bytes count.
    def body(scope):
        raw = air.alloc([57344], i8, scope=scope)
        raw.view_as(f32, [14336])
        raw.view_as(bf16, [28672])

    in_herd(body)
    print("no error")


def refused(make):
    def body(scope):
        make(scope)

    in_herd(body)


# CHECK-LABEL: TEST: not_bytes
# CHECK: TypeError: view_as reads the bytes of a 1-D i8 L1 buffer from air.alloc, got L1 bf16 [1024]
@run
def not_bytes():
    refused(lambda s: air.alloc([1024], bf16, scope=s).view_as(f32, [16]))


# CHECK-LABEL: TEST: not_flat
# CHECK: TypeError: view_as reads the bytes of a 1-D i8 L1 buffer from air.alloc, got L1 i8 [8, 512]
@run
def not_flat():
    refused(lambda s: air.alloc([8, 512], i8, scope=s).view_as(f32, [16]))


# CHECK-LABEL: TEST: view_of_view
# CHECK: TypeError: view_as reads the bytes of a 1-D i8 L1 buffer from air.alloc, got L1 i8 [1024]
@run
def view_of_view():
    refused(
        lambda s: air.alloc([4096], i8, scope=s).view_as(i8, [1024]).view_as(f32, [16])
    )


# CHECK-LABEL: TEST: misaligned
# CHECK: ValueError: view_as: at is a byte offset, a multiple of 64; got 32
@run
def misaligned():
    refused(lambda s: air.alloc([4096], i8, scope=s).view_as(f32, [16], at=32))


# CHECK-LABEL: TEST: too_far
# CHECK: ValueError: view_as: 1024 f32 from byte 128 need bytes up to 4224, past the buffer's 4096
@run
def too_far():
    refused(lambda s: air.alloc([4096], i8, scope=s).view_as(f32, [1024], at=128))


# CHECK-LABEL: TEST: block_lanes
# CHECK: ValueError: view_as: a bfp16ebs8 view is moved, not computed on; it takes no vector=
@run
def block_lanes():
    refused(
        lambda s: air.alloc([4608], i8, scope=s).view_as(bfp16ebs8, [64], vector=32)
    )


# CHECK-LABEL: TEST: negative_lanes
# CHECK: ValueError: view_as: vector width must be >= 0, got -1 (0 selects the scalar path)
@run
def negative_lanes():
    refused(lambda s: air.alloc([4096], i8, scope=s).view_as(f32, [16], vector=-1))


def segment_view(scope_of):
    # An L1 buffer allocated at segment scope, viewed inside the herd.
    out = air.tensor([64], i8)
    with air.launch(name="views", target="npu2") as launch:

        @launch.body
        def _():
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    raw = air.alloc([4096], i8, scope=scope_of(seg))
                    with air.herd([range(1)], name="h") as h:

                        @h.body
                        def _(tx):
                            raw.view_as(f32, [16])[:] = 0.0
                            done = air.alloc([64], i8, scope=h.private())
                            ops.fill(done, 0)
                            ops.store(done, out)

    launch.mlir(target="npu2")


# CHECK-LABEL: TEST: segment_shared_view
# CHECK: TypeError: view_as: a f32 view is made in the herd body that allocates its buffer from <herd>.private(); got a buffer of SegmentContext.shared()
@run
def segment_shared_view():
    segment_view(lambda seg: seg.shared())


# CHECK-LABEL: TEST: per_core_view
# CHECK: TypeError: view_as: a f32 view is made in the herd body that allocates its buffer from <herd>.private(); got a buffer of SegmentContext.per_core()
@run
def per_core_view():
    segment_view(lambda seg: seg.per_core())


# CHECK-LABEL: TEST: dealloc_view
# CHECK: TypeError: air.dealloc: this is a view_as view, which ends with the buffer it views; release that buffer instead
@run
def dealloc_view():
    refused(lambda s: air.dealloc(air.alloc([4096], i8, scope=s).view_as(f32, [16])))


# CHECK-LABEL: TEST: transfer_view
# CHECK: TypeError: load: this is a view_as view, which is for computing on; move the bytes of the buffer it views instead
@run
def transfer_view():
    X = air.tensor([16], i32)
    out = air.tensor([64], i8)
    with air.launch(name="views", target="npu2") as launch:

        @launch.body
        def _():
            with air.herd([range(1)], name="h") as h:

                @h.body
                def _(tx):
                    raw = air.alloc([4096], i8, scope=h.private())
                    ops.load(raw.view_as(i32, [16]), X)

    launch.mlir(target="npu2")


# CHECK-LABEL: TEST: channel_view
# CHECK: TypeError: channel get: this is a view_as view, which is for computing on; move the bytes of the buffer it views instead
@run
def channel_view():
    X = air.tensor([16], i32)
    xin = air.channel("XIn")
    with air.launch(name="views", target="npu2") as launch:

        @launch.body
        def _():
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    xin.put(X)
                    with air.herd([range(1)], name="h", shape=(1,)) as h:

                        @h.body
                        def _(tx):
                            raw = air.alloc([4096], i8, scope=h.private())
                            xin.get(raw.view_as(i32, [16]))

    launch.mlir(target="npu2")

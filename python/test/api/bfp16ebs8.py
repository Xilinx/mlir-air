# ./python/test/api/bfp16ebs8.py -*- Python -*-

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# RUN: %PYTHON %s | FileCheck %s

"""A bfp16ebs8 buffer or tensor is indexed in blocks and moved as bytes.

Its views keep the block axes and carry each block's 72 bytes along; a
transfer, a kernel call and a dealloc see the i8 storage, and the L1 budget
counts the bytes.
"""

from air import api as air
from air.api import ops
from air.api.types import bfp16ebs8, i8


def run(f):
    print("\nTEST:", f.__name__)
    try:
        f()
    except Exception as e:
        print(f"{type(e).__name__}: {e}")
    return f


def in_herd(body):
    out = air.tensor([64], i8)
    with air.launch(name="blocks", target="npu2") as launch:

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


# CHECK-LABEL: TEST: views
# CHECK: alloc (4, 6) storage [4, 6, 72]
# CHECK: reshape (24,) storage [24, 72]
# CHECK: reshape (2, 2, 6) storage [2, 2, 6, 72]
# CHECK: transpose (6, 4) storage [6, 4, 72] strides [72, 432, 1]
# CHECK: subscript (2, 6) storage [2, 6, 72] offsets ['1', '0', '0']
# CHECK: broadcast_to (3, 4, 6) storage [3, 4, 6, 72] strides [0, 432, 72, 1] readonly True
# CHECK: whole (4, 6) storage [4, 6, 72]
@run
def views():
    def body(scope):
        b = air.alloc([4, 6], bfp16ebs8, scope=scope)
        print("alloc", b.shape, "storage", list(b.storage.shape))
        r = b.reshape(24)
        print("reshape", r.shape, "storage", list(r.storage.sizes))
        r = b.reshape(2, 2, 6)
        print("reshape", r.shape, "storage", list(r.storage.sizes))
        t = b.transpose(1, 0)
        print(
            "transpose",
            t.shape,
            "storage",
            list(t.storage.sizes),
            "strides",
            list(t.storage.strides),
        )
        s = b[1:3, :]
        print(
            "subscript",
            s.shape,
            "storage",
            list(s.storage.sizes),
            "offsets",
            [str(o) for o in s.storage.offsets],
        )
        c = b.broadcast_to(3, 4, 6)
        print(
            "broadcast_to",
            c.shape,
            "storage",
            list(c.storage.sizes),
            "strides",
            list(c.storage.strides),
            "readonly",
            c.readonly,
        )
        w = b[:, :]
        print("whole", w.shape, "storage", list(w.storage.sizes))

    in_herd(body)


# CHECK-LABEL: TEST: ellipsis
# CHECK: IndexError: a region of blocks takes no Ellipsis subscript
@run
def ellipsis():
    in_herd(lambda scope: air.alloc([4, 6], bfp16ebs8, scope=scope)[..., 0])


# CHECK-LABEL: TEST: budget
# CHECK: ValueError: air.alloc([1000, 72], air.api.i8) needs 70.3 KB
@run
def budget():
    # 1000 blocks are 72000 bytes, more than a core's L1.
    in_herd(lambda scope: air.alloc([1000], bfp16ebs8, scope=scope))


# CHECK-LABEL: TEST: moved_as_bytes
# CHECK: func.func private @use_blocks(memref<32x3x72xi8, 2 : i32>)
# CHECK: func.func @moved(%{{.*}}: memref<32x3x72xi8>, %{{.*}}: memref<16x1x72xi8>)
# CHECK: air.channel.put @XIn[] (%{{.*}}[] [] []) : (memref<32x3x72xi8>)
# CHECK: air.channel.get @XIn[] (%{{.*}}[] [] []) : (memref<32x3x72xi8, 2 : i32>)
# CHECK: func.call @use_blocks(%{{.*}}) : (memref<32x3x72xi8, 2 : i32>) -> ()
# CHECK: air.channel.put @XOut[] (%{{.*}}[0, 1, 0] [16, 1, 72] [216, 72, 1]) : (memref<32x3x72xi8, 2 : i32>)
# CHECK: memref.dealloc %{{.*}} : memref<32x3x72xi8, 2 : i32>
# CHECK: air.channel.get @XOut[] (%{{.*}}[] [] []) : (memref<16x1x72xi8>)
@run
def moved_as_bytes():
    X = air.tensor([32, 3], bfp16ebs8)
    Y = air.tensor([16, 1], bfp16ebs8)
    xin = air.channel("XIn")
    xout = air.channel("XOut")
    use = air.extern("use_blocks", link_with="use_blocks.o")

    with air.launch(name="moved", target="npu2") as launch:

        @launch.body
        def _():
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    xin.put(X)
                    with air.herd([range(1)], name="h", shape=(1,)) as h:

                        @h.body
                        def _(tx):
                            xq = air.alloc([32, 3], bfp16ebs8, scope=h.private())
                            xin.get(xq)
                            use(xq)
                            xout.put(xq[0:16, 1:2])
                            air.dealloc(xq)

                    xout.get(Y)

    print(launch.mlir(target="npu2"))


# CHECK-LABEL: TEST: not_a_block_dtype
# CHECK: Buffer
@run
def not_a_block_dtype():
    # Only a BlockDType allocates blocks: i8 stays a plain buffer.
    in_herd(lambda scope: print(type(air.alloc([72], i8, scope=scope)).__name__))


# CHECK-LABEL: TEST: load_store
# CHECK: func.func @moved_by_dma(%{{.*}}: memref<8x3x72xi8>, %{{.*}}: memref<8x3x72xi8>)
# CHECK: air.dma_memcpy_nd {{.*}} : (memref<8x3x72xi8, 2 : i32>, memref<8x3x72xi8>)
# CHECK: air.dma_memcpy_nd {{.*}} : (memref<8x3x72xi8>, memref<8x3x72xi8, 2 : i32>)
@run
def load_store():
    X = air.tensor([8, 3], bfp16ebs8)
    Y = air.tensor([8, 3], bfp16ebs8)
    with air.launch(name="moved_by_dma", target="npu2") as launch:

        @launch.body
        def _():
            with air.herd([range(1)], name="h") as h:

                @h.body
                def _(tx):
                    xq = air.alloc([8, 3], bfp16ebs8, scope=h.private())
                    ops.load(xq, X)
                    ops.store(xq, Y)

    print(launch.mlir(target="npu2"))

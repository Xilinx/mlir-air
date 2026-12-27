# ./python/test/api/dot_bfp16.py -*- Python -*-

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# RUN: %PYTHON %s | FileCheck %s

"""A bfp16ebs8 buffer holds 8x8 blocks: ops.encode_bfp16 converts tiles into
one, and ops.dot(.., inline=True) contracts it as its a operand.

encode_bfp16 is aievec.encode_bfp16_blocks, which reads tiles of 64 consecutive
values; tiles made of rows of a wider buffer are gathered into staging first.
A transposed tile is converted in registers (aievec.to_bfp16 transpose) and
written through the block-vector store FIFO, without staging.
dot loads each a block with aievec.load_bfp16 and converts each b block once
per K step, as [n, k], for aievec.matmul_aie2p_bfp16.
"""

from air import api as air
from air.api import ops
from air.api.types import bf16, bfp16ebs8, f32, i8


def build(body, target="npu2"):
    out = air.tensor([2, 4, 8, 8], f32)

    with air.launch(name="bfp", target=target) as launch:

        @launch.body
        def _():
            with air.herd([range(1)], name="h") as h:

                @h.body
                def _(tx):
                    p = h.private()
                    global scope
                    scope = p
                    rows = air.alloc([2, 8, 256], bf16, scope=p)
                    global staging
                    staging = air.alloc([4096], bf16, scope=p)
                    xq = air.alloc([32 * 2], bfp16ebs8, scope=p)
                    w = air.alloc([4 * 32 * 64], bf16, scope=p)
                    acc = air.alloc([2, 4, 8, 8], f32, scope=p)
                    body(rows, xq, w, acc)
                    air.ops.store(acc, out)

    return launch.mlir(target=target)


def run(f):
    print("\nTEST:", f.__name__)
    try:
        f()
    except Exception as e:
        print(f"{type(e).__name__}: {e}")
    return f


def encode_rows(rows, xq, w, acc):
    # Two groups of 8 rows x 256 columns -> blocks [k/8][group].
    ops.encode_bfp16(
        rows.reshape(2, 8, 32, 8).transpose(2, 0, 1, 3),
        xq.reshape(32, 2),
        staging=staging,
    )


# CHECK-LABEL: TEST: encode
# CHECK: scf.for {{.*}} to %c32
# CHECK: scf.for {{.*}} to %c2
# CHECK-COUNT-8: vector.transfer_read {{.*}} vector<8xbf16>
# CHECK: vector.transfer_write {{.*}} vector<64xbf16>
# CHECK: aievec.encode_bfp16_blocks {{.*}} {blocks = 64 : i64}
@run
def encode():
    print(build(encode_rows))


def encode_tiles(rows, xq, w, acc):
    # Tiles already 64 consecutive values: no staging.
    ops.encode_bfp16(w[0:4096].reshape(64, 8, 8), xq)


# CHECK-LABEL: TEST: contiguous
# CHECK-NOT: vector.transfer_write
# CHECK: aievec.encode_bfp16_blocks {{.*}} {blocks = 64 : i64}
@run
def contiguous():
    print(build(encode_tiles))


# CHECK-LABEL: TEST: no_staging
# CHECK: ValueError: air.api.ops.encode_bfp16: src's tiles are not 64 consecutive values each; pass staging= to gather them
@run
def no_staging():
    build(
        lambda rows, xq, w, acc: ops.encode_bfp16(
            rows.reshape(2, 8, 32, 8).transpose(2, 0, 1, 3), xq.reshape(32, 2)
        )
    )


def encode_transposed(rows, xq, w, acc):
    # Each tile transposed: a block row is a column of the tile.
    ops.encode_bfp16(w[0:4096].reshape(64, 8, 8), xq, transpose=True)


# CHECK-LABEL: TEST: transpose
# CHECK: scf.for {{.*}} to %c64
# CHECK-COUNT-8: vector.transfer_read {{.*}} vector<8xbf16>
# CHECK-NOT: vector.transpose
# CHECK: aievec.to_bfp16 {{.*}} transpose : vector<8x8xbf16> -> vector<64xi8>, vector<8xi8>
# CHECK: aievec.fifo_start
# CHECK: aievec.fifo_st_push_bfp16
# CHECK-NOT: aievec.encode_bfp16_blocks
@run
def transpose():
    print(build(encode_transposed))


def encode_transposed_f32(rows, xq, w, acc):
    # f32 tiles: transposed while gathered (aievec.to_bfp16 transposes 16-bit tiles only).
    wf = air.alloc([16 * 64], f32, scope=scope)
    ops.encode_bfp16(
        wf.reshape(16, 8, 8),
        xq[0:16],
        staging=air.alloc([16 * 64], f32, scope=scope),
        transpose=True,
    )


# CHECK-LABEL: TEST: transpose_f32
# CHECK: vector.transpose {{.*}} [1, 0] : vector<8x8xf32> to vector<8x8xf32>
# CHECK: aievec.encode_bfp16_blocks {{.*}} {blocks = 16 : i64}
@run
def transpose_f32():
    print(build(encode_transposed_f32))


def encode_transposed_in_place(rows, xq, w, acc):
    # src and dst share a buffer: a block written early would overwrite rows still to be read, so the tiles are
    # gathered into staging first.
    raw = air.alloc([4096], i8, scope=scope)
    ops.encode_bfp16(
        raw.view_as(bf16, [16, 8, 8]),
        raw.view_as(bfp16ebs8, [16]),
        staging=staging,
        transpose=True,
    )


# CHECK-LABEL: TEST: transpose_in_place
# CHECK: vector.transpose {{.*}} [1, 0] : vector<8x8xbf16> to vector<8x8xbf16>
# CHECK-NOT: aievec.fifo_st_push_bfp16
# CHECK: aievec.encode_bfp16_blocks {{.*}} {blocks = 16 : i64}
@run
def transpose_in_place():
    print(build(encode_transposed_in_place))


# CHECK-LABEL: TEST: transpose_f32_no_staging
# CHECK: ValueError: air.api.ops.encode_bfp16: transpose= of f32 tiles, or of tiles in dst's own buffer, gathers them; pass staging= to gather them
@run
def transpose_f32_no_staging():
    build(
        lambda rows, xq, w, acc: ops.encode_bfp16(
            air.alloc([16 * 64], f32, scope=scope).reshape(16, 8, 8),
            xq[0:16],
            transpose=True,
        )
    )


# CHECK-LABEL: TEST: staging_shares_src
# CHECK: ValueError: air.api.ops.encode_bfp16: staging is in src's own buffer; the gather would overwrite rows it has yet to read
@run
def staging_shares_src():
    def body(rows, xq, w, acc):
        raw = air.alloc([2 * 8192], i8, scope=scope)
        src = raw.view_as(bf16, [2, 8, 256])
        ops.encode_bfp16(
            src.reshape(2, 8, 32, 8).transpose(2, 0, 1, 3),
            xq.reshape(32, 2),
            staging=raw.view_as(bf16, [4096], at=8192),
        )

    build(body)


def contract(rows, xq, w, acc):
    # 2 loops x 2 n tiles x 2 m groups, the a blocks shared by both loops.
    ops.dot(
        xq.reshape(32, 2).broadcast_to(2, 32, 2),
        w.reshape(2, 2, 32, 8, 8),
        acc=acc.reshape(2, 2, 2, 8, 8),
        inline=True,
    )


# CHECK-LABEL: TEST: dot
# CHECK: scf.for {{.*}} to %c2
# CHECK: scf.for {{.*}} to %c32{{.*}} -> (vector<8x8xf32>, vector<8x8xf32>, vector<8x8xf32>, vector<8x8xf32>)
# CHECK-COUNT-2: aievec.load_bfp16
# CHECK-COUNT-2: aievec.to_bfp16 {{.*}} transpose
# CHECK-COUNT-4: aievec.matmul_aie2p_bfp16
# CHECK-NOT: vector.contract
@run
def dot():
    print(build(contract))


# CHECK-LABEL: TEST: not_blocks
# CHECK: TypeError: air.api.ops.encode_bfp16 writes a bfp16ebs8 buffer or region, got bf16
@run
def not_blocks():
    build(lambda rows, xq, w, acc: ops.encode_bfp16(w[0:4096].reshape(64, 8, 8), w))


# CHECK-LABEL: TEST: blocks_as_b
# CHECK: TypeError: air.api.ops.dot: b is bfp16ebs8 blocks; only a may be bfp16ebs8
@run
def blocks_as_b():
    build(
        lambda rows, xq, w, acc: ops.dot(
            w.reshape(32, 4, 8, 8),
            xq.reshape(1, 32, 2).broadcast_to(4, 32, 2),
            acc=acc.reshape(4, 2, 8, 8),
            inline=True,
        )
    )


# CHECK-LABEL: TEST: block_view
# CHECK: Blocks(bfp16ebs8, shape=(2, 32))
@run
def block_view():
    build(lambda rows, xq, w, acc: print(xq.reshape(32, 2).transpose(1, 0)))


# CHECK-LABEL: TEST: encode_f32
# CHECK: aievec.encode_bfp16_blocks {{.*}} {blocks = 8 : i64} : memref<512xf32, 2 : i32>
@run
def encode_f32():
    print(
        build(lambda rows, xq, w, acc: ops.encode_bfp16(acc.reshape(8, 8, 8), xq[0:8]))
    )


# CHECK-LABEL: TEST: staging_type
# CHECK: TypeError: air.api.ops.encode_bfp16: staging is bf16 like src, got f32
@run
def staging_type():
    build(
        lambda rows, xq, w, acc: ops.encode_bfp16(
            rows.reshape(2, 8, 32, 8).transpose(2, 0, 1, 3),
            xq.reshape(32, 2),
            staging=acc,
        )
    )


# CHECK-LABEL: TEST: staging_view
# CHECK: TypeError: air.api.ops.encode_bfp16: staging is a whole L1 buffer, got BufferSlice
@run
def staging_view():
    build(
        lambda rows, xq, w, acc: ops.encode_bfp16(
            rows.reshape(2, 8, 32, 8).transpose(2, 0, 1, 3),
            xq.reshape(32, 2),
            staging=w[0:4096],
        )
    )


# CHECK-LABEL: TEST: staging_small
# CHECK: ValueError: air.api.ops.encode_bfp16: staging holds 2048 values, the 64 tiles need 4096
@run
def staging_small():
    def body(rows, xq, w, acc):
        small = air.alloc([2048], bf16, scope=scope)
        ops.encode_bfp16(
            rows.reshape(2, 8, 32, 8).transpose(2, 0, 1, 3),
            xq.reshape(32, 2),
            staging=small,
        )

    build(body)


# CHECK-LABEL: TEST: src_type
# CHECK: TypeError: air.api.ops.encode_bfp16 converts bf16 or f32, got i8
@run
def src_type():
    def body(rows, xq, w, acc):
        b = air.alloc([4096], i8, scope=scope)
        ops.encode_bfp16(b.reshape(64, 8, 8), xq)

    build(body)


# CHECK-LABEL: TEST: src_shape
# CHECK: ValueError: air.api.ops.encode_bfp16: src is the grid (64,), then axes of 8 rows, then 8 contiguous values; got sizes (64, 4, 16)
@run
def src_shape():
    build(lambda rows, xq, w, acc: ops.encode_bfp16(w[0:4096].reshape(64, 4, 16), xq))


# CHECK-LABEL: TEST: dst_not_contiguous
# CHECK: NotImplementedError: air.api.ops.encode_bfp16: dst's blocks must be contiguous, in tile order
@run
def dst_not_contiguous():
    build(
        lambda rows, xq, w, acc: ops.encode_bfp16(
            w[0:4096].reshape(2, 32, 8, 8), xq.reshape(32, 2).transpose(1, 0)
        )
    )


# CHECK-LABEL: TEST: dot_not_8x8x8
# CHECK: NotImplementedError: air.api.ops.dot: bfp16 blocks contract 8x8x8, got m, k, n = (8, 8, 16)
@run
def dot_not_8x8x8():
    build(
        lambda rows, xq, w, acc: ops.dot(
            xq.reshape(32, 2).broadcast_to(1, 32, 2),
            w.reshape(1, 2, 32, 8, 16),
            acc=acc.reshape(1, 2, 2, 8, 16),
            inline=True,
        )
    )


# CHECK-LABEL: TEST: npu1
# CHECK: NotImplementedError: air.api.ops.encode_bfp16 is an npu2 (AIE2P) operation
@run
def npu1():
    build(encode_rows, target="npu1")


def three_groups(rows, xq, w, acc):
    # 4 n tiles, one K loop each over 3 m groups; every loop reads the
    # same a blocks.
    xq3 = air.alloc([32, 3], bfp16ebs8, scope=scope)
    acc3 = air.alloc([4, 1, 3, 8, 8], f32, scope=scope)
    ops.dot(
        xq3.broadcast_to(4, 32, 3),
        w.reshape(4, 1, 32, 8, 8),
        acc=acc3,
        inline=True,
    )


# CHECK-LABEL: TEST: three_groups
# CHECK: scf.for {{.*}} to %c4
# CHECK: scf.for {{.*}} to %c32{{.*}} -> (vector<8x8xf32>, vector<8x8xf32>, vector<8x8xf32>)
# CHECK-COUNT-3: aievec.load_bfp16
# CHECK-COUNT-1: aievec.to_bfp16 {{.*}} transpose
# CHECK-COUNT-3: aievec.matmul_aie2p_bfp16
# CHECK-NOT: aievec.matmul_aie2p_bfp16
# CHECK: scf.yield
@run
def three_groups_dot():
    print(build(three_groups))


# CHECK-LABEL: TEST: staging_is_src
# CHECK: ValueError: air.api.ops.encode_bfp16: staging is in src's own buffer; the gather would overwrite rows it has yet to read
@run
def staging_is_src():
    build(
        lambda rows, xq, w, acc: ops.encode_bfp16(
            rows.reshape(2, 8, 32, 8).transpose(2, 0, 1, 3),
            xq.reshape(32, 2),
            staging=rows,
        )
    )


# CHECK-LABEL: TEST: staging_l2
# CHECK: TypeError: air.api.ops.encode_bfp16: staging is a whole L1 buffer, got an L2 buffer
@run
def staging_l2():
    out = air.tensor([64], f32)
    with air.launch(name="l2staging", target="npu2") as launch:

        @launch.body
        def _():
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    l2 = air.alloc([4096], bf16, scope=seg.private())
                    with air.herd([range(1)], name="h", shape=(1,)) as h:

                        @h.body
                        def _(tx):
                            p = h.private()
                            rows = air.alloc([2, 8, 256], bf16, scope=p)
                            xq = air.alloc([32, 2], bfp16ebs8, scope=p)
                            ops.encode_bfp16(
                                rows.reshape(2, 8, 32, 8).transpose(2, 0, 1, 3),
                                xq,
                                staging=l2,
                            )

    launch.mlir(target="npu2")


# CHECK-LABEL: TEST: dot_b_type
# CHECK: TypeError: air.api.ops.dot: with a bfp16ebs8 a, b is bf16 or f32 and acc f32; got b i8, acc f32
@run
def dot_b_type():
    def body(rows, xq, w, acc):
        b = air.alloc([2 * 32 * 64], i8, scope=scope)
        ops.dot(
            xq.reshape(32, 2).broadcast_to(2, 32, 2),
            b.reshape(2, 1, 32, 8, 8),
            acc=acc[0:1, :, :, :].reshape(2, 1, 2, 8, 8),
            inline=True,
        )

    build(body)


# CHECK-LABEL: TEST: dot_acc_type
# CHECK: TypeError: air.api.ops.dot: with a bfp16ebs8 a, b is bf16 or f32 and acc f32; got b bf16, acc bf16
@run
def dot_acc_type():
    def body(rows, xq, w, acc):
        acc16 = air.alloc([2, 1, 2, 8, 8], bf16, scope=scope)
        ops.dot(
            xq.reshape(32, 2).broadcast_to(2, 32, 2),
            w[0:4096].reshape(2, 1, 32, 8, 8),
            acc=acc16,
            inline=True,
        )

    build(body)

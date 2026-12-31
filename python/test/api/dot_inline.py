# ./python/test/api/dot_inline.py -*- Python -*-

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# RUN: %PYTHON %s | FileCheck %s

"""air.api lowers ops.dot(inline=True) to vector.contract over blocked views.

Leading axes are batch axes, each an scf.for around the K loop, which carries
only that batch index's accumulator blocks. b's N/n blocks interleaved into one contiguous run are
read once and split with vector.shuffle.
"""

from air import api as air
from air.api import ops
from air.api.types import bf16, f32, i8, i32


def build(
    body, x_shape=(32, 8, 8), w_shape=(8192,), acc_shape=(4, 8, 8), acc_vector=None
):
    out = air.tensor(list(acc_shape), f32)

    with air.launch(name="dot", target="npu2") as launch:

        @launch.body
        def _():
            with air.herd([range(1)], name="h") as h:

                @h.body
                def _(tx):
                    p = h.private()
                    x = air.alloc(list(x_shape), bf16, scope=p)
                    w = air.alloc(list(w_shape), bf16, scope=p)
                    acc = air.alloc(
                        list(acc_shape),
                        f32,
                        scope=p,
                        **({"vector": acc_vector} if acc_vector else {}),
                    )
                    body(x, w, acc)
                    air.ops.store(acc, out)

    return launch.mlir(target="npu2")


def run(f):
    print("\nTEST:", f.__name__)
    try:
        f()
    except Exception as e:
        print(f"{type(e).__name__}: {e}")
    return f


def rows_by_half(x, w, acc):
    ops.dot(
        x.reshape(32, 1, 8, 8).broadcast_to(2, 32, 1, 8, 8),
        w.reshape(2, 32, 8, 2, 8).transpose(0, 3, 1, 2, 4),
        acc=acc.reshape(2, 2, 1, 8, 8),
        inline=True,
    )


# CHECK-LABEL: TEST: interleaved
# CHECK: memref.collapse_shape {{.*}} into memref<2048xbf16, 2 : i32>
# CHECK: memref.collapse_shape {{.*}} into memref<256xf32, 2 : i32>
# CHECK: scf.for %[[R:.*]] = %c0{{.*}} to %c2 step
# CHECK: vector.transfer_read {{.*}} vector<64xf32>
# CHECK: vector.transfer_read {{.*}} vector<64xf32>
# CHECK: scf.for {{.*}} = %c0{{.*}} to %c32{{.*}} step %c1{{.*}} iter_args({{.*}}) -> (vector<8x8xf32>, vector<8x8xf32>)
# CHECK: vector.transfer_read {{.*}} vector<64xbf16>
# CHECK: vector.transfer_read {{.*}} vector<128xbf16>
# CHECK: vector.shuffle {{.*}} [0, 1, 2, 3, 4, 5, 6, 7, 16, 17
# CHECK: vector.shuffle {{.*}} [8, 9, 10, 11, 12, 13, 14, 15, 24, 25
# CHECK-COUNT-2: vector.contract
# CHECK: scf.yield
# CHECK-COUNT-2: vector.transfer_write {{.*}} vector<64xf32>
# CHECK-NEXT: }
# CHECK-NOT: vector.contract
@run
def interleaved():
    print(build(rows_by_half))


# CHECK-LABEL: TEST: contiguous_blocks
# One read per block, no shuffle, and four accumulators for 2x2 blocks.
# CHECK: scf.for {{.*}} -> (vector<8x8xf32>, vector<8x8xf32>, vector<8x8xf32>, vector<8x8xf32>)
# CHECK-NOT: vector.shuffle
# CHECK-COUNT-4: vector.contract
@run
def contiguous_blocks():
    print(
        build(
            lambda x, w, acc: ops.dot(
                x.reshape(4, 2, 8, 8), w.reshape(2, 4, 8, 8), acc=acc, inline=True
            ),
            x_shape=(512,),
            w_shape=(512,),
            acc_shape=(2, 2, 8, 8),
        )
    )


# CHECK-LABEL: TEST: batch_mismatch
# CHECK: ValueError: air.api.ops.dot batch axes differ: a's are (1,), b's are (2,)
@run
def batch_mismatch():
    build(
        lambda x, w, acc: ops.dot(
            x.reshape(1, 32, 1, 8, 8),
            w.reshape(2, 32, 8, 2, 8).transpose(0, 3, 1, 2, 4),
            acc=acc.reshape(2, 2, 1, 8, 8),
            inline=True,
        )
    )


# CHECK-LABEL: TEST: broadcast_acc
# CHECK: TypeError: air.api.ops.dot: acc is a broadcast view, which is read-only
@run
def broadcast_acc():
    build(
        lambda x, w, acc: ops.dot(
            x.reshape(32, 1, 8, 8).broadcast_to(2, 32, 1, 8, 8),
            w.reshape(2, 32, 8, 2, 8).transpose(0, 3, 1, 2, 4),
            acc=acc[0:2, :, :].reshape(2, 1, 8, 8).broadcast_to(2, 2, 1, 8, 8),
            inline=True,
        )
    )


# CHECK-LABEL: TEST: scattered_b
# CHECK: NotImplementedError: air.api.ops.dot(inline=True): b's blocks are neither contiguous nor interleaved
@run
def scattered_b():
    build(
        lambda x, w, acc: ops.dot(
            x.reshape(32, 1, 8, 8).broadcast_to(2, 32, 1, 8, 8),
            w.reshape(2, 32, 8, 2, 8).transpose(3, 0, 1, 2, 4),
            acc=acc.reshape(2, 2, 1, 8, 8),
            inline=True,
        )
    )


# CHECK-LABEL: TEST: short_k_unrolled
# Two K steps are two contractions in line: no K loop.
# CHECK-NOT: scf.for
# CHECK-COUNT-2: vector.contract
# CHECK-NOT: scf.for
# CHECK-LABEL: TEST: transposed_a_block
@run
def short_k_unrolled():
    print(
        build(
            lambda x, w, acc: ops.dot(
                x.reshape(2, 1, 8, 8), w.reshape(1, 2, 8, 8), acc=acc, inline=True
            ),
            x_shape=(128,),
            w_shape=(128,),
            acc_shape=(1, 1, 8, 8),
        )
    )


# A transposed a block is one contiguous read, passed as stored: the
# contraction's lhs map reads it [k, m].
# CHECK: affine_map<(d0, d1, d2) -> (d2, d0)>
# CHECK: scf.for {{.*}} to %c4
# CHECK: vector.transfer_read {{.*}} vector<64xbf16>
# CHECK-NEXT: vector.shape_cast {{.*}} to vector<8x8xbf16>
# CHECK-NOT: vector.shuffle
# CHECK: vector.contract
@run
def transposed_a_block():
    print(
        build(
            lambda x, w, acc: ops.dot(
                x.reshape(4, 1, 8, 8).transpose(0, 1, 3, 2),
                w.reshape(1, 4, 8, 8),
                acc=acc,
                inline=True,
            ),
            x_shape=(256,),
            w_shape=(256,),
            acc_shape=(1, 1, 8, 8),
        )
    )


# CHECK-LABEL: TEST: acc_at_vector_width
# An acc buffer whose vector width fills an accumulator register, 32 f32
# lanes, moves its blocks at that width.
# CHECK-COUNT-2: vector.transfer_read {{.*}} vector<32xf32>
# CHECK: vector.contract
# CHECK-COUNT-2: vector.transfer_write {{.*}} vector<32xf32>
@run
def acc_at_vector_width():
    print(
        build(
            lambda x, w, acc: ops.dot(
                x.reshape(4, 1, 8, 8),
                w.reshape(1, 4, 8, 8),
                acc=acc.reshape(1, 1, 8, 8),
                inline=True,
            ),
            x_shape=(256,),
            w_shape=(256,),
            acc_shape=(64,),
            acc_vector=32,
        )
    )


# CHECK-LABEL: TEST: acc_not_halved
# Three accumulator registers do not halve evenly: the block moves whole.
# CHECK: vector.transfer_read {{.*}} vector<96xf32>
# CHECK: vector.contract
# CHECK: vector.transfer_write {{.*}} vector<96xf32>
@run
def acc_not_halved():
    print(
        build(
            lambda x, w, acc: ops.dot(
                x.reshape(4, 1, 8, 8),
                w.reshape(1, 4, 8, 12),
                acc=acc.reshape(1, 1, 8, 12),
                inline=True,
            ),
            x_shape=(256,),
            w_shape=(384,),
            acc_shape=(96,),
            acc_vector=32,
        )
    )


# CHECK-LABEL: TEST: transposed_b_blocks
# b blocks each stored [n, k] in a run of their own: each is one read, passed
# as stored with the rhs map reading it [n, k].
# CHECK: affine_map<(d0, d1, d2) -> (d1, d2)>
# CHECK: scf.for
# CHECK-COUNT-2: vector.transfer_read {{.*}} vector<64xbf16>
# CHECK-NOT: vector.shuffle
# CHECK: vector.contract
@run
def transposed_b_blocks():
    print(
        build(
            lambda x, w, acc: ops.dot(
                x.reshape(4, 1, 8, 8),
                w.reshape(4, 2, 8, 8).transpose(1, 0, 3, 2),
                acc=acc.reshape(2, 1, 8, 8),
                inline=True,
            ),
            x_shape=(256,),
            w_shape=(512,),
            acc_shape=(128,),
        )
    )


def build_beta(body, in_t=bf16, acc_t=f32):
    out = air.tensor([128], acc_t)

    with air.launch(name="dot", target="npu2") as launch:

        @launch.body
        def _():
            with air.herd([range(1)], name="h") as h:

                @h.body
                def _(tx):
                    p = h.private()
                    a = air.alloc([128], in_t, scope=p, vector=32)
                    b = air.alloc([256], in_t, scope=p, vector=32)
                    acc = air.alloc([128], acc_t, scope=p, vector=32)
                    beta = air.alloc([64], acc_t, scope=p, vector=32)
                    body(a, b, acc, beta)
                    air.ops.store(acc, out)

    return launch.mlir(target="npu2")


# CHECK-LABEL: TEST: acc_scaled_by_beta
# Every K step's operands are read first; each accumulator part is then read
# and scaled by beta's matching part, before the contractions.
# CHECK-COUNT-6: vector.transfer_read {{.*}} vector<64xbf16>
# CHECK: vector.transfer_read {{.*}} vector<32xf32>
# CHECK: vector.transfer_read {{.*}} vector<32xf32>
# CHECK: arith.mulf {{.*}} : vector<32xf32>
# CHECK-NOT: vector.transfer_read {{.*}}bf16
# CHECK-COUNT-4: vector.contract
@run
def acc_scaled_by_beta():
    print(
        build_beta(
            lambda a, b, acc, beta: ops.dot(
                a.reshape(2, 1, 8, 8),
                b.reshape(2, 2, 8, 8).transpose(1, 0, 2, 3),
                acc=acc.reshape(2, 1, 8, 8),
                beta=beta.reshape(1, 1, 8, 8).broadcast_to(2, 1, 8, 8),
                inline=True,
            )
        )
    )


# CHECK-LABEL: TEST: int_acc_scaled_by_beta
# An integer accumulator is scaled with arith.muli.
# CHECK: arith.muli {{.*}} : vector<32xi32>
# CHECK-NOT: arith.mulf
# CHECK-COUNT-4: vector.contract
@run
def int_acc_scaled_by_beta():
    print(
        build_beta(
            lambda a, b, acc, beta: ops.dot(
                a.reshape(2, 1, 8, 8),
                b.reshape(2, 2, 8, 8).transpose(1, 0, 2, 3),
                acc=acc.reshape(2, 1, 8, 8),
                beta=beta.reshape(1, 1, 8, 8).broadcast_to(2, 1, 8, 8),
                inline=True,
            ),
            in_t=i8,
            acc_t=i32,
        )
    )


# CHECK-LABEL: TEST: beta_wrong_shape
# CHECK: ValueError: air.api.ops.dot: beta is acc's shape and type
@run
def beta_wrong_shape():
    build_beta(
        lambda a, b, acc, beta: ops.dot(
            a.reshape(2, 1, 8, 8),
            b.reshape(2, 2, 8, 8).transpose(1, 0, 2, 3),
            acc=acc.reshape(2, 1, 8, 8),
            beta=beta.reshape(1, 1, 8, 8),
            inline=True,
        )
    )


# CHECK-LABEL: TEST: beta_not_inline
# CHECK: NotImplementedError: air.api.ops.dot: beta= needs inline=True
@run
def beta_not_inline():
    build_beta(
        lambda a, b, acc, beta: ops.dot(
            a.reshape(16, 8), b.reshape(8, 32), acc=acc.reshape(16, 8), beta=beta
        )
    )

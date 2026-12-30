# ./python/test/api/counting_token.py -*- Python -*-

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# RUN: %PYTHON %s | FileCheck %s

"""air.api allocates counting tokens (``air.token``) beside a shared L1 buffer.

Two cores that share a ``<segment>.shared()`` buffer hand it to each other with
a pair of tokens: the writer takes "empty" and gives "full", the reader takes
"full" and gives "empty". A token is allocated at segment scope like the buffer
it is bound to, and every herd in scope receives it as an operand the same way,
after the buffers; the ones a herd never uses are pruned like unused buffers.
"""

from air import api as air
from air.api.types import bf16

N = 64


def run(f):
    print("\nTEST:", f.__name__)
    f()
    return f


# CHECK-LABEL: TEST: handoff
# CHECK: %[[BUF:.*]] = memref.alloc() : memref<64xbf16, 2 : i32>
# CHECK: %[[EMPTY:.*]] = air.token.alloc %[[BUF]] init(1) : memref<64xbf16, 2 : i32>
# CHECK: %[[FULL:.*]] = air.token.alloc %[[BUF]] : memref<64xbf16, 2 : i32>
# CHECK: air.herd @h {{.*}}args({{.*}}%[[B:[a-z0-9]+]]=%[[BUF]], %[[E:[a-z0-9]+]]=%[[EMPTY]], %[[F:[a-z0-9]+]]=%[[FULL]]) : {{.*}}memref<64xbf16, 2 : i32>, !air.token, !air.token {
# CHECK: scf.if
# CHECK:   air.token.acquire %[[E]]
# CHECK:   vector.transfer_write
# CHECK:   air.token.release %[[F]]{{$}}
# CHECK: } else {
# CHECK:   air.token.acquire %[[F]]{{$}}
# CHECK:   vector.transfer_read %[[B]]
# CHECK:   air.token.release %[[E]]
@run
def handoff():
    out = air.tensor([N], bf16)

    with air.launch(name="handoff", target="npu2") as launch:

        @launch.body
        def _():
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    buf = air.alloc([N], bf16, scope=seg.shared(), vector=32)
                    empty = air.counting_token(buf, init=1)
                    full = air.counting_token(buf)
                    with air.herd([range(1), range(2)], name="h") as h:

                        @h.body
                        def _(tx, ty):
                            with air.ops.branch(ty == 0) as writer:
                                src = air.alloc([N], bf16, scope=h.private())
                                air.ops.fill(src, 1.0)
                                empty.acquire()
                                buf[0:N] = src[0:N]
                                full.release()
                            with writer.otherwise():
                                out_l1 = air.alloc([N], bf16, scope=h.private())
                                full.acquire()
                                out_l1[0:N] = buf[0:N]
                                empty.release()
                                air.ops.store(out_l1, out[0:N])

    print(launch.mlir())


# CHECK-LABEL: TEST: unused_token_is_pruned
# A herd that does not use a token does not take it.
# CHECK: air.herd @other {{.*}}args(%{{[a-z0-9]+}}=%{{[a-z0-9_]+}}) : memref<64xbf16, 2 : i32> {
@run
def unused_token_is_pruned():
    air.tensor([1], bf16)
    with air.launch(name="pruned", target="npu2") as launch:

        @launch.body
        def _():
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    buf = air.alloc([N], bf16, scope=seg.shared(), vector=32)
                    air.counting_token(buf, init=1)
                    with air.herd([range(1), range(1)], name="other") as h:

                        @h.body
                        def _(tx, ty):
                            src = air.alloc([N], bf16, scope=h.private())
                            air.ops.fill(src, 0.0)
                            buf[0:N] = src[0:N]

    print(launch.mlir())


# CHECK-LABEL: TEST: misuse
# CHECK: RuntimeError: air.counting_token is allocated at segment scope
# CHECK: TypeError: air.counting_token binds an L1 buffer allocated with <segment>.shared()
# CHECK: ValueError: a token's initial count must be >= 0, got -1
# CHECK: ValueError: a token acquire takes a positive count, got 0
# CHECK: RuntimeError: a token release belongs in a herd body
@run
def misuse():
    def attempt(body):
        air.tensor([1], bf16)
        with air.launch(name="misuse", target="npu2") as launch:

            @launch.body
            def _():
                with air.segment(name="seg") as seg:

                    @seg.body
                    def _():
                        try:
                            body(seg)
                        except (RuntimeError, TypeError, ValueError) as e:
                            print(f"{type(e).__name__}: {e}")

        # The bodies run when the module is built.
        launch.mlir()

    def in_herd(seg):
        buf = air.alloc([N], bf16, scope=seg.shared(), vector=32)
        with air.herd([range(1), range(1)], name="h") as h:

            @h.body
            def _(tx, ty):
                buf[0:N] = buf[0:N]
                try:
                    air.counting_token(buf)
                except RuntimeError as e:
                    print(f"RuntimeError: {e}")

    attempt(in_herd)
    attempt(lambda seg: air.counting_token(air.alloc([N], bf16, scope=seg.private())))
    attempt(
        lambda seg: air.counting_token(
            air.alloc([N], bf16, scope=seg.shared()), init=-1
        )
    )
    attempt(
        lambda seg: air.counting_token(
            air.alloc([N], bf16, scope=seg.shared())
        ).acquire(0)
    )
    attempt(
        lambda seg: air.counting_token(
            air.alloc([N], bf16, scope=seg.shared())
        ).release()
    )

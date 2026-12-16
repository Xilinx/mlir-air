# ./python/test/api/vector_align.py -*- Python -*-

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# RUN: %PYTHON %s | FileCheck %s

"""Alignment of elementwise vector accesses.

A vector access of n bytes has to start at a multiple of n, up to 64; a
misaligned one lands on the aligned address below without any error. An
access whose start is known to be misaligned when emitting is refused.
"""

from air import api as air
from air.api import types as T


def build(body, shape=(256,), width=32, dtype=T.bf16):
    n = 1
    for e in shape:
        n *= e
    out = air.tensor([n], dtype)

    with air.launch(name="v", target="npu2") as launch:

        @launch.body
        def _():
            with air.herd([range(2)], name="h") as h:

                @h.body
                def _(tx):
                    p = h.private()
                    dst = air.alloc(list(shape), dtype, scope=p, vector=width)
                    src = air.alloc(list(shape), dtype, scope=p, vector=width)
                    body(dst, src, tx)
                    air.ops.store(dst.reshape(n), out)

    return launch.mlir(target="npu2")


def run(f):
    print("\nTEST:", f.__name__)
    try:
        f()
    except Exception as e:
        print(f"{type(e).__name__}: {e}")
    return f


# CHECK-LABEL: TEST: aligned_regions
# CHECK-COUNT-2: vector.transfer_read {{.*}} vector<32xbf16>
# CHECK: vector.transfer_write {{.*}} vector<32xbf16>
@run
def aligned_regions():
    def body(d, s, tx):
        d[64:128] = s[32:96] + s[96:160]

    print(build(body))


# CHECK-LABEL: TEST: misaligned_read
# CHECK: NotImplementedError: a 32-lane read at element 16 is not aligned to 64 bytes
@run
def misaligned_read():
    def body(d, s, tx):
        d[0:64] = s[16:80]

    build(body)


# CHECK-LABEL: TEST: misaligned_store
# CHECK: NotImplementedError: a 32-lane store at element 8 is not aligned to 64 bytes
@run
def misaligned_store():
    def body(d, s, tx):
        d[8:72] = s[0:64]

    build(body)


# CHECK-LABEL: TEST: misaligned_rows
# Each row starts 48 elements after the last, so every other row is misaligned.
# CHECK: NotImplementedError: a 32-lane store steps 48 elements from one row to the next
@run
def misaligned_rows():
    def body(d, s, tx):
        d[0:4, 0:32] = s[0:4, 0:32]

    build(body, shape=(4, 48), width=32)


# CHECK-LABEL: TEST: offset_known_at_run_time
# A herd coordinate times 8 may or may not be a multiple of 32: not refused.
# CHECK: vector.transfer_read {{.*}} vector<32xbf16>
@run
def offset_known_at_run_time():
    def body(d, s, tx):
        d[0:64] = s[tx * 8 : tx * 8 + 64]

    print(build(body))


# CHECK-LABEL: TEST: wide_f32_at_64_bytes
# 32 f32 lanes are two 64-byte accesses, so 64-byte alignment is enough.
# CHECK: vector.transfer_read {{.*}} vector<32xf32>
@run
def wide_f32_at_64_bytes():
    def body(d, s, tx):
        d[0:64] = s[16:80]

    print(build(body, dtype=T.f32))


# CHECK-LABEL: TEST: view_store_at_core_offset
# Every core's start is 32 elements apart plus 16: never 64-byte aligned.
# CHECK: NotImplementedError: a 32-lane store into a view at element 16 is not aligned to 64 bytes
@run
def view_store_at_core_offset():
    def body(d, s, tx):
        d[tx * 32 + 16 : tx * 32 + 48] = s.reshape(4, 8, 8)[:, 3:4, :]

    build(body)


# CHECK-LABEL: TEST: view_assign_misaligned_read
# CHECK: NotImplementedError: a 32-lane read at element 16 is not aligned to 64 bytes
@run
def view_assign_misaligned_read():
    def body(d, s, tx):
        d.reshape(2, 8, 2, 8)[0:2, 0:1, 0:2, :].transpose(1, 2, 0, 3)[...] = s[16:48]

    build(body, shape=(256,), width=32)


# CHECK-LABEL: TEST: refused_before_the_nest
# The read is refused before any loop is opened, so the body can go on.
# CHECK: func.func
# CHECK: vector.transfer_read {{.*}} vector<32xbf16>
@run
def refused_before_the_nest():
    def body(d, s, tx):
        try:
            d[0:64] = s[16:80]
        except NotImplementedError:
            d[0:64] = s[0:64]

    print(build(body))

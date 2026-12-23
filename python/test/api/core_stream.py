# ./python/test/api/core_stream.py -*- Python -*-

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# RUN: %PYTHON %s | FileCheck %s

"""Core stream ends: ``channel_type="npu_core_stream"``.

``chan.stream([tx, ty])`` in a herd names the core's input stream port as the
channel's receiving end, ``stream_out`` its output port as a sending end; the
handle goes to an ``air.extern`` kernel, which is declared with an
``!air.stream`` parameter there. The other end is an ordinary put or get.
"""

from air import api as air
from air.api import i32


def build():
    A = air.tensor([256], i32)
    C = air.tensor([256], i32)
    a = air.channel("A", size=[1, 1], channel_type="npu_core_stream", core_port=1)
    c = air.channel("C", size=[1, 1], channel_type="npu_core_stream")
    k = air.extern("k", link_with="k.o", scalars=[i32])
    with air.launch(name="cs") as launch:

        @launch.body
        def _():
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    a.put(A, indices=[0, 0])
                    with air.herd([range(1), range(1)], name="h", shape=(1, 1)) as h:

                        @h.body
                        def _(tx, ty):
                            k(a.stream([tx, ty]), c.stream_out([tx, ty]), 64)

                    c.get(C, indices=[0, 0])

    return launch


# CHECK: func.func private @k(!air.stream, !air.stream, i32)
# CHECK: air.channel @A [1, 1] {channel_type = "npu_core_stream", core_port = 1 : i32}
# CHECK: air.channel @C [1, 1] {channel_type = "npu_core_stream"}
# CHECK: air.channel.put {{.*}}@A[
# CHECK: %[[I:.*]] = air.channel.stream_get @A[%{{.*}}, %{{.*}}] : !air.stream
# CHECK: %[[O:.*]] = air.channel.stream_put @C[%{{.*}}, %{{.*}}] : !air.stream
# CHECK: func.call @k(%[[I]], %[[O]], %{{.*}})
# CHECK: air.channel.get {{.*}}@C[
print(build().build(target="npu3"))


# CHECK: ValueError: air.channel(core_port=...) names a core stream port
try:
    air.channel("X", core_port=0)
except ValueError as e:
    print(f"ValueError: {e}")


# CHECK: ValueError: air.channel 'Y' is not a core stream channel
def wrong_type():
    air.tensor([64], i32)
    y = air.channel("Y", size=[1, 1])
    with air.launch(name="w") as launch:

        @launch.body
        def _():
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    with air.herd([range(1), range(1)], name="h", shape=(1, 1)) as h:

                        @h.body
                        def _(tx, ty):
                            y.stream([tx, ty])

    return launch


try:
    wrong_type().build(target="npu3")
except ValueError as e:
    print(f"ValueError: {e}")


# A kernel declared with signature=: a stream parameter is given as air.Stream
# or as the MLIR type !air.stream, and is no scalar.
def with_signature(stream_type):
    A = air.tensor([256], i32)
    a = air.channel("S", size=[1, 1], channel_type="npu_core_stream")
    with air.launch(name="sig") as launch:

        @launch.body
        def _():
            k = air.extern("ks", link_with="k.o", signature=[stream_type(), i32])
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    a.put(A, indices=[0, 0])
                    with air.herd([range(1), range(1)], name="h", shape=(1, 1)) as h:

                        @h.body
                        def _(tx, ty):
                            k(a.stream([tx, ty]), 64)

    return launch


# CHECK: func.func private @ks(!air.stream, i32)
print(with_signature(lambda: air.Stream).build(target="npu3"))


def mlir_stream_type():
    from air.ir import Type

    return Type.parse("!air.stream")


# CHECK: func.func private @ks(!air.stream, i32)
print(with_signature(mlir_stream_type).build(target="npu3"))

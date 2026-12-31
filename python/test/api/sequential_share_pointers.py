# ./python/test/api/sequential_share_pointers.py -*- Python -*-

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# RUN: %PYTHON %s | FileCheck %s

"""air.sequential(share_pointers=True) marks its scf.for aie.share_pointers:
aiecc then addresses the loop's transfers on one buffer from one pointer, as a
hand-written kernel does. Unmarked loops keep a pointer per transfer.
"""

from air import api as air
from air.api import ops
from air.api.types import f32


def build(**loop_kwargs):
    x = air.tensor([64], f32)
    y = air.tensor([64], f32)
    with air.launch(name="sp", target="npu2") as launch:

        @launch.body
        def _():
            with air.herd([range(1), range(1)], name="h") as h:

                @h.body
                def _(tx, ty):
                    a = air.alloc([64], f32, scope=h.private(), vector=16)
                    ops.load(a, x[:])
                    for i in air.sequential(0, 64, 32, **loop_kwargs):
                        a[i : i + 16] = a[i : i + 16] + a[i + 16 : i + 32]
                    ops.store(a, y[:])

    return str(launch.build())


print("marked:", build(share_pointers=True).count("aie.share_pointers"))
# CHECK: marked: 1

print("default:", build().count("aie.share_pointers"))
# CHECK: default: 0

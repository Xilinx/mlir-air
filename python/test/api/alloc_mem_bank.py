# ./python/test/api/alloc_mem_bank.py -*- Python -*-

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# RUN: %PYTHON %s | FileCheck %s

"""air.alloc(mem_bank=...) stamps aie.mem_bank on a core's L1 alloc, which
air-to-aie copies to the aie.buffer
(test/Conversion/AIRToAIE/air_herd_to_aie_mem_bank.mlir). Other allocations
and other values are refused.
"""

from air import api as air
from air.api import ops
from air.api.types import f32


def build(l1_bank=None, l2_bank=None):
    x = air.tensor([16], f32)
    y = air.tensor([16], f32)
    with air.launch(name="mb", target="npu2") as launch:

        @launch.body
        def _():
            with air.segment(name="s") as seg:

                @seg.body
                def _():
                    kw = {} if l2_bank is None else {"mem_bank": l2_bank}
                    air.alloc([16], f32, scope=seg.private(), **kw)
                    with air.herd([range(1), range(1)], name="h") as h:

                        @h.body
                        def _(tx, ty):
                            kw = {} if l1_bank is None else {"mem_bank": l1_bank}
                            a = air.alloc([16], f32, scope=h.private(), vector=16, **kw)
                            ops.load(a, x[:])
                            a[:] = a[:] * 2.0
                            ops.store(a, y[:])

    return str(launch.build())


def l1_allocs(text):
    return [
        l.strip() for l in text.splitlines() if "memref.alloc()" in l and ", 2" in l
    ]


print("set:", any("aie.mem_bank = 3 : i32" in l for l in l1_allocs(build(l1_bank=3))))
# CHECK: set: True

print(
    "bank 0:", any("aie.mem_bank = 0 : i32" in l for l in l1_allocs(build(l1_bank=0)))
)
# CHECK: bank 0: True

print("default:", "aie.mem_bank" in build())
# CHECK: default: False

try:
    build(l2_bank=1)
except ValueError as e:
    print("L2:", "only to L1 buffers" in str(e))
# CHECK: L2: True

for bad in (-1, 2**31, 1.5, True, "2"):
    try:
        build(l1_bank=bad)
        print("accepted", repr(bad))
    except TypeError:
        print("refused", repr(bad))
# CHECK: refused -1
# CHECK: refused 2147483648
# CHECK: refused 1.5
# CHECK: refused True
# CHECK: refused '2'

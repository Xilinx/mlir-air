# ./python/test/api/llms_inline_kernels.py -*- Python -*-

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# RUN: %PYTHON %s %air_src_root | FileCheck %s

"""The llms/ activation, RoPE and depthwise-conv builders emit inline vector ops.

Each builder must build without an external kernel: no func.call, no private
func declaration, no link_with. The arithmetic inside the herd is printed in
order so the checks pin the numerics that matter -- RoPE and the convolution
accumulate in f32 and round once, the tail of a partial rotary is a 16-lane
copy, and the conv taps after the first are fmas.
"""

import re
import sys
import types

sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    sys.argv[1] + "/programming_examples"
]

from ml_dtypes import bfloat16

from air_examples.conv1d_depthwise.conv1d_depthwise import (
    build_module as build_conv1d,
)
from air_examples.gelu_and_mul.gelu_and_mul import build_module as build_gelu
from air_examples.llms.shared.builders.rms_gemms_rope_multi import _build_rope_2d
from air_examples.llms.shared.builders.rms_gemv_rope_multi import _build_rope_1d
from air_examples.rope_halfsplit.rope_halfsplit import build_module as build_rope
from air_examples.silu_and_mul.silu_and_mul import build_module as build_silu

OPS = re.compile(
    r"\b(arith\.(?:extf|truncf|mulf|addf|subf|negf)|vector\.fma|math\.tanh"
    r"|vector\.transfer_read|vector\.transfer_write|memref\.copy)\b"
)
SHORT = {"vector.transfer_read": "read", "vector.transfer_write": "write"}


def report(name, module):
    text = str(module)
    externs = len(re.findall(r"func\.call|func\.func private|link_with", text))
    print(f"{name}: externs={externs}")
    for line in text[text.index("air.herd") :].splitlines():
        m = OPS.search(line)
        if not m:
            continue
        op = SHORT.get(m.group(1), m.group(1))
        # The result type is the last vector<...> on the line; writes have none.
        ty = re.findall(r"vector<[^>]*>", line)
        print(f"  {op} {ty[-1] if op != 'write' and ty else ''}".rstrip())


report("silu", build_silu(4096, 512, bfloat16, herd_x=8))
# CHECK-LABEL: silu: externs=0
# CHECK: math.tanh
# CHECK: write

report("gelu", build_gelu(4096, 512, bfloat16, herd_x=8))
# CHECK-LABEL: gelu: externs=0
# CHECK: math.tanh
# CHECK: write

report("rope", build_rope(16, 64, herd_x=8).build(target="npu2"))
# CHECK-LABEL: rope: externs=0
# CHECK:      arith.extf vector<16xf32>
# CHECK:      arith.negf vector<16xf32>
# CHECK:      arith.mulf vector<16xf32>
# CHECK-NEXT: vector.fma vector<16xf32>
# CHECK-NEXT: arith.truncf vector<16xbf16>
# CHECK-NEXT: write
# CHECK:      arith.mulf vector<16xf32>
# CHECK-NEXT: vector.fma vector<16xf32>
# CHECK-NEXT: arith.truncf vector<16xbf16>
# CHECK-NEXT: write
# CHECK-NOT:  arith.subf
# CHECK-NOT:  memref.copy

# Halves of 24 do not fill a 16-lane vector: scalar loops, no fma.
report("rope_scalar_halves", build_rope(16, 48, herd_x=8).build(target="npu2"))
# CHECK-LABEL: rope_scalar_halves: externs=0
# CHECK-NOT:  vector.fma
# CHECK:      arith.subf

report("rope_2d_partial", _build_rope_2d(16, 128, 128, bfloat16, 8, rope_dim=96))
# CHECK-LABEL: rope_2d_partial: externs=0
# CHECK:      arith.negf vector<16xf32>
# CHECK:      vector.fma vector<16xf32>
# CHECK:      vector.fma vector<16xf32>
# CHECK-NEXT: arith.truncf vector<16xbf16>
# CHECK-NEXT: write
# CHECK-NEXT: read vector<16xbf16>
# CHECK-NEXT: write
# CHECK-NOT:  memref.copy

report("rope_1d", _build_rope_1d(8, 64, bfloat16))
# CHECK-LABEL: rope_1d: externs=0
# CHECK: arith.negf vector<16xf32>
# CHECK: vector.fma vector<16xf32>
# CHECK: vector.fma vector<16xf32>

report("conv1d", build_conv1d(64, 128, 8, bfloat16, herd_x=8))
# CHECK-LABEL: conv1d: externs=0
# CHECK:      arith.mulf vector<16xf32>
# CHECK:      vector.fma vector<16xf32>
# CHECK:      vector.fma vector<16xf32>
# CHECK-NEXT: arith.truncf vector<16xbf16>

# ./python/test/api/llms_fused_prefill_rs_a_locks.py -*- Python -*-

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# RUN: %PYTHON %s %air_src_root | FileCheck %s

"""The fused prefill's row-split GEMM (llms/shared/fused_prefill/device.py
_gemm_rs) gets its A tiles into two L1 buffers that rotate, which air-to-aie
gives one lock pair only while every loop getting into one of them gets into
both. A loop getting into one alone (as an odd mg's tail did when it was a
0/1-trip loop) splits them into a lock pair each, and the GEMM's cores then
need more locks than their tiles have. Checked on Qwen4-35B-A3B's gate | up
and down ops: every scf.for in a GEMM herd gets into both A buffers or
neither, and each herd has a get into one A buffer alone (the tails, under
scf.if).
"""

import sys
import types
from pathlib import Path

SRC = Path(sys.argv[1])
sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(SRC / "programming_examples")
]
from air_examples.llms.shared.fused_prefill import device as D  # noqa: E402
from air_examples.llms.qwen4_35b_a3b_q4nx import fused_spec as S  # noqa: E402

A_CHANNEL = "rA2L1"


def walk(op, fn):
    fn(op)
    for region in op.regions:
        for block in region.blocks:
            for o in block.operations:
                walk(o.operation, fn)


def a_buffers(op):
    """The L1 buffers op's region (op included) gets A tiles into."""
    out = set()

    def visit(o):
        if o.name == "air.channel.get" and A_CHANNEL in str(o.attributes["chan_name"]):
            dst = [v for v in o.operands if str(v.type).startswith("memref")]
            out.add(dst[0].get_name())

    walk(op, visit)
    return out


for name, form in (("gu", D.RS_GLU), ("down", D.RS_PLAIN)):
    k, n = S.SHAPES[name]
    module = D.build(S.CFG, "r", k, n, D.FMT_Q4K, 1, form, name=name, own=True)
    module = module.build(target="npu2")
    herds, loops, alone = [], [], 0
    walk(
        module.operation,
        lambda o: (
            herds.append(o)
            if o.name == "air.herd"
            and str(o.attributes["sym_name"]).startswith('"gemm')
            else None
        ),
    )
    for herd in herds:
        bufs = a_buffers(herd)
        assert len(bufs) == 2, bufs

        def visit(o):
            global alone
            if o.name == "scf.for":
                loops.append(len(a_buffers(o)))
            if o.name == "scf.if" and len(a_buffers(o)) == 1:
                alone += 1

        walk(herd, visit)
    print(f"{name}: loops with one A buffer alone:", loops.count(1))
    print(f"{name}: tails present:", alone > 0)
# CHECK: gu: loops with one A buffer alone: 0
# CHECK: gu: tails present: True
# CHECK: down: loops with one A buffer alone: 0
# CHECK: down: tails present: True

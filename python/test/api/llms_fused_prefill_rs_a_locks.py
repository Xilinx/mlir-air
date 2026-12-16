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


def a_gets(op, scope=(), out=None):
    """{n: (name, the L1 buffers its region gets A tiles into)} for the n-th
    scf.for / scf.if under op, and op's whole region's buffers under key
    None, in one walk."""
    if out is None:
        out = {None: (None, set())}
    if op.name in ("scf.for", "scf.if"):
        key = len(out)
        out[key] = (op.name, set())
        scope = scope + (key,)
    if op.name == "air.channel.get" and A_CHANNEL in str(op.attributes["chan_name"]):
        dst = [v for v in op.operands if str(v.type).startswith("memref")]
        for key in (None,) + scope:
            out[key][1].add(dst[0])
    for region in op.regions:
        for block in region.blocks:
            for o in block.operations:
                a_gets(o.operation, scope, out)
    return out


def herds(op, out):
    if op.name == "air.herd":
        if str(op.attributes["sym_name"]).startswith('"gemm'):
            out.append(op)
        return out
    for region in op.regions:
        for block in region.blocks:
            for o in block.operations:
                herds(o.operation, out)
    return out


for name, form in (("gu", D.RS_GLU), ("down", D.RS_PLAIN)):
    k, n = S.SHAPES[name]
    module = D.build(S.CFG, "r", k, n, D.FMT_Q4K, 1, form, name=name, own=True)
    module = module.build(target="npu2")
    one_in_loop, tails = 0, 0
    for herd in herds(module.operation, []):
        gets = a_gets(herd)
        assert len(gets[None][1]) == 2, gets[None]
        for kind, bufs in gets.values():
            one_in_loop += kind == "scf.for" and len(bufs) == 1
            tails += kind == "scf.if" and len(bufs) == 1
    print(f"{name}: loops with one A buffer alone:", one_in_loop)
    print(f"{name}: tails present:", tails > 0)
# CHECK: gu: loops with one A buffer alone: 0
# CHECK: gu: tails present: True
# CHECK: down: loops with one A buffer alone: 0
# CHECK: down: tails present: True

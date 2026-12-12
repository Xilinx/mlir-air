# ./python/test/api/llms_fused_prefill_gemm_l2_balance.py -*- Python -*-

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# RUN: %PYTHON %s %air_src_root | FileCheck %s

"""The fused prefill GEMM's memtiles (llms/shared/fused_prefill/device.py)
move as many elements as the shim does on each of gAIn, gBIn and gCOut: a
segment's body runs once, so its transfers loop over the wave's rounds rather
than leaving the repeats to the memtile's circular BD chain. Checked per
channel index, for each kind of weights, single chunks and pairs.
"""

import re
import sys
import types
from math import prod
from pathlib import Path

SRC = Path(sys.argv[1])
sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(SRC / "programming_examples")
]
from air_examples.llms.shared.fused_prefill import device as D  # noqa: E402
from air_examples.llms.shared.fused_prefill.models import MODELS, spec  # noqa: E402

XFER = re.compile(
    r"air\.channel\.(put|get)\s+@(gAIn|gBIn|gCOut)\[%c(\d+)\w*\]\s*"
    r"\(%[\w]+\[[^\]]*\]\s*\[([^\]]*)\]\s*\[[^\]]*\]\)\s*:\s*\(memref<([\dx]+)x"
)


def elems(sizes, shape):
    if sizes.strip():
        return prod(int(v) for v in sizes.split(","))
    return prod(int(v) for v in shape.split("x"))


def balance(ir):
    """Per (channel, index): elements the shim moves, and the segment."""
    lines = ir.splitlines()
    seg = next(i for i, l in enumerate(lines) if "air.segment @seg" in l)
    consts = dict(re.findall(r"(%c\w+) = arith.constant (\d+) : i32", ir))
    args = dict(re.findall(r"(%arg\d+)=(%c\w+)", lines[seg]))
    casts = dict(re.findall(r"(%\d+) = arith.index_cast (%arg\d+) : i32", ir))
    applies = dict(re.findall(r"(%\d+) = affine.apply #map\d*\(\)\[(%\d+)\]", ir))
    shim, mem = {}, {}
    seg_ind = len(lines[seg]) - len(lines[seg].lstrip())
    end = next(
        i
        for i in range(seg + 1, len(lines))
        if lines[i].strip() == "}" and len(lines[i]) - len(lines[i].lstrip()) == seg_ind
    )
    # the launch's transfers: puts before the segment, gets after it
    for l in lines[:seg] + lines[end + 1 :]:
        for _, ch, idx, sizes, shape in XFER.findall(l):
            key = (ch, int(idx))
            shim[key] = shim.get(key, 0) + elems(sizes, shape)
    trips = []  # (indent, trip count) of the enclosing segment loops
    herd = None  # the indent of the herd being skipped: its cores' side
    for l in lines[seg + 1 : end]:
        ind = len(l) - len(l.lstrip())
        if herd is not None:
            if ind > herd or not l.strip().startswith("}"):
                continue
            herd = None
            continue
        if "air.herd" in l:
            herd = ind
            continue
        while trips and ind <= trips[-1][0]:
            trips.pop()
        m = re.search(r"scf\.for %\w+ = %\w+ to (%\w+) step", l)
        if m:
            v = m.group(1)
            v = casts.get(applies.get(v, v), v)
            trips.append((ind, int(consts[args[v]])))
            continue
        for _, ch, idx, sizes, shape in XFER.findall(l):
            key = (ch, int(idx))
            n = prod(t for _, t in trips) * elems(sizes, shape)
            mem[key] = mem.get(key, 0) + n
    return shim, mem


cfg = spec(MODELS["llama31_8b_q4nx"]).CFG
attn = {"a0": D.Attn(col=0, dh=128, lkp=32, kv_heads=2, max_blocks=4)}
cases = [
    ("int4", cfg, 1),
    ("bf16", cfg, 0),
    ("mxfp4", D.Config(attn=attn, act="silu", mxfp4=True), 2),
    ("q4k", D.Config(attn=attn, act="silu", q4k=True), 3),
]
for name, c, wq in cases:
    k, n = (D.Q4K_COLS, D.NR) if wq == 3 else (2048, 1536)
    for pair in (0, 1):
        ir = str(
            D.build(c, "g", k, n, 0, wq, pair, name="g", own=True).build(target="npu2")
        )
        shim, mem = balance(ir)
        print(
            f"{name} pair={pair}:",
            sorted({ch for ch, _ in shim}),
            "balanced" if shim == mem else f"UNBALANCED {shim} {mem}",
        )
# CHECK: int4 pair=0: ['gAIn', 'gBIn', 'gCOut'] balanced
# CHECK: int4 pair=1: ['gAIn', 'gBIn', 'gCOut'] balanced
# CHECK: bf16 pair=0: ['gAIn', 'gBIn', 'gCOut'] balanced
# CHECK: bf16 pair=1: ['gAIn', 'gBIn', 'gCOut'] balanced
# CHECK: mxfp4 pair=0: ['gAIn', 'gBIn', 'gCOut'] balanced
# CHECK: mxfp4 pair=1: ['gAIn', 'gBIn', 'gCOut'] balanced
# CHECK: q4k pair=0: ['gAIn', 'gBIn', 'gCOut'] balanced
# CHECK: q4k pair=1: ['gAIn', 'gBIn', 'gCOut'] balanced

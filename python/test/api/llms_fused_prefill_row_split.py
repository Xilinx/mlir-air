# ./python/test/api/llms_fused_prefill_row_split.py -*- Python -*-

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# RUN: %PYTHON %s %air_src_root | FileCheck %s

"""The fused prefill's row-split GEMM (llms/shared/fused_prefill/device.py
_gemm_rs) on Qwen4-35B-A3B's device: every column, 32 single-core herds whose
core pairs share their dequantized halves through segment-shared L1 buffers
(each herd is charged only for the four it uses). The gate | up op's GLU drain
writes the down GEMM's A: each column's 16 x 32 pieces land in the slots of
the down's A tiles, K step r GNC / 4 + tx // 4, piece tx % 4. The down op
reads only the pieces of each slot.
"""

import itertools
import re
import sys
import types
from pathlib import Path

SRC = Path(sys.argv[1])
sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(SRC / "programming_examples")
]
from air_examples.llms.shared.fused_prefill import device as D  # noqa: E402
from air_examples.llms.qwen4_35b_a3b_q4nx import fused_spec as S  # noqa: E402

cfg = S.CFG
GNC, HR, MG = cfg.gnc, D.HR, 2
SLOT = D.RS_SLOT // 2  # bf16 elements
PAT = r"\((%\w+)\[([^\]]*)\]\s*\[([^\]]*)\]\s*\[([^\]]*)\]\)"


def transfers(ir, chan, verb):
    out = {}
    rx = re.compile(rf"air\.channel\.{verb}\s+@{chan}\[%c(\d+)\w*\]\s*" + PAT)
    for col, _, offs, sizes, strides in rx.findall(ir):
        out[int(col)] = [[int(v) for v in t.split(",")] for t in (offs, sizes, strides)]
    return out


def starts(offs, sizes, strides, inner):
    """The element offsets of each contiguous run of `inner` elements."""
    base = sum(o * s for o, s in zip(offs, strides))
    outer = [range(n) for n in sizes[:-1]]
    return [
        base + sum(i * s for i, s in zip(idx, strides[:-1]))
        for idx in itertools.product(*outer)
    ]


k, n = S.SHAPES["gu"]
ir = str(
    D.build(cfg, "r", k, n, D.FMT_Q4K, MG, D.RS_GLU, name="gu", own=True).build(
        target="npu2"
    )
)
herds = sorted(set(re.findall(r"air\.herd @gemm(\d)_(\d)", ir)))
print("herds:", len(herds), "columns:", sorted({int(x) for x, _ in herds}))
rounds = D.rs_npad(n, cfg) // D.rs_nr(cfg)
ksd = rounds * GNC // 4
ok = True
for tx, (offs, sizes, strides) in sorted(transfers(ir, "rCOut", "get").items()):
    assert sizes[-1] == SLOT and strides[-1] == 1, (sizes, strides)
    got = starts(offs, sizes, strides, SLOT)
    # the memtile sends a column's slots per round, row group, core row
    want = [
        (((ty * ksd + r * GNC // 4 + tx // 4) * MG + g) * 4 + tx % 4) * SLOT
        for r in range(rounds)
        for g in range(MG)
        for ty in range(HR)
    ]
    ok &= got == want
print("gate|up C into the down's A slots:", ok)
# CHECK: herds: 32 columns: [0, 1, 2, 3, 4, 5, 6, 7]
# CHECK: gate|up C into the down's A slots: True

k, n = S.SHAPES["down"]
ir = str(
    D.build(cfg, "r", k, n, D.FMT_Q4K, MG, D.RS_GLU_A, name="dn", own=True).build(
        target="npu2"
    )
)
puts = transfers(ir, "rAIn", "put")
q = k // D.TK * MG * 4
print(
    "down A reads the pieces:",
    sorted(puts) == list(range(HR))
    and all(
        sizes[1:] == [q, D.RS_PIECE] and strides[1:] == [D.RS_SLOT, 1]
        for _, sizes, strides in puts.values()
    ),
)
# CHECK: down A reads the pieces: True

# Each core holds its own buffer of a step slot between "empty" and "full"
# around rs_dq, and its partner's between "full" and "empty" around rs_take:
# the tokens bound to the buffer each call names, in that order.
tokens = {
    t: (buf, int(init or 0))
    for t, buf, init in re.findall(
        r"(%\w+) = air\.token\.alloc (%\w+)(?: init\((\d+)\))?", ir
    )
}
handoffs = ok = 0
for body in re.split(r"(?=air\.herd @gemm)", ir)[1:]:
    args = dict(re.findall(r"(%arg\d+)=(%\w+)", body.split("{", 1)[0]))
    ops = re.findall(
        r"air\.token\.(acquire|release)\s+(%\w+)|func\.call @(rs_dq|rs_take)\(([^)]*)\)",
        body,
    )
    for i, (_, _, fn, call_args) in enumerate(ops):
        if not fn:
            continue
        handoffs += 1
        buf = args.get(call_args.split(", ")[2 if fn == "rs_dq" else 0].strip())
        take, give = ops[i - 1], ops[i + 1]
        want = (1, 0) if fn == "rs_dq" else (0, 1)
        ok += (
            take[0] == "acquire"
            and give[0] == "release"
            and tokens.get(args.get(take[1])) == (buf, want[0])
            and tokens.get(args.get(give[1])) == (buf, want[1])
        )
print("handoffs held by their buffer's tokens:", handoffs > 0 and ok == handoffs)
# CHECK: handoffs held by their buffer's tokens: True

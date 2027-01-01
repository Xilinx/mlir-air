# Copyright (C) 2027, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The order a MoE prefill runs and adds its routed experts in (RSEngine.experts, rs_slots.SlotExperts): host only,
so the per-PR host suite checks it (test_expert_blocks.py)."""

import numpy as np


def expert_blocks(top_i, top_v, cap, parts, group):
    """The routed experts' blocks, (mg, expert, rows, weights), in `parts`
    parts: per expert from the highest id down (a shared expert, holding the
    last slot and every row, goes first), its rows in order in blocks of up
    to cap rows, mg the block's groups of `group` rows (a core row's share);
    a part is a run of consecutive blocks, the parts near equal in blocks.
    Adding a row's experts in block order then adds them in descending id
    order, whatever the other rows of the batch."""
    blocks = []
    flat = top_i.ravel()
    counts = np.bincount(flat, minlength=int(flat.max()) + 1)
    order = np.argsort(flat, kind="stable")
    start = np.concatenate([[0], np.cumsum(counts)])
    rows_all, wt_all = order // top_i.shape[1], top_v.ravel()[order]
    for e in np.nonzero(counts)[0][::-1]:
        rows = rows_all[start[e] : start[e + 1]]
        wt = wt_all[start[e] : start[e + 1]]
        for r0 in range(0, len(rows), cap):
            t = len(rows[r0 : r0 + cap])
            mg = -(-t // group)
            blocks.append((mg, int(e), rows[r0 : r0 + cap], wt[r0 : r0 + cap]))
    cut = [len(blocks) * k // parts for k in range(parts + 1)]
    return [blocks[a:b] for a, b in zip(cut, cut[1:])]

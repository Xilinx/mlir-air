# Copyright (C) 2027, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""fused_prefill.expert_blocks, the order RSEngine.experts and rs_slots.SlotExperts add a row's routed experts in: a
row's sum, added in block order in f32 as rs_scatter_n does, is the same bit for bit whether the row runs in the whole
batch or in a tail or a 128-row chunk of it. Routings with uneven expert counts, experts of several blocks (mixed
mg) and several parts. Host only."""

import unittest

import numpy as np

from shared.fused_prefill.expert_blocks import expert_blocks

CAP, GROUP = 4 * 16 * 4, 4 * 16  # HR x RS_TG x RS_MG rows a block, HR x RS_TG an mg


def routing(rng, n, n_experts, k, skew):
    """Top-k expert ids [n, k] (distinct per row) drawn with weights ~ rank^-skew, and their weights."""
    p = 1.0 / np.arange(1, n_experts + 1) ** skew
    p /= p.sum()
    ti = np.stack(
        [rng.choice(n_experts, k, replace=False, p=p) for _ in range(n)]
    ).astype(np.int64)
    tv = rng.uniform(0.02, 0.4, ti.shape).astype(np.float32)
    return ti, tv


def summed(top_i, top_v, contrib, parts):
    """Each row's weighted sum of its experts' contributions [n, k] (a stand-in for the down's rows), added in f32 in
    the order the blocks give, part by part."""
    out = np.zeros(top_i.shape[0], np.float32)
    for part in expert_blocks(top_i, top_v, CAP, parts, GROUP):
        for mg, e, rows, wt in part:
            assert mg == -(-len(rows) // GROUP)
            slot = np.nonzero(top_i[rows] == e)[1]
            out[rows] = out[rows] + wt * contrib[rows, slot]
    return out


class ExpertBlocks(unittest.TestCase):
    def test_rows_add_experts_in_descending_id_order(self):
        rng = np.random.default_rng(0)
        ti, tv = routing(rng, 700, 16, 8, 1.2)
        seen = [[] for _ in range(ti.shape[0])]
        for part in expert_blocks(ti, tv, CAP, 4, GROUP):
            for _, e, rows, _ in part:
                for r in rows:
                    seen[r].append(e)
        for r, es in enumerate(seen):
            self.assertEqual(es, sorted(ti[r], reverse=True))

    def test_parts_are_consecutive_and_cover_every_block(self):
        rng = np.random.default_rng(1)
        ti, tv = routing(rng, 1000, 16, 8, 1.5)
        parts = expert_blocks(ti, tv, CAP, 4, GROUP)
        self.assertEqual(len(parts), 4)
        flat = [(e, int(rows[0])) for part in parts for _, e, rows, _ in part]
        self.assertEqual(flat, sorted(flat, key=lambda b: (-b[0], b[1])))
        self.assertLessEqual(max(map(len, parts)) - min(map(len, parts)), 1)
        self.assertGreater(len({mg for part in parts for mg, _, _, _ in part}), 1)

    def test_a_tail_or_chunk_sums_as_in_the_whole_batch(self):
        rng = np.random.default_rng(2)
        for n, n_experts, k, skew in (
            (700, 16, 8, 1.2),
            (1300, 128, 8, 0.8),
            (300, 9, 9, 0.0),
        ):
            ti, tv = routing(rng, n, n_experts, k, skew)
            contrib = rng.standard_normal(ti.shape).astype(np.float32)
            whole = summed(ti, tv, contrib, 4)
            subsets = [slice(s, n) for s in (1, 5, 128, 129, n - 1)]
            subsets += [slice(c, min(c + 128, n)) for c in range(0, n, 128)]
            for sl in subsets:
                for parts in (1, 4):
                    got = summed(ti[sl], tv[sl], contrib[sl], parts)
                    self.assertTrue(
                        np.array_equal(got, whole[sl]),
                        f"n {n} rows {sl.start}:{sl.stop} parts {parts}",
                    )


if __name__ == "__main__":
    unittest.main()

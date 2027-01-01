# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The generated planner, controller and residual cores of the one-dispatch program (layers24_gen): their
schedules against the numpy models in the cycle simulator. No Peano or NPU needed."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

import layers24_gen as L  # noqa: E402


class Planner(unittest.TestCase):
    def test_tiles(self):
        for seed in (0, 1):
            with self.subTest(seed=seed):
                self.assertEqual(list(L.sim_tiles(seed)), [])

    def test_plan(self):
        # a sliding and a full layer
        for seed, lay in ((0, 3), (1, 0)):
            with self.subTest(seed=seed, lay=lay):
                self.assertEqual(L.sim_plan24(seed, lay), [])

    def test_headers_and_copies(self):
        self.assertEqual(L.sim_small(), [])


class Controller(unittest.TestCase):
    def test_a_wave_of_messages(self):
        # the QKV head, the plan head, a later head, every column's tokens, and a stray message
        for seed in (0, 1):
            with self.subTest(seed=seed):
                self.assertEqual(L.sim_ct_msg(seed), [])


class Residual(unittest.TestCase):
    def test_glue(self):
        # the copies, the wave's first stage, the logits' start and end, + bo on full, short and past stages
        self.assertEqual(L.sim_res_glue(), [])

    def test_rstd(self):
        for seed in (0, 1):
            with self.subTest(seed=seed):
                self.assertEqual(L.sim_rstd(seed), [])

    def test_division(self):
        # m / 2880 rounded once: around the quotient's binade change, the largest and smallest mantissas, the
        # normal range's ends, and 0
        m = [0.0, 1.0, 2880.0, 3.0e-34, 3.5e-35, 1.0e-38, 3.0e38]
        m += [
            np.ldexp(float(M), e)
            for M in (8388608, 11796479, 11796480, 16777215)
            for e in (-23, 0, 17)
        ]
        m += list(np.random.default_rng(0).uniform(0, 1e4, 24))
        self.assertEqual(L.sim_div2880(m), [])

    def test_rows(self):
        # x1 and x2 on the first, a middle and the last (half) piece
        self.assertEqual(L.sim_xrow(), [])

    def test_logits(self):
        self.assertEqual(L.sim_lg(), [])

    def test_sum_phase(self):
        for seed in (0, 1):
            with self.subTest(seed=seed):
                self.assertEqual(L.sim_grid(seed), [])
                self.assertEqual(L.sim_ungrid(seed), [])
                # pieces across the row groups, past the row, terms past the grid and at its edge
                self.assertEqual(L.sim_gadd(seed), [])


class ResidualObject(unittest.TestCase):
    def items(self):
        return {f: L.res_items_of(f) for f in L.RES_FUNCS}

    def test_widening_mode_set(self):
        # vups / vsrs take their lane width from crUPSMode / crSRSMode: a function that uses them sets it
        for f, items in self.items().items():
            ops = [op for b in items if isinstance(b, list) for op in b]
            ops += [
                op
                for b in items
                if isinstance(b, L.Q.Loop)
                for bb in b.body
                for op in bb
            ]
            kinds = {op.sem[0] for op in ops}
            with self.subTest(f=f):
                if kinds & {"ups64", "srs64"}:
                    self.assertIn(L.UPS32, items)
                    self.assertIn(L.SRS32, items)
                if "ups" in kinds:
                    self.assertIn(L.UPS16, items)

    def test_labels_unique(self):
        # one object, one assembler file
        labels = [
            it
            for items in self.items().values()
            for it in items
            if isinstance(it, str) and it.endswith(":")
        ]
        labels += [
            "ls_" + str(it.tag)
            for items in self.items().values()
            for it in items
            if isinstance(it, L.Q.Loop)
        ]
        self.assertEqual(len(labels), len(set(labels)))


if __name__ == "__main__":
    unittest.main()

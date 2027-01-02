# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The verify pass's generated cores (layers_b8_gen): their schedules against the numpy models in the cycle
simulator, where they set the rounding mode, and their entries. No Peano or NPU needed.
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import layers_b8_gen as L  # noqa: E402


class LayersB8GenTests(unittest.TestCase):
    def test_functions_match_the_model(self):
        self.assertEqual(L.sim_all(), [])

    def test_every_function_has_a_case(self):
        tails = set(L.TAIL.values())
        self.assertEqual(set(L.FUNCS) - {f for f, _ in L.CASES} - tails, set())

    def test_the_model_is_checked(self):
        # one top-8 pick off shows
        orig = L.planmake_model

        def wrong(lg, a, b):
            out = orig(lg, a, b).copy()
            out.view(np.int32)[8] += 1
            return out

        try:
            L.planmake_model = wrong
            self.assertTrue(any(f == "plan_make" for f, _, _ in L.sim_all()))
        finally:
            L.planmake_model = orig

    def test_the_last_partial_word_is_checked(self):
        # moe_glu's 288 bytes end in a flushed partial word; a wrong last byte shows
        orig = L.model

        def wrong(f, b, sc=()):
            orig(f, b, sc)
            if f == "moe_glu":
                b["y"][L.PAY + 287] ^= 1

        try:
            L.model = wrong
            self.assertTrue(any(f == "moe_glu" for f, _, _ in L.sim_all()))
        finally:
            L.model = orig

    def test_rounding_mode(self):
        # the functions the kernels set it in set it; the others round as it stands
        for f in L.FUNCS:
            if f == "q4k_tiles":
                continue
            self.assertEqual("crrnd" in L.emit({}, False, (f,)), f not in L.NO_RND, f)

    def test_tables_only_with_the_planner(self):
        self.assertIn(".Lpl_exp2:", L.emit({}, False, ("plan_make",)))
        self.assertNotIn(".Lpl_exp2:", L.emit({}, False, ("res_xn",)))


if __name__ == "__main__":
    unittest.main()

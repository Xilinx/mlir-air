# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The generated planner and controller of the one-dispatch program (layers24_gen): their schedules against the
numpy models in the cycle simulator. No Peano or NPU needed."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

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


if __name__ == "__main__":
    unittest.main()

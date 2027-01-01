# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The generated Q4_K and Q8_0 block kernels (q4k_gen): their schedules against the numpy models in the cycle
simulator, and where they set the rounding mode. No Peano or NPU needed."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import q4k_gen as K  # noqa: E402


class Q4kGenTests(unittest.TestCase):
    def test_functions_match_the_model(self):
        # zero, flush, the block (x to bfp16 tiles, then q4k_tiles) and q4k_tiles on its own
        self.assertEqual(K.sim_all(), [])

    def test_the_model_is_checked(self):
        # one min off by one shows
        orig = K.tiles_model

        def wrong(xb, w, acc):
            w = w.copy()
            w[K.MN_AT] ^= 1
            return orig(xb, w, acc)

        try:
            K.tiles_model = wrong
            self.assertTrue(any(f == "q4k_tiles" for f, _, _ in K.sim_all((0,))))
        finally:
            K.tiles_model = orig

    def test_q8_block_matches_the_model(self):
        for seed, cb in ((0, 1), (1, 0)):
            self.assertEqual(len(K.sim_q8(seed, cb)), 0)

    def test_rounding_mode(self):
        # the functions the C++ set it in set it; q8_b8_block and q4k_tiles round as it stands
        text = {f: K.emit({}, False, (f,)) for f in K.FUNCS}
        text.update({f: K.q8_emit({}, False, (f,)) for f in K.Q8_FUNCS})
        for f in text:
            self.assertEqual(
                "crrnd" in text[f], f not in ("q4k_tiles", "q8_b8_block"), f
            )


if __name__ == "__main__":
    unittest.main()

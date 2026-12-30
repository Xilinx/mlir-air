# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The attention shard's generated pv_seed_asm: its schedule against a numpy
model in sm_gen's cycle simulator, its loop, its memory-bank pairing and its
argument offsets. No Peano or NPU needed."""

import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import paths  # noqa: F401  (puts the dflash directory on sys.path)
from common import pv_gen
from air.generators.fa.sm_gen import loopify


class PvSeedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundles = pv_gen.kernel()

    def test_schedule_matches_model_bit_for_bit(self):
        for seed in (0, 1, 2):
            with self.subTest(seed=seed):
                self.assertEqual(pv_gen.sim(self.bundles, seed), [])

    def test_one_block_every_ten_cycles(self):
        pro, body, trips, epi = loopify(self.bundles, pv_gen.PER)
        ops = [o.text for b in body for o in b]
        # a trip is two d blocks: 4 VMACs and 8 stores each
        self.assertEqual(len(body), 20)
        self.assertEqual(sum(t.startswith("vmac.f") for t in ops), 8)
        self.assertEqual(sum(t.startswith("vst ") for t in ops), 16)

    def test_no_load_shares_a_cycle_with_a_store_of_its_buffer(self):
        # p0 / p2 load / store y, p1 / p3 y2
        for t, ops in enumerate(self.bundles):
            ptrs = {
                re.search(r"\[(p\d)", o.text).group(1) for o in ops if "[" in o.text
            }
            with self.subTest(cycle=t):
                self.assertFalse({"p0", "p2"} <= ptrs)
                self.assertFalse({"p1", "p3"} <= ptrs)

    def test_argument_offsets(self):
        """Run the entry code on (s, v, y, y2, group) and compare the pointers
        with attn_ops' layouts: group * 2048 B into v, y and y2, group * 256 B
        into s, the second key half of v 4096 B on."""
        nargs, entry = pv_gen.sm_gen.ARGS[pv_gen.NAME]
        self.assertEqual(nargs, 4)
        s, v, y, y2 = 0x1000, 0x3000, 0x6000, 0x9000
        for group in (0, 1):
            r = dict(p0=s, p1=v, p2=y, p3=y2, r0=group)
            for line in entry:
                op, *args = re.split(r"[ ,]+", line.replace("[", "").replace("]", ""))
                imm = lambda a: int(a.lstrip("#"))  # noqa: E731
                if op in ("mova", "movxm"):
                    r[args[0]] = imm(args[1])
                elif op == "mov":
                    r[args[0]] = r[args[1]]
                elif op == "lshl":
                    r[args[0]] = r[args[1]] << r[args[2]]
                elif op == "padda":
                    r[args[0]] += r[args[1]]
                else:
                    self.fail(f"unmodelled entry instruction {line!r}")
            with self.subTest(group=group):
                self.assertEqual(r["p6"], s + 256 * group)
                self.assertEqual(r["p4"], v + 2048 * group)
                self.assertEqual(r["p5"], v + 2048 * group + 4096)
                self.assertEqual((r["p0"], r["p2"]), (y + 2048 * group,) * 2)
                self.assertEqual((r["p1"], r["p3"]), (y2 + 2048 * group,) * 2)


if __name__ == "__main__":
    unittest.main()

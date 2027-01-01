# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The generated Q4_1 kernel (q41_gen): its schedule against the numpy model
in the cycle simulator, its loop and its entry code. No Peano or NPU needed."""

import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import q41_gen as Q  # noqa: E402


class Q41GenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pro, cls.body = Q.kernel()

    def test_block_matches_model_bit_for_bit(self):
        bundles = self.pro + self.body * (Q.GROUPS // Q.PER)
        for seed in (0, 1, 2):
            with self.subTest(seed=seed):
                bad, _, _ = Q.sim(bundles, seed)
                self.assertEqual(list(bad), [])

    def test_trip_macs(self):
        # per group: 4 column tiles x 5 sums x 2 limbs into bfp16, 4 tiles x 4
        # limb products of the fold
        ops = [o.text for b in self.body for o in b]
        self.assertEqual(sum(t.startswith("vmul.f") for t in ops), 5 * Q.PER)
        bfp = sum(t.startswith(("vmac.f", "vmul.f")) and " ex" in t for t in ops)
        self.assertEqual(bfp, 40 * Q.PER)
        self.assertEqual(sum(t.startswith("vldb.unpack") for t in ops), 8 * Q.PER)

    def test_block_entry_pointers(self):
        """Run q41_b8_block's entry code on (x, w, acc) and compare the
        pointers with the ones sim() starts from."""
        x, w, acc = 0x1000, 0x2000, 0x3000
        r = dict(p0=x, p1=w, p2=acc)
        for line in Q.ARGS["q41_b8_block"][1]:
            op, *a = re.split(r"[ ,]+", line.replace("[", "").replace("]", ""))
            if op == "mov":
                r[a[0]] = r.get(a[1], 0)
            elif op in ("movxm", "mova"):
                r[a[0]] = int(a[1].lstrip("#"))
            elif op == "padda":
                r[a[0]] += int(a[1].lstrip("#")) if a[1][0] == "#" else r[a[1]]
        want = dict(
            p0=x,
            p1=x + Q.X_LIMB,
            p4=w + Q.NIB_AT,
            p5=w + Q.NIB_AT + Q.STRIPE,
            p6=w,
            p7=w + Q.MIN_AT,
            p3=acc,
            p2=acc + 512,
            r24=0,
            r25=0,
        )
        for k, v in want.items():
            with self.subTest(reg=k):
                self.assertEqual(r[k], v)

    def test_assembler_text(self):
        text = Q.function("q41_b8_block", self.pro, self.body, Q.GROUPS // Q.PER)
        self.assertIn(".Lq41_le_0:", text)
        self.assertIn("mov crrnd, #12", text)
        # stream ops take p0 / p1 only
        for line in text.splitlines():
            if ".fill." in line or ".pop." in line:
                for part in line.split(";"):
                    m = re.search(r"\.(?:fill|pop)\.\d+[^\[]*\[(p\d)", part)
                    if m:
                        self.assertIn(m.group(1), ("p0", "p1"))


class FunctionTests(unittest.TestCase):
    def test_early_return_avoids_long_instructions(self):
        # a long movxm takes the alu slot as well as the move slot, so ret goes in another bundle
        bundles = Q.schedule([Q.movxm("r0", 0x12345678)])
        text = Q.function("t", bundles, args={"t": (0, [], 0)}, rnd=False)
        ret = [line for line in text.splitlines() if "ret lr" in line]
        self.assertEqual(len(ret), 1)
        self.assertNotIn("movxm", ret[0])


if __name__ == "__main__":
    unittest.main()

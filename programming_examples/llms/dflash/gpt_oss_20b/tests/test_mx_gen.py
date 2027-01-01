# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The generated MXFP4 kernel (mx_gen): its schedules against the numpy models
in the cycle simulator, its loop, its entry code and its layout rules. No
Peano or NPU needed."""

import re
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mx_gen as X  # noqa: E402
import q41_gen as Q  # noqa: E402
from air.generators.fa import sm_gen  # noqa: E402


def run_entry(lines, regs):
    for line in lines:
        op, *a = re.split(r"[ ,]+", line.replace("[", "").replace("]", ""))
        if op == "mov" and a[1] in regs:
            regs[a[0]] = regs[a[1]]
        elif op in ("movxm", "mova") and a[1].startswith("#"):
            regs[a[0]] = int(a[1].lstrip("#"))
        elif op == "padda":
            regs[a[0]] += int(a[1].lstrip("#")) if a[1][0] == "#" else regs[a[1]]
    return regs


class MxGenTests(unittest.TestCase):
    def test_decode(self):
        self.assertEqual(
            list(X.decode_e2m1(np.arange(16))),
            [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12],
        )

    def test_block_matches_model_bit_for_bit(self):
        for cb in (0, 1):
            bundles = X.block_bundles(cb)
            for seed in (0, 1, 2):
                with self.subTest(cb=cb, seed=seed):
                    bad, _, _ = X.sim(bundles, cb, seed)
                    self.assertEqual(list(bad), [])

    def test_glu_matches_model_bit_for_bit(self):
        bundles = sm_gen.schedule(X.glu_ops())
        for seed in (0, 1, 2):
            with self.subTest(seed=seed):
                bad, _, _ = X.glu_sim(bundles, seed)
                self.assertEqual(list(bad), [])

    def test_small_block_matches_model_bit_for_bit(self):
        # a group a loop trip, the fifos filled each group (layers24_array.o's block)
        for cb in (0, 1):
            bundles = X.block_bundles(cb, per=1)
            for seed in (0, 1):
                with self.subTest(cb=cb, seed=seed):
                    bad, _, _ = X.sim(bundles, cb, seed)
                    self.assertEqual(list(bad), [])

    def test_small_glu_matches_model_bit_for_bit(self):
        # a pair a loop trip, the pointers moving on (layers24_array.o's SwiGLU)
        items = X.glu_items(small=True)
        bundles = []
        for b in items:
            bundles += b.body * 4 if isinstance(b, X.Q.Loop) else [b]
        for seed in (0, 1):
            with self.subTest(seed=seed):
                bad, _, _ = X.glu_sim(bundles, seed)
                self.assertEqual(list(bad), [])

    def test_silu_glu_matches_model_bit_for_bit(self):
        # draft_array's SwiGLU, flat and a pair a loop trip
        for small in (False, True):
            bundles = []
            for b in X.glu_items(small=small, silu=True):
                bundles += b.body * 4 if isinstance(b, X.Q.Loop) else [b]
            for seed in (0, 1):
                with self.subTest(small=small, seed=seed):
                    bad, _, _ = X.glu_sim(bundles, seed, silu=True)
                    self.assertEqual(list(bad), [])

    def test_trip(self):
        # per group: 4 column tiles x 4 row tiles x 2 limbs; 7 ALU ops per 64 codes
        _, _, body, _ = X.kernel()
        ops = [o.text for b in body for o in b]
        self.assertEqual(sum(t.startswith("vmac.f") for t in ops), 32 * X.PER)
        alu = ("vsub_ge.8", "vsel.8", "vmaxdiff_lt.8", "vadd.8", "vaddsub.8")
        self.assertEqual(sum(t.startswith(alu) for t in ops), 7 * 16 * X.PER)

    def test_block_entry_pointers(self):
        x, w, acc = 0x1000, 0x2000, 0x3000
        r = run_entry(X.ARGS["mx_b8_block"][1], dict(p0=x, p1=w, p2=acc))
        want = dict(
            p0=x,
            p1=x + X.X_LIMB,
            p4=w + X.NIB_AT,
            p5=w + X.NIB_AT + X.STRIPE,
            p6=w,
            p7=w + X.BIAS_AT,
            p3=acc,
            p2=acc + 512,
        )
        for k, v in want.items():
            with self.subTest(reg=k):
                self.assertEqual(r[k], v)

    def test_glu_entry_pointers(self):
        g, u = 0x1000, 0x2000
        r = run_entry(X.ARGS["mx_b8_glu"][1], dict(p0=g, p1=u))
        self.assertEqual((r["p3"], r["p4"]), (g + 512, u + 512))

    def test_glu_constants_fit_the_frame(self):
        # mx_b8_glu's frame holds the constants it stores; all of them fit 64 B more than the table
        frame = X.ARGS["mx_b8_glu"][2]
        self.assertTrue(all(-frame < X.GLU_AT[k] < 0 for k in X.MX_GLU))
        self.assertTrue(
            all(-64 * (len(X.GLU_K) + 1) < at < 0 for at in X.GLU_AT.values())
        )
        self.assertLessEqual(set(X.SILU_GLU), set(X.GLU_K))

    def test_branch_target_and_loop_setup(self):
        text = X.block_function()
        lines = text.splitlines()
        nb = lines.index(".Lmx_nobias:")
        # the bias skip lands on a 16-byte boundary, and the loop is set up after it
        self.assertEqual(lines[nb - 1], ".p2align 4")
        setup = [i for i, l in enumerate(lines) if l.startswith("movxm l")]
        self.assertTrue(setup and min(setup) > nb)
        self.assertIn("lc, #%d" % (X.GROUPS // X.PER), text)

    def test_trimmed_loop_keeps_every_op(self):
        full = sm_gen.schedule(X.trip_ops())
        n = sum(len(b) for b in full)
        body, late = Q.trim_loop(full)
        self.assertLess(len(body), len(full))
        self.assertEqual(sum(len(b) for b in body), n)
        self.assertGreater(late, 0)

    def test_register_pairs(self):
        self.assertEqual(sm_gen.atoms("r17:r16"), ["r16", "r17"])
        s = sm_gen.Sim(np.zeros(16, np.uint8), {})
        s.put("r19:r18", (5 << 32) | 7)
        self.assertEqual((s.get("r18"), s.get("r19")), (7, 5))
        self.assertEqual(s.get("r19:r18"), (5 << 32) | 7)


if __name__ == "__main__":
    unittest.main()

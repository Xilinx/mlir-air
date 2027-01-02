# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The generated MoE planner (plan_gen): the integer float steps against
numpy's float32, the schedules against the numpy models in the cycle
simulator, and the entry code. No Peano or NPU needed."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import plan_gen as P  # noqa: E402
import q41_gen as Q  # noqa: E402
from air.generators.fa.sm_gen import schedule  # noqa: E402

f32 = lambda u: np.asarray(u, np.uint32).view(np.float32)  # noqa: E731
bits = lambda f: np.asarray(f, np.float32).view(np.uint32)  # noqa: E731


class FloatStepModels(unittest.TestCase):
    """the integer models round as float32 does"""

    def test_fmul(self):
        rng = np.random.default_rng(0)
        a = rng.integers(0x30000000, 0x50000000, 500_000, dtype=np.uint32)
        b = rng.integers(0x30000000, 0x50000000, 500_000, dtype=np.uint32)
        self.assertTrue(np.array_equal(P.model_fmul(a, b), bits(f32(a) * f32(b))))
        # every mantissa against log2(e), and exact halves (x 1.5 of odd mantissas)
        a = np.arange(1 << 23, dtype=np.uint32) | np.uint32(0x40000000)
        k = np.full_like(a, P.LOG2E)
        self.assertTrue(np.array_equal(P.model_fmul(a, k), bits(f32(a) * f32(k))))
        a = a[1::2]
        h = np.full_like(a, 0x3FC00000)
        self.assertTrue(np.array_equal(P.model_fmul(a, h), bits(f32(a) * f32(h))))
        self.assertEqual(int(P.model_fmul(np.uint32([0]), np.uint32([P.LOG2E]))[0]), 0)

    def test_i2f(self):
        rng = np.random.default_rng(1)
        n = np.concatenate(
            [
                rng.integers(0, 1 << 31, 300_000),
                np.arange(1 << 16),
                [(1 << k) + d for k in range(24, 31) for d in range(-200, 200)],
            ]
        ).astype(np.int64)
        self.assertTrue(np.array_equal(P.model_i2f(n), bits(n.astype(np.float32))))

    def test_f2i(self):
        rng = np.random.default_rng(2)
        x = rng.integers(0x3F000000, 0x4E000000, 300_000, dtype=np.uint32)
        self.assertTrue(np.array_equal(P.model_f2i(x), f32(x).astype(np.int64)))

    def test_fdiv1(self):
        s = np.arange(1 << 23, dtype=np.uint32) | np.uint32(154 << 23)
        self.assertTrue(np.array_equal(P.model_fdiv1(s), bits(np.float32(1) / f32(s))))


class FloatStepCode(unittest.TestCase):
    """the scalar code of each step computes its model, in the simulator"""

    REGS = ["r%d" % i for i in range(2, 16)] + ["r17", "r18", "r19", "r20"]
    T = ["r21", "r22", "r23", "r24", "r25"]

    def run_code(self, build, inputs, out="r30"):
        K = P.Pool(self.REGS)
        body = build(K)  # fills the pool, so before setup()
        b = schedule(K.setup() + body)
        got = []
        for regs in inputs:
            s = P.PlanSim(np.zeros(64, np.uint8), regs)
            s.run2(b)
            got.append(s.R[out])
        return np.array(got, np.int64)

    def test_fmul(self):
        rng = np.random.default_rng(3)
        a = rng.integers(0x30000000, 0x50000000, 200, dtype=np.uint32)
        b = rng.integers(0x30000000, 0x50000000, 200, dtype=np.uint32)
        a[:2], b[:2] = [0, 0x3F800000], [0x40000000, 0]

        def build(K):
            ops = P.split_ops(K, "r26", "r21", "r22", "r23")
            ops += P.split_ops(K, "r28", "r24", "r25", "r29")
            t = ["r31", "r16", "r17", "r18", "r19"]
            return ops + P.fmul_ops(
                K, "r30", "r21", "r22", "r23", "r24", "r25", "r29", t
            )

        regs = [dict(r26=int(x), r28=int(y)) for x, y in zip(a, b)]
        self.REGS = ["r%d" % i for i in range(2, 16)]
        got = self.run_code(build, regs)
        self.assertTrue(np.array_equal(got, P.model_fmul(a, b)))

    def test_i2f(self):
        n = np.concatenate(
            [np.random.default_rng(4).integers(0, 1 << 31, 200), [0, 1, (1 << 25) + 3]]
        )
        got = self.run_code(
            lambda K: P.i2f_ops(K, "r30", "r28", self.T[:4]),
            [dict(r28=int(v)) for v in n],
        )
        self.assertTrue(np.array_equal(got, P.model_i2f(n)))

    def test_f2i(self):
        x = np.random.default_rng(5).integers(
            0x3F000000, 0x4E000000, 200, dtype=np.uint32
        )
        got = self.run_code(
            lambda K: P.f2i_ops(K, "r30", "r28", self.T[:2]),
            [dict(r28=int(v)) for v in x],
        )
        self.assertTrue(np.array_equal(got, P.model_f2i(x)))

    def test_fdiv1(self):
        x = np.random.default_rng(6).integers(
            0x4D000000, 0x4E800000, 100, dtype=np.uint32
        )
        x[:2] = [0x4D000000, 0x4E000000]
        got = self.run_code(
            lambda K: P.fdiv1_ops(K, "r30", "r28", self.T[:4]),
            [dict(r28=int(v)) for v in x],
        )
        self.assertTrue(np.array_equal(got, P.model_fdiv1(x)))


class Functions(unittest.TestCase):
    def test_init_blk_tiles_pad(self):
        for seed in (0, 1):
            with self.subTest(seed=seed):
                self.assertEqual(list(P.sim_init(seed)), [])
                self.assertEqual(list(P.sim_blk(seed)), [])
                self.assertEqual(list(P.sim_tiles(seed)), [])
        self.assertEqual(list(P.sim_pad(3, 7)), [])
        self.assertEqual(list(P.sim_pad(0, 1)), [])

    def test_plan(self):
        for seed, nlive in ((0, 8), (1, 5), (2, 1), (3, 0)):
            with self.subTest(nlive=nlive):
                bad, got = P.sim_plan(seed, nlive)
                self.assertEqual(list(bad), [])

    def test_plan_model(self):
        """the model's plan against float64: each row's top 4 and scores near the softmax"""
        rng = np.random.default_rng(7)
        lg = (rng.standard_normal(256) * 2).astype(np.float32)
        pi = P.plan_model(lg, 64, 8)
        u = int(pi[1])
        ids = pi[P.IDS : P.IDS + u] - 64
        sc = pi[P.SCORES :].view(np.float32).reshape(32, 8)
        for r in range(8):
            row = np.array(
                [lg[(e >> 3) * 64 + r * 8 + (e & 7)] for e in range(32)], np.float64
            )
            top = np.argsort(-row, kind="stable")[:4]
            want = np.exp(row[top] - row[top].max())
            want /= want.sum()
            got = {int(ids[s]): sc[s, r] for s in range(u) if sc[s, r] != 0}
            self.assertEqual(sorted(got), sorted(int(t) for t in top))
            np.testing.assert_allclose([got[int(t)] for t in top], want, atol=1e-5)
        self.assertEqual(int(pi[0]), (u + 3) // 4)

    def test_entry_and_branch_targets(self):
        r = P.run_entry(P.ARGS["rt_b8_blk"][1], dict(p0=0x1000, p1=0x3000))
        self.assertEqual(
            (r["p3"], r["p4"], r["p5"], r["p6"]), (0x1000, 0x1400, 0x1000, 0x1500)
        )
        self.assertEqual(r["p2"], 0x3200)
        for items in (P.plan_items(), P.pad_items()):
            text = [i for i in items if isinstance(i, str)]
            for n, line in enumerate(text):
                if line.endswith(":") and not line.startswith(".p2align"):
                    self.assertEqual(text[n - 1], ".p2align 4", line)


class WritePorts(unittest.TestCase):
    def test_move_not_in_a_compare_write_cycle(self):
        # a compare's scalar result and a mv-slot move share the register write port: the move waits
        cmp, mov = P.veqz32("r24", "x11"), P.mov_p("r27", "r23")
        schedule([P.veqz32("r23", "x9"), cmp, mov])
        self.assertNotEqual(mov.T, cmp.T + 1)


class Immediates(unittest.TestCase):
    def test_add_immediate_range(self):
        # the assembler wraps an add immediate past 7 bits to its low bits without an error
        for imm in (-64, 0, 63):
            P.addi("r1", "r1", imm)
        for imm in (-65, 64, 256):
            with self.assertRaises(AssertionError):
                P.addi("r1", "r1", imm)


class DeviceAdd(unittest.TestCase):
    """vadd.f / vsub.f round both addends to the larger one's grid before adding: at a tie this differs from
    IEEE (0x3f40017d + 0xb3000000 keeps 0x3f40017d), and the simulator and the model must add as the device
    """

    A, B = 0x3F40017D, 0xB3000000

    def test_rule(self):
        a, b = (np.array([v], np.uint32).view(np.float32) for v in (self.A, self.B))
        self.assertEqual(int(Q.hw_add(a, b).view(np.uint32)[0]), self.A)
        self.assertEqual(int((a + b).view(np.uint32)[0]), self.A - 1)

    def test_plan_on_a_tie(self):
        # the first logit minus the second is that tie; with IEEE adds the plan would differ
        lg = np.full(256, -8.0, np.float32)
        lg[:2] = np.array([self.A, self.B], np.uint32).view(np.float32)
        bad, _ = P.sim_plan(0, 8, 64, lg=lg)
        self.assertEqual(list(bad), [])
        keep = Q.hw_add
        Q.hw_add = lambda x, y: (np.float32(x) + np.float32(y)).astype(np.float32)
        try:
            ieee = np.asarray(P.plan_model(lg, 64, 8))
        finally:
            Q.hw_add = keep
        self.assertTrue((ieee != np.asarray(P.plan_model(lg, 64, 8))).any())


if __name__ == "__main__":
    unittest.main()

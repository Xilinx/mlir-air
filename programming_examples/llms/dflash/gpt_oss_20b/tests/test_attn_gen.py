# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The generated attention kernel (attn_gen): its schedules against the numpy
model in the cycle simulator, its branches, its entry code and the scheduling
rules it depends on. No Peano or NPU needed."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import attn_gen as A  # noqa: E402
import plan_gen as P  # noqa: E402
from air.generators.fa import sm_gen  # noqa: E402


class Schedules(unittest.TestCase):
    """each function's bundles against the model, bit for bit"""

    def test_q(self):
        for seed in (0, 1):
            with self.subTest(seed=seed):
                self.assertEqual(list(A.sim_q(seed)), [])

    def test_init(self):
        self.assertEqual(list(A.sim_init()), [])

    def test_exp(self):
        for seed in (0, 1, 2):
            with self.subTest(seed=seed):
                self.assertEqual(list(A.sim_exp(seed)), [])

    def test_fin(self):
        for seed in (0, 1):
            with self.subTest(seed=seed):
                self.assertEqual(list(A.sim_fin(seed)), [])

    def test_blk(self):
        # full; sliding with dead blocks; a window inside a block (keys masked on both sides); the first block
        for case in (
            (0, 40, 0, None),
            (1, 200, 128, range(3, 14)),
            (4, 37, 5, None),
            (3, 0, 0, None),
        ):
            with self.subTest(case=case[:3]):
                self.assertEqual([b for b in A.check_blk(*case) if b[1] or b[2]], [])


class Glue(unittest.TestCase):
    """attn16.o's and attn16pre.o's functions against the C++ cores' models"""

    def test_setup_mark_init(self):
        self.assertEqual(A.sim_a16_small(), [])

    def test_tail(self):
        # rows in the block's first or second half, straddling it, none (a block before / after P .. P + 7)
        for pos, blk in (
            (37, 2),
            (37, 3),
            (40, 2),
            (5, 0),
            (100, 6),
            (100, 7),
            (100, 5),
            (100, 8),
        ):
            with self.subTest(pos=pos, blk=blk):
                rows, copy = A.sim_a16_tail(0, pos, blk)
                self.assertEqual((list(rows), list(copy)), ([], []))

    def test_blob(self):
        for pair in (0, 3):
            with self.subTest(pair=pair):
                self.assertEqual(list(A.sim_pre_blob(pair, pair)), [])

    def test_feed(self):
        q, kv = A.sim_pre_feed()
        self.assertEqual((list(q), list(kv)), ([], []))

    def test_head(self):
        for j in (0, 1):
            with self.subTest(j=j):
                kn, qb, counted = A.sim_pre_head(j, j)
                self.assertEqual((list(kn), list(qb), counted), ([], [], True))

    def test_draft_attn(self):
        self.assertEqual(A.sim_dra_small(), [])

    def test_draft_pre(self):
        self.assertEqual(list(A.sim_pre_blob(0, 1, A.DP_BSTR)), [])
        for seed, j in ((0, 1), (1, 0)):
            with self.subTest(seed=seed, j=j):
                kn, qb = A.sim_dpre_head(seed, j)
                self.assertEqual((list(kn), list(qb)), ([], []))

    def test_layers24_attn(self):
        self.assertEqual(A.sim_a24_small(), [])

    def test_blk_not_causal(self):
        # every token sees keys up to P + 7: a block wholly before them, the one they end in, one after
        for case in ((0, 40, 0, None), (2, 15, 0, None), (5, 100, 0, range(4, 8))):
            with self.subTest(case=case[:3]):
                bad = A.check_blk(*case, st=True, causal=False)
                self.assertEqual([b for b in bad if b[1] or b[2]], [])

    def test_blk_from_its_state(self):
        bad = A.check_blk(4, 37, 5, st=True)
        self.assertEqual([b for b in bad if b[1] or b[2]], [])


class Branches(unittest.TestCase):
    def test_blk_takes_both_ways_of_the_rescale(self):
        seen = []
        run = A.run_items

        def counting(sim, items):
            get = sim.get

            def spy(reg):
                v = get(reg)
                if reg == "r20":
                    seen.append(int(v) != 0)
                return v

            sim.get = spy
            return run(sim, items)

        A.run_items = counting
        try:
            A.check_blk(0, 40, 0)
        finally:
            A.run_items = run
        self.assertIn(True, seen)
        self.assertIn(False, seen)


class Rules(unittest.TestCase):
    def test_w_load_holds_its_write_port(self):
        # vconv.bf16.fp32 writes an x through the port a vlda's w write takes 5 cycles after it issues
        for load in (A.ld_w_i("wl0", "p0", 0), A.lda_m("r20", "p0", "m0")):
            convs = [sm_gen.vconv_tox("x%d" % i, "cml1") for i in range(1, 12)]
            sm_gen.schedule([load] + convs)
            with self.subTest(load=load.text):
                self.assertNotIn(load.T + 5, [c.T for c in convs])

    def test_exp_needs_its_shift_setup(self):
        # vups / vsrs read s0 / s1: the kernel sets them, the simulator starts without them
        keep = A.shift_ops
        A.shift_ops = lambda t0, t1: []
        try:
            self.assertGreater(len(A.sim_exp(0)), 0)
        finally:
            A.shift_ops = keep

    def test_q_config(self):
        # the 32-lane bf16 MACs run with the C++ kernel's configuration
        pre = A.q_items()[:-1]
        cfg = [
            op.sem[2]
            for b in pre
            for op in b
            if op.sem[0] == "movi" and op.sem[1] == A.CFG_Q
        ]
        self.assertEqual(cfg, [828])

    def test_blk_entry_loads_y_from_the_stack(self):
        # the 7th pointer is at the caller's sp - 4, the frame below it
        lines = A.ARGS["att_blk"][1]
        self.assertEqual(
            lines[:4],
            [
                "mov p6, sp",
                "movxm m0, #-%d" % (A.BLK_FRAME + 4),
                "padda [p6], m0",
                "lda p6, [p6, #0]",
            ],
        )
        self.assertGreaterEqual(lines[4:].count("nop"), 6)

    def test_branches_test_a_written_register(self):
        # a raw jz / jnz names its register as text: the ops before it must write that register
        for f in (
            A.FUNCS
            + A.A16_FUNCS
            + A.PRE_FUNCS
            + A.DRA_FUNCS
            + A.LA_FUNCS
            + A.DPRE_FUNCS
        ):
            written = set()
            for it in A.items_of(f):
                if isinstance(it, list):
                    written |= {r for op in it for r, _ in op.writes}
                elif isinstance(it, str) and it.startswith(("jz ", "jnz ")):
                    with self.subTest(f=f, branch=it):
                        self.assertIn(it.split()[1].rstrip(","), written)

    def test_reader_issues_after_its_writer(self):
        # vadd.f reads its accumulators late: it would fit a cycle before the vmov that writes one, which in order
        # cannot feed it
        ops = [
            P.vbcst32("x0", "r3"),
            A.sm_gen.vmov_bm("bmll0", "x0"),
            P.vfadd("add", "dm1", "dm0", "dm2", "r1"),
        ]
        A.sm_gen.schedule(ops)
        self.assertGreaterEqual(ops[2].T, ops[1].T)

    def test_configuration_guard(self):
        mem = np.zeros(1 << 12, np.uint8)
        with self.assertRaises(AssertionError):
            A.run_items(
                A.AttnSim(mem, dict(r1=5)),
                A.sm_gen.schedule([P.vfadd("add", "dm1", "dm0", "dm2", "r1")]),
            )
        A.run_items(
            A.AttnSim(mem, dict(r1=60)),
            A.sm_gen.schedule([P.vfadd("add", "dm1", "dm0", "dm2", "r1")]),
        )

    def test_vsel16_is_not_a_scalar_select(self):
        self.assertEqual(A.vsel16("x0", "x1", "x2", "r18").sem[0], "vsel16")
        self.assertEqual(P.sel("r1", "r2", "r3").sem[0], "sel")


if __name__ == "__main__":
    unittest.main()

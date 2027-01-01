# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The generated planner, controller, residual and array cores of the one-dispatch program (layers24_gen): their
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


class Array(unittest.TestCase):
    def test_functions(self):
        # each function and mo_step's states (a pass's first block, its end, the SwiGLU pairs after, the down
        # pass) against their models; the called block functions run their own models
        self.assertEqual(L.sim_array_all(), [])

    def test_h_tiles_and_add_scaled_are_checked(self):
        # the cases reach both: a wrong model shows
        orig = L.add_scaled_model
        try:
            L.add_scaled_model = lambda acc, sh, sl, s: orig(acc, sh, sl * 0, s)
            self.assertTrue(any(b[0] == "mo_step" for b in L.sim_array_all()))
        finally:
            L.add_scaled_model = orig

    def test_labels_unique(self):
        labels = [
            it
            for f in L.AR_FUNCS
            for it in L.ar_items_of(f)
            if isinstance(it, str) and it.endswith(":")
        ]
        self.assertEqual(len(labels), len(set(labels)))


class DraftArray(unittest.TestCase):
    def test_functions(self):
        # each function against its model; the block functions run their models, the SwiGLU its
        # instructions (the accumulations as the hardware rounds them)
        self.assertEqual(L.sim_draft_all(), [])

    def test_glu_frame(self):
        # dr_glu keeps the SwiGLU constants on its stack
        self.assertGreaterEqual(L.DR_ARGS["dr_glu"][2], -min(L.X.GLU_AT.values()))


class DraftHead(unittest.TestCase):
    def test_functions(self):
        self.assertEqual(L.sim_head_all(), [])


class Moe16(unittest.TestCase):
    def test_functions(self):
        # each function, moe16_step's states (mo_step's, past a pass's last pair, a turn's and a column's last
        # step) and the controller's messages (the plan's head, a token, a round's last, x's start)
        self.assertEqual(L.sim_moe16_all(), [])

    def test_ctl_cases_reach_the_starts(self):
        orig = L.mz_ctl_model
        try:
            L.mz_ctl_model = lambda tb, pb, cs: (
                orig(tb, pb, cs),
                cs.__setitem__(slice(16, 32), 0),
            )
            self.assertTrue(any(b[0] == "moe16_ctl" for b in L.sim_moe16_all()))
        finally:
            L.mz_ctl_model = orig

    def test_rounding_mode(self):
        # the scores' limbs round as crRnd stands (the first turn's plan comes before any step sets it); the
        # step sets it
        for f in ("moe16_xin", "moe16_readplan"):
            self.assertNotIn("crrnd", L.mz_function(f), f)
        self.assertIn("crrnd", L.mz_function("moe16_step"))

    def test_labels_unique(self):
        labels = [
            it
            for f in L.MZ_FUNCS
            for it in L.mz_items_of(f)
            if isinstance(it, str) and it.endswith(":")
        ]
        self.assertEqual(len(labels), len(set(labels)))


class Calls(unittest.TestCase):
    """run_items: a call runs the callee's model and leaves only callee-saved registers; a ret runs its delay
    slots, then ends the function"""

    def sim(self):
        sim = L.L24Sim(np.zeros(1 << 16, np.uint8), dict(p0=0x1000, sp=0xF000))
        sim.calls = {"g": lambda s: s.mem.__setitem__(slice(0x2000, 0x2004), 7)}
        return sim

    def test_call(self):
        items = L.schedule([L.k("r1", 3), L.k("r9", 4)]) + L.call("g")
        sim = self.sim()
        L.A.run_items(sim, items)
        self.assertEqual(list(sim.mem[0x2000:0x2004]), [7] * 4)
        self.assertEqual(int(sim.get("r9")), 4)
        self.assertNotEqual(int(sim.get("r1")), 3)

    def test_tail_jump(self):
        # a jump to a name that is not one of the function's labels is a tail call: the callee, then done
        items = ["j #g", *[[]] * 5, [L.P.st_i("r0", "p0", 0)]]
        sim = self.sim()
        sim.put("r0", 5)
        self.assertFalse(L.A.run_items(sim, items))
        self.assertEqual(list(sim.mem[0x2000:0x2004]), [7] * 4)
        self.assertEqual(sim.mem[0x1000:0x1004].view(np.int32)[0], 0)

    def test_call_after_its_delay_slots(self):
        # an argument set in a delay slot reaches the callee, and the slot runs once
        sim = self.sim()
        seen = []
        sim.calls = {"g": lambda s: seen.append(int(s.get("r0")))}
        items = ["jl #g", [L.k("r0", 7)], [], [], [], [], [L.k("r9", 1)]]
        L.A.run_items(sim, items)
        self.assertEqual(seen, [7])
        self.assertEqual(int(sim.get("r9")), 1)

    def test_ret_runs_its_delay_slots(self):
        # the store in the first delay slot happens, the one after the fifth does not
        items = ["ret lr", [L.P.st_i("r0", "p0", 0)], [], [], [], []]
        items += [[L.P.st_i("r0", "p0", 4)]]
        sim = self.sim()
        sim.put("r0", 5)
        L.A.run_items(sim, items)
        self.assertEqual(list(sim.mem[0x1000:0x1008].view(np.int32)), [5, 0])


if __name__ == "__main__":
    unittest.main()

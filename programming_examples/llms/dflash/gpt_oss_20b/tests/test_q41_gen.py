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

    def bundle_of(self, text, needle):
        """index of the instruction line holding needle, counting only instruction lines"""
        lines = [
            ln
            for ln in text.splitlines()
            if ln and not ln.startswith(("\t", ".")) and not ln.endswith(":")
        ]
        return next(i for i, ln in enumerate(lines) if needle in ln)

    def test_tail_jump_replaces_return(self):
        bundles = Q.schedule([Q.movxm("r0", 5, True)])
        text = Q.function("t", bundles, args={"t": (0, [], 0)}, rnd=False, tail="f")
        self.assertIn("j #f", text)
        self.assertNotIn("ret lr", text)

    def test_tail_waits_for_pointer_arguments(self):
        # a return may leave a pointer write in flight; the callee of a tail jump reads it at once
        op = Q.movxm("p2", 64)
        bundles = Q.schedule([op])
        args = {"t": (0, [], 0)}
        ret = Q.function("t", bundles, args=args, rnd=False)
        tail = Q.function("t", bundles, args=args, rnd=False, tail="f")
        lands = op.it["ops"]["dst"]
        self.assertGreaterEqual(self.bundle_of(tail, "j #f"), lands - 6)
        self.assertGreaterEqual(
            self.bundle_of(tail, "j #f"), self.bundle_of(ret, "ret lr")
        )

    def test_tail_waits_for_stores(self):
        # the callee may load what was just stored: the jump's delay slots end with the schedule, pads kept
        bundles = Q.schedule([Q.movxm("r0", 5, True), Q.st_w("wl0", "p0", 32)])
        self.assertEqual(bundles[-1], [])
        text = Q.function("t", bundles, args={"t": (0, [], 0)}, rnd=False, tail="f")
        self.assertGreaterEqual(self.bundle_of(text, "j #f"), len(bundles) - 6)

    def test_return_after_the_last_label(self):
        # a short run after a label: the ret / tail jump stays in it, not in the path before the label
        items = Q.schedule([Q.movxm("r0", 5, True)]) + ["jnz r0, #.Lx", "nop", ".Lx:"]
        items += Q.schedule([Q.movxm("r1", 6, True)])
        for tail in (None, "f"):
            text = Q.function("t", items, args={"t": (0, [], 0)}, rnd=False, tail=tail)
            after = text.split(".Lx:")[1]
            self.assertIn("j #f" if tail else "ret lr", after)

    def test_call_saves_the_link_register(self):
        items = [".p2align 4", "nopa ; nopb ; nops ; jl #g ; nopv"]
        items += [Q.full_text([])] * 5 + Q.schedule([Q.movxm("r0", 5, True)])
        text = Q.function("t", items, args={"t": (0, [], 0)}, rnd=False)
        self.assertRegex(text, r"st lr, \[sp, #-\d+\]")
        self.assertRegex(text, r"lda lr, \[sp, #-\d+\]")
        self.assertIn("ret lr", text)
        # a leaf does not
        leaf = Q.function("t", items[-1:], args={"t": (0, [], 0)}, rnd=False)
        self.assertNotIn("st lr", leaf)

    def test_ret_in_the_body_with_saved_registers(self):
        # a ret before the end would skip the saved registers' restore; a leaf's is fine
        def body(r):
            return (
                Q.schedule([Q.movxm(r, 5, True)])
                + ["ret lr"]
                + [[]] * 5
                + Q.schedule([Q.movxm("r0", 6, True)])
            )

        with self.assertRaises(ValueError):
            Q.function("t", body("r8"), args={"t": (0, [], 0)}, rnd=False)
        self.assertIn(
            "ret lr", Q.function("t", body("r1"), args={"t": (0, [], 0)}, rnd=False)
        )


class LoopSetupDistance(unittest.TestCase):
    """A zero-overhead loop's end label must be LOOP_SETUP_BYTES past the last write of ls / le / lc; closer,
    the hardware runs the body once."""

    ARGS = {"t": (1, [], 0)}
    LS, LE = ".L%s_ls_0" % Q.KEY, ".L%s_le_0" % Q.KEY

    def loop(self, body_bundles, between=0):
        setup = Q.schedule(
            [Q.movxm_lbl("ls", self.LS), Q.movxm_lbl("le", self.LE), Q.movxm("lc", 9)]
        )
        filler = [[Q.movxm("r2", i, True)] for i in range(between)]
        body = [[Q.movxm("r3", i, True)] for i in range(body_bundles)]
        return setup + filler + [Q.Loop(body, 0, compact=True)]

    def test_chain(self):
        items = self.loop(4, between=2)
        n, chain, setup, texts = Q.setup_chains(items)[0]
        self.assertEqual(n, len(items) - 1)
        # body bundles but the last (nearest the end first), then the two between
        self.assertEqual(chain, [(n, 2), (n, 1), (n, 0), n - 1, n - 2])
        self.assertTrue(any(r == "lc" for op in items[setup] for r, _ in op.writes))
        self.assertEqual(texts, 0)

    def test_text_bundles_count(self):
        # hand-written 16-byte nops between the setup and the loop count toward the distance
        items = self.loop(2)
        items = (
            items[:-1] + ["nopa ; nopb ; nops ; nopx ; nopm ; nopv"] * 6 + items[-1:]
        )
        self.assertEqual(Q.setup_chains(items)[0][3], 6)
        text = Q.function("t", items, args=self.ARGS, rnd=False)
        self.assertEqual(text.count("nopa ; nopb"), 6)

    def test_short_text_bundles_do_not_count(self):
        # a bare nop is 2 bytes: six of them leave the loop short, so it still gets its 16-byte nops
        items = self.loop(2)
        items = items[:-1] + ["nop"] * 6 + items[-1:]
        self.assertEqual(Q.setup_chains(items)[0][3], 0)
        text = Q.function("t", items, args=self.ARGS, rnd=False)
        self.assertEqual(text.split(self.LS + ":")[0].count(Q.full_text([])), 6)

    def test_without_layout_widens_and_pads(self):
        # 2 bundles between the setup and the end label: both widened, 5 16-byte nops ahead of the loop
        text = Q.function("t", self.loop(3), args=self.ARGS, rnd=False)
        body = text.split(self.LS + ":")[1].split(self.LE + ":")[0]
        self.assertEqual(body.count("nopv"), 2)
        self.assertEqual(text.split(self.LS + ":")[0].count(Q.full_text([])), 5)

    def test_layout_widens_the_nearest(self):
        items = self.loop(6)
        Q.PROBES.clear()
        Q.function("t", items, args=self.ARGS, rnd=False, grow=set(), probe=True)
        n, chain, setup, _ = Q.PROBES["t"][0]
        # 4-byte bundles from the setup's end: 5 of them and the end label 20 bytes on
        sym = {Q.probe_label("t", setup, True): 0, Q.probe_label("t", "le%d" % n): 20}
        for k, bid in enumerate(reversed(chain)):
            sym[Q.probe_label("t", bid)] = 4 * k
            sym[Q.probe_label("t", bid, True)] = 4 * k + 4
        grow = Q.layout_grow(sym, Q.PROBES)["t"]
        # 92 bytes short: all 5 widened (60 bytes), then 2 nop bundles
        self.assertEqual(grow, set(chain) | {("pad", n, 2)})
        sym[Q.probe_label("t", "le%d" % n)] = Q.LOOP_SETUP_BYTES
        self.assertEqual(Q.layout_grow(sym, Q.PROBES), {})


if __name__ == "__main__":
    unittest.main()

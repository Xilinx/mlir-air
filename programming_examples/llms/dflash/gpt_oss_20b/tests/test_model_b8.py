# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Host checks of the 8-row operand formats, block emulations, routing plans
and float64 references against the GPT-OSS B1 example's own reference."""

import itertools
from pathlib import Path
import sys
import unittest

import numpy as np
import torch
from ml_dtypes import bfloat16

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import model_b8 as M  # noqa: E402

g = M.g


def random_q41(rng, nrb, ncb):
    """Q4_1 blocks with bf16 scales and mins of realistic size."""
    b = rng.integers(0, 256, (nrb, ncb, M.BB), dtype=np.uint8)
    sc = (rng.uniform(0.002, 0.02, (nrb, ncb, 128))).astype(bfloat16)
    mn = (-8 * sc.astype(np.float32) * rng.uniform(0.8, 1.2, sc.shape)).astype(bfloat16)
    b[..., 0:256] = sc.view(np.uint8).reshape(nrb, ncb, 256)
    b[..., 256:512] = mn.view(np.uint8).reshape(nrb, ncb, 256)
    return b


def random_mxfp4(rng, nrb, ncb):
    b = rng.integers(0, 256, (nrb, ncb, M.BB), dtype=np.uint8)
    b[..., 0:128] = rng.integers(118, 124, (nrb, ncb, 128), dtype=np.uint8)
    bias = rng.normal(0, 0.1, (nrb, ncb, 32)).astype(bfloat16)
    b[..., 128:192] = bias.view(np.uint8).reshape(nrb, ncb, 64)
    return b


class BfpTest(unittest.TestCase):
    def test_exact_values_round_trip(self):
        # integers times a shared power of two need no more than 7 bits
        rng = np.random.default_rng(0)
        x = rng.integers(-127, 128, (8, 64)).astype(np.float32) * 2.0**-5
        x[:, ::8] = 127 * 2.0**-5  # every group's largest value sets the exponent
        np.testing.assert_array_equal(M.bfp_round(x), x)

    def test_error_is_within_half_a_step(self):
        rng = np.random.default_rng(1)
        x = rng.normal(0, 3, (8, 256)).astype(np.float32)
        e, _ = M.bfp_encode(x)
        step = np.ldexp(1.0, e.astype(np.int32) - 127 - M.BFP_SHIFT)
        err = np.abs(M.bfp_round(x) - x.astype(bfloat16).astype(np.float32))
        self.assertTrue(np.all(err.reshape(8, -1, 8) <= step[..., None] / 2 + 1e-12))

    def test_mantissa_overflow_raises_the_exponent(self):
        # 255.9 rounds to mantissa 128 at the largest value's exponent
        x = np.zeros((8, 8), np.float32)
        x[:, 0] = 255.9
        e, m = M.bfp_encode(x)
        self.assertTrue(np.all(np.abs(m.astype(np.int32)) <= 127))
        np.testing.assert_array_equal(e, 127 + 8)

    def test_tiles_round_trip(self):
        rng = np.random.default_rng(2)
        x = rng.normal(0, 1, (8, 2880)).astype(np.float32)
        t = M.to_tiles(x)
        self.assertEqual(t.size, M.NCB * M.CHUNK)
        got = M.from_tiles(t, M.D_PAD)
        np.testing.assert_array_equal(got[:, : M.D], M.bfp_round(x))
        np.testing.assert_array_equal(got[:, M.D :], 0)


class BlockCodecTest(unittest.TestCase):
    def test_q41_fields_match_the_b1_dequant(self):
        b = random_q41(np.random.default_rng(3), 2, 3)
        q, sc, mn = M.q41_fields(b)
        w = (
            q.astype(np.float32).reshape(2, 3, 32, 4, 32) * sc[..., None]
            + mn[..., None]
        )
        w = w.reshape(2, 3, 32, 128).transpose(0, 2, 1, 3).reshape(64, 384)
        want = g.dequant_q4_1(torch.from_numpy(b)).numpy()
        np.testing.assert_array_equal(w, want)

    def test_mxfp4_fields_match_the_b1_dequant(self):
        b = random_mxfp4(np.random.default_rng(4), 2, 3)
        v2, sc, bias = M.mxfp4_fields(b)
        w = v2.astype(np.float32).reshape(2, 3, 32, 4, 32) * sc[..., None]
        w = w.reshape(2, 3, 32, 128).transpose(0, 2, 1, 3).reshape(64, 384)
        want, want_bias = g.dequant_mxfp4(torch.from_numpy(b))
        np.testing.assert_array_equal(w, want.numpy())
        np.testing.assert_array_equal(bias[:, 0].reshape(-1), want_bias.numpy())


class EmulationTest(unittest.TestCase):
    def test_q41_matches_the_exact_product(self):
        rng = np.random.default_rng(5)
        b = random_q41(rng, 4, 6)
        x = rng.normal(0, 1, (8, 768)).astype(np.float32)
        w = g.dequant_q4_1(torch.from_numpy(b)).numpy().astype(np.float64)
        cos, rel = M.compare(M.emulate_q41(b, x), x.astype(np.float64) @ w.T)
        self.assertGreater(cos, 0.9999)
        self.assertLess(rel, 1e-2)

    def test_mxfp4_matches_the_exact_product_with_bias(self):
        rng = np.random.default_rng(6)
        b = random_mxfp4(rng, 4, 6)
        x = rng.normal(0, 1, (8, 768)).astype(np.float32)
        w, bias = g.dequant_mxfp4(torch.from_numpy(b))
        want = x.astype(np.float64) @ w.numpy().astype(np.float64).T + bias.numpy()
        cos, rel = M.compare(M.emulate_mxfp4(b, x), want)
        self.assertGreater(cos, 0.9999)
        self.assertLess(rel, 1e-2)


class ResidualSumTest(unittest.TestCase):
    """The residual cores' integer sums (layers24_gen.py's layers24_res.o), by their emulation."""

    def setUp(self):
        rng = np.random.default_rng(11)
        # outlier dims as in GPT-OSS's residual stream, and small ones
        self.h = (rng.normal(0, 1, (4, 64)) * 10 ** rng.uniform(-3, 3, (4, 64))).astype(
            np.float32
        )
        big = np.abs(self.h).max()
        self.parts = [
            (
                rng.normal(0, 1, (4, 64)) * big * 10 ** rng.uniform(-5, 0.5, (4, 64))
            ).astype(np.float32)
            for _ in range(4)
        ]

    def test_any_order_gives_the_same_bits(self):
        want = M.residual_sum(self.h, self.parts).tobytes()
        for perm in itertools.permutations(self.parts):
            self.assertEqual(M.residual_sum(self.h, perm).tobytes(), want)

    def test_error_is_the_terms_rounding_and_one_float32_rounding(self):
        got = M.residual_sum(self.h, self.parts).astype(np.float64)
        exact = self.h.astype(np.float64) + sum(
            p.astype(np.float64) for p in self.parts
        )
        grid = np.ldexp(1.0, M.sum_grid(self.h) - 127)
        bound = 2.5 * grid + np.spacing(np.abs(exact).astype(np.float32))
        self.assertTrue(np.all(np.abs(got - exact) <= bound))

    def test_growth_of_the_first_layer_fits(self):
        # the drafter's first layer: 8-dim groups grow ~1700x from the embedding
        h = np.full((1, 8), 0.05, np.float32)
        got = M.residual_sum(h, [np.full((1, 8), 0.05 * 1700 / 4, np.float32)] * 4)
        np.testing.assert_allclose(got, 0.05 * 1701, rtol=1e-6)

    def test_a_term_beyond_the_range_makes_nan(self):
        h = np.ones((1, 8), np.float32)
        got = M.residual_sum(h, [np.full((1, 8), 1e4, np.float32)] + [h] * 3)
        self.assertTrue(np.isnan(got).all())


class PlanTest(unittest.TestCase):
    def setUp(self):
        self.top = np.array([[3, 1, 7, 2]] * 4 + [[1, 9, 3, 30]] * 4)
        self.w = np.full((8, 4), 0.25)

    def test_union_in_first_use_order_with_empty_slots(self):
        ex, sc = M.plan(self.top, self.w)
        np.testing.assert_array_equal(ex, [3, 1, 7, 2, 9, 30, -1, -1])
        np.testing.assert_allclose(sc.sum(0), 1)
        np.testing.assert_array_equal(sc[6:], 0)

    def test_rows_past_nlive_are_left_out(self):
        ex, sc = M.plan(self.top, self.w, nlive=4)
        np.testing.assert_array_equal(ex, [3, 1, 7, 2])
        np.testing.assert_array_equal(sc[:, 4:], 0)

    def test_route_softmax_is_over_the_top_four(self):
        rng = np.random.default_rng(7)
        x, wr, br = (
            rng.normal(size=(8, 16)),
            rng.normal(size=(32, 16)),
            rng.normal(size=32),
        )
        top, wts = M.route(x, wr, br)
        lg = x @ wr.T + br
        np.testing.assert_array_equal(
            np.sort(top, 1), np.sort(np.argsort(-lg, 1)[:, :4], 1)
        )
        np.testing.assert_allclose(wts.sum(1), 1)

    def test_bytes_per_verify(self):
        b8, b1 = M.union_bytes(13.2)
        self.assertAlmostEqual(b1 / 1e9, 1.975, places=2)
        self.assertAlmostEqual(b8 / b1, 2.817, places=3)


class AttentionTest(unittest.TestCase):
    """The float64 8-row attention against the B1 example's torch reference
    (g.attention), on random weights at small scale."""

    def weights(self, rng):
        t = lambda *s: torch.from_numpy(
            rng.normal(0, 0.05, s).astype(np.float32)
        )  # noqa: E731
        return dict(
            wq=t(M.DQ, M.D),
            wk=t(M.DK, M.D),
            wv=t(M.DK, M.D),
            wo=t(M.D, M.DQ),
            bq=t(M.DQ),
            bk=t(M.DK),
            bv=t(M.DK),
            bo=t(M.D),
            sinks=t(M.NQ) * 20,
        )

    def check(self, layer, pos):
        rng = np.random.default_rng(pos + 100 * layer)
        a = self.weights(rng)
        ctx = torch.from_numpy(rng.normal(0, 1, (pos, M.D)).astype(np.float32))
        x = rng.normal(0, 1, (8, M.D)).astype(np.float32)
        kv = [torch.zeros(M.NKV, 0, M.DH), torch.zeros(M.NKV, 0, M.DH)]
        if pos:
            g.attention(a, layer, ctx, kv, list(range(pos)))
        cache = (kv[0].transpose(0, 1).numpy(), kv[1].transpose(0, 1).numpy())
        want = g.attention(a, layer, torch.from_numpy(x), kv, list(range(pos, pos + 8)))
        got, (k, v) = M.attention_reference(a, layer, x, cache, pos)
        cos, rel = M.compare(got, want.numpy())
        self.assertGreater(cos, 0.99999, (layer, pos))
        np.testing.assert_allclose(
            k, kv[0][:, pos:].transpose(0, 1).numpy(), rtol=1e-3, atol=1e-3
        )

    def test_full_and_sliding_layers(self):
        for layer in (0, 1):  # sliding, full
            for pos in (0, 5, 130):
                self.check(layer, pos)


if __name__ == "__main__":
    unittest.main()

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Host checks of the DFlare context reference, weights and configuration."""

import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np
from ml_dtypes import bfloat16

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths  # noqa: E402
from common.build_identity import EXAMPLES, identity_sources  # noqa: E402
from common.context_reference import rmsnorm, rope  # noqa: E402
from common.prepass import BF16DFlareReference  # noqa: E402
from dflare_weights import DFlareWeights  # noqa: E402
from selected_config import require_selected, selected_config  # noqa: E402

LAYERS, TAPS, HIDDEN = 3, 4, 256


def bf16(x):
    return np.asarray(x, np.float32).astype(bfloat16).astype(np.float32)


class FakeWeights:
    """Random DFlare tensors at a reduced hidden size. Only the target-side
    K/V projections exist, so reading the block-side ones fails."""

    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        self.config = dict(
            rms_norm_eps=1e-6,
            rope_theta=1_000_000,
            num_hidden_layers=LAYERS,
            hidden_size=HIDDEN,
        )
        self.tensors = {
            "layer_fusion_weights": rng.normal(size=(LAYERS, TAPS)),
            "hidden_norm.weight": 1 + 0.1 * rng.normal(size=HIDDEN),
        }
        for i in range(LAYERS):
            for kind in ("k", "v"):
                self.tensors[f"layers.{i}.self_attn.{kind}_proj_target.weight"] = (
                    rng.normal(size=(1024, HIDDEN)) / 16
                )
            self.tensors[f"layers.{i}.self_attn.k_norm.weight"] = 1 + 0.1 * rng.normal(
                size=128
            )
        self.tensors = {k: np.asarray(v, bfloat16) for k, v in self.tensors.items()}

    def tensor(self, name):
        return self.tensors[name]

    def layer_qk_norm(self, layer):
        return None, self.tensors[f"layers.{layer}.self_attn.k_norm.weight"]


class ReferenceTest(unittest.TestCase):
    def setUp(self):
        self.weights = FakeWeights()
        self.reference = BF16DFlareReference(self.weights)
        rng = np.random.default_rng(1)
        self.taps = bf16(rng.normal(size=(5, TAPS * HIDDEN)) * 4)

    def test_rope_theta_under_rope_parameters(self):
        # transformers 5 writes the RoPE base under rope_parameters
        nested = FakeWeights()
        theta = nested.config.pop("rope_theta")
        nested.config["rope_parameters"] = dict(rope_theta=theta, rope_type="default")
        reference = BF16DFlareReference(nested)
        positions = np.arange(len(self.taps)) + 40
        for got, want in zip(
            reference.from_features(reference.features(self.taps), positions),
            self.reference.from_features(self.reference.features(self.taps), positions),
        ):
            np.testing.assert_array_equal(got, want)

    def test_coefficients_are_bf16_softmax_rows(self):
        logits = self.weights.tensor("layer_fusion_weights").astype(np.float64)
        expected = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        got = self.reference.coefficients
        np.testing.assert_array_equal(got, bf16(got))
        np.testing.assert_allclose(got, expected, rtol=2**-8)

    def test_features_mix_taps_per_layer(self):
        features = self.reference.features(self.taps)
        self.assertEqual(features.shape, (LAYERS, len(self.taps), HIDDEN))
        taps = self.taps.reshape(len(self.taps), TAPS, HIDDEN)
        norm = self.weights.tensor("hidden_norm.weight").astype(np.float32)
        for layer in range(LAYERS):
            mixed = sum(
                self.reference.coefficients[layer, t] * taps[:, t] for t in range(TAPS)
            )
            expected = bf16(rmsnorm(bf16(mixed), norm, 1e-6))
            np.testing.assert_allclose(features[layer], expected, rtol=2**-7, atol=0)
        # Each draft layer gets its own mixture.
        self.assertFalse(np.array_equal(features[0], features[1]))

    def test_context_kv_uses_target_projections(self):
        positions = np.array([0, 3, 17, 40, 4095])
        features = self.reference.features(self.taps)
        k, v = self.reference.from_features(features, positions)
        self.assertEqual(k.shape, (LAYERS, len(positions), 1024))
        for layer in range(LAYERS):
            w = self.weights.tensors
            wk = w[f"layers.{layer}.self_attn.k_proj_target.weight"].astype(np.float32)
            wv = w[f"layers.{layer}.self_attn.v_proj_target.weight"].astype(np.float32)
            kn = w[f"layers.{layer}.self_attn.k_norm.weight"].astype(np.float32)
            key = rmsnorm((features[layer] @ wk.T).reshape(-1, 8, 128), kn, 1e-6)
            np.testing.assert_allclose(
                k[layer], rope(key, positions).reshape(-1, 1024), rtol=1e-5, atol=1e-5
            )
            np.testing.assert_allclose(
                v[layer], features[layer] @ wv.T, rtol=1e-5, atol=1e-5
            )

    def test_rejects_mismatched_positions(self):
        features = self.reference.features(self.taps)
        with self.assertRaises(ValueError):
            self.reference.from_features(features, np.arange(len(self.taps) + 1))


def write_snapshot(root, **overrides):
    config = dict(
        hidden_size=2560,
        num_hidden_layers=7,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        intermediate_size=9728,
        vocab_size=151936,
        dflash_config=dict(
            mask_token_id=151669, target_layer_ids=[1, 5, 9, 13, 17, 21, 25, 29, 33]
        ),
    )
    config.update(overrides)
    (root / "config.json").write_text(json.dumps(config))
    header = json.dumps({}).encode()
    (root / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header)


class WeightsTest(unittest.TestCase):
    def test_tap_slots_follow_target_layer_ids(self):
        with tempfile.TemporaryDirectory() as d:
            write_snapshot(Path(d))
            weights = DFlareWeights(snapshot=d)
            self.assertEqual(weights.tap_slots, [2, 6, 10, 14, 18, 22, 26, 30, 34])
            self.assertEqual(weights.mask_token_id, 151669)

    def test_rejects_dflash_geometry(self):
        with tempfile.TemporaryDirectory() as d:
            write_snapshot(Path(d), num_hidden_layers=5)
            with self.assertRaises(ValueError):
                DFlareWeights(snapshot=d)

    def test_rejects_other_tap_counts(self):
        with tempfile.TemporaryDirectory() as d:
            write_snapshot(
                Path(d),
                dflash_config=dict(
                    mask_token_id=151669, target_layer_ids=[1, 9, 17, 25, 33]
                ),
            )
            with self.assertRaises(ValueError):
                DFlareWeights(snapshot=d)


class ConfigTest(unittest.TestCase):
    def test_capacity_holds_a_block(self):
        from dataclasses import replace

        config = selected_config("target", 24)
        with self.assertRaisesRegex(ValueError, "at least one block"):
            replace(config, capacity=16)
        self.assertEqual(replace(config, capacity=32).build_length, 9)

    def test_selected_drafter_has_seven_layers(self):
        for block in (8, 16, 24):
            self.assertEqual(selected_config("drafter", block).layers, 7)
            self.assertEqual(selected_config("target", block).layers, 36)

    def test_rejects_five_layer_drafter(self):
        from dataclasses import replace

        five = replace(selected_config("drafter", 16), layers=5)
        with self.assertRaises(ValueError):
            require_selected(five, "drafter")
        require_selected(selected_config("drafter", 16), "drafter")


class BuildIdentityTest(unittest.TestCase):
    """Builds reuse Qwen3-4B's sources, so their identities must cover both
    directories."""

    def names(self, kind):
        return {
            str(p.relative_to(EXAMPLES))
            for p in identity_sources(kind, paths.MODEL_DIRS)
            if p.is_file()
        }

    def test_decoder_covers_overrides_and_inherited_graph(self):
        names = self.names("decoder")
        for name in (
            "qwen3_4b_dflare/selected_config.py",
            "qwen3_4b_dflare/build_target.py",
            "qwen3_4b/batch_graph.py",
            "qwen3_4b/target_config.py",
            "qwen3_4b/selected_config.py",
        ):
            self.assertIn("llms/dflash/" + name, names)

    def test_baseline_covers_the_inherited_builder(self):
        names = self.names("baseline")
        self.assertIn("llms/dflash/qwen3_4b/build_baseline.py", names)
        self.assertIn("llms/dflash/qwen3_4b_dflare/build_baseline.py", names)

    def test_prepass_covers_this_builder(self):
        self.assertIn(
            "llms/dflash/qwen3_4b_dflare/build_bfp_prepass.py", self.names("prepass")
        )


if __name__ == "__main__":
    unittest.main()

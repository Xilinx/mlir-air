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
from draft_weights import DraftWeights  # noqa: E402
import model_spec  # noqa: E402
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
        hidden_size=4096,
        num_hidden_layers=7,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        intermediate_size=12288,
        vocab_size=151936,
        rms_norm_eps=1e-6,
        rope_theta=1000000,
        block_size=16,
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
            weights = DraftWeights(snapshot=d)
            self.assertEqual(weights.tap_slots, [2, 6, 10, 14, 18, 22, 26, 30, 34])
            self.assertEqual(weights.mask_token_id, 151669)

    def test_rope_theta_under_rope_parameters(self):
        # transformers 5 writes the RoPE base under rope_parameters
        for theta, ok in ((1000000, True), (10000, False)):
            with self.subTest(theta=theta), tempfile.TemporaryDirectory() as d:
                write_snapshot(
                    Path(d),
                    rope_theta=None,
                    rope_parameters=dict(rope_theta=theta, rope_type="default"),
                )
                if ok:
                    self.assertEqual(DraftWeights(snapshot=d).mask_token_id, 151669)
                else:
                    with self.assertRaises(ValueError):
                        DraftWeights(snapshot=d)

    def test_rejects_dflash_geometry(self):
        with tempfile.TemporaryDirectory() as d:
            write_snapshot(Path(d), num_hidden_layers=5)
            with self.assertRaises(ValueError):
                DraftWeights(snapshot=d)

    def test_rejects_other_tap_counts(self):
        with tempfile.TemporaryDirectory() as d:
            write_snapshot(
                Path(d),
                dflash_config=dict(
                    mask_token_id=151669, target_layer_ids=[1, 9, 17, 25, 33]
                ),
            )
            with self.assertRaises(ValueError):
                DraftWeights(snapshot=d)

    def test_rejects_other_mask_token(self):
        with tempfile.TemporaryDirectory() as d:
            write_snapshot(
                Path(d),
                dflash_config=dict(
                    mask_token_id=0, target_layer_ids=list(model_spec.TAP_LAYERS)
                ),
            )
            with self.assertRaises(ValueError):
                DraftWeights(snapshot=d)

    def test_spec_selects_the_dflare_drafter(self):
        self.assertEqual(model_spec.DRAFT_LAYERS, 7)
        self.assertEqual(model_spec.DRAFT_ID, "AngelSlim/Qwen3-8b-dflare")
        self.assertEqual(model_spec.TARGET_LAYERS, 36)
        self.assertEqual(model_spec.TARGET_ID, "Qwen/Qwen3-8B")


class PrepareWeightsTest(unittest.TestCase):
    def test_scripts_fall_back_to_the_base_example(self):
        from common.prepare_weights_8b import _script

        with tempfile.TemporaryDirectory() as here, tempfile.TemporaryDirectory() as base:
            (Path(here) / "prepare_draft.py").touch()
            self.assertEqual(
                _script("prepare_draft.py", here, base), Path(here) / "prepare_draft.py"
            )
            self.assertEqual(
                _script("prepare_target.py", here, base),
                Path(base) / "prepare_target.py",
            )
            # Without a base example a missing script stays in model_dir, so
            # running it fails with that path.
            self.assertEqual(
                _script("prepare_target.py", here, None),
                Path(here) / "prepare_target.py",
            )

    def test_this_example_overrides_only_the_drafter_script(self):
        here = Path(paths.HERE)
        for name in ("prepare_target.py", "prefill_weights.py"):
            self.assertFalse((here / name).exists(), name)
            self.assertTrue((paths.BASE / name).is_file(), name)
        self.assertTrue((here / "prepare_draft.py").is_file())


class PromptStateIdentityTest(unittest.TestCase):
    """Saved prompt states are reused while their identity matches, so it must
    change with every input of the NPU prefill that produced them."""

    def identity(self, weights_manifest):
        import benchmark_data
        from unittest import mock

        with tempfile.TemporaryDirectory() as artifacts, tempfile.TemporaryDirectory() as cache:
            (Path(artifacts) / "manifest.json").write_text('{"entries": {}}')
            (Path(artifacts) / "dflash_prefill_config.json").write_text("{}")
            (Path(cache) / "manifest.json").write_text(weights_manifest)
            with mock.patch.dict("os.environ", {"DFLASH_PREFILL_WEIGHTS": cache}):
                return benchmark_data.preparation_identity(artifacts)

    def test_prefill_weight_cache_is_part_of_the_identity(self):
        self.assertNotEqual(
            self.identity('{"model_sha256": "a"}'),
            self.identity('{"model_sha256": "b"}'),
        )

    def test_sources_cover_the_inherited_prefill(self):
        sources = self.identity("{}")["source_sha256"]
        for name in (
            "qwen3_4b/qwen3_4b_prefill.py",
            "qwen3_4b/qwen3_4b_weights.py",
            "qwen3_8b_q4nx/qwen3_8b_q4nx_prefill.py",
            "dflash/qwen3_8b/npu_prefill.py",
        ):
            self.assertIn(name, sources)

    def test_taps_are_part_of_the_identity(self):
        self.assertEqual(
            self.identity("{}")["tap_slots"], [2, 6, 10, 14, 18, 22, 26, 30, 34]
        )


class ConfigTest(unittest.TestCase):
    def test_selected_drafter_has_seven_layers(self):
        for block in (8, 16):
            self.assertEqual(selected_config("drafter", block).layers, 7)
            self.assertEqual(selected_config("target", block).layers, 36)

    def test_rejects_five_layer_drafter(self):
        from dataclasses import replace

        five = replace(selected_config("drafter", 16), layers=5)
        with self.assertRaises(ValueError):
            require_selected(five, "drafter")
        require_selected(selected_config("drafter", 16), "drafter")


class BuildIdentityTest(unittest.TestCase):
    """Builds reuse Qwen3-8B's sources, so their identities must cover both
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
            "qwen3_8b_dflare/model_spec.py",
            "qwen3_8b_dflare/build_target.py",
            "qwen3_8b/model_spec.py",
            "qwen3_8b/target_config.py",
            "qwen3_8b/selected_config.py",
        ):
            self.assertIn("llms/dflash/" + name, names)

    def test_baseline_covers_the_inherited_builder(self):
        names = self.names("baseline")
        self.assertIn("llms/dflash/qwen3_8b/build_baseline.py", names)
        self.assertIn("llms/dflash/qwen3_8b_dflare/build_baseline.py", names)

    def test_prepass_covers_this_builder(self):
        self.assertIn(
            "llms/dflash/qwen3_8b_dflare/build_bfp_prepass.py", self.names("prepass")
        )


if __name__ == "__main__":
    unittest.main()

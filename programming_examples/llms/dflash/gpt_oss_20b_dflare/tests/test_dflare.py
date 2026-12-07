# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Host checks of the DFlare overrides: the drafter's checkpoint checks, its
revision and caches, and that the DFlash example's modules pick them up."""

import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths  # noqa: E402
import draft_runtime  # noqa: E402
import drafter_torch  # noqa: E402
from draft_weights import DraftWeights  # noqa: E402
import model_paths  # noqa: E402
import model_spec  # noqa: E402
import provenance  # noqa: E402


def write_snapshot(root, taps, mask):
    config = dict(
        num_hidden_layers=8,
        hidden_size=2880,
        head_dim=64,
        num_attention_heads=64,
        num_key_value_heads=8,
        intermediate_size=7680,
        block_size=8,
        dflash_config=dict(mask_token_id=mask, target_layer_ids=list(taps)),
    )
    (root / "config.json").write_text(json.dumps(config))
    header = json.dumps({}).encode()
    (root / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header)


class OverrideTest(unittest.TestCase):
    def test_modules_come_from_the_right_directories(self):
        self.assertEqual(Path(model_spec.__file__).parent, paths.HERE)
        self.assertEqual(Path(model_paths.__file__).parent, paths.HERE)
        self.assertEqual(Path(draft_runtime.__file__).parent, paths.BASE)
        self.assertEqual(paths.MODEL_DIRS, (paths.HERE, paths.BASE))

    def test_drafter_fields(self):
        self.assertEqual(model_spec.DRAFT_ARCH, "dflare")
        self.assertEqual(len(model_spec.TAP_LAYERS), 7)
        self.assertEqual(model_spec.TARGET_DEPTH, 24)
        self.assertEqual(model_spec.EOS_IDS, (200002, 199999, 200012))
        self.assertEqual(DraftWeights.arch, "dflare")

    def test_revision_and_caches(self):
        self.assertEqual(model_paths.DRAFT_MODEL, "AngelSlim/Gpt-oss-20b-dflare")
        self.assertEqual(
            drafter_torch.REVISIONS[model_paths.DRAFT_MODEL], model_paths.DRAFT_REVISION
        )
        with mock.patch.dict(os.environ, {"DFLARE_DRAFT_SNAPSHOT": "/snap"}):
            self.assertEqual(model_paths.default_draft_snapshot(), Path("/snap"))
        with mock.patch.dict(os.environ, {"DFLASH_CACHE_DIR": "/x"}):
            self.assertEqual(model_paths.default_draft_cache(), Path("/x/draft/dflare"))
            # the target's caches are the DFlash example's
            self.assertEqual(model_paths.default_target_cache(), Path("/x/layers24"))

    def test_records_its_own_sources(self):
        names = provenance.runtime_identity()["source_sha256"]
        self.assertIn("gpt_oss_20b_dflare/model_spec.py", names)
        self.assertIn("gpt_oss_20b/target_runtime.py", names)
        self.assertEqual(
            provenance.runtime_identity()["model_revisions"]["drafter"],
            model_paths.DRAFT_REVISION,
        )


class WeightsTest(unittest.TestCase):
    def test_dflare_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            write_snapshot(Path(d), model_spec.TAP_LAYERS, 200019)
            w = DraftWeights(snapshot=d)
            self.assertEqual(w.tap_slots, [2, 5, 8, 13, 16, 19, 22])
            self.assertEqual(w.mask_token_id, 200019)

    def test_rejects_the_dflash_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            write_snapshot(Path(d), (1, 6, 11, 16, 21), 200000)
            with self.assertRaises(ValueError):
                DraftWeights(snapshot=d)

    def test_build_must_be_dflare(self):
        with tempfile.TemporaryDirectory() as d:
            made = dict(status="compiled", backend="npu", arch="dflare")
            (Path(d) / "manifest.json").write_text(json.dumps(made))
            self.assertEqual(draft_runtime.read_build(d)["arch"], "dflare")
            made["arch"] = "dflash"
            (Path(d) / "manifest.json").write_text(json.dumps(made))
            with self.assertRaisesRegex(RuntimeError, "dflash"):
                draft_runtime.read_build(d)


if __name__ == "__main__":
    unittest.main()

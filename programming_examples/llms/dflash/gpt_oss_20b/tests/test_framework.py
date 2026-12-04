# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Host checks of the example's side of the shared DFlash code: pinned
revisions, the drafter checkpoint checks, the drafter backend selection, the
target's cache and tap layouts, and the torch drafter's context rollback.
No NPU, no weights."""

import json
import os
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import paths  # noqa: E402
import draft_runtime  # noqa: E402
import drafter_torch  # noqa: E402
from draft_weights import DraftWeights  # noqa: E402
from dflash_model import MODEL, require_selected  # noqa: E402
import model_paths  # noqa: E402
import model_spec  # noqa: E402
import provenance  # noqa: E402
import target_runtime  # noqa: E402

D = model_spec.HIDDEN


def write_snapshot(root, **overrides):
    config = dict(
        num_hidden_layers=8,
        hidden_size=2880,
        head_dim=64,
        num_attention_heads=64,
        num_key_value_heads=8,
        intermediate_size=7680,
        block_size=8,
        dflash_config=dict(
            mask_token_id=model_spec.MASK_TOKEN_ID,
            target_layer_ids=list(model_spec.TAP_LAYERS),
        ),
    )
    config.update(overrides)
    (root / "config.json").write_text(json.dumps(config))
    header = json.dumps({}).encode()
    (root / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header)


class PinsTest(unittest.TestCase):
    def test_target_revision_is_the_b1_examples(self):
        import model_b8  # noqa: F401
        import gpt_oss_20b_q4nx_weights as g

        self.assertEqual(model_paths.TARGET_REPO, g.FLM_REPO)
        self.assertEqual(model_paths.TARGET_REVISION, g.FLM_REVISION)

    def test_drafter_revisions_agree(self):
        revisions = drafter_torch.REVISIONS
        self.assertEqual(revisions[model_paths.DRAFT_MODEL], model_paths.DRAFT_REVISION)
        self.assertEqual(
            revisions[model_paths.TOKENIZER_MODEL], model_paths.TOKENIZER_REVISION
        )

    def test_chat_date_is_pinned(self):
        tok = SimpleNamespace(
            chat_template='{{- "Current date: " + strftime_now("%Y-%m-%d") }}'
        )
        model_paths.pin_chat_date(tok, "2025-08-05")
        self.assertEqual(tok.chat_template, '{{- "Current date: " + "2025-08-05" }}')
        with self.assertRaises(ValueError):
            model_paths.pin_chat_date(SimpleNamespace(chat_template="{{ x }}"))

    def test_caches_follow_the_cache_root(self):
        with mock.patch.dict(os.environ, {"GPT_OSS_DFLASH_CACHE": "/x"}):
            self.assertEqual(model_paths.default_target_cache(), Path("/x/layers24"))
            self.assertEqual(
                model_paths.default_draft_cache(),
                Path("/x/draft") / model_spec.DRAFT_ARCH,
            )


class DraftWeightsTest(unittest.TestCase):
    def test_taps_and_mask_follow_the_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            write_snapshot(Path(d))
            w = DraftWeights(snapshot=d)
            self.assertEqual(w.tap_slots, [t + 1 for t in model_spec.TAP_LAYERS])
            self.assertEqual(w.mask_token_id, model_spec.MASK_TOKEN_ID)
            self.assertEqual(w.arch, model_spec.DRAFT_ARCH)

    def test_rejects_another_drafter(self):
        for overrides in (
            dict(num_hidden_layers=5),
            dict(intermediate_size=6144),
            dict(block_size=16),
            dict(dflash_config=dict(mask_token_id=1, target_layer_ids=[1])),
        ):
            with tempfile.TemporaryDirectory() as d:
                write_snapshot(Path(d), **overrides)
                with self.assertRaises(ValueError):
                    DraftWeights(snapshot=d)

    def test_shared_embedding_shape(self):
        with tempfile.TemporaryDirectory() as d:
            write_snapshot(Path(d))
            with self.assertRaises(ValueError):
                DraftWeights(snapshot=d, shared_embedding=np.zeros((4, D), bfloat16))


class BackendTest(unittest.TestCase):
    """A missing NPU drafter fails; the iGPU stand-in only loads when chosen."""

    def build(self, d, backend):
        with mock.patch.dict(os.environ, {draft_runtime.SELECT: backend}):
            if backend == draft_runtime.STANDIN:
                draft_runtime.build(d)
            else:
                (Path(d) / "manifest.json").write_text(
                    json.dumps(
                        dict(
                            status="compiled",
                            backend=backend,
                            arch=model_spec.DRAFT_ARCH,
                        )
                    )
                )

    def test_no_build(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(RuntimeError, "make compile"):
                draft_runtime.read_build(d)

    def test_standin_build_needs_the_selection(self):
        with tempfile.TemporaryDirectory() as d:
            self.build(d, draft_runtime.STANDIN)
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop(draft_runtime.SELECT, None)
                with self.assertRaisesRegex(RuntimeError, "stand-in"):
                    draft_runtime.read_build(d)
            with mock.patch.dict(
                os.environ, {draft_runtime.SELECT: draft_runtime.STANDIN}
            ):
                made = draft_runtime.read_build(d)
            self.assertEqual(made["backend"], draft_runtime.STANDIN)

    def test_npu_build_needs_npu(self):
        with tempfile.TemporaryDirectory() as d:
            self.build(d, draft_runtime.NPU)
            with mock.patch.dict(
                os.environ, {draft_runtime.SELECT: draft_runtime.STANDIN}
            ):
                with self.assertRaises(RuntimeError):
                    draft_runtime.read_build(d)

    def test_other_arch_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "manifest.json").write_text(
                json.dumps(dict(status="compiled", backend="npu", arch="other"))
            )
            with mock.patch.dict(os.environ, {draft_runtime.SELECT: "npu"}):
                with self.assertRaisesRegex(RuntimeError, "other"):
                    draft_runtime.read_build(d)

    def test_missing_npu_drafter_is_an_error(self):
        with mock.patch.dict(sys.modules, {"drafter_npu": None}):
            with self.assertRaisesRegex(RuntimeError, "not in this checkout"):
                draft_runtime.npu_modules()

    def test_unknown_selection(self):
        with mock.patch.dict(os.environ, {draft_runtime.SELECT: "cpu"}):
            with self.assertRaises(ValueError):
                draft_runtime.selected_backend()

    def test_npu_prepass_passes_rows_through(self):
        taps = np.arange(3 * len(model_spec.TAP_LAYERS) * 4, dtype=np.float32)
        taps = taps.reshape(3, -1)
        _, per, pos = draft_runtime.NpuContextPrepass().run(taps, [5, 6, 7])
        self.assertEqual(len(per), len(model_spec.TAP_LAYERS))
        np.testing.assert_array_equal(per[1], taps[:, 4:8])
        np.testing.assert_array_equal(pos, [5, 6, 7])


class SelectionTest(unittest.TestCase):
    def config(self, **k):
        base = dict(
            role="target",
            batch=8,
            capacity=model_spec.CAPACITY,
            layers=model_spec.TARGET_DEPTH,
            causal=True,
        )
        return SimpleNamespace(**dict(base, **k))

    def test_target_and_drafter(self):
        require_selected(self.config(), "target")
        require_selected(
            self.config(role="drafter", layers=model_spec.DRAFT_LAYERS, causal=False),
            "drafter",
        )
        for bad in (dict(batch=16), dict(capacity=2048), dict(layers=12)):
            with self.assertRaises(ValueError):
                require_selected(self.config(**bad), "target")

    def test_model(self):
        self.assertEqual(MODEL.eos_ids, model_spec.EOS_IDS)
        self.assertFalse(MODEL.cpu_prefill)


class FakeFused24:
    """Fused24's cache and taps in host memory: a verify at P writes rows
    P .. P + 7 of every layer's K and V; layer l's output row t is
    ids[t] + l, its K the position and its V the token (exact in BF16)."""

    def __init__(self, layers=24, cap=64):
        self.k = np.zeros((layers, cap, 8, 64), np.float32)
        self.v = np.zeros_like(self.k)
        self.layers = layers
        self.calls = []

    def seed(self, kv):
        self.k[:] = self.v[:] = 0
        for l, (k, v) in enumerate(kv):
            self.k[l, : len(k)], self.v[l, : len(v)] = k, v

    def read_kv(self, l, n):
        return self.k[l, :n].copy(), self.v[l, :n].copy()

    def forward(self, ids, P, taps=(), logits=True):
        self.calls.append((list(ids), P, logits))
        for l in range(self.layers):
            self.k[l, P : P + 8] = np.arange(P, P + 8)[:, None, None]
            self.v[l, P : P + 8] = np.asarray(ids, np.float32)[:, None, None]
        out = {
            l: np.asarray(ids, np.float64)[:, None] + l + np.zeros((8, D)) for l in taps
        }
        lg = np.zeros((8, 16), np.float32)
        lg[np.arange(8), (np.asarray(ids) + 1) % 16] = 1
        return (lg if logits else None), out


def fake_target(cap=64):
    t = object.__new__(target_runtime.GptOssTarget)
    t.verify_pass = FakeFused24(cap=cap)
    t.batch, t.capacity, t.layers = 8, cap, 24
    t.tap_layers = list(model_spec.TAP_LAYERS)
    t.holds, t._taps = None, None
    return t


class TargetTest(unittest.TestCase):
    def test_prefill_taps_kv_and_first_token(self):
        t = fake_target()
        ids = list(range(3, 14))  # 11 tokens: two dispatches, the last padded
        first, k, v, taps = t.prefill(ids)
        calls = t.verify_pass.calls
        self.assertEqual([c[1] for c in calls], [0, 8])
        self.assertEqual(calls[1][0], ids[8:] + [ids[-1]] * 5)
        self.assertEqual([c[2] for c in calls], [False, True])
        self.assertEqual(first, (ids[-1] + 1) % 16)
        self.assertEqual(k.shape, (24, 11, 512))
        np.testing.assert_array_equal(k[5, :, 0].astype(np.float32), np.arange(11))
        np.testing.assert_array_equal(v[7, :, 3].astype(np.float32), ids)
        self.assertEqual(taps.shape, (11, len(t.tap_layers) * D))
        per = taps.reshape(11, len(t.tap_layers), D)
        for i, l in enumerate(t.tap_layers):
            np.testing.assert_array_equal(per[:, i, 0], np.asarray(ids) + l)
        # the cache holds this prompt: seeding it again is free
        t.verify_pass.k[:] = -1
        t.seed_kv(k, v, 11)
        self.assertTrue((t.verify_pass.k == -1).all())

    def test_seed_and_read_round_trip(self):
        t = fake_target()
        rng = np.random.default_rng(0)
        k = rng.normal(size=(24, 20, 512)).astype(bfloat16)
        v = rng.normal(size=(24, 20, 512)).astype(bfloat16)
        t.seed_kv(k, v, 13)
        kv = t.read_kv(13)
        self.assertEqual(kv.shape, (24, 2, 13, 512))
        np.testing.assert_array_equal(kv[:, 0], k[:, :13].view(np.uint16))
        np.testing.assert_array_equal(kv[:, 1], v[:, :13].view(np.uint16))
        with self.assertRaises(ValueError):
            t.seed_kv(k, v, t.capacity - 7)

    def test_verify_rows_and_taps(self):
        t = fake_target()
        block = list(range(20, 28))
        got = t.verify(block, 9)
        self.assertEqual(got.logits.shape, (8, 16))
        h = t.hidden([t.tap_layers[0] + 1, t.tap_layers[-1] + 1])
        self.assertEqual(h.shape, (2, 8, D))
        self.assertEqual(h.dtype, np.uint16)
        np.testing.assert_array_equal(
            h[1, :, 0].view(bfloat16).astype(np.float32),
            np.asarray(block) + t.tap_layers[-1],
        )
        # a rejected row is rewritten by the next verify, which starts there
        t.verify(list(range(40, 48)), 11)
        kv = t.read_kv(19).view(bfloat16).astype(np.float32)
        np.testing.assert_array_equal(kv[0, 1, 9:19, 0], [20, 21] + list(range(40, 48)))
        with self.assertRaises(ValueError):
            t.verify(block, t.capacity - 7)


class TorchContextTest(unittest.TestCase):
    """The torch drafter's context: appending at a position replaces the rows
    from there on, as DFlash's decoder interface requires."""

    def drafter(self):
        d = object.__new__(drafter_torch.Drafter)
        d.L = 2
        d.reset()
        return d

    def rows(self, start, n):
        r = torch.arange(start, start + n, dtype=torch.float32).view(1, 1, n, 1)
        return [r, r + 100], [r * 2, r * 2 + 100]

    def test_append_replaces_from_position(self):
        d = self.drafter()
        d.append(*self.rows(0, 5), 0)
        d.append(*self.rows(50, 3), 3)
        self.assertEqual(d.context_length(), 6)
        self.assertEqual(d.kc[1].flatten().tolist(), [100, 101, 102, 150, 151, 152])
        self.assertEqual(d.vc[0].flatten().tolist(), [0, 2, 4, 100, 102, 104])
        with self.assertRaises(ValueError):
            d.append(*self.rows(0, 1), 9)
        d.append(*self.rows(7, 2), 0)
        self.assertEqual(d.context_length(), 2)


class WeightCacheTest(unittest.TestCase):
    """layers24.weight_cache: packed once, repacked when what it was made
    from changes, an unrecorded cache kept only if it repacks identically."""

    def test_records_and_rebuilds(self):
        import layers24

        calls = []

        def maker(name, value):
            return lambda: calls.append(name) or np.full(4, value, np.int32)

        makers = {"a": maker("a", 1), "b": maker("b", 2)}
        quiet = dict(log=lambda *_: None)
        with tempfile.TemporaryDirectory() as d:
            got = layers24.weight_cache(d, {"v": 1}, makers, "a", **quiet)
            self.assertEqual(calls, ["a", "b"])
            self.assertEqual(int(got["b"][0]), 2)
            layers24.weight_cache(d, {"v": 1}, makers, "a", **quiet)
            self.assertEqual(calls, ["a", "b"])
            layers24.weight_cache(d, {"v": 2}, makers, "a", **quiet)
            self.assertEqual(calls, ["a", "b"] * 2)
            # unrecorded but identical: kept after one probe, then recorded
            (Path(d) / "manifest.json").unlink()
            layers24.weight_cache(d, {"v": 2}, makers, "a", **quiet)
            self.assertEqual(calls[4:], ["a"])
            self.assertTrue((Path(d) / "manifest.json").is_file())
            # unrecorded and different: repacked
            (Path(d) / "manifest.json").unlink()
            np.save(Path(d) / "a.npy", np.zeros(4, np.int32))
            got = layers24.weight_cache(d, {"v": 2}, makers, "a", **quiet)
            self.assertEqual(calls[5:], ["a", "a", "b"])
            self.assertEqual(int(got["a"][0]), 1)


class DraftSourceTest(unittest.TestCase):
    """prepare_draft.source: what the NPU drafter's packed cache records."""

    def test_pinned_snapshot_and_a_local_one(self):
        import prepare_draft

        arch = model_spec.DRAFT_ARCH
        repo = prepare_draft.DRAFTERS[arch]
        pinned = prepare_draft.source(arch)
        self.assertEqual(pinned["revision"], drafter_torch.REVISIONS[repo])
        with tempfile.TemporaryDirectory() as d:
            hub = Path(d) / ("models--" + repo.replace("/", "--")) / "snapshots"
            self.assertEqual(
                prepare_draft.source(arch, hub / pinned["revision"]), pinned
            )
            local = Path(d) / "local"
            local.mkdir()
            for name in ("config.json", "model.safetensors"):
                (local / name).write_text("{}")
            made = prepare_draft.source(arch, local)
            self.assertNotEqual(made, pinned)
            self.assertEqual(prepare_draft.source(arch, local), made)
            (local / "model.safetensors").write_text("{} ")
            self.assertNotEqual(prepare_draft.source(arch, local), made)


class StampTest(unittest.TestCase):
    """A program's build stamp covers the kernels it links and what they
    include, not every kernel in kernels/."""

    def test_kernel_sources(self):
        import verify_b8

        text = 'attributes {link_with = "layers24_res.o"} {link_with = "q41_b8.o"}'
        names = {f.name for f in verify_b8.kernel_sources(text)}
        self.assertEqual(names, {"layers24_res.cc", "q41_b8.cc", "b8_common.h"})
        everything = {f.name for f in verify_b8.kernel_sources('link_with = "x.o"')}
        self.assertIn("layers24_res.cc", everything)
        self.assertGreater(len(everything), len(names))


class ProvenanceTest(unittest.TestCase):
    def test_identity_names_existing_sources(self):
        for engine in ("dflash", "b1"):
            identity = provenance.runtime_identity(engine)
            self.assertIn("target", identity["model_revisions"])
        self.assertEqual(
            provenance.runtime_identity()["drafter"]["arch"], model_spec.DRAFT_ARCH
        )

    def test_perf_model_names(self):
        name = f"gpt_oss_20b_{model_spec.DRAFT_ARCH}_b8"
        for lit in ("run_npu2_profile.lit", "run_npu2_verify.lit"):
            text = (paths.HERE / lit).read_text()
            self.assertIn(f"PERF_MODEL: {name}", text)


if __name__ == "__main__":
    unittest.main()

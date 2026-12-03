# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The adapter opt-ins for a checkpoint that ships its own Python model and no
tokenizer (openelm_1b_q4nx), and the affine dequant map, without weights or
an NPU."""

import importlib
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import verify_runner  # noqa: E402  (publishes air_examples)
import accuracy  # noqa: E402

try:
    import torch
except ImportError:  # the host suite may run without torch
    torch = None


def _adapter(model):
    return importlib.import_module(f"air_examples.llms.{model}.verify_adapter")


class OptInTest(unittest.TestCase):
    def test_openelm_opts_in(self):
        a = _adapter("openelm_1b_q4nx")
        self.assertTrue(verify_runner.trust_remote_code(a))
        c = a.build_config()
        self.assertEqual((c.n_layers, c.n_heads, c.hidden_dim), (28, 32, 8192))
        # the pin of the reference environment setup_reference_envs.py makes
        self.assertEqual(a.REFERENCE_TRANSFORMERS, "4.39.3")
        with mock.patch(
            "air_examples.llms.shared.affine_verify.pinned_snapshot",
            return_value="/tok",
        ) as snap:
            self.assertEqual(verify_runner.tokenizer_name(a, "/ckpt"), "/tok")
        repo, revision, patterns = snap.call_args.args
        self.assertEqual(repo, "NousResearch/Llama-2-7b-hf")
        self.assertIn("tokenizer*", patterns)

    def test_openelm_reference_python_is_required(self):
        a = _adapter("openelm_1b_q4nx")
        env = dict(os.environ)
        env.pop("AIR_OPENELM_REFERENCE_PYTHON", None)
        with mock.patch.dict(os.environ, env, clear=True):
            with self.assertRaises(SystemExit):
                verify_runner.reference_python(a)
        with mock.patch.dict(os.environ, {"AIR_OPENELM_REFERENCE_PYTHON": "/ref/py"}):
            self.assertEqual(verify_runner.reference_python(a), "/ref/py")

    def test_openelm_dequant_trusts_remote_code(self):
        a = _adapter("openelm_1b_q4nx")
        with mock.patch(
            "air_examples.llms.shared.affine_verify.build_dequant_hf_model"
        ) as build:
            a.build_dequant_hf_model("m", "ref", None)
        self.assertTrue(build.call_args.kwargs.get("trust_remote_code"))

    def test_other_affine_models_do_not(self):
        a = _adapter("granite33_2b_q4nx")
        self.assertFalse(verify_runner.trust_remote_code(a))
        self.assertEqual(verify_runner.tokenizer_name(a, "x/y"), "x/y")
        self.assertEqual(verify_runner.reference_python(a), sys.executable)
        verify_runner.check_reference_env(a)  # no pin, no check
        with mock.patch(
            "air_examples.llms.shared.affine_verify.build_dequant_hf_model"
        ) as build:
            a.build_dequant_hf_model("m", "ref", None)
        self.assertFalse(build.call_args.kwargs.get("trust_remote_code", False))

    def test_reference_env_pin_is_checked(self):
        fake = SimpleNamespace(__version__="4.39.3")
        with mock.patch.dict(sys.modules, {"transformers": fake}):
            with self.assertRaises(SystemExit):
                verify_runner.check_reference_env(
                    SimpleNamespace(REFERENCE_TRANSFORMERS="0.0.1")
                )
            verify_runner.check_reference_env(
                SimpleNamespace(REFERENCE_TRANSFORMERS="4.39.3")
            )

    def test_reference_is_not_built_in_the_wrong_environment(self):
        # Every gate phase and diagnosis build the reference through
        # build_hf_reference; the pin is checked before anything is loaded.
        pinned = SimpleNamespace(
            REFERENCE_TRANSFORMERS="0.0.1",
            build_hf_model=mock.Mock(),
        )
        fake = SimpleNamespace(__version__="4.39.3")
        with mock.patch.dict(sys.modules, {"transformers": fake}):
            with self.assertRaises(SystemExit):
                verify_runner.build_hf_reference(pinned, "m", "ref", None, 8, True)
        pinned.build_hf_model.assert_not_called()


class FingerprintTest(unittest.TestCase):
    META = {"weights": {"r": "abc"}, "reference_sha256": "123"}

    def test_own_tokenizer_keeps_the_key_it_had(self):
        # Without an adapter-named tokenizer the key is computed as before, so
        # existing base files stay valid.
        keys = ("weights", "hook_sha256", "reference_sha256")
        old = accuracy.hashlib.sha256(
            accuracy.json.dumps(
                {k: self.META.get(k) for k in keys}, sort_keys=True
            ).encode()
        ).hexdigest()[:8]
        self.assertEqual(accuracy.reference_fingerprint(dict(self.META)), old)

    def test_named_tokenizer_is_part_of_the_key(self):
        a = accuracy.reference_fingerprint({**self.META, "tokenizer_revision": "t1"})
        b = accuracy.reference_fingerprint({**self.META, "tokenizer_revision": "t2"})
        self.assertNotEqual(a, b)
        self.assertNotEqual(a, accuracy.reference_fingerprint(dict(self.META)))


class DequantMapTest(unittest.TestCase):
    """dequant_weights on a stand-in for the canonical Q4 tensors."""

    def test_replaces_the_q4_matrices_only(self):
        from air_examples.llms.shared.affine_verify import dequant_weights

        values = {"a.qkv_proj.weight": np.arange(6.0), "b.proj_2.weight": -np.ones(4)}
        q4 = SimpleNamespace(
            entries={
                "a.qkv_proj.weight": {"kind": "affine_q4_g32"},
                "transformer.token_embeddings.weight": {"kind": "bf16"},
                "a.attn_norm.weight": {"kind": "bf16"},
                "b.proj_2.weight": {"kind": "affine_q4_g32"},
            },
            dequant=lambda name: values[name],
        )
        got = dict(dequant_weights(q4))
        self.assertEqual(set(got), set(values))
        np.testing.assert_array_equal(
            got["a.qkv_proj.weight"]((3, 2)), np.arange(6.0).reshape(3, 2)
        )
        np.testing.assert_array_equal(got["b.proj_2.weight"]((2, 2)), -np.ones((2, 2)))


@unittest.skipIf(torch is None, "needs torch")
class LogitsToKeepTest(unittest.TestCase):
    def test_forward_without_the_argument_keeps_the_last_rows(self):
        class Old(torch.nn.Module):
            def forward(self, ids, use_cache=False):
                n = ids.shape[1]
                return SimpleNamespace(logits=torch.arange(n).view(1, n, 1))

        model = accuracy.accept_logits_to_keep(Old())
        out = model(torch.zeros(1, 5), use_cache=False, logits_to_keep=2)
        self.assertEqual(out.logits.flatten().tolist(), [3, 4])
        self.assertEqual(model(torch.zeros(1, 3)).logits.flatten().tolist(), [0, 1, 2])

    def test_forward_with_the_argument_is_unchanged(self):
        class New(torch.nn.Module):
            def forward(self, ids, logits_to_keep=0):
                return ids

        m = accuracy.accept_logits_to_keep(New())
        self.assertNotIn("forward", vars(m))


if __name__ == "__main__":
    unittest.main()

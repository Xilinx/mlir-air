# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The tensor map behind GPT-OSS-20B's `ACC_REF=dequant` reference and the
host LM head of its prefill path, on a stand-in bundle (no weights, no NPU)."""

import importlib
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import torch
except ImportError:  # the host suite may run without torch
    torch = None

import verify_runner  # noqa: E402,F401  (publishes air_examples)
from dequant_reference import LM_HEAD  # noqa: E402

_KEYS = ("wq", "wk", "wv", "wo")
# the GptOssQ4nx.attn() key each HF projection must read
_SOURCE = {"q_proj": "wq", "k_proj": "wk", "v_proj": "wv", "o_proj": "wo"}


class FakeGptOssBundle:
    """Stand-in for GptOssQ4nx. Projection p of layer k holds
    k * 100 + its index in _KEYS everywhere, and the LM head -1, so a test can
    tell which tensor a value came from."""

    def __init__(self, shapes):
        self.shapes = shapes
        self.calls = []

    def attn(self, layer):
        self.calls.append(("attn", layer))
        return {
            key: torch.full(self.shapes[key], float(layer * 100 + i))
            for i, key in enumerate(_KEYS)
        }

    def lm_head(self):
        self.calls.append(("lm_head",))
        return torch.full(self.shapes["head"], -1.0)


@unittest.skipIf(torch is None, "needs torch")
class GptOssDequantWeightsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ad = importlib.import_module(
            "air_examples.llms.gpt_oss_20b_q4nx.verify_adapter"
        )
        cls.g = cls.ad.g
        g = cls.g
        cls.hf_shape = {
            "q_proj": (g.N_Q_HEADS * g.DH, g.D),
            "k_proj": (g.N_KV_HEADS * g.DH, g.D),
            "v_proj": (g.N_KV_HEADS * g.DH, g.D),
            "o_proj": (g.D, g.N_Q_HEADS * g.DH),
        }
        # small stand-ins of the same aspect: only the names and sources matter
        cls.shapes = {"wq": (8, 4), "wk": (2, 4), "wv": (2, 4), "wo": (4, 8)}
        cls.shapes["head"] = (6, 4)
        cls.small = {
            "q_proj": cls.shapes["wq"],
            "k_proj": cls.shapes["wk"],
            "v_proj": cls.shapes["wv"],
            "o_proj": cls.shapes["wo"],
        }

    def _weights(self, n_layers):
        w = FakeGptOssBundle(self.shapes)
        return w, self.ad.dequant_weights(w, n_layers)

    def test_names(self):
        _, weights = self._weights(self.g.N_LAYERS)
        names = [n for n, _ in weights]
        want = {
            f"model.layers.{k}.self_attn.{p}.weight"
            for k in range(self.g.N_LAYERS)
            for p in self.hf_shape
        } | {LM_HEAD}
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(set(names), want)

    def test_each_projection_reads_its_bundle_tensor(self):
        _, weights = self._weights(3)
        for name, fn in weights:
            if name == LM_HEAD:
                np.testing.assert_array_equal(fn(self.shapes["head"]), -1.0)
                continue
            k, p = int(name.split(".")[2]), name.split(".")[4]
            got = fn(self.small[p])
            want = k * 100 + _KEYS.index(_SOURCE[p])
            np.testing.assert_array_equal(got, want, name)

    def test_one_bundle_read_per_layer(self):
        w, weights = self._weights(2)
        for name, fn in weights:
            p = name.split(".")[4] if name != LM_HEAD else None
            fn(self.small[p] if p else self.shapes["head"])
        self.assertEqual(w.calls, [("attn", 0), ("attn", 1), ("lm_head",)])

    def test_shape_mismatch_is_an_error(self):
        _, weights = self._weights(1)
        name, fn = weights[0]
        self.assertTrue(name.endswith("q_proj.weight"))
        with self.assertRaises(ValueError):
            fn((self.shapes["wq"][0] + 1, self.shapes["wq"][1]))

    def test_host_head_is_norm_then_head(self):
        g = self.g
        rng = np.random.default_rng(0)
        x = rng.standard_normal((3, 8)).astype(np.float32)
        norm = torch.from_numpy(rng.standard_normal(8).astype(np.float32))
        head = torch.from_numpy(rng.standard_normal((5, 8)).astype(np.float32))
        got = self.ad.host_logits(x, norm, head)
        rms = np.sqrt((x.astype(np.float64) ** 2).mean(-1, keepdims=True) + g.RMS_EPS)
        want = (x / rms * norm.numpy()) @ head.numpy().T
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)


class NpuLockTest(unittest.TestCase):
    """The runner holds the shared NPU lock from before its first hardware
    context, with stand-ins for the decode and the fused prefill."""

    def test_lock_is_held_before_the_first_hardware_context(self):
        from types import ModuleType, SimpleNamespace
        from unittest import mock

        ad = importlib.import_module(
            "air_examples.llms.gpt_oss_20b_q4nx.verify_adapter"
        )
        events = []

        class Lock:
            def __init__(self, path):
                self.path = path

            def acquire(self):
                events.append(("lock", self.path))

        class Decoder:
            def __init__(self, *args):
                events.append(("decoder",))
                self.bo = {"WE": None}

        dec = ModuleType("gpt_oss_20b_q4nx_decode")
        dec.compile_decode = lambda *a: ("elf", "kernel")
        dec.NpuDecoder = Decoder
        gw = ModuleType("gpt_oss_20b_q4nx_weights")
        gw.N_LAYERS = 1
        gw.GptOssQ4nx = lambda: SimpleNamespace(final_norm=lambda: None)
        pre = ModuleType("prefill")
        pre.MIN_PREFILL = 32
        fused = ModuleType("prefill_fused")
        fused.GptOssFused = lambda *a, **k: events.append(("prefill",))
        fakes = {m.__name__: m for m in (dec, gw, pre, fused)}
        with mock.patch.dict(sys.modules, fakes), mock.patch.object(
            ad.filelock, "FileLock", Lock
        ), mock.patch.dict("os.environ", {"FUSED_PREFILL_DIR": "/fused"}):
            ad.NpuRunner(max_seq=64)
        self.assertEqual([e[0] for e in events], ["lock", "decoder", "prefill"])
        self.assertTrue(events[0][1].endswith("npu.lock"))


if __name__ == "__main__":
    unittest.main()

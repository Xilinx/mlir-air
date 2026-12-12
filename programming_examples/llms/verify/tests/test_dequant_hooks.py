# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The tensor maps behind the Gemma4 and Qwen3.5 `ACC_REF=dequant` references,
on stand-in bundles (no weights, no NPU)."""

import importlib
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import verify_runner  # noqa: E402,F401  (publishes air_examples)
from dequant_reference import LM_HEAD  # noqa: E402


def _bf(x):
    return np.float32(bfloat16(x))


class FakeQwen35Bundle:
    """Stand-in for q35_weights.Q4nx. Each tensor's values are
    row index * 1000 + column, plus 0.5 on the prefill's Q4 grid, so a test can
    tell which reader produced a value and in what row order."""

    def __init__(self, q8=()):
        self.q8 = set(q8)
        self.calls = []

    def kind(self, name):
        return "q8" if name in self.q8 else "q4k"

    def _grid(self, rows, K):
        return np.arange(rows)[:, None] * 1000.0 + np.arange(K)[None, :]

    def dequant(self, name, rows, K):
        self.calls.append(("dequant", name, rows, K))
        return self._grid(rows, K)

    def q4(self, name, rows, K):
        self.calls.append(("q4", name, rows, K))
        from air_examples.llms.qwen35_0_8b_q4nx import q35_weights as W

        g = self._grid(rows, K) + 0.5
        # q = 1, scale = the value, min = 0, constant over each group
        q = np.ones((rows, K), np.float32)
        sc = g[:, :: W.G]
        return q, sc, np.zeros_like(sc)

    def embed(self):
        return np.full((4, 8), 3, bfloat16)

    def gemm_values(self, name, rows, K, path="decode"):
        from air_examples.llms.qwen35_0_8b_q4nx import q35_weights as W

        return W.Q4nx.gemm_values(self, name, rows, K, path)


class Qwen35DequantWeightsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ad = importlib.import_module(
            "air_examples.llms.qwen35_0_8b_q4nx.verify_adapter"
        )

    def test_q_proj_rows_interleave_query_and_gate_per_head(self):
        # 2 heads of 2: bundle [q0 q0 q1 q1 | g0 g0 g1 g1] -> HF [q0 g0 q1 g1]
        np.testing.assert_array_equal(
            self.ad.q_proj_rows(8, 2), [0, 1, 4, 5, 2, 3, 6, 7]
        )

    def _weights(self, path, q8=()):
        Wt = FakeQwen35Bundle(q8)
        types = ["linear_attention", "full_attention"]
        return Wt, dict(self.ad.dequant_weights(Wt, types, path, head_dim=2))

    def test_names_per_layer_type(self):
        _, w = self._weights("decode")
        want = {
            "model.layers.0.linear_attn.in_proj_qkv.weight",
            "model.layers.0.linear_attn.in_proj_z.weight",
            "model.layers.0.linear_attn.in_proj_b.weight",
            "model.layers.0.linear_attn.in_proj_a.weight",
            "model.layers.0.linear_attn.out_proj.weight",
            "model.layers.1.self_attn.q_proj.weight",
            "model.layers.1.self_attn.k_proj.weight",
            "model.layers.1.self_attn.v_proj.weight",
            "model.layers.1.self_attn.o_proj.weight",
            "model.embed_tokens.weight",
        }
        want |= {
            f"model.layers.{k}.mlp.{p}.weight"
            for k in (0, 1)
            for p in ("gate_proj", "up_proj", "down_proj")
        }
        self.assertEqual(set(w), want)

    def test_reads_the_bundle_tensor_of_each_hf_parameter(self):
        Wt, w = self._weights("decode")
        w["model.layers.0.linear_attn.in_proj_z.weight"]((32, 256))
        w["model.layers.0.linear_attn.in_proj_b.weight"]((32, 256))
        self.assertEqual(
            [c[1] for c in Wt.calls],
            [
                "model.layers.0.self_attn.gate_proj.weight",
                "model.layers.0.linear_attn.ssm_beta_proj.weight",
            ],
        )

    def test_decode_is_exact_and_prefill_is_on_the_q4_grid(self):
        beta = "model.layers.0.linear_attn.ssm_beta_proj.weight"
        shape = (32, 256)
        for path, offset in (("decode", 0.0), ("prefill", 0.5)):
            _, w = self._weights(path, q8=[beta])
            got = w["model.layers.0.mlp.up_proj.weight"](shape)
            self.assertEqual(got[3, 64], 3064 + offset, path)
            # Q8 is exact on both paths
            got = w["model.layers.0.linear_attn.in_proj_b.weight"](shape)
            self.assertEqual(got[3, 64], 3064.0, path)

    def test_q_proj_is_reordered_and_other_projections_are_not(self):
        _, w = self._weights("decode")
        q = w["model.layers.1.self_attn.q_proj.weight"]((8, 4))
        np.testing.assert_array_equal(q[:, 0] // 1000, [0, 1, 4, 5, 2, 3, 6, 7])
        k = w["model.layers.1.self_attn.k_proj.weight"]((8, 4))
        np.testing.assert_array_equal(k[:, 0] // 1000, np.arange(8))

    def test_embedding_is_the_bundles_bf16_table(self):
        _, w = self._weights("prefill")
        got = w["model.embed_tokens.weight"]((4, 8))
        self.assertEqual(got.dtype, np.float32)
        np.testing.assert_array_equal(got, np.full((4, 8), 3.0))


def _write_int8_bundle(path, tables):
    """A minimal Codec B model.q4nx holding int8 group-32 tables:
    {name: (q int8 [V, W], scale float32 [V, W / 32])}."""
    hdr, blobs, off = {}, [], 0
    for name, (q, sc) in tables.items():
        for n, a, dt in ((name, q, "I8"), (name + ".scale", sc, "F32")):
            b = np.ascontiguousarray(a).tobytes()
            hdr[n] = {
                "dtype": dt,
                "shape": list(a.shape),
                "data_offsets": [off, off + len(b)],
            }
            blobs.append(b)
            off += len(b)
    h = json.dumps(hdr).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + b"".join(blobs))


class Gemma4EmbedTableTest(unittest.TestCase):
    def test_matches_embed_rows_across_read_slices(self):
        gw = importlib.import_module(
            "air_examples.llms.gemma4_e2b_q4nx.verify_adapter"
        ).gw

        rng = np.random.default_rng(0)
        q = rng.integers(-128, 128, (7, 64), dtype=np.int8)
        sc = rng.random((7, 2), dtype=np.float32)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "model.q4nx"
            _write_int8_bundle(p, {"t": (q, sc)})
            qm = gw.Q4nxModel(str(p))
            got = qm.embed_table("t", rows_per_read=3)
            np.testing.assert_array_equal(got, qm.embed_rows("t", range(7)))
        want = q.astype(np.float32) * np.repeat(sc, 32, 1)
        np.testing.assert_array_equal(got, want)


class FakeGemma4Bundle:
    def __init__(self):
        self.calls = []

    def dequant(self, name, M, K):
        self.calls.append((name, M, K))
        return np.zeros((M, K), np.float32)

    def embed_table(self, name):
        return np.full((2, 4), 64.0, np.float32)


class Gemma4DequantWeightsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ad = importlib.import_module(
            "air_examples.llms.gemma4_e2b_q4nx.verify_adapter"
        )
        cls.gw = cls.ad.gw

    def test_kv_shared_layers_get_no_k_or_v(self):
        n = self.gw.NUM_LAYERS
        names = [k for k, _ in self.ad.dequant_weights(FakeGemma4Bundle(), n)]
        owning = sum(self.gw.owns_kv(k) for k in range(n))
        self.assertTrue(0 < owning < n)
        self.assertEqual(len(names), 7 * owning + 5 * (n - owning) + 3)
        self.assertEqual(len(set(names)), len(names))
        T = "model.language_model.layers."
        for k in range(n):
            has_k = f"{T}{k}.self_attn.k_proj.weight" in names
            has_v = f"{T}{k}.self_attn.v_proj.weight" in names
            self.assertEqual((has_k, has_v), (self.gw.owns_kv(k),) * 2, k)

    def test_head_first_and_bundle_names(self):
        qm = FakeGemma4Bundle()
        w = self.ad.dequant_weights(qm, 1)
        self.assertEqual(w[0][0], LM_HEAD)
        w[0][1]((32, 256))
        dict(w)["model.language_model.layers.0.mlp.down_proj.weight"]((256, 32))
        self.assertEqual(
            qm.calls,
            [
                ("lm_head.weight", 32, 256),
                ("model.layers.0.mlp.down_proj.weight", 256, 32),
            ],
        )

    def test_tables_divide_out_hfs_bf16_lookup_scale(self):
        w = dict(self.ad.dequant_weights(FakeGemma4Bundle(), 1))
        T = "model.language_model."
        got = w[T + "embed_tokens.weight"]((2, 4))
        np.testing.assert_array_equal(got, 64.0 / _bf(self.gw.D**0.5))
        got = w[T + "embed_tokens_per_layer.weight"]((2, 4))
        np.testing.assert_array_equal(got, 64.0 / _bf(self.gw.PLI_D**0.5))


if __name__ == "__main__":
    unittest.main()

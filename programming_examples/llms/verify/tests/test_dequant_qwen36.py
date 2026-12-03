# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The tensor map behind the Qwen3.6-35B-A3B `ACC_REF=dequant` reference, on
stand-in bundles (no weights, no NPU)."""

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

_ADAPTER = "air_examples.llms.qwen36_35b_a3b_q4nx.verify_adapter"


def _bf16_bytes(a):
    return np.asarray(a, np.float32).astype(bfloat16).view(np.uint16)


def _q4k_blocks(rng, nbi, nbj):
    """Random Q4K blocks [nbi, nbj, 4736] (sc, m, nibbles, d, dmin)."""
    b = rng.integers(0, 256, (nbi, nbj, 4736), dtype=np.uint8)
    d = rng.uniform(1e-3, 2e-3, (nbi, nbj, 32))
    dm = -rng.uniform(1e-3, 2e-3, (nbi, nbj, 32))
    b[..., 4608:4672] = _bf16_bytes(d).view(np.uint8).reshape(nbi, nbj, 64)
    b[..., 4672:4736] = _bf16_bytes(dm).view(np.uint8).reshape(nbi, nbj, 64)
    return b


def _q8_blocks(rng, nbi, nbj):
    """Random Q8 blocks [nbi, nbj, 8704] (bf16 scales, int8 values)."""
    b = rng.integers(0, 256, (nbi, nbj, 8704), dtype=np.uint8)
    sc = rng.uniform(1e-3, 2e-3, (nbi, nbj, 256))
    b[..., :512] = _bf16_bytes(sc).view(np.uint8).reshape(nbi, nbj, 512)
    return b


def _write_bundle(path, tensors):
    """A minimal model.q4nx: {name: uint8 blocks [nbi, nbj, block bytes]}."""
    hdr, blobs, off = {}, [], 0
    for name, a in tensors.items():
        b = np.ascontiguousarray(a).tobytes()
        hdr[name] = {
            "dtype": "I8",
            "shape": list(a.shape),
            "data_offsets": [off, off + len(b)],
        }
        blobs.append(b)
        off += len(b)
    h = json.dumps(hdr).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + b"".join(blobs))


class BundleReaderTest(unittest.TestCase):
    """bundle_reader on a real (synthetic) bundle: the decode's exact values,
    the prefill's bf16 grid, Q8 exact on both, any row window."""

    @classmethod
    def setUpClass(cls):
        cls.ad = importlib.import_module(_ADAPTER)
        rng = np.random.default_rng(0)
        cls.dir = tempfile.TemporaryDirectory()
        p = Path(cls.dir.name) / "model.q4nx"
        _write_bundle(p, {"q4": _q4k_blocks(rng, 4, 2), "q8": _q8_blocks(rng, 2, 1)})
        cls.Wt = cls.ad.W.Qwen36Q4nx(str(p))

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def test_decode_reads_the_exact_values_in_any_row_window(self):
        read = self.ad.bundle_reader(self.Wt, "decode")
        whole = self.Wt.dequant("q4", 128, 512)
        for r0, r1 in ((0, 128), (32, 96), (40, 75), (100, 128)):
            np.testing.assert_array_equal(read("q4", r0, r1, 512), whole[r0:r1])

    def test_prefill_reads_the_bf16_grid(self):
        read = self.ad.bundle_reader(self.Wt, "prefill")
        q, sc, mn = self.Wt.q4("q4", 128, 512)
        grid = q * np.repeat(sc, 32, 1) + np.repeat(mn, 32, 1)
        got = read("q4", 40, 75, 512)
        np.testing.assert_array_equal(got, grid[40:75])
        # the grid is not the exact values (else the path would not matter)
        self.assertGreater(
            np.abs(got - self.Wt.dequant("q4", 128, 512)[40:75]).max(), 0
        )

    def test_q8_is_exact_on_both_paths(self):
        want = self.Wt.dequant("q8", 64, 256)
        for path in ("decode", "prefill"):
            got = self.ad.bundle_reader(self.Wt, path)("q8", 8, 64, 256)
            np.testing.assert_array_equal(got, want[8:64], path)


class FakeBundle:
    """Stand-in for the bundle's bf16 tensors: a norm's values are all 1.25,
    any other tensor's are 0, 1, 2, ... in storage order."""

    def bf16(self, name):
        if "norm" in name:
            return np.full(4, 1.25, np.float32)
        return np.arange(6, dtype=np.float32)


def _fake_read(names):
    """read() whose value at (row, column) of tensor `name` is
    id(name) * 1e6 + row * 100 + column, the rows absolute."""

    def read(name, r0, r1, K):
        i = names.setdefault(name, len(names) + 1)
        rows = np.arange(r0, r1)[:, None] * 100.0
        return i * 1e6 + rows + np.arange(K)[None, :]

    return read


class DequantWeightsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ad = importlib.import_module(_ADAPTER)

    def _weights(self, n_layers=4, slab=3):
        names = {}
        w = self.ad.dequant_weights(_fake_read(names), FakeBundle(), n_layers, slab)
        return names, w

    def test_q_proj_rows_interleave_query_and_gate_per_head(self):
        # 2 heads of 2: bundle [q0 q0 q1 q1 | g0 g0 g1 g1] -> HF [q0 g0 q1 g1]
        np.testing.assert_array_equal(
            self.ad.q_proj_rows(8, 2), [0, 1, 4, 5, 2, 3, 6, 7]
        )

    def test_names_per_layer_type(self):
        _, w = self._weights()
        names = [n for n, _ in w]
        self.assertEqual(len(names), len(set(names)))
        moe = {
            "mlp.experts.gate_up_proj",
            "mlp.experts.down_proj",
            "mlp.shared_expert.gate_proj.weight",
            "mlp.shared_expert.up_proj.weight",
            "mlp.shared_expert.down_proj.weight",
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
        }
        gdn = {
            "linear_attn.in_proj_a.weight",
            "linear_attn.in_proj_b.weight",
            "linear_attn.in_proj_qkv.weight",
            "linear_attn.in_proj_z.weight",
            "linear_attn.out_proj.weight",
        }
        attn = {
            f"self_attn.{p}.weight"
            for p in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm")
        }
        want = {LM_HEAD, "model.norm.weight", "model.embed_tokens.weight"}
        for k in range(4):
            want |= {f"model.layers.{k}.{n}" for n in moe | (attn if k == 3 else gdn)}
        self.assertEqual(set(names), want)

    def test_reads_the_bundle_tensor_of_each_hf_parameter(self):
        names, w = self._weights()
        w = dict(w)
        for hf in (
            "model.layers.0.linear_attn.in_proj_z.weight",
            "model.layers.0.linear_attn.out_proj.weight",
            "model.layers.3.self_attn.k_proj.weight",
            "model.layers.0.mlp.shared_expert.up_proj.weight",
            LM_HEAD,
        ):
            w[hf]((4, 4))
        self.assertEqual(
            list(names),
            [
                "model.layer.0.self_attn.gate_proj.weight",
                "model.layer.0.linear_attn.ssm_out_proj.weight",
                "model.layer.3.self_attn.k_proj.weight",
                "model.layer.0.mlp.share_up_exps_proj.weight",
                "lm_head.weight",
            ],
        )

    def test_q_proj_is_reordered_and_other_projections_are_not(self):
        names, w = self._weights()
        w = dict(w)
        dh = self.ad.W.DH
        rows = 4 * dh  # two heads
        q = w["model.layers.3.self_attn.q_proj.weight"]((rows, 2))
        row = (q[:, 0] % 1e6) // 100
        np.testing.assert_array_equal(row[::dh], [0, 2 * dh, dh, 3 * dh])
        k = w["model.layers.3.self_attn.k_proj.weight"]((rows, 2))
        np.testing.assert_array_equal((k[:, 0] % 1e6) // 100, np.arange(rows))

    def test_experts_gate_then_up_per_expert_across_slabs(self):
        names, w = self._weights(slab=3)
        E, I, D = 7, 2, 3
        gu = dict(w)["model.layers.0.mlp.experts.gate_up_proj"]((E, 2 * I, D))
        gate = names["model.layer.0.mlp.gate_exps_proj.weight"]
        up = names["model.layer.0.mlp.up_exps_proj.weight"]
        for e in range(E):
            np.testing.assert_array_equal(gu[e, :I, 0] // 1e6, gate)
            np.testing.assert_array_equal(gu[e, I:, 0] // 1e6, up)
            want = np.arange(e * I, (e + 1) * I)
            np.testing.assert_array_equal((gu[e, :I, 0] % 1e6) // 100, want)
            np.testing.assert_array_equal((gu[e, I:, 0] % 1e6) // 100, want)
        np.testing.assert_array_equal(gu[2, 0], gate * 1e6 + 4 * 100 + np.arange(D))

    def test_down_experts_rows_per_expert_across_slabs(self):
        names, w = self._weights(slab=3)
        E, D, I = 7, 3, 2
        dn = dict(w)["model.layers.0.mlp.experts.down_proj"]((E, D, I))
        down = names["model.layer.0.mlp.down_exps_proj.weight"]
        for e in range(E):
            np.testing.assert_array_equal(dn[e, :, 0] // 1e6, down)
            np.testing.assert_array_equal(
                (dn[e, :, 0] % 1e6) // 100, np.arange(e * D, (e + 1) * D)
            )
        np.testing.assert_array_equal(dn[4, 1], down * 1e6 + 13 * 100 + np.arange(I))

    def test_alpha_beta_are_transposed_and_embedding_is_the_bundles(self):
        _, w = self._weights()
        w = dict(w)
        for n in ("in_proj_a", "in_proj_b"):
            got = w[f"model.layers.0.linear_attn.{n}.weight"]((2, 3))
            np.testing.assert_array_equal(got, np.arange(6).reshape(3, 2).T)
        got = w["model.embed_tokens.weight"]((3, 2))
        np.testing.assert_array_equal(got, np.arange(6).reshape(3, 2))

    def test_norms_take_the_bundles_one_plus_w(self):
        _, w = self._weights()
        w = dict(w)
        for n in (
            "model.norm.weight",
            "model.layers.0.input_layernorm.weight",
            "model.layers.3.self_attn.q_norm.weight",
        ):
            np.testing.assert_array_equal(w[n]((4,)), np.full(4, 0.25))


if __name__ == "__main__":
    unittest.main()

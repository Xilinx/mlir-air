# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The tensor map behind the Hy-Memory-30B-A3B `ACC_REF=dequant` reference, on
a small bundle of random blocks in the example's container (no weights, no
NPU): layer 0 dense, layer 1 a MoE with a shared expert."""

import importlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import verify_runner  # noqa: E402,F401  (publishes air_examples)
from dequant_reference import LM_HEAD  # noqa: E402

# the stand-in's sizes: blocks are 32 rows by 256 columns
E, D, I, DQ, DKV, ID = 2, 256, 256, 256, 32, 512


def _q4k_blocks(rng, rows, K):
    """Random Q4_K blocks [rows / 32, K / 256, 4736]: any scale, min and
    nibble bytes, with bf16 d > 0 and dmin < 0 per row."""
    nbi, nbj = rows // 32, K // 256
    b = rng.integers(0, 256, (nbi, nbj, 4736), dtype=np.uint8)
    d = rng.uniform(1e-4, 1e-3, (nbi, nbj, 32)).astype(bfloat16)
    dm = -rng.uniform(1e-4, 1e-3, (nbi, nbj, 32)).astype(bfloat16)
    b[..., 4608:4672] = d.view(np.uint8)
    b[..., 4672:] = dm.view(np.uint8)
    return b


def _q8_blocks(rng, rows, K):
    nbi, nbj = rows // 32, K // 256
    b = rng.integers(0, 256, (nbi, nbj, 8704), dtype=np.uint8)
    sc = rng.uniform(1e-3, 1e-2, (nbi, nbj, 256)).astype(bfloat16)
    b[..., :512] = sc.view(np.uint8)
    return b


def _write_bundle(path, tensors):
    hdr, blobs, off = {}, [], 0
    for name, a in tensors.items():
        hdr[name] = {
            "dtype": "I8",
            "shape": list(a.shape),
            "data_offsets": [off, off + a.nbytes],
        }
        blobs.append(a.tobytes())
        off += a.nbytes
    h = json.dumps(hdr).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(np.uint64(len(h)).tobytes() + h + b"".join(blobs))


class HyMemoryDequantWeightsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ad = importlib.import_module(
            "air_examples.llms.hy_memory_30b_a3b_q4nx.verify_adapter"
        )
        W = cls.W = cls.ad._w
        assert W.is_dense(0) and not W.is_dense(1)
        rng = np.random.default_rng(0)
        t = {"lm_head.weight": _q8_blocks(rng, 64, D)}
        for l in range(2):
            for p, r, k in (("q", DQ, D), ("k", DKV, D), ("v", DKV, D), ("o", D, DQ)):
                t[W.name(l, f"self_attn.{p}_proj.weight")] = _q4k_blocks(rng, r, k)
        for p, r, k in (("gate", ID, D), ("up", ID, D), ("down", D, ID)):
            t[W.name(0, f"mlp.{p}_proj.weight")] = _q4k_blocks(rng, r, k)
        for p, r, k in (("gate", I, D), ("up", I, D), ("down", D, I)):
            t[W.name(1, f"mlp.share_{p}_exps_proj.weight")] = _q4k_blocks(rng, r, k)
            t[W.name(1, f"mlp.{p}_exps_proj.weight")] = _q4k_blocks(rng, E * r, k)
        cls.tmp = tempfile.TemporaryDirectory()
        path = Path(cls.tmp.name) / "model.q4nx"
        _write_bundle(path, t)
        cls.Wt = W.HyMemoryQ4nx(str(path))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _map(self, path):
        return dict(self.ad.dequant_weights(self.Wt, 2, path))

    def _exact(self, name, rows, K):
        return self.Wt.dequant(name, rows, K)

    def _prefill_grid(self, name, rows, K):
        """d * sc and dmin * m rounded to bf16 per group, as hostops.c
        q4k_prefill stores them, computed here from the raw fields."""
        q, sc, m, d, dm = self.Wt.q4k(name, rows, K)
        r = lambda a, n: np.repeat(a, n, 1)  # noqa: E731
        s = (r(d, 8) * sc).astype(bfloat16).astype(np.float32)
        mn = (r(dm, 8) * m).astype(bfloat16).astype(np.float32)
        return q * r(s, 32) + r(mn, 32)

    def test_bundle_source_keys_the_dequant_cache(self):
        sources = {
            k: v
            for k, v in vars(self.ad).items()
            if k.endswith("MODEL_SOURCE") and isinstance(v, str)
        }
        self.assertEqual(list(sources), ["BUNDLE_MODEL_SOURCE"])
        want = os.environ.get("Q4NX_MODEL_SOURCE") or self.W.REPO
        self.assertEqual(sources["BUNDLE_MODEL_SOURCE"], want)

    def test_names(self):
        attn = {
            f"self_attn.{p}.weight" for p in ("q_proj", "k_proj", "v_proj", "o_proj")
        }
        want = {LM_HEAD}
        want |= {f"model.layers.0.{n}" for n in attn}
        want |= {f"model.layers.0.mlp.{p}_proj.weight" for p in ("gate", "up", "down")}
        want |= {f"model.layers.1.{n}" for n in attn}
        want |= {
            f"model.layers.1.mlp.shared_experts.{p}_proj.weight"
            for p in ("gate", "up", "down")
        }
        want |= {
            f"model.layers.1.mlp.experts.{p}" for p in ("gate_up_proj", "down_proj")
        }
        for path in ("decode", "prefill"):
            names = [n for n, _ in self.ad.dequant_weights(self.Wt, 2, path)]
            self.assertEqual(len(names), len(set(names)))
            self.assertEqual(set(names), want)

    def test_rows_reads_one_expert(self):
        name = self.W.name(1, "mlp.down_exps_proj.weight")
        whole = self._exact(name, E * D, I)
        got = self.Wt.rows(name, D, 2 * D).dequant(name, D, I)
        np.testing.assert_array_equal(got, whole[D:])

    def test_dense_and_shared_read_their_own_tensors(self):
        w = self._map("decode")
        for hf, part, shape in (
            ("model.layers.0.mlp.down_proj.weight", (0, "mlp.down_proj"), (D, ID)),
            ("model.layers.0.mlp.gate_proj.weight", (0, "mlp.gate_proj"), (ID, D)),
            (
                "model.layers.1.mlp.shared_experts.up_proj.weight",
                (1, "mlp.share_up_exps_proj"),
                (I, D),
            ),
            (
                "model.layers.1.mlp.shared_experts.down_proj.weight",
                (1, "mlp.share_down_exps_proj"),
                (D, I),
            ),
        ):
            want = self._exact(self.W.name(part[0], part[1] + ".weight"), *shape)
            np.testing.assert_array_equal(w[hf](shape), want)

    def test_experts_stack_gate_then_up_per_expert(self):
        name = lambda p: self.W.name(1, f"mlp.{p}_exps_proj.weight")  # noqa: E731
        for path, read in (("decode", self._exact), ("prefill", self._prefill_grid)):
            w = self._map(path)
            gu = w["model.layers.1.mlp.experts.gate_up_proj"]((E, 2 * I, D))
            dn = w["model.layers.1.mlp.experts.down_proj"]((E, D, I))
            gate, up = read(name("gate"), E * I, D), read(name("up"), E * I, D)
            down = read(name("down"), E * D, I)
            for e in range(E):
                np.testing.assert_allclose(
                    gu[e, :I], gate[e * I : (e + 1) * I], rtol=1e-6
                )
                np.testing.assert_allclose(
                    gu[e, I:], up[e * I : (e + 1) * I], rtol=1e-6
                )
                np.testing.assert_allclose(dn[e], down[e * D : (e + 1) * D], rtol=1e-6)

    def test_decode_is_exact_and_prefill_rounds_scale_and_min(self):
        name = self.W.name(0, "self_attn.k_proj.weight")
        shape = (DKV, D)
        exact, grid = self._exact(name, *shape), self._prefill_grid(name, *shape)
        self.assertGreater(np.abs(exact - grid).max(), 0)
        dec = self._map("decode")["model.layers.0.self_attn.k_proj.weight"](shape)
        pre = self._map("prefill")["model.layers.0.self_attn.k_proj.weight"](shape)
        np.testing.assert_array_equal(dec, exact)
        np.testing.assert_allclose(pre, grid, rtol=1e-6, atol=0)

    def test_head_is_q8_on_both_paths(self):
        want = self._exact("lm_head.weight", 64, D)
        for path in ("decode", "prefill"):
            got = self._map(path)[LM_HEAD]((64, D))
            np.testing.assert_array_equal(got, want)


if __name__ == "__main__":
    unittest.main()

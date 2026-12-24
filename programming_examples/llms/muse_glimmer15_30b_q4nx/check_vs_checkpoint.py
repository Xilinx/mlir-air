# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The bundle's weights against the HF checkpoint (meta-models/Muse-Glimmer-
1.5-30B, bf16), tensor by tensor: that FastFlowLM's converter kept each
tensor's rows in the model's order and its norms as 1 + w. check_vs_hf.py then
checks the reference's arithmetic on the bundle's weights; together they tie
the reference to the model.

The bundle is converted from the released Q4_K GGUF, not from this
checkpoint, so its values differ from the checkpoint's by the quantization
(Q4_K projections about 0.99 in cosine, less for the late layers' k / v,
whose weights are larger; the embedding's rows likewise) and its norms by a
few bf16 steps. A row in another place would show as a head (128 rows) with a
cosine near 0, which the per-head floor catches; a norm stored as w instead
of 1 + w would not reach the norms' floor."""

import argparse
import json
import sys

import numpy as np

import muse_glimmer15_30b_q4nx_weights as W

HF_REPO = "meta-models/Muse-Glimmer-1.5-30B"


class Checkpoint:
    """The text model's tensors of the HF checkpoint, by name suffix."""

    def __init__(self, path=None):
        from pathlib import Path

        if path is None:
            from huggingface_hub import snapshot_download

            path = snapshot_download(
                HF_REPO, allow_patterns=["*.json", "*.safetensors"]
            )
        self.dir = Path(path)
        self.map = json.load(open(self.dir / "model.safetensors.index.json"))[
            "weight_map"
        ]

    def find(self, suffix):
        hits = [
            k
            for k in self.map
            if k.endswith(suffix) and "vision" not in k and "visual" not in k
        ]
        assert len(hits) == 1, (suffix, hits)
        return hits[0]

    def get(self, suffix):
        from safetensors import safe_open

        k = self.find(suffix)
        with safe_open(self.dir / self.map[k], "pt") as f:
            return f.get_tensor(k).float().numpy()


def cos(a, b):
    a, b = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def compare(name, ours, theirs, floor, block=None):
    """Cosine of the whole tensor, or the least over blocks of `block` rows,
    against `floor`."""
    assert ours.shape == theirs.shape, (name, ours.shape, theirs.shape)
    if block:
        c = min(
            cos(ours[r : r + block], theirs[r : r + block])
            for r in range(0, ours.shape[0], block)
        )
    else:
        c = cos(ours, theirs)
    rel = float(np.abs(ours - theirs).max() / (np.abs(theirs).max() + 1e-30))
    ok = c >= floor
    print(
        f"{name:52s} {'min block ' if block else ''}cos {c:.6f}  max |diff| / max {rel:.2e}  {'ok' if ok else 'FAIL'}"
    )
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="0,3,51")
    ap.add_argument("--checkpoint", default=None, help="HF snapshot directory")
    ap.add_argument(
        "--floor",
        type=float,
        default=0.95,
        help="least cosine of a Q4K tensor's 128-row block (a head)",
    )
    a = ap.parse_args()
    w = W.MuseQ4nx()
    hf = Checkpoint(a.checkpoint)
    ok = True
    for l in (int(x) for x in a.layers.split(",")):
        q, g, k, v, o, qn, kn = w.attn(l)
        p = f"layers.{l}."
        for n, x in (
            ("self_attn.q_proj", q),
            ("self_attn.gate_proj", g),
            ("self_attn.k_proj", k),
            ("self_attn.v_proj", v),
            ("self_attn.o_proj", o),
        ):
            ok &= compare(p + n, x, hf.get(p + n + ".weight"), a.floor, W.DH)
        gate, up, down = w.mlp(l)
        for n, x in (
            ("mlp.gate_proj", gate),
            ("mlp.up_proj", up),
            ("mlp.down_proj", down),
        ):
            ok &= compare(p + n, x, hf.get(p + n + ".weight"), a.floor, W.DH)
        names = (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        )
        for n, x in zip(names, w.norms(l)):
            ok &= compare(p + n + " (1 + w)", x, 1 + hf.get(p + n + ".weight"), 0.9999)
        # no q / k norm weights in the model: FastFlowLM's stand for its
        # weightless norm, q scaled by qk_scale_factor
        assert np.all(qn == np.float32(W.QK_SCALE)) and np.all(kn == 1)
    rows = [0, 1, 1000, 200000, W.VOCAB - 1]
    e = hf.get("embed_tokens.weight")
    ok &= compare("embed_tokens (bf16, rows)", w.embed(rows), e[rows], 0.9, 1)
    head = hf.get("lm_head.weight")
    ok &= compare(
        "lm_head (rows 0..4095)", w.lm_head_rows(0, 4096), head[:4096], a.floor, W.DH
    )
    ok &= compare("norm", w.final_norm(), hf.get("language_model.norm.weight"), 0.9999)
    print("PASS!" if ok else "failed")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

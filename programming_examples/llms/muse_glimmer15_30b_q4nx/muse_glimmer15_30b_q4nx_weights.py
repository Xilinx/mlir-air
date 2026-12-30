# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""FastFlowLM's Muse Glimmer 1.5 30B `model.q4nx`
(FastFlowLM/Muse-Glimmer-1.5-30B-NPU2), text weights only.

Every projection and the LM head are Q4K in 32 x 256 blocks (Q35's format);
the embedding is bf16. The four layer norms hold the (1 + w) of the model's
centred RMSNorm, the final norm a plain w. The q / k norms are FastFlowLM's:
q_norm holds qk_scale_factor and k_norm ones, so that rmsnorm(q) * q_norm is
the model's weightless q norm times qk_scale_factor. q / k rows are in the
rotate-half order (FastFlowLM's converter undoes llama.cpp's interleaving).

Per layer: q_proj and gate_proj [4096, 6656], k_proj / v_proj [256, 6656]
(two KV heads), o_proj [6656, 4096], MLP gate / up [19968, 6656] and down
[6656, 19968]. Layer l is a full-attention layer (no RoPE) when l % 4 == 3,
else a sliding-window layer (window 2048, RoPE theta 5e5 over the whole head).
"""

import json
import os
import sys
import types
from pathlib import Path

import numpy as np

# llms/ is imported as the air_examples package, not through sys.path.
sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(Path(__file__).resolve().parents[2])
]

from air_examples.llms.qwen35_0_8b_q4nx import q35_weights  # noqa: E402

REPO = "FastFlowLM/Muse-Glimmer-1.5-30B-NPU2"
REVISION = "4cbb8276f28bca586d4aec496894b29ec113732c"  # main
SHA256 = "aa8f59f02309e7390ddf394898c7239e69b3392446b4e5ddf5631b840f55c1cd"

N_LAYERS, D, VOCAB = 52, 6656, 202048
NQ, NKV, DH = 32, 2, 128
I = 19968
THETA, WINDOW = 5e5, 2048
EPS, POST_EPS = 1e-5, 1e-8  # input / pre-ffn / q / k / embedding / final; post norms
QK_SCALE = 3.87
SOFTCAP, OUTPUT_MULTIPLIER = 20.0, 0.19611613513818404


def is_full(layer):
    """Full attention without RoPE (every fourth layer); else sliding window."""
    return layer % 4 == 3


def bundle_path(source=None):
    """`source` (else $Q4NX_MODEL_SOURCE, else $MUSE_FLM_DIR) when it is
    model.q4nx or a directory holding it, else the Hub download of REPO at
    REVISION. A downloaded file is checked against SHA256."""
    source = (
        source or os.environ.get("Q4NX_MODEL_SOURCE") or os.environ.get("MUSE_FLM_DIR")
    )
    if source and os.path.isdir(source):
        source = os.path.join(source, "model.q4nx")
    if source and os.path.isfile(source):
        return source
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(REPO, "model.q4nx", revision=REVISION)
    got = q35_weights.sha256(path)
    if got != SHA256:
        raise ValueError(f"{path}: sha256 {got}, expected {SHA256}")
    return path


class MuseQ4nx(q35_weights.Q4nx):
    """The bundle by layer, as float32 numpy (dequantized) or raw blocks."""

    def __init__(self, path=None):
        self.path = Path(bundle_path(path))
        with open(self.path, "rb") as f:
            n = int(np.frombuffer(f.read(8), "<u8")[0])
            self.hdr = json.loads(f.read(n))
        self.off = 8 + n
        self.mm = np.memmap(self.path, np.uint8, "r")

    def file(self, name):
        """A file of the bundle (tokenizer.json, config.json), from next to
        model.q4nx or from REPO."""
        path = self.path.parent / name
        if not path.is_file():
            from huggingface_hub import hf_hub_download

            path = Path(hf_hub_download(REPO, name, revision=REVISION))
        return path

    def tokenizer(self):
        from tokenizers import Tokenizer

        return Tokenizer.from_file(str(self.file("tokenizer.json")))

    @staticmethod
    def name(layer, part):
        return f"model.layer.{layer}.{part}"

    def mat(self, layer, part, rows, K):
        """A whole projection, dequantized: float32 [rows, K]."""
        return self.dequant(self.name(layer, part), rows, K)

    def vec(self, layer, part):
        return self.bf16(self.name(layer, part))

    def attn(self, layer):
        """(q [4096, D], gate [4096, D], k, v [256, D], o [D, 4096], q_norm,
        k_norm [128])."""
        sa = "self_attn."
        return (
            self.mat(layer, sa + "q_proj.weight", NQ * DH, D),
            self.mat(layer, sa + "gate_proj.weight", NQ * DH, D),
            self.mat(layer, sa + "k_proj.weight", NKV * DH, D),
            self.mat(layer, sa + "v_proj.weight", NKV * DH, D),
            self.mat(layer, sa + "o_proj.weight", D, NQ * DH),
            self.vec(layer, sa + "q_norm.weight"),
            self.vec(layer, sa + "k_norm.weight"),
        )

    def norms(self, layer):
        """(input, post-attention, pre-feedforward, post-feedforward), each
        holding 1 + w."""
        return tuple(
            self.vec(layer, f"{n}.weight")
            for n in (
                "input_layernorm",
                "post_attention_layernorm",
                "pre_feedforward_layernorm",
                "post_feedforward_layernorm",
            )
        )

    def mlp(self, layer):
        """(gate, up [I, D], down [D, I])."""
        m = "mlp."
        return (
            self.mat(layer, m + "gate_proj.weight", I, D),
            self.mat(layer, m + "up_proj.weight", I, D),
            self.mat(layer, m + "down_proj.weight", D, I),
        )

    def embed(self, ids):
        """Embedding rows of `ids` (bf16, exact), float32 [len(ids), D],
        before the model's weightless norm."""
        return self.bf16_rows("model.embed_tokens.weight", ids)

    def bf16_rows(self, name, ids):
        """Rows `ids` of the bf16 matrix `name`, float32."""
        s, _ = self.hdr[name]["data_offsets"]
        K = self.shape(name)[1]
        tab = self.mm[self.off + s : self.off + s + VOCAB * K * 2].view(np.uint16)
        tab = tab.reshape(VOCAB, K)
        out = tab[np.asarray(ids, np.int64)].astype(np.uint32) << 16
        return out.view(np.float32)

    def final_norm(self):
        return self.bf16("model.norm.weight")

    def lm_head_rows(self, r0, r1):
        """lm_head rows r0..r1, float32 [r1 - r0, D] (Q4K values, exact)."""
        return self.dequant_rows("lm_head.weight", r0, r1, D)

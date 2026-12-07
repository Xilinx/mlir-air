# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""FastFlowLM's Hy-Memory-30B-A3B `model.q4nx` (FastFlowLM/Hy-Memory-30B-A3B-NPU2),
read by tensor name.

The model is tencent/Hy-Memory-30B-A3B (transformers `hy_v3`): 48 layers of
GQA attention (32 query / 4 KV heads, head_dim 128, q/k RMSNorm before RoPE),
layer 0 a dense SwiGLU FFN of 6912, layers 1-47 a MoE of 128 experts of 768
(top 8) plus one ungated shared expert of 768. The router is a sigmoid with a
per-expert float32 bias that only picks the experts: the weights are the
unbiased sigmoids of the top 8, normalized to sum 1 and scaled by 2.826.

The block formats are Qwen3.5's (q35_weights): every projection, the experts
included, is Q4K in 32 x 256 blocks (FLM converted them from a llama.cpp Q4_K
GGUF without re-quantizing); lm_head is Q8. Norms, router [D, E] (transposed)
are bf16; the expert bias is float32. The bundle has its own embedding (bf16)
and an untied lm_head.

Layer 0's FFN is presented here the way the decode runs it: 6912 = 9 x 768,
so its gate/up rows and down columns split into nine chunks of an expert's
shape. Chunks 0-7 stand in the routed experts' places (the router picks them
with weight 1) and chunk 8 in the shared expert's. SwiGLU is elementwise in
the intermediate dimension, so the sum of the chunks' outputs is the FFN's.
"""

import functools
import os
import sys
import types
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

# llms/ is imported as the air_examples package, not through sys.path.
sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(Path(__file__).resolve().parents[2])
]

from air_examples.llms.qwen35_0_8b_q4nx import q35_weights  # noqa: E402

REPO = "FastFlowLM/Hy-Memory-30B-A3B-NPU2"
REVISION = "f658a85cb55b4307b4505e5d780b9927e1516b46"
SHA256 = "62f6880181efe868f118bb1de927e4811dd43160276158e02abeb35fdcdafda9"
# the bf16 checkpoint FLM's bundle was derived from (the verify reference)
HF_REPO = "tencent/Hy-Memory-30B-A3B"
HF_REVISION = "64a460a94d5498b7316fb02395c72d01c47a7347"

N_LAYERS, D, VOCAB, EPS = 48, 2048, 120832, 1e-5
NQ, NKV, DH, THETA = 32, 4, 128, 11158840.0
N_EXPERTS, TOP_K, I_EXP, I_DENSE = 128, 8, 768, 6912
ROUTER_SCALE = 2.826
DENSE_LAYERS = (0,)  # first_k_dense_replace = 1
N_CHUNKS = I_DENSE // I_EXP  # a dense FFN as expert-shaped chunks
assert N_CHUNKS * I_EXP == I_DENSE and N_CHUNKS == TOP_K + 1

RB, CB, G = q35_weights.RB, q35_weights.CB, q35_weights.G
Q4K_BYTES, Q8_BYTES = q35_weights.Q4K_BYTES, q35_weights.Q8_BYTES


def name(layer, part):
    return f"model.layer.{layer}.{part}"


def is_dense(layer):
    return layer in DENSE_LAYERS


def bundle_path(source=None):
    """`source` (else $Q4NX_MODEL_SOURCE) when it is model.q4nx or a directory
    holding it, else the Hub download of REPO at REVISION. A downloaded file
    is checked against SHA256."""
    source = source or os.environ.get("Q4NX_MODEL_SOURCE")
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


class HyMemoryQ4nx(q35_weights.Q4nx):
    """The bundle by layer, as float32 numpy (dequantized) or raw blocks."""

    name = staticmethod(name)

    def __init__(self, path=None):
        import json

        self.path = Path(bundle_path(path))
        with open(self.path, "rb") as f:
            n = int(np.frombuffer(f.read(8), "<u8")[0])
            self.hdr = json.loads(f.read(n))
        self.off = 8 + n
        self.mm = np.memmap(self.path, np.uint8, "r")

    def tokenizer(self):
        from tokenizers import Tokenizer

        local = Path(self.path).parent / "tokenizer.json"
        if local.is_file():
            return Tokenizer.from_file(str(local))
        from huggingface_hub import hf_hub_download

        return Tokenizer.from_file(
            hf_hub_download(REPO, "tokenizer.json", revision=REVISION)
        )

    def block_rows(self, name_, b0, b1, nbj_cols=None):
        """Raw blocks [b1 - b0, nbj, BB] of row blocks b0..b1 of `name_`, or of
        column blocks nbj_cols = (c0, c1) of them."""
        nbi, nbj, nb = self.shape(name_)
        t = np.asarray(self.raw(name_)).reshape(nbi, nbj, nb)[b0:b1]
        if nbj_cols is not None:
            t = t[:, nbj_cols[0] : nbj_cols[1]]
        return t

    def rows(self, name_, r0, r1):
        """Rows r0..r1 (multiples of RB) of the block tensor `name_` alone, as
        a reader that has them under the same name: one expert of a stacked
        tensor, without reading the others."""
        nbi, nbj, nb = self.shape(name_)
        assert r0 % RB == 0 and r1 % RB == 0 and 0 <= r0 < r1 <= nbi * RB
        s, _ = self.hdr[name_]["data_offsets"]
        b0 = self.off + s + r0 // RB * nbj * nb
        sub = self.mm[b0 : b0 + (r1 - r0) // RB * nbj * nb]
        t = q35_weights.Q4nx.__new__(q35_weights.Q4nx)
        t.hdr = {
            name_: {
                "shape": [(r1 - r0) // RB, nbj, nb],
                "data_offsets": [0, sub.size],
                "dtype": "I8",
            }
        }
        t.off, t.mm = 0, sub
        return t

    def mat(self, layer, part, rows, K):
        return self.dequant(name(layer, part), rows, K)

    def vec(self, layer, part):
        return self.bf16(name(layer, part))

    def attn(self, layer):
        """(q [4096, D], k, v [512, D], o [D, 4096], q_norm, k_norm)."""
        sa = "self_attn."
        return (
            self.mat(layer, sa + "q_proj.weight", NQ * DH, D),
            self.mat(layer, sa + "k_proj.weight", NKV * DH, D),
            self.mat(layer, sa + "v_proj.weight", NKV * DH, D),
            self.mat(layer, sa + "o_proj.weight", D, NQ * DH),
            self.vec(layer, sa + "q_norm.weight"),
            self.vec(layer, sa + "k_norm.weight"),
        )

    def norms(self, layer):
        return (
            self.vec(layer, "input_layernorm.weight"),
            self.vec(layer, "post_attention_layernorm.weight"),
        )

    def router(self, layer):
        """(router [N_EXPERTS, D], expert bias float32 [N_EXPERTS]) of a MoE
        layer."""
        return (
            self.vec(layer, "moe_router.weight").T,
            self.bf16(name(layer, "moe_expert_bias")),
        )

    # ---- the FFN as the decode runs it: N_EXPERTS expert slots and a shared
    # slot, raw Q4K blocks

    def ffn_blocks(self, layer):
        """(gate, up [N_EXPERTS * I_EXP / 32, D / 256, BB], down [N_EXPERTS *
        D / 32, I_EXP / 256, BB], shared (gate, up, down) of one expert's
        shape). A dense layer's chunks 0-7 fill the first 8 expert slots (the
        rest are zero) and chunk 8 the shared one."""
        rb_i, cb_i = I_EXP // RB, I_EXP // CB
        if not is_dense(layer):
            m = lambda p: np.asarray(  # noqa: E731
                self.raw(name(layer, f"mlp.{p}.weight"))
            ).reshape(self.shape(name(layer, f"mlp.{p}.weight")))
            return (
                m("gate_exps_proj"),
                m("up_exps_proj"),
                m("down_exps_proj"),
                (
                    m("share_gate_exps_proj"),
                    m("share_up_exps_proj"),
                    m("share_down_exps_proj"),
                ),
            )
        g, u, dn = (
            self.block_rows(name(layer, f"mlp.{p}_proj.weight"), 0, None)
            for p in ("gate", "up", "down")
        )
        gate = np.zeros((N_EXPERTS * rb_i, D // CB, Q4K_BYTES), np.uint8)
        up = np.zeros_like(gate)
        down = np.zeros((N_EXPERTS * D // RB, cb_i, Q4K_BYTES), np.uint8)
        for c in range(TOP_K):
            gate[c * rb_i : (c + 1) * rb_i] = g[c * rb_i : (c + 1) * rb_i]
            up[c * rb_i : (c + 1) * rb_i] = u[c * rb_i : (c + 1) * rb_i]
            down[c * D // RB : (c + 1) * D // RB] = dn[:, c * cb_i : (c + 1) * cb_i]
        c = TOP_K
        shared = (
            g[c * rb_i : (c + 1) * rb_i],
            u[c * rb_i : (c + 1) * rb_i],
            np.ascontiguousarray(dn[:, c * cb_i : (c + 1) * cb_i]),
        )
        return gate, up, down, shared

    # ---- dequantized, for the host reference

    def dense_ffn(self, layer):
        """(gate, up [I_DENSE, D], down [D, I_DENSE]) of a dense layer."""
        mp = "mlp."
        return (
            self.mat(layer, mp + "gate_proj.weight", I_DENSE, D),
            self.mat(layer, mp + "up_proj.weight", I_DENSE, D),
            self.mat(layer, mp + "down_proj.weight", D, I_DENSE),
        )

    def shared_expert(self, layer):
        """(gate, up [I_EXP, D], down [D, I_EXP]) of a MoE layer's shared
        expert."""
        mp = "mlp.share_"
        return (
            self.mat(layer, mp + "gate_exps_proj.weight", I_EXP, D),
            self.mat(layer, mp + "up_exps_proj.weight", I_EXP, D),
            self.mat(layer, mp + "down_exps_proj.weight", D, I_EXP),
        )

    # dequantized experts are large: room for a token's and some reuse
    @functools.lru_cache(maxsize=512)
    def expert(self, layer, e):
        """(gate, up [I_EXP, D], down [D, I_EXP]) of expert e."""
        rows = lambda part, n, K: self.dequant_rows(  # noqa: E731
            name(layer, f"mlp.{part}_exps_proj.weight"), e * n, (e + 1) * n, K
        )
        return rows("gate", I_EXP, D), rows("up", I_EXP, D), rows("down", D, I_EXP)

    def embed(self, ids):
        t = np.asarray(self.raw("model.embed_tokens.weight")).view(bfloat16)
        return t.reshape(VOCAB, D)[np.asarray(ids)].astype(np.float32)

    def final_norm(self):
        return self.bf16("model.norm.weight")

    @functools.cached_property
    def lm_head(self):
        """float32 [VOCAB, D] (the Q8 values, exact)."""
        return self.dequant("lm_head.weight", VOCAB, D)

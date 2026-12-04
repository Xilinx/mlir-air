# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The GPT-OSS-20B DFlash (z-lab) and DFlare (AngelSlim) drafters in torch:
the reference tests/check_drafter.py checks the NPU drafter against, and the
drafter of the staging loop stage_dflare.py.

Both are 8-layer Qwen3-style decoders (hidden 2880, 64 x 64 query heads, 8 KV
heads, attention bias, YaRN RoPE) over a block of 8 tokens, attending to the
context K/V of the target taps without a causal mask. DFlash fuses its taps
with one projection shared by every layer; DFlare mixes them per layer with a
softmax over learned weights (BF16 einsum, one rounding) and projects the
context K/V with separate target-side weights. Implemented from z-lab's
dflash.py and the DFlare description; checked against greedy decoding of the
HF target, whose output it reproduces.
"""

from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3Config,
    Qwen3RotaryEmbedding,
    rotate_half,
)

BF16 = torch.bfloat16
REVISIONS = {
    "z-lab/gpt-oss-20b-DFlash": "d53f6551543204c859e8bbaaddbd15d11b447af9",
    "AngelSlim/Gpt-oss-20b-dflare": "7c4c0a31ad7b387a4c2c67350c3d86776844c034",
    "openai/gpt-oss-20b": "6cee5e81ee83917806bbde320786a8fb61efebee",
}


def snapshot(repo):
    """The pinned snapshot directory of repo (downloaded when not cached)."""
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo, revision=REVISIONS[repo]))


def rmsnorm(x, w, eps):
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return w * xf.to(x.dtype)


def rope(x, cos, sin):
    # x [1, heads, n, d]; cos/sin [1, n, d]
    return x * cos.unsqueeze(1) + rotate_half(x) * sin.unsqueeze(1)


class Drafter:
    def __init__(self, source, arch, device):
        """source: a pinned repo id or a snapshot directory."""
        snap = snapshot(source) if source in REVISIONS else Path(source)
        self.cfg = Qwen3Config.from_pretrained(snap)
        self.W = load_file(str(snap / "model.safetensors"), device=device)
        self.arch = arch
        self.L = self.cfg.num_hidden_layers
        self.eps = self.cfg.rms_norm_eps
        self.taps = self.cfg.dflash_config["target_layer_ids"]
        self.mask_id = self.cfg.dflash_config["mask_token_id"]
        self.block = self.cfg.block_size
        self.H, self.D = self.cfg.num_attention_heads, self.cfg.head_dim
        self.KV = self.cfg.num_key_value_heads
        self.rot = Qwen3RotaryEmbedding(self.cfg, device=device)
        if arch == "dflare":
            logits = self.W["layer_fusion_weights"].float()
            self.coef = torch.softmax(logits, -1).to(BF16)
            assert self.coef.shape == (self.L, len(self.taps))
        self.reset()

    def reset(self):
        self.kc = [None] * self.L
        self.vc = [None] * self.L

    def lin(self, x, name):
        return F.linear(x, self.W[name + ".weight"], self.W.get(name + ".bias"))

    def features(self, taps):
        """taps: list of [n, hidden] BF16 -> per-layer context features."""
        norm = self.W["hidden_norm.weight"]
        if self.arch == "dflash":
            f = rmsnorm(
                F.linear(torch.cat(taps, -1), self.W["fc.weight"]), norm, self.eps
            )
            return [f] * self.L
        stacked = torch.stack(taps, 0).float()  # [T, n, h]
        mixed = torch.einsum("tnh,lt->lnh", stacked, self.coef.float()).to(BF16)
        return [rmsnorm(mixed[i], norm, self.eps) for i in range(self.L)]

    def heads(self, x, n, heads):
        return x.view(1, n, heads, self.D)

    def context_kv(self, taps, positions):
        """Each layer's context K and V [1, KV heads, n, head dim] of taps
        (list of [n, hidden] BF16) at positions."""
        n = len(positions)
        cos, sin = self.rot(taps[0][None], positions[None])
        suffix = "_target" if self.arch == "dflare" else ""
        K, V = [], []
        for i, f in enumerate(self.features(taps)):
            a = f"layers.{i}.self_attn."
            k = self.heads(self.lin(f[None], a + "k_proj" + suffix), n, self.KV)
            k = rmsnorm(k, self.W[a + "k_norm.weight"], self.eps).transpose(1, 2)
            v = self.heads(self.lin(f[None], a + "v_proj" + suffix), n, self.KV)
            K.append(rope(k, cos, sin))
            V.append(v.transpose(1, 2))
        return K, V

    def context_length(self):
        return 0 if self.kc[0] is None else self.kc[0].shape[2]

    def append(self, K, V, position):
        """The context from position on replaced by K, V (context_kv's)."""
        if position > self.context_length():
            raise ValueError(
                f"context rows {self.context_length()} .. {position} are missing"
            )
        for i in range(self.L):
            if position == 0:
                self.kc[i], self.vc[i] = K[i], V[i]
                continue
            kc, vc = self.kc[i][:, :, :position], self.vc[i][:, :, :position]
            self.kc[i] = torch.cat([kc, K[i]], 2)
            self.vc[i] = torch.cat([vc, V[i]], 2)

    def add_context(self, taps, positions):
        self.append(*self.context_kv(taps, positions), int(positions[0]))

    def draft(self, embed, positions, lm_head):
        n = embed.shape[1]
        cos, sin = self.rot(embed, positions[None])
        h = embed
        for i in range(self.L):
            a = f"layers.{i}."
            x = rmsnorm(h, self.W[a + "input_layernorm.weight"], self.eps)
            s = a + "self_attn."
            q = self.heads(self.lin(x, s + "q_proj"), n, self.H)
            q = rmsnorm(q, self.W[s + "q_norm.weight"], self.eps).transpose(1, 2)
            k = self.heads(self.lin(x, s + "k_proj"), n, self.KV)
            k = rmsnorm(k, self.W[s + "k_norm.weight"], self.eps).transpose(1, 2)
            v = self.heads(self.lin(x, s + "v_proj"), n, self.KV).transpose(1, 2)
            q, k = rope(q, cos, sin), rope(k, cos, sin)
            K = torch.cat([self.kc[i], k], 2)
            V = torch.cat([self.vc[i], v], 2)
            g = self.H // self.KV
            K = K.repeat_interleave(g, 1)
            V = V.repeat_interleave(g, 1)
            w = torch.softmax((q @ K.transpose(-1, -2)).float() * self.D**-0.5, -1)
            o = (w.to(BF16) @ V).transpose(1, 2).reshape(1, n, -1).contiguous()
            h = h + self.lin(o, s + "o_proj")
            x = rmsnorm(h, self.W[a + "post_attention_layernorm.weight"], self.eps)
            m = a + "mlp."
            g = F.silu(self.lin(x, m + "gate_proj")) * self.lin(x, m + "up_proj")
            h = h + self.lin(g, m + "down_proj")
        h = rmsnorm(h, self.W["norm.weight"], self.eps)
        return lm_head(h[:, 1:]).argmax(-1)[0]

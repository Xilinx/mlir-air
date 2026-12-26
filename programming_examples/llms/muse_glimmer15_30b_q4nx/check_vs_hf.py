# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The reference against transformers' Muse Glimmer text model fed the same
dequantized weights: decoder layers (a sliding-window layer and a full one,
on a prompt and then decode steps that carry the caches over, with a short
window so that the prompt crosses it), the embedding's norm, and the final
norm, LM head and softcap."""

import argparse
import json
import sys

import numpy as np
import torch

import muse_glimmer15_30b_q4nx_weights as W
from reference import Reference, rmsnorm, softcap, t


def hf_config(w, window):
    from transformers.models.muse_glimmer.configuration_muse_glimmer import (
        MuseGlimmerTextConfig,
    )

    cfg = json.load(open(w.file("config.json")))
    keep = {k: v for k, v in cfg.items() if k != "vision_config"}
    c = MuseGlimmerTextConfig(**keep)
    c.sliding_window = window
    c._attn_implementation = "eager"
    return c


def hf_layer(w, cfg, l):
    """transformers' decoder layer l with the bundle's weights."""
    from transformers.models.muse_glimmer import modeling_muse_glimmer as M

    layer = M.MuseGlimmerTextDecoderLayer(cfg, l).float().eval()
    q, g, k, v, o, qn, kn = w.attn(l)
    # the model's q / k norms have no weight: q is scaled by qk_scale_factor
    assert np.all(qn == np.float32(W.QK_SCALE)) and np.all(kn == 1), (qn, kn)
    sd = {
        "self_attn.q_proj.weight": q,
        "self_attn.gate_proj.weight": g,
        "self_attn.k_proj.weight": k,
        "self_attn.v_proj.weight": v,
        "self_attn.o_proj.weight": o,
    }
    names = (
        "input_layernorm",
        "post_attention_layernorm",
        "pre_feedforward_layernorm",
        "post_feedforward_layernorm",
    )
    for n, x in zip(names, w.norms(l)):
        sd[n + ".weight"] = x - 1  # the model's centred RMSNorm takes 1 + w
    sd["mlp.gate_proj.weight"], sd["mlp.up_proj.weight"], sd["mlp.down_proj.weight"] = (
        w.mlp(l)
    )
    missing = layer.load_state_dict({k: t(v) for k, v in sd.items()}, strict=False)
    assert not missing.missing_keys and not missing.unexpected_keys, missing
    return layer


def cos(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return float(a @ b / (a.norm() * b.norm()))


def mask(cfg, l, pos, n, window):
    """The additive mask of n queries from position pos over pos + n keys."""
    q = torch.arange(pos, pos + n)[:, None]
    k = torch.arange(pos + n)[None]
    drop = k > q
    if not W.is_full(l):
        drop |= q - k >= window
    return torch.zeros(n, pos + n).masked_fill(drop, float("-inf"))[None, None]


@torch.no_grad()
def check_layer(w, cfg, l, x, steps, window):
    from transformers.models.muse_glimmer import modeling_muse_glimmer as M
    from transformers.cache_utils import DynamicCache

    layer = hf_layer(w, cfg, l)
    rot = M.MuseGlimmerTextRotaryEmbedding(cfg)
    # every key kept: the mask applies the window (transformers' sliding
    # cache would drop keys below it, the reference keeps them all)
    cache = DynamicCache()
    ref = Reference(w, layers=[l], window=window)
    worst, pos = 1.0, 0
    for chunk in [x[:-steps]] + [x[i : i + 1] for i in range(len(x) - steps, len(x))]:
        n = chunk.shape[0]
        ids = torch.arange(pos, pos + n)[None]
        h = layer(
            chunk[None],
            position_embeddings=None if W.is_full(l) else rot(chunk[None], ids),
            attention_mask=mask(cfg, l, pos, n, window),
            position_ids=ids,
            cache=cache,
        )
        h = h[0] if isinstance(h, tuple) else h
        got = ref.layer(l, chunk)
        ref.pos = pos = pos + n
        c = cos(got, h[0])
        # a NaN would never lower the minimum
        worst = min(worst, c) if np.isfinite(c) else -1.0
        kind = "full" if W.is_full(l) else "sliding"
        print(f"layer {l} ({kind}) tokens {pos - n}..{pos - 1}: cos {c:.7f}")
    return worst


@torch.no_grad()
def check_ends(w, cfg, ids):
    """The embedding with its weightless norm, and the final norm, LM head
    and softcap, against transformers' modules on the same weights."""
    from transformers.models.muse_glimmer import modeling_muse_glimmer as M

    e = t(w.embed(ids))
    emb = M.MuseGlimmerRMSNorm(eps=cfg.rms_norm_eps, with_scale=False)
    c1 = cos(rmsnorm(e), emb(e))
    fn = M.MuseGlimmerRMSNorm(W.D, eps=cfg.rms_norm_eps)
    fn.weight.data = t(w.final_norm())
    h = e[-1]
    rows = t(w.lm_head_rows(0, 4096))  # a slice of the head is enough
    ref = softcap(rows @ rmsnorm(h, t(w.final_norm())))
    z = rows @ fn(h)
    z = torch.tanh(z * cfg.output_multiplier / cfg.final_logit_softcapping)
    c2 = cos(ref, z * cfg.final_logit_softcapping)
    print(f"embedding norm: cos {c1:.7f}; final norm + head + softcap: cos {c2:.7f}")
    return min(c1, c2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="0,3")
    ap.add_argument("--tokens", type=int, default=12)
    ap.add_argument(
        "--steps", type=int, default=3, help="decode steps after the prompt"
    )
    ap.add_argument(
        "--window", type=int, default=8, help="sliding window for the check"
    )
    a = ap.parse_args()
    w = W.MuseQ4nx()
    cfg = hf_config(w, a.window)
    ids = list(range(1000, 1000 + a.tokens))
    x = rmsnorm(t(w.embed(ids)))  # the first layer's input
    worst = check_ends(w, cfg, ids)
    for l in a.layers.split(","):
        worst = min(worst, check_layer(w, cfg, int(l), x, a.steps, a.window))
    ok = worst >= 0.9999
    print("PASS!" if ok else f"failed: worst cos {worst:.7f}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

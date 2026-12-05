# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Two checks of the host reference against transformers' hy_v3:

- the reference's layers against HYV3DecoderLayer fed the same dequantized
  weights, on a prompt and then decode steps that carry the KV cache over
  (layer 0 is the dense one);
- with --hf-dir, the bundle's tensors against the bf16 checkpoint they were
  quantized from: the bf16 / float32 ones exactly, the Q4_K ones by cosine.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

import hy_memory_30b_a3b_q4nx_weights as W
from reference import Reference, t


def hf_config(w):
    from transformers.models.hy_v3.configuration_hy_v3 import HYV3Config

    path = Path(w.path).parent / "config.json"
    if not path.is_file():
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(W.REPO, "config.json", revision=W.REVISION)
    c = HYV3Config(**json.load(open(path)))
    # the experts are expert_hidden_dim wide; hy_v3 reads moe_intermediate_size
    c.moe_intermediate_size = c.expert_hidden_dim
    c._attn_implementation = "eager"
    return c


def hf_layer(w, cfg, l):
    """transformers' decoder layer l with the bundle's weights."""
    from transformers.models.hy_v3 import modeling_hy_v3 as M

    layer = M.HYV3DecoderLayer(cfg, l).float().eval()
    sd = {}
    sd["input_layernorm.weight"], sd["post_attention_layernorm.weight"] = w.norms(l)
    q, k, v, o, qn, kn = w.attn(l)
    sd["self_attn.q_proj.weight"], sd["self_attn.k_proj.weight"] = q, k
    sd["self_attn.v_proj.weight"], sd["self_attn.o_proj.weight"] = v, o
    sd["self_attn.q_norm.weight"], sd["self_attn.k_norm.weight"] = qn, kn
    if W.is_dense(l):
        g, u, d = w.dense_ffn(l)
        sd["mlp.gate_proj.weight"], sd["mlp.up_proj.weight"] = g, u
        sd["mlp.down_proj.weight"] = d
    else:
        sd["mlp.gate.weight"], sd["mlp.e_score_correction_bias"] = w.router(l)
        ex = [w.expert(l, e) for e in range(W.N_EXPERTS)]
        sd["mlp.experts.gate_up_proj"] = np.stack([np.concatenate(e[:2]) for e in ex])
        sd["mlp.experts.down_proj"] = np.stack([e[2] for e in ex])
        w.expert.cache_clear()
        g, u, d = w.shared_expert(l)
        sd["mlp.shared_experts.gate_proj.weight"] = g
        sd["mlp.shared_experts.up_proj.weight"] = u
        sd["mlp.shared_experts.down_proj.weight"] = d
    missing = layer.load_state_dict({k: t(v) for k, v in sd.items()}, strict=False)
    assert not missing.missing_keys and not missing.unexpected_keys, missing
    return layer


def cos(a, b):
    a = torch.as_tensor(np.asarray(a)).flatten().double()
    b = torch.as_tensor(np.asarray(b)).flatten().double()
    return float(a @ b / (a.norm() * b.norm()))


@torch.no_grad()
def check(w, cfg, l, x, steps):
    from transformers.cache_utils import DynamicCache
    from transformers.models.hy_v3 import modeling_hy_v3 as M

    layer = hf_layer(w, cfg, l)
    rot = M.HYV3RotaryEmbedding(cfg)
    cache = DynamicCache(config=cfg)
    ref = Reference(w, layers=[l])
    worst = 1.0
    pos = 0
    for chunk in [x[:-steps]] + [x[i : i + 1] for i in range(len(x) - steps, len(x))]:
        n = chunk.shape[0]
        ids = torch.arange(pos, pos + n)[None]
        mask = None
        if n > 1:
            mask = torch.full((n, pos + n), float("-inf")).triu(pos + 1)[None, None]
        h = layer(
            chunk[None],
            position_embeddings=rot(chunk[None], ids),
            attention_mask=mask,
            position_ids=ids,
            past_key_values=cache,
        )
        h = h[0] if isinstance(h, tuple) else h
        got = ref.layer(l, chunk)
        ref.pos = pos = pos + n
        c = cos(got, h[0])
        # a NaN would never lower the minimum
        worst = min(worst, c) if np.isfinite(c) else -1.0
        print(f"layer {l} tokens {pos - n}..{pos - 1}: cos {c:.7f}")
    return worst


def check_bundle(w, hf_dir, layers):
    """The bundle against the bf16 checkpoint: (exact mismatches, worst Q4_K
    cosine)."""
    from safetensors import safe_open

    hf_dir = Path(hf_dir)
    where = json.loads((hf_dir / "model.safetensors.index.json").read_text())
    where = where["weight_map"]
    files = {}

    def hf(n):
        f = where[n]
        if f not in files:
            files[f] = safe_open(str(hf_dir / f), "pt")
        return files[f].get_tensor(n).float().numpy()

    bad, worst = 0, 1.0

    def exact(what, got, want):
        nonlocal bad
        ok = np.array_equal(np.asarray(got, np.float32), want.astype(np.float32))
        bad += not ok
        print(f"{what}: {'exact' if ok else 'DIFFERS'}")

    def close(what, got, want):
        nonlocal worst
        c = cos(got, want)
        # a NaN would never lower the minimum
        worst = min(worst, c) if np.isfinite(c) else -1.0
        print(f"{what}: cos {c:.5f}")

    exact(
        "embed",
        w.embed(np.arange(0, W.VOCAB, 997)),
        hf("model.embed_tokens.weight")[::997],
    )
    exact("final norm", w.final_norm(), hf("model.norm.weight"))
    close("lm_head rows 0..4096", w.lm_head[:4096], hf("lm_head.weight")[:4096])
    for l in layers:
        h = f"model.layers.{l}."
        n1, n2 = w.norms(l)
        exact(f"L{l} input norm", n1, hf(h + "input_layernorm.weight"))
        exact(f"L{l} post norm", n2, hf(h + "post_attention_layernorm.weight"))
        q, k, v, o, qn, kn = w.attn(l)
        for nm, got in (("q", q), ("k", k), ("v", v), ("o", o)):
            close(f"L{l} {nm}_proj", got, hf(h + f"self_attn.{nm}_proj.weight"))
        exact(f"L{l} q_norm", qn, hf(h + "self_attn.q_norm.weight"))
        exact(f"L{l} k_norm", kn, hf(h + "self_attn.k_norm.weight"))
        if W.is_dense(l):
            for nm, got in zip(("gate", "up", "down"), w.dense_ffn(l)):
                close(f"L{l} dense {nm}", got, hf(h + f"mlp.{nm}_proj.weight"))
            continue
        r, b = w.router(l)
        exact(f"L{l} router", r, hf(h + "mlp.router.gate.weight"))
        exact(f"L{l} expert bias", b, hf(h + "mlp.expert_bias"))
        for nm, got in zip(("gate", "up", "down"), w.shared_expert(l)):
            close(f"L{l} shared {nm}", got, hf(h + f"mlp.shared_mlp.{nm}_proj.weight"))
        for e in (0, 77, W.N_EXPERTS - 1):
            for nm, got in zip(("gate", "up", "down"), w.expert(l, e)):
                want = hf(h + f"mlp.experts.{e}.{nm}_proj.weight")
                close(f"L{l} expert {e} {nm}", got, want)
    return bad, worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="0,1,47")
    ap.add_argument("--tokens", type=int, default=12)
    ap.add_argument(
        "--steps", type=int, default=3, help="decode steps after the prompt"
    )
    ap.add_argument(
        "--hf-dir", help="the bf16 checkpoint: also check the bundle against it"
    )
    a = ap.parse_args()
    w = W.HyMemoryQ4nx()
    layers = [int(l) for l in a.layers.split(",")]
    ok = True
    if a.hf_dir:
        bad, qworst = check_bundle(w, a.hf_dir, layers)
        # a Q4_K tensor against the bf16 tensor it was quantized from
        ok &= bad == 0 and qworst >= 0.99
        print(f"bundle: {bad} exact mismatches, worst Q4_K cos {qworst:.5f}")
    cfg = hf_config(w)
    # token embeddings as the layer input
    x = t(w.embed(list(range(1000, 1000 + a.tokens))))
    worst = min(check(w, cfg, l, x, a.steps) for l in layers)
    ok &= worst >= 0.9999
    print("PASS!" if ok else f"failed: worst cos {worst:.7f}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

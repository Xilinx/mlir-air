# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The reference against transformers' Qwen4 MoE text model (qwen4_moe)
fed the same dequantized weights, on a prompt and then decode steps that
carry the caches over.

A Qwen4 layer's input is the 4 hyper-connection streams, and the n-gram
block and the sparse-attention indexer need the token ids and the
compression mask the model builds, so transformers runs the model's first
--layers layers (Qwen4MoeTextModel with num_hidden_layers cut), not one
decoder layer alone. Compared per call: every layer's output streams and
the head mixer's output. The n-gram table is not loaded into transformers'
embedding (82 GB in float32): its rows are gathered from the table file.
"""

import argparse
import json
import sys

import numpy as np
import torch

import qwen4_35b_a3b_q4nx_weights as W
from reference import Reference, t


def hf_config(w, n_layers):
    from transformers.models.qwen4_moe.configuration_qwen4_moe import (
        Qwen4MoeTextConfig,
    )

    path = w.path.parent / "config.json"
    if not path.is_file():
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(W.REPO, "config.json", revision=W.REVISION)
    cfg = dict(json.load(open(path)).get("text_config"))
    cfg["num_hidden_layers"] = n_layers
    cfg["layer_types"] = cfg["layer_types"][:n_layers]
    c = Qwen4MoeTextConfig(**cfg)
    c._attn_implementation = "eager"
    return c


class TableRows(torch.nn.Module):
    """The n-gram embedding: row ids -> the table's rows (float32)."""

    def __init__(self, table):
        super().__init__()
        self.table = table
        # transformers reads the embedding's device from .weight
        self.register_buffer("weight", torch.empty(0), persistent=False)

    def forward(self, ids):
        rows = self.table.rows(ids.flatten().tolist())
        return t(rows).view(*ids.shape, W.PLE_ROW)


def check_hash_constants(w):
    """transformers' n-gram hash constants against the bundle's."""
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M

    cfg = hf_config(w, W.PLE_LAYER + 1)
    mult = M._build_layer_multipliers(
        cfg.vocab_size, cfg.ngram_size, 0, cfg.seed
    ).tolist()
    sizes = [
        M._find_nth_prime_after(cfg.ngram_vocab_size_base - 1, h + 1)
        for h in range(W.PLE_HEADS)
    ]
    offs = list(np.cumsum([0] + sizes[:-1]))
    ok = (
        mult == w.i64("model.ple.layer_multipliers").tolist()
        and sizes == w.i64("model.ple.head_vocab_sizes").tolist()
        and offs == w.i64("model.ple.head_offsets").tolist()
    )
    print(f"n-gram hash constants match transformers: {ok}")
    return ok


def mixer_sd(m, prefix, sd):
    norm, down, up, inject = m
    sd[prefix + "hc_norm.weight"] = norm - 1  # the model's RMSNorm takes 1 + w
    sd[prefix + "input_mix_weight_down.weight"] = down
    sd[prefix + "input_mix_weight_up.weight"] = up
    if inject is not None:
        sd[prefix + "block_inject_weight.weight"] = inject


def hf_model(w, cfg):
    """transformers' text model, cut to cfg.num_hidden_layers layers, with
    the bundle's weights."""
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M

    with torch.device("meta"):
        model = M.Qwen4MoeTextModel(cfg)
    sd = {"embed_tokens.weight": w.embed(np.arange(W.VOCAB))}
    mixer_sd(w.mixer(None, None), "hyper_connection_mixer.", sd)
    for l in range(cfg.num_hidden_layers):
        p = f"layers.{l}."
        mixer_sd(w.mixer(l, "hc_attn"), p + "attn_hyper_connection.", sd)
        mixer_sd(w.mixer(l, "hc_ffn"), p + "mlp_hyper_connection.", sd)
        if W.is_attention(l):
            q, g, k, v, o, qn, kn = w.attn(l)
            # transformers' q_proj rows run [q, gate] per head
            qg = np.stack([q.reshape(W.NQ, W.DH, -1), g.reshape(W.NQ, W.DH, -1)], 1)
            a = p + "self_attn."
            sd[a + "q_proj.weight"] = qg.reshape(2 * W.NQ * W.DH, -1)
            sd[a + "k_proj.weight"], sd[a + "v_proj.weight"] = k, v
            sd[a + "o_proj.weight"] = o
            sd[a + "q_norm.weight"], sd[a + "k_norm.weight"] = qn - 1, kn - 1
            iq, ik, iqn, ikn = w.indexer(l)
            sd[a + "indexer.index_qk_proj.weight"] = np.concatenate([iq, ik])
            sd[a + "indexer.q_layernorm.weight"] = iqn - 1
            sd[a + "indexer.k_layernorm.weight"] = ikn - 1
        else:
            qkv, z, out, al, be, conv, nrm, a_, dt = w.gdn(l)
            a = p + "linear_attn."
            sd[a + "in_proj_qkv.weight"], sd[a + "in_proj_z.weight"] = qkv, z
            sd[a + "in_proj_a.weight"], sd[a + "in_proj_b.weight"] = al, be
            sd[a + "out_proj.weight"] = out
            sd[a + "conv1d.weight"] = conv[:, None, :]
            sd[a + "norm.weight"] = nrm  # the gated norm takes w
            sd[a + "A_log"] = np.log(-a_)
            sd[a + "dt_bias"] = dt
        if l == W.PLE_LAYER:
            key, value, conv, nk, nq, nc = w.ple(l)
            a = p + "ple."
            sd[a + "key_proj.weight"], sd[a + "value_proj.weight"] = key, value
            sd[a + "conv1d.weight"] = conv[:, None, :]
            sd[a + "norm_key.weight"] = nk - 1
            sd[a + "norm_query.weight"] = nq - 1
            sd[a + "norm_conv.weight"] = nc - 1
            e = a + "ple_embedding."
            sd[e + "layer_multipliers"] = w.i64("model.ple.layer_multipliers")
            sd[e + "ngram_heads_offsets"] = w.i64("model.ple.head_offsets")
            sd[e + "ngram_heads_vocab_sizes"] = w.i64("model.ple.head_vocab_sizes")
        router, sgate = w.router(l)
        m = p + "mlp."
        sd[m + "gate.weight"] = router
        sd[m + "shared_expert_gate.weight"] = sgate[None]
        sg, su, sdn = w.shared(l)
        sd[m + "shared_expert.gate_proj.weight"] = sg
        sd[m + "shared_expert.up_proj.weight"] = su
        sd[m + "shared_expert.down_proj.weight"] = sdn
        ex = [w.expert(l, e) for e in range(W.N_EXPERTS)]
        sd[m + "experts.gate_up_proj"] = np.stack([np.concatenate(e[:2]) for e in ex])
        sd[m + "experts.down_proj"] = np.stack([e[2] for e in ex])
        w.expert.cache_clear()
    if cfg.num_hidden_layers > W.PLE_LAYER:
        model.layers[W.PLE_LAYER].ple.ple_embedding.ngram_embedding = TableRows(w.ngram)
    res = model.load_state_dict(
        {k: t(v) for k, v in sd.items()}, strict=False, assign=True
    )
    assert not res.unexpected_keys, res.unexpected_keys
    left = [n for n, p in model.named_parameters() if p.is_meta]
    assert not left, left
    model.rotary_emb = M.Qwen4MoeTextRotaryEmbedding(cfg)  # its buffers were meta
    return model.float().eval()


def cos(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return float(a @ b / (a.norm() * b.norm()))


@torch.no_grad()
def check(w, n_layers, ids, steps):
    from transformers.cache_utils import DynamicCache

    cfg = hf_config(w, n_layers)
    model = hf_model(w, cfg)
    cache = DynamicCache(config=cfg)
    ref = Reference(w, layers=list(range(n_layers)))
    seen = {}  # layer -> its output streams, by forward hooks
    for l, layer in enumerate(model.layers):
        layer.register_forward_hook(lambda m, i, o, l=l: seen.__setitem__(l, o))
    worst = 1.0
    n_prompt = len(ids) - steps
    for chunk in [ids[:n_prompt]] + [ids[i : i + 1] for i in range(n_prompt, len(ids))]:
        p0 = ref.pos
        out = model(
            input_ids=torch.tensor([chunk]),
            cache=cache,
            use_cache=True,
        )
        collect = {}
        res = ref.forward(chunk, collect=collect, lm=False)
        cs = [cos(collect[l]["out"], seen[l][0]) for l in range(n_layers)]
        ch = cos(ref.head(res), out.last_hidden_state[0])
        for c in cs + [ch]:  # a NaN would never lower the minimum
            worst = min(worst, c) if np.isfinite(c) else -1.0
        print(
            f"tokens {p0}..{ref.pos - 1}: layers "
            + " ".join(f"{c:.7f}" for c in cs)
            + f"  head {ch:.7f}"
        )
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=4, help="the first N layers")
    ap.add_argument("--tokens", type=int, default=12)
    ap.add_argument(
        "--steps", type=int, default=3, help="decode steps after the prompt"
    )
    a = ap.parse_args()
    w = W.Qwen4Q4nx()
    ok = check_hash_constants(w)
    rng = np.random.default_rng(0)
    # a prompt with a repeat (n-gram rows seen twice) and an EOS (cuts the context)
    ids = [int(i) for i in rng.integers(1000, 100000, a.tokens)]
    ids[a.tokens // 2] = W.EOS
    ids[a.tokens // 2 + 2 : a.tokens // 2 + 4] = ids[1:3]
    worst = check(w, a.layers, ids, a.steps)
    ok = ok and worst >= 0.9999
    print("PASS!" if ok else f"failed: worst cos {worst:.7f}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

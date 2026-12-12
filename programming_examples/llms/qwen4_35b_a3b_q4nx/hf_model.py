# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""transformers' Qwen4 MoE text model (qwen4_moe) on the CPU, with the
bundle's weights dequantized (check_vs_hf.py, and the dequant reference of
`make accuracy`) or with the bf16 checkpoint's (the bf16 reference of
`make accuracy` and `make tasks`).

The models are built on the meta device and filled a layer at a time, so a
bf16 model never holds a float32 copy of itself. Neither n-gram table is
loaded into transformers' embedding (the checkpoint's is 41 GB in bf16):
its rows are gathered from the file on each call.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import qwen4_35b_a3b_q4nx_weights as W  # noqa: E402
from reference import t  # noqa: E402


def hf_config(path, n_layers=W.N_LAYERS):
    """The text config in the config.json at `path`, cut to n_layers."""
    from transformers.models.qwen4_moe.configuration_qwen4_moe import (
        Qwen4MoeTextConfig,
    )

    cfg = dict(json.load(open(path)).get("text_config"))
    cfg["num_hidden_layers"] = n_layers
    cfg["layer_types"] = cfg["layer_types"][:n_layers]
    c = Qwen4MoeTextConfig(**cfg)
    c._attn_implementation = "eager"
    return c


def bundle_config(w, n_layers=W.N_LAYERS):
    """The text config of the bundle `w`, from next to it or from W.REPO."""
    path = w.path.parent / "config.json"
    if not path.is_file():
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(W.REPO, "config.json", revision=W.REVISION)
    return hf_config(path, n_layers)


class TableRows(torch.nn.Module):
    """The n-gram embedding: row ids -> rows(ids) as `dtype`."""

    def __init__(self, rows, dtype):
        super().__init__()
        self.rows = rows
        # transformers reads the embedding's device and dtype from .weight
        self.register_buffer("weight", torch.empty(0, dtype=dtype), persistent=False)

    def forward(self, ids):
        out = self.rows(ids.flatten().numpy())
        return out.to(self.weight.dtype).view(*ids.shape, -1)


def bundle_rows(table):
    """The bundle's n-gram table (W.NGramTable) as TableRows' rows."""
    return lambda ids: t(table.rows([int(i) for i in ids]))


def checkpoint_rows(files, prefix):
    """The checkpoint's n-gram table, stored as shards `prefix`shard_<i>
    .weight of equal row counts, as TableRows' rows: each shard memory-mapped
    in its safetensors file."""
    shards = {}
    for f in files:
        with open(f, "rb") as fh:
            n = int(np.frombuffer(fh.read(8), "<u8")[0])
            hdr = json.loads(fh.read(n))
        for k, v in hdr.items():
            if k.startswith(prefix + "shard_"):
                i = int(k[len(prefix + "shard_") :].split(".")[0])
                assert v["dtype"] == "BF16", v["dtype"]
                rows, width = v["shape"]
                s, e = v["data_offsets"]
                shards[i] = np.memmap(
                    f, np.uint16, "r", offset=8 + n + s, shape=(rows, width)
                )
    per = shards[0].shape[0]
    assert all(s.shape[0] == per for s in shards.values())

    def rows(ids):
        ids = np.asarray(ids, np.int64)
        out = np.empty((len(ids), shards[0].shape[1]), np.uint16)
        for i in np.unique(ids // per):
            sel = ids // per == i
            out[sel] = shards[int(i)][ids[sel] % per]
        return torch.from_numpy(out).view(torch.bfloat16)

    return rows


def _mixer_sd(m, prefix, sd):
    norm, down, up, inject = m
    sd[prefix + "hc_norm.weight"] = norm - 1  # the model's RMSNorm takes 1 + w
    sd[prefix + "input_mix_weight_down.weight"] = down
    sd[prefix + "input_mix_weight_up.weight"] = up
    if inject is not None:
        sd[prefix + "block_inject_weight.weight"] = inject


def _layer_sd(w, l):
    """Layer l's parameters from the bundle, by their names in the layer."""
    sd = {}
    _mixer_sd(w.mixer(l, "hc_attn"), "attn_hyper_connection.", sd)
    _mixer_sd(w.mixer(l, "hc_ffn"), "mlp_hyper_connection.", sd)
    if W.is_attention(l):
        q, g, k, v, o, qn, kn = w.attn(l)
        # transformers' q_proj rows run [q, gate] per head
        qg = np.stack([q.reshape(W.NQ, W.DH, -1), g.reshape(W.NQ, W.DH, -1)], 1)
        a = "self_attn."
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
        a = "linear_attn."
        sd[a + "in_proj_qkv.weight"], sd[a + "in_proj_z.weight"] = qkv, z
        sd[a + "in_proj_a.weight"], sd[a + "in_proj_b.weight"] = al, be
        sd[a + "out_proj.weight"] = out
        sd[a + "conv1d.weight"] = conv[:, None, :]
        sd[a + "norm.weight"] = nrm  # the gated norm takes w
        sd[a + "A_log"] = np.log(-a_)
        sd[a + "dt_bias"] = dt
    if l == W.PLE_LAYER:
        key, value, conv, nk, nq, nc = w.ple(l)
        a = "ple."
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
    m = "mlp."
    sd[m + "gate.weight"] = router
    sd[m + "shared_expert_gate.weight"] = sgate[None]
    sg, su, sdn = w.shared(l)
    sd[m + "shared_expert.gate_proj.weight"] = sg
    sd[m + "shared_expert.up_proj.weight"] = su
    sd[m + "shared_expert.down_proj.weight"] = sdn
    return sd


def _experts(w, l, dtype, path):
    """Layer l's routed experts as transformers stacks them, as `path`'s
    GEMMs take them, built in `dtype` an expert at a time."""
    gate_up = torch.empty(W.N_EXPERTS, 2 * W.I_EXP, W.D, dtype=dtype)
    down = torch.empty(W.N_EXPERTS, W.D, W.I_EXP, dtype=dtype)
    for e in range(W.N_EXPERTS):
        g, u, d = w.expert(l, e, path)
        gate_up[e, : W.I_EXP], gate_up[e, W.I_EXP :] = t(g), t(u)
        down[e] = t(d)
    w.expert.cache_clear()
    return {"mlp.experts.gate_up_proj": gate_up, "mlp.experts.down_proj": down}


def _load(module, sd, dtype):
    """sd into `module`, each value as `dtype` (integer buffers as they are)."""
    sd = {k: v if torch.is_tensor(v) else t(v) for k, v in sd.items()}
    sd = {k: v.to(dtype) if v.is_floating_point() else v for k, v in sd.items()}
    res = module.load_state_dict(sd, strict=False, assign=True)
    assert not res.unexpected_keys, res.unexpected_keys


def _finish(model, cfg):
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M

    left = [n for n, p in model.named_parameters() if p.is_meta]
    assert not left, left
    text = model.model if hasattr(model, "lm_head") else model
    text.rotary_emb = M.Qwen4MoeTextRotaryEmbedding(cfg)  # its buffers were meta
    return model.eval()


def text_model(w, cfg, dtype=torch.float32, lm=False, path="decode"):
    """transformers' text model (with lm: the causal LM), cut to
    cfg.num_hidden_layers layers, with the bundle `w`'s weights as `dtype`:
    the values the NPU runs on `path`. They differ only in the routed
    experts, the bundle's one Q4K tensor kind (the rest is Q8 or bf16)."""
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M

    with torch.device("meta"):
        model = (M.Qwen4MoeForCausalLM if lm else M.Qwen4MoeTextModel)(cfg)
    text = model.model if lm else model
    sd = {"embed_tokens.weight": w.embed(np.arange(W.VOCAB))}
    _mixer_sd(w.mixer(None, None), "hyper_connection_mixer.", sd)
    _load(text, sd, dtype)
    for l in range(cfg.num_hidden_layers):
        sd = {**_layer_sd(w, l), **_experts(w, l, dtype, path)}
        _load(text.layers[l], sd, dtype)
    if cfg.num_hidden_layers > W.PLE_LAYER:
        text.layers[W.PLE_LAYER].ple.ple_embedding.ngram_embedding = TableRows(
            bundle_rows(w.ngram), dtype
        )
    if lm:
        _load(model, {"lm_head.weight": w.lm_head}, dtype)
    return _finish(model, cfg)


def checkpoint_lm(path, dtype=torch.bfloat16):
    """transformers' causal LM with the weights of the checkpoint in the
    directory `path`, as `dtype`."""
    from safetensors import safe_open
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M

    path = Path(path)
    cfg = hf_config(path / "config.json")
    with torch.device("meta"):
        model = M.Qwen4MoeForCausalLM(cfg)
    files = sorted(path.glob("*.safetensors"))
    text = "model.language_model."
    ngram = f"{text}layers.{W.PLE_LAYER}.ple.ple_embedding.ngram_embedding."
    for f in files:
        sd = {}
        with safe_open(str(f), framework="pt") as st:
            for k in st.keys():
                if k.startswith(ngram):
                    continue
                if k.startswith(text):
                    sd["model." + k[len(text) :]] = st.get_tensor(k)
                elif k == "lm_head.weight":
                    sd[k] = st.get_tensor(k)
        _load(model, sd, dtype)
    model.model.layers[W.PLE_LAYER].ple.ple_embedding.ngram_embedding = TableRows(
        checkpoint_rows(files, ngram), dtype
    )
    return _finish(model, cfg)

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
import sys

import numpy as np
import torch

import hf_model as H
import qwen4_35b_a3b_q4nx_weights as W
from reference import Reference


def check_hash_constants(w):
    """transformers' n-gram hash constants against the bundle's."""
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M

    cfg = H.bundle_config(w, W.PLE_LAYER + 1)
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


def cos(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return float(a @ b / (a.norm() * b.norm()))


@torch.no_grad()
def check(w, n_layers, ids, steps):
    from transformers.cache_utils import DynamicCache

    cfg = H.bundle_config(w, n_layers)
    model = H.text_model(w, cfg)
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

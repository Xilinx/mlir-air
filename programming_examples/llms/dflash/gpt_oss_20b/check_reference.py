# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The float64 8-row layer reference (model_b8.layer_reference) against the
GPT-OSS B1 example's token-by-token Reference on the real weights: a prompt
fills the cache, then 8 more tokens go through every layer both ways."""

import argparse
import json
import sys

import numpy as np
import torch

import model_b8 as M

g = M.g


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--context", type=int, default=140)
    ap.add_argument("--output")
    a = ap.parse_args()
    w = g.GptOssQ4nx()
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(w.path.parent / "tokenizer.json"))
    text = " ".join(
        ["Speculative decoding verifies a block of drafted tokens in one pass."] * 40
    )
    ids = tok.encode(text).ids[: a.context + M.TOK]
    assert len(ids) == a.context + M.TOK
    ref = g.Reference(w)
    ref.forward(ids[: a.context])
    caches = [(k.transpose(0, 1).numpy(), v.transpose(0, 1).numpy()) for k, v in ref.kv]
    collect = []
    ref.forward(ids[a.context :], collect=collect)
    h = w.embed(torch.tensor(ids[a.context :])).numpy()
    rows, passed = [], True
    for layer in range(M.LAYERS):
        h, _, top = M.layer_reference(w, layer, h, caches[layer], a.context)
        want, want_top = collect[layer]
        cos, rel = M.compare(h, want.numpy())
        same = [set(x) == set(y) for x, y in zip(top.tolist(), want_top.tolist())]
        rows.append(dict(layer=layer, cos=cos, rel=rel, same_experts=sum(same)))
        passed &= cos > 0.999
        print(
            f"layer {layer:2d} cos {cos:.6f} rel {rel:.2e} same experts {sum(same)}/8"
        )
    result = dict(context=a.context, passed=bool(passed), layers=rows)
    if a.output:
        with open(a.output, "w") as f:
            json.dump(result, f, indent=2)
    print("PASS" if passed else "FAIL")
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()

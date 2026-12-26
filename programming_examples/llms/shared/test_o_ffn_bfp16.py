# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The bfp16 O + FFN kernel (builders/o_ffn_bfp16.py) on the NPU against a float64 reference, element by element,
for shapes that take its less common paths: a rectangular O GEMM (Qwen3-0.6B: attention width 2048, embedding
1024) and a 64-row down tile with a padded FFN (Qwen2.5-0.5B: embedding 896, FFN 4864). The inputs are scaled
per row and per column so that a row, column or packed-strip mix-up shows."""

import os
import sys
import types
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

# programming_examples/ is reached as the air_examples package, never put on sys.path
sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(Path(__file__).resolve().parents[2])
]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llama32_1b"))

import llama32_1b_prefill as P  # noqa: E402
from llama32_1b_weights import LayerWeights, LlamaConfig  # noqa: E402
from air_examples.llms.shared.builders.o_ffn_bfp16 import (  # noqa: E402
    build_o_ffn_bfp16,
    kernel_objects,
)
from air_examples.llms.shared.infra.cache import KernelCache  # noqa: E402

S = 512
CASES = {  # name: (emb, n_heads, head_dim, hidden)
    "qwen3_0_6b": (1024, 16, 128, 3072),
    "qwen25_0_5b": (896, 14, 64, 4864),
}


def scaled(rng, rows, cols):
    """Normal values times a per-row and a per-column scale (0.25 .. 4)."""
    r = 2.0 ** rng.uniform(-2, 2, (rows, 1))
    c = 2.0 ** rng.uniform(-2, 2, (1, cols))
    return rng.standard_normal((rows, cols)) * r * c


def run(name, emb, n_heads, head_dim, hidden):
    c = LlamaConfig()
    c.emb_dim, c.n_heads, c.head_dim, c.hidden_dim = emb, n_heads, head_dim, hidden
    Q = n_heads * head_dim
    rng = np.random.default_rng(0)
    w = lambda *s: (scaled(rng, *s) / np.sqrt(s[0])).astype(bfloat16)  # noqa: E731
    lw = LayerWeights(
        attn_norm=np.ones(emb, bfloat16),
        wq=None,
        wk=None,
        wv=None,
        wo=w(Q, emb),
        ffn_norm=(1 + 0.1 * rng.standard_normal(emb)).astype(bfloat16),
        w_gate=w(emb, hidden),
        w_up=w(emb, hidden),
        w_down=w(hidden, emb),
    )
    sh = P._bfp16_offn_shapes(c, S, emb, hidden)
    assert sh, f"{name}: the bfp16 O + FFN kernel does not take these shapes"
    cache = KernelCache(cache_dir=os.path.abspath(f"cache_{name}"))
    be = P._o_ffn_run_backend(True)
    kernel_objects(emb, sh.tiles)
    cache.compile_and_cache(
        "o_ffn_bfp16", build_o_ffn_bfp16(S, emb, hidden, q_dim=Q), be
    )
    args = P._bfp16_offn_args(sh, lw)
    args[0] = scaled(rng, S, Q).astype(bfloat16)
    args[2] = scaled(rng, S, emb).astype(bfloat16)
    out = P._BFP16_OFFN_OUT
    r = cache.load_and_run(
        "o_ffn_bfp16",
        be,
        *args,
        output_indices=[out],
        static_input_indices=P._BFP16_OFFN_STATIC,
    )
    f = lambda a: np.asarray(a, np.float64)  # noqa: E731
    res1 = f(args[0]) @ f(lw.wo) + f(args[2])
    nrm = res1 / np.sqrt((res1**2).mean(1, keepdims=True) + 1e-5) * f(lw.ffn_norm)
    g, u = nrm @ f(lw.w_gate), nrm @ f(lw.w_up)
    ref = (g / (1 + np.exp(-g)) * u) @ f(lw.w_down) + res1
    got = f(np.asarray(r[out]).astype(np.float32)).reshape(ref.shape)
    # error per element relative to its row's largest value: rows differ in scale by design. bfp16 shares one
    # exponent per 8 values, so with columns 16x apart the small ones keep few bits: a few percent at worst,
    # ~0.3% on average. A row, column or strip out of place is off by the order of the values themselves.
    err = np.abs(got - ref) / np.abs(ref).max(axis=1, keepdims=True)
    ok = bool(np.isfinite(got).all()) and err.max() < 0.1 and err.mean() < 0.006
    print(
        f"{name}: max err {err.max():.2e} mean err {err.mean():.2e} {'PASS' if ok else 'FAIL'}"
    )
    return ok


if __name__ == "__main__":
    results = [run(n, *c) for n, c in CASES.items()]
    print("PASS!" if all(results) else "FAIL")
    sys.exit(0 if all(results) else 1)

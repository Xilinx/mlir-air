# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Kernels of the bfp16 layer at two lengths sharing one layer's device buffers, as fused_prefill/layer.py runs them:
512 rows, then 1024, then 512 again with other inputs, one bo_key throughout. The first call writes the weights and
the 1024-row RoPE tables (the 512-row kernel reads their leading rows); the later calls pass placeholders for them,
and their activations come from buffers of their own sizes. Each output is checked against the float64 reference
of test_layer_bfp16.py.
"""

import importlib.util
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
# the reference and helpers of test_layer_bfp16 (which puts llama32_1b on sys.path)
_spec = importlib.util.spec_from_file_location(
    "test_layer_bfp16", Path(__file__).resolve().parent / "test_layer_bfp16.py"
)
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)

P = T.P
from air_examples.llms.shared.builders import layer_bfp16 as L  # noqa: E402
from air_examples.llms.shared.infra.cache import KernelCache  # noqa: E402

EMB, NH, NKV, HD, HIDDEN = 2048, 32, 8, 64, 8192  # Llama-3.2-1B's layer


def main():
    c = T.LlamaConfig()
    c.emb_dim, c.n_heads, c.n_kv_heads, c.head_dim, c.hidden_dim = (
        EMB,
        NH,
        NKV,
        HD,
        HIDDEN,
    )
    rng = np.random.default_rng(0)
    w = lambda *s: (rng.standard_normal(s) / np.sqrt(s[0])).astype(
        bfloat16
    )  # noqa: E731
    lw = T.LayerWeights(
        attn_norm=(1 + 0.1 * rng.standard_normal(EMB)).astype(bfloat16),
        wq=w(EMB, NH * HD),
        wk=w(EMB, NKV * HD),
        wv=w(EMB, NKV * HD),
        wo=w(NH * HD, EMB),
        ffn_norm=(1 + 0.1 * rng.standard_normal(EMB)).astype(bfloat16),
        w_gate=w(EMB, HIDDEN),
        w_up=w(EMB, HIDDEN),
        w_down=w(HIDDEN, EMB),
    )
    cache = KernelCache(cache_dir=os.path.abspath("cache_buckets"))
    shapes, names = {}, {}
    for S in (512, 1024):
        shapes[S], names[S] = P._bfp16_layer(c, S, False), f"layer_bfp16_s{S}"
        P._compile_bfp16_layer(cache, c, S, None, names[S])
    lut = T.generate_rope_lut(c, seq_len=1024)
    big = P._bfp16_layer_args(shapes[1024], lw, lut, c)  # the 1024-row tables
    static = {}
    ok = True
    for step, S in enumerate((512, 1024, 512)):
        if not static:
            a = P._bfp16_layer_args(shapes[S], lw, lut, c)
            a[3], a[4] = big[3], big[4]
            static = {i: (a[i].shape, a[i].dtype) for i in L.STATIC}
        else:  # this layer's buffers hold them: placeholders of their sizes
            s = P._bfp16_layer_scratch(shapes[S])
            for i, (shape, dt) in static.items():
                s[i] = np.broadcast_to(np.zeros(1, dt), shape)
            a = [s[i] for i in range(len(s))]
        x = rng.standard_normal((S, EMB)).astype(bfloat16)
        a[0] = x
        r = P._bfp16_layer_call(cache, a, 0, names[S])
        _, k, v, out = T.reference(x, lw, lut, c, None)
        kh, vh = P._bfp16_kv_heads(shapes[S], r[L.KVB], c)
        f32 = lambda t: np.asarray(t).astype(np.float32)  # noqa: E731
        for part, got, ref in (
            ("k", f32(kh).transpose(1, 0, 2), k),
            ("v", f32(vh).transpose(1, 0, 2), v),
            ("out", f32(r[L.OUT]).reshape(S, EMB), out),
        ):
            mx, mn = T.err(got, ref)
            good = bool(np.isfinite(got).all()) and mx < 0.04 and mn < 0.004
            ok &= good
            print(
                f"step {step} ({S} rows) {part}: max err {mx:.2e} mean err {mn:.2e} "
                + ("PASS" if good else "FAIL")
            )
    print("PASS!" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

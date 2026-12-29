# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The bfp16 encoder layer kernel (builders/ln_layer_bfp16.py) on the NPU against a float64 reference, element by
element: whisper-large-v3-turbo's encoder layer (1280 wide, 20 heads of 64, FFN 5120) over 1536 rows, attention
over the first 1500 keys; 512 rows over every key; 1024 rows over the first 700 keys, whose later key blocks
flash attention skips; and 512 rows over 64 keys (one whole key block). The checks cover the K and V the layer
writes (kvb), the residual after attention (res1) and the layer output.
"""

import os
import sys
import types
from math import erf
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

# programming_examples/ is reached as the air_examples package, never put on sys.path
sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(Path(__file__).resolve().parents[2])
]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llama32_1b"))

import llama32_1b_prefill as P  # noqa: E402
from air_examples.llms.shared.builders import ln_layer_bfp16 as L  # noqa: E402
from air_examples.llms.shared.builders.bfp16_parts import kernel_objects  # noqa: E402
from air_examples.llms.shared.infra.cache import KernelCache  # noqa: E402

CASES = {  # name: (seq, emb, n_heads, head_dim, ffn, keys)
    "whisper_enc": (1536, 1280, 20, 64, 5120, 1500),
    "enc_s512": (512, 1280, 20, 64, 5120, 512),
    # keys well short of the rows: the key blocks past the last key are skipped, not masked
    "enc_k700": (1024, 1280, 20, 64, 5120, 700),
    # one whole key block: no tail mask, and three of the four cascade stages skip every block they hold
    "enc_k64": (512, 1280, 20, 64, 5120, 64),
}


def layer_norm(x, w, b, eps=1e-5):
    m = x.mean(1, keepdims=True)
    v = ((x - m) ** 2).mean(1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * w + b


def reference(x, p, heads, keys):
    """(K, V [S][heads][hd], residual after attention, layer output) in float64."""
    f = lambda a: np.asarray(a, np.float64)  # noqa: E731
    S, E = x.shape
    hd = E // heads
    n = layer_norm(f(x), f(p["ln1"][:E]), f(p["ln1"][E:]))
    qkv = n @ f(p["wqkv"]) + f(p["bqkv"])
    q, k, v = (qkv[:, i * E : (i + 1) * E].reshape(S, heads, hd) for i in range(3))
    att = np.empty((S, heads, hd))
    for i in range(heads):
        sc = q[:, i] @ k[:keys, i].T / np.sqrt(hd)
        e = np.exp(sc - sc.max(1, keepdims=True))
        att[:, i] = (e / e.sum(1, keepdims=True)) @ v[:keys, i]
    res1 = f(x) + att.reshape(S, E) @ f(p["wo"]) + f(p["bo"])
    hh = layer_norm(res1, f(p["ln2"][:E]), f(p["ln2"][E:])) @ f(p["w1"]) + f(p["b1"])
    g = 0.5 * hh * (1 + np.vectorize(erf)(hh / np.sqrt(2)))
    return k, v, res1, res1 + g @ f(p["w2"]) + f(p["b2"])


def err(got, ref):
    """(max, mean) error relative to the reference's largest value."""
    e = np.abs(np.asarray(got, np.float64) - ref) / np.abs(ref).max()
    return e.max(), e.mean()


def args(sh, p):
    """The kernel's args (ln_layer_bfp16's docstring): weights packed, the RoPE tables cos 1, sin 0, the rest
    zeros."""
    from air_examples.llms.shared.builders import qkv_bfp16
    from air_examples.llms.shared.builders.bfp16_parts import STRIP

    S, E, F, q = sh.S, sh.E, sh.F, sh.q
    bf = lambda *s: np.zeros(s, bfloat16)  # noqa: E731
    i8 = lambda n: np.zeros(n, np.int8)  # noqa: E731
    lut = np.zeros((S, q.HD), np.float32)
    lut[:, : q.HD // 2] = 1.0
    lut = lut.astype(bfloat16)
    wqkv, wo, w1, w2 = L.pack_weights(sh, p["wqkv"], p["wo"], p["w1"], p["w2"])
    b = np.asarray(p["bqkv"], np.float32)
    named = dict(
        x=bf(S, E),
        ln1=np.asarray(p["ln1"], bfloat16),
        wqkv=wqkv,
        lut_q=np.repeat(lut, q.NH, axis=0).ravel(),
        lut_k=np.repeat(lut, q.NKVH, axis=0).ravel(),
        px=i8(S * E * 9 // 8),
        qkv=bf(S, q.N),
        qp=i8(q.NH * (S // 64) * q.HD // 64 * STRIP),
        kvb=bf(q.NKVH * S * 2 * q.HD),
        kvp=i8(q.NKVH * (S // 64) * 2 * q.HD // 64 * STRIP),
        pa=i8(S * E * 9 // 8),
        wo=wo,
        bo=np.asarray(p["bo"], bfloat16),
        proj=bf(S, E),
        res1=bf(S, E),
        ln2=np.asarray(p["ln2"], bfloat16),
        w1=w1,
        b1=np.asarray(p["b1"], bfloat16),
        pn=i8(S * E * 9 // 8),
        h=bf(S, F),
        ps=i8(S * F * 9 // 8),
        w2=w2,
        b2=np.asarray(p["b2"], bfloat16),
        down=bf(S, E),
        out=bf(S * E),
        prm=np.asarray(
            qkv_bfp16.fix_rows(q, bq=b[:E], bk=b[E : 2 * E], bv=b[2 * E :]), bfloat16
        ),
        qkf=bf(S, q.fix_heads * q.HD),
    )
    return [named[n] for n in L.ARGS]


def run(name, seq, emb, heads, hd, ffn, keys):
    rng = np.random.default_rng(0)
    w = lambda *s: (rng.standard_normal(s) / np.sqrt(s[0])).astype(  # noqa: E731
        bfloat16
    )
    norm = lambda: np.concatenate(  # noqa: E731
        [1 + 0.1 * rng.standard_normal(emb), 0.1 * rng.standard_normal(emb)]
    ).astype(bfloat16)
    p = dict(
        ln1=norm(),
        wqkv=w(emb, 3 * emb),
        bqkv=(0.5 * rng.standard_normal(3 * emb)).astype(bfloat16),
        wo=w(emb, emb),
        bo=(0.5 * rng.standard_normal(emb)).astype(bfloat16),
        ln2=norm(),
        w1=w(emb, ffn),
        b1=(0.5 * rng.standard_normal(ffn)).astype(bfloat16),
        w2=w(ffn, emb),
        b2=(0.5 * rng.standard_normal(emb)).astype(bfloat16),
    )
    p["bqkv"][emb : 2 * emb] = 0  # whisper's k has no bias
    sh = L.Shapes(seq, emb, heads, hd, ffn, keys)
    cache = KernelCache(cache_dir=os.path.abspath(f"cache_{name}"))
    kernel_objects(emb, sh.tiles)
    cache.compile_and_cache(
        "ln_layer_bfp16",
        L.build_ln_layer_bfp16(seq, emb, heads, hd, ffn, keys),
        {"verbose": cache.verbose, **P._bfp16_backend("layer")},
    )
    a = args(sh, p)
    x = rng.standard_normal((seq, emb)).astype(bfloat16)
    a[0] = x
    r = cache.load_and_run(
        "ln_layer_bfp16",
        P._bfp16_backend("layer"),
        *a,
        output_indices=[L.KVB, L.RES1, L.OUT],
        static_input_indices=L.STATIC,
    )
    k, v, res1, out = reference(x, p, heads, keys)
    f32 = lambda t: np.asarray(t).astype(np.float32)  # noqa: E731
    kb = f32(r[L.KVB]).reshape(heads, seq // 64, 2, 64, hd)
    got = {
        "k": (kb[:, :, 0].reshape(heads, seq, hd).transpose(1, 0, 2), k),
        "v": (kb[:, :, 1].reshape(heads, seq, hd).transpose(1, 0, 2), v),
        "res1": (f32(r[L.RES1]).reshape(seq, emb), res1),
        "out": (f32(r[L.OUT]).reshape(seq, emb), out),
    }
    ok = True
    for part, (g_, ref) in got.items():
        mx, mn = err(g_, ref)
        good = bool(np.isfinite(g_).all()) and mx < 0.04 and mn < 0.004
        ok &= good
        print(
            f"{name} {part}: max err {mx:.2e} mean err {mn:.2e} {'PASS' if good else 'FAIL'}"
        )
    return ok


if __name__ == "__main__":
    results = [run(n, *c) for n, c in CASES.items()]
    print("PASS!" if all(results) else "FAIL")
    sys.exit(0 if all(results) else 1)

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The whole bfp16 layer kernel (builders/layer_bfp16.py) on the NPU against a float64 reference, element by element,
with the fix-ups of the QKV heads: Qwen3-1.7B's QK-norm, Qwen2.5-1.5B's QKV bias (GQA 6) and Qwen2.5-0.5B's (head dim
64, GQA 7, run as GQA 4 over padded heads), Phi-4-mini's RoPE over 96 of its 128 head dims, and the embeddings
whose GEMM B slices outgrow the memtile (Qwen2.5-7B's 3584, Llama-3.1-8B's 4096; at 512 and 2048 tokens); and the
attention half of a MoE layer (attn_o_bfp16.py: QK-norm, GQA 8, head dim 128); OLMo2-1B's norms after the sublayers
and QK-norm over all heads' columns, OpenELM's widest layer. The checks cover the fixed-up heads
(qkf), the rotated K and V the decode cache takes (kvb) and the layer output (the attention half's O projection).
"""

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
from llama32_1b_weights import (
    LayerWeights,
    LlamaConfig,
    generate_rope_lut,
)  # noqa: E402
from air_examples.llms.shared.builders import layer_bfp16 as L  # noqa: E402
from air_examples.llms.shared.infra.cache import KernelCache  # noqa: E402

S_DEFAULT = 512  # the sequence of every case but those in SEQ
CASES = {  # name: (emb, n_heads, n_kv, head_dim, hidden, fix[, rope_dim])
    "qwen3_1_7b": (2048, 16, 8, 128, 6144, "norm"),
    "qwen25_1_5b": (1536, 12, 2, 128, 8960, "bias"),
    "qwen25_0_5b": (896, 14, 2, 64, 4864, "bias"),
    "phi4_mini": (3072, 24, 8, 128, 8192, None, 96),
    "qwen25_7b": (3584, 28, 4, 128, 18944, "bias"),
    "llama31_8b": (4096, 32, 8, 128, 14336, None),
    "qwen25_7b_s2048": (3584, 28, 4, 128, 18944, "bias"),
    "llama31_8b_s2048": (4096, 32, 8, 128, 14336, None),
    # MoE layers (Hy-Memory-30B-A3B's, Qwen3-Coder-30B-A3B's): no dense FFN, the attention half (attn_o_bfp16)
    "moe_a3b": (2048, 32, 4, 128, None, "norm"),
    "moe_a3b_s2048": (2048, 32, 4, 128, None, "norm"),
    # OLMo2-1B: norms after the sublayers, QK-norm over all heads' columns (MHA, head dim 128)
    "olmo2_1b": (2048, 16, 16, 128, 8192, "rows"),
    "olmo2_1b_s2048": (2048, 16, 16, 128, 8192, "rows"),
    # OpenELM-1.1B's widest layer (narrower ones run zero-padded to it): GQA 4 at head dim 64, per-head QK-norm
    "openelm_1b": (2048, 32, 8, 64, 8192, "norm"),
}
POST_NORM = {"olmo2_1b", "olmo2_1b_s2048"}
# production length for the wide embeddings: their gate|up parts, O parts and RMSNorm tile loop differ from S = 512's
SEQ = {
    "qwen25_7b_s2048": 2048,
    "llama31_8b_s2048": 2048,
    "moe_a3b_s2048": 2048,
    "olmo2_1b_s2048": 2048,
}


def reference(x, lw, lut, c, fix):
    """(fixed-up Q | K (| V) heads, rotated K, V, layer output) in float64; without a dense FFN (c.hidden_dim None)
    the O projection in place of the layer output."""
    S = x.shape[0]
    f = lambda a: np.asarray(a, np.float64)  # noqa: E731
    hd, NH, NKV = c.head_dim, c.n_heads, c.n_kv_heads
    rms = (
        lambda a, w: a / np.sqrt((a**2).mean(1, keepdims=True) + 1e-5) * f(w)
    )  # noqa: E731
    post = getattr(c, "post_norm", False)  # norms after the sublayers, none before
    n = f(x) if post else rms(f(x), lw.attn_norm)
    q, k, v = n @ f(lw.wq), n @ f(lw.wk), n @ f(lw.wv)
    if fix == "bias":
        q, k, v = q + f(lw.bq), k + f(lw.bk), v + f(lw.bv)
    if fix == "rows":  # over all heads' columns
        q, k = rms(q, lw.q_norm), rms(k, lw.k_norm)
    q, k, v = (a.reshape(S, -1, hd) for a in (q, k, v))
    if fix == "norm":
        q = q / np.sqrt((q**2).mean(2, keepdims=True) + 1e-6) * f(lw.q_norm)
        k = k / np.sqrt((k**2).mean(2, keepdims=True) + 1e-6) * f(lw.k_norm)
    fixed = np.concatenate(
        [q.reshape(S, -1), k.reshape(S, -1)]
        + ([v.reshape(S, -1)] if fix == "bias" else []),
        1,
    )
    r = getattr(c, "rope_dim", None) or hd  # columns rotated, the rest pass through
    h = r // 2
    cs, sn = f(lut[:S, :h])[:, None, :], f(lut[:S, h:r])[:, None, :]

    def rot(a):
        x, y = a[..., :h], a[..., h:r]
        return np.concatenate([x * cs - y * sn, x * sn + y * cs, a[..., r:]], -1)

    q, k = rot(q), rot(k)
    att = np.empty((S, NH, hd))
    mask = np.triu(np.full((S, S), -np.inf), 1)
    for i in range(NH):
        kh = i // (NH // NKV)
        sc = q[:, i] @ k[:, kh].T / np.sqrt(hd) + mask
        p = np.exp(sc - sc.max(1, keepdims=True))
        att[:, i] = (p / p.sum(1, keepdims=True)) @ v[:, kh]
    if c.hidden_dim is None:
        return fixed, k, v, att.reshape(S, -1) @ f(lw.wo)
    o = att.reshape(S, -1) @ f(lw.wo)
    res1 = (rms(o, lw.attn_norm) if post else o) + f(x)
    nrm = res1 if post else rms(res1, lw.ffn_norm)
    g, u = nrm @ f(lw.w_gate), nrm @ f(lw.w_up)
    down = (g / (1 + np.exp(-g)) * u) @ f(lw.w_down)
    if post:  # the sublayers' parts too: res1, the normed FFN output
        ffn = rms(down, lw.ffn_norm)
        return fixed, k, v, (ffn + res1, res1, ffn)
    return fixed, k, v, down + res1


def err(got, ref):
    """(max, mean) error relative to the reference's largest value."""
    e = np.abs(np.asarray(got, np.float64) - ref) / np.abs(ref).max()
    return e.max(), e.mean()


def rope_table(c, rope_dim, S):
    """A partial-rotary table as such models hand it over: [S][head_dim], rope_dim / 2 cos, as many sin, zeros;
    scaled as LongRoPE scales it."""
    h = rope_dim // 2
    ang = np.outer(np.arange(S), c.rope_base ** (-np.arange(h) / h))
    lut = np.zeros((S, c.head_dim))
    lut[:, :h], lut[:, h:rope_dim] = 1.19 * np.cos(ang), 1.19 * np.sin(ang)
    return lut.astype(bfloat16)


def run(name, emb, n_heads, n_kv, head_dim, hidden, fix, rope_dim=None):
    S = SEQ.get(name, S_DEFAULT)
    c = LlamaConfig()
    c.emb_dim, c.n_heads, c.n_kv_heads, c.head_dim, c.hidden_dim = (
        emb,
        n_heads,
        n_kv,
        head_dim,
        hidden,
    )
    c.post_norm = name in POST_NORM
    QD, KV = n_heads * head_dim, n_kv * head_dim
    rng = np.random.default_rng(0)
    w = lambda *s: (rng.standard_normal(s) / np.sqrt(s[0])).astype(
        bfloat16
    )  # noqa: E731
    lw = LayerWeights(
        attn_norm=(1 + 0.1 * rng.standard_normal(emb)).astype(bfloat16),
        wq=w(emb, QD),
        wk=w(emb, KV),
        wv=w(emb, KV),
        wo=w(QD, emb),
        ffn_norm=None,
        w_gate=None,
        w_up=None,
        w_down=None,
    )
    if hidden:
        lw.ffn_norm = (1 + 0.1 * rng.standard_normal(emb)).astype(bfloat16)
        lw.w_gate, lw.w_up, lw.w_down = w(emb, hidden), w(emb, hidden), w(hidden, emb)
    if fix == "bias":
        lw.bq, lw.bk, lw.bv = (
            rng.standard_normal(n).astype(bfloat16) for n in (QD, KV, KV)
        )
    elif fix in ("norm", "rows"):  # weights away from 1, so that a skipped norm shows
        lw.q_norm, lw.k_norm = (
            (1 + 0.5 * rng.standard_normal(n if fix == "rows" else head_dim)).astype(
                bfloat16
            )
            for n in (QD, KV)
        )
    x = rng.standard_normal((S, emb)).astype(bfloat16)
    shapes = P._bfp16_layer(c, S, False, fix)
    assert shapes, f"{name}: the bfp16 layer kernel does not take these shapes"
    cache = KernelCache(cache_dir=os.path.abspath(f"cache_{name}"))
    P._compile_bfp16_layer(cache, c, S, fix)
    if rope_dim:
        c.rope_dim = rope_dim
    lut = rope_table(c, rope_dim, S) if rope_dim else generate_rope_lut(c, seq_len=S)
    args = P._bfp16_layer_args(shapes, lw, lut, c)
    args[0] = x
    K = P._bfp16_kernel(shapes)  # layer_bfp16, or attn_o_bfp16 without a dense FFN
    OUT = K.OUT if K is L else K.PROJ
    r = cache.load_and_run(
        "layer_bfp16",
        P._bfp16_backend("layer"),
        *args,
        output_indices=[K.KVB, OUT]
        + ([K.QKF] if fix else [])
        + ([K.ARGS.index("res1"), K.ARGS.index("proj")] if c.post_norm else []),
        static_input_indices=K.STATIC | ({K.PRM} if fix else set()),
    )
    fixed, k, v, out = reference(x, lw, lut, c, fix)
    # the kernel's heads (padded at head dim 64 past GQA 4): the reference's laid out alike, the model's K / V the
    # first copy of each
    kc = P._bfp16_layer_config(c)
    fixed = np.concatenate(
        [P._bfp16_spread_heads(fixed[:, :QD], c, kc, False, 1)]
        + [
            P._bfp16_spread_heads(fixed[:, o : o + KV], c, kc, True, 1)
            for o in range(QD, fixed.shape[1], KV)
        ],
        1,
    )
    f32 = lambda a: np.asarray(a).astype(np.float32)  # noqa: E731
    kb = f32(r[K.KVB]).reshape(kc.n_kv_heads, S // 64, 2, 64, head_dim)
    kb = kb[:: kc.n_kv_heads // n_kv]
    order = P._bfp16_rope_order(c)  # K's columns back in the model's order
    kr = kb[:, :, 0] if order is None else kb[:, :, 0][..., np.argsort(order)]
    got = {
        "k": (kr.reshape(n_kv, S, head_dim).transpose(1, 0, 2), k),
        "v": (kb[:, :, 1].reshape(n_kv, S, head_dim).transpose(1, 0, 2), v),
        "out": (f32(r[OUT]).reshape(S, emb), out[0] if c.post_norm else out),
    }
    # A norm after a sublayer brings every row of its output to unit scale, and the row's error with it: the late
    # rows of this test's attention output (averages of many random V rows) are far below its largest, and the
    # bfp16 error they carry at the largest one's scale reaches the layer output about 10x up. A post-norm layer is
    # checked at a tolerance that allows that, its two parts too (res1, and the normed FFN output proj holds at the
    # end); a misplaced tile or row still shows as errors of the values' own size.
    tol = (0.1, 0.01) if c.post_norm else (0.04, 0.004)
    if c.post_norm:
        got["res1"] = (f32(r[K.ARGS.index("res1")]).reshape(S, emb), out[1])
        got["ffn"] = (f32(r[K.ARGS.index("proj")]).reshape(S, emb), out[2])
    if fix:
        got["qkf"] = (f32(r[K.QKF]).reshape(S, -1), fixed)
    ok = True
    for part, (g_, ref) in got.items():
        mx, mn = err(g_, ref)
        good = bool(np.isfinite(g_).all()) and mx < tol[0] and mn < tol[1]
        ok &= good
        print(
            f"{name} {part}: max err {mx:.2e} mean err {mn:.2e} {'PASS' if good else 'FAIL'}"
        )
    return ok


if __name__ == "__main__":
    results = [run(n, *c) for n, c in CASES.items()]
    print("PASS!" if all(results) else "FAIL")
    sys.exit(0 if all(results) else 1)

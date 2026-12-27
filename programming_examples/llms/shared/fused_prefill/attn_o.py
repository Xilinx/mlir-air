# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The attention half of a MoE model's layers on one kernel per layer (shared/builders/attn_o_bfp16.py: RMSNorm,
QKV, QK-norm, RoPE, causal flash attention and the O projection over the whole prompt in bfp16), compiled for the
smallest of layer.BUCKETS rows that holds the prompt. The MoE half stays on the model's fused prefill.

A layer's attention weights are dequantized and packed on its first prompt, written to its device buffers and
dropped from the host; the kernels of every bucket share them (one bo_key per layer), the RoPE tables being the
largest bucket's, of which a shorter kernel reads the leading rows. The kernels are compiled when the model loads,
in the directory of their cache, under names that hash their shapes and the sources they are built from.
"""

import hashlib
import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

from .layer import BUCKETS, _cwd, _sources_digest

_LLMS = Path(__file__).resolve().parents[2]
if str(_LLMS / "llama32_1b") not in sys.path:
    sys.path.insert(0, str(_LLMS / "llama32_1b"))


class AttnO:
    """The attention half of the layers of a model with d-wide rows, `heads` query and `kv_heads` key / value heads
    of width dh (QK-norm, RoPE over the whole head at base theta, norms of epsilon eps), for prompts of at most
    BUCKETS[-1] (and max_len) tokens. weights(L) gives layer L's (input norm, q [heads * dh][d], k, v, o
    [d][heads * dh], q_norm, k_norm) as the model stores them (y = W x)."""

    def __init__(self, cache_dir, d, heads, kv_heads, dh, eps, theta, max_len, weights):
        from air_examples.llms.shared.infra.cache import KernelCache
        from llama32_1b_prefill import _bfp16_layer, _compile_bfp16_layer
        from llama32_1b_weights import LlamaConfig

        c = self.config = LlamaConfig()
        c.emb_dim, c.n_heads, c.n_kv_heads, c.head_dim = d, heads, kv_heads, dh
        c.hidden_dim = None  # no dense FFN: attn_o_bfp16
        self.theta, self.weights = theta, weights
        self.buckets = {}  # rows -> (kernel name, shapes)
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        self.cache = KernelCache(cache_dir=str(cache_dir))
        self.cache.load_manifest()
        key = repr((d, heads, kv_heads, dh, eps))
        digest = hashlib.sha256((key + _sources_digest()).encode()).hexdigest()[:16]
        with _cwd(cache_dir):  # the compiler's objects and scratch go beside the cache
            for S in BUCKETS:
                shapes = _bfp16_layer(c, S, False, "norm")
                if not shapes or S > max_len:
                    continue
                name = f"attn_o_bfp16_s{S}_{digest}"
                if name not in self.cache.artifacts:
                    _compile_bfp16_layer(self.cache, c, S, "norm", name, eps)
                    self.cache._save_manifest()
                self.buckets[S] = (name, shapes)
        self.static = (
            {}
        )  # layer -> {index: (shape, dtype)} of its args written to its device buffers
        self.args = {}  # (rows, layer) -> the kernel's args

    def bucket(self, n):
        """The rows of the kernel that runs an n-token prompt, or None."""
        return min((S for S in self.buckets if S >= n), default=None)

    def _args(self, S, L):
        """The args of layer L at S rows: a layer's first call packs its weights (and the largest bucket's RoPE
        tables); later calls, at any length, pass placeholders of their sizes for its resident buffers.
        """
        from llama32_1b_prefill import _bfp16_layer_args, _bfp16_layer_scratch
        from llama32_1b_weights import LayerWeights

        if (S, L) in self.args:
            return self.args[(S, L)]
        shapes = self.buckets[S][1]
        if L in self.static:
            a = _bfp16_layer_scratch(shapes)
            for i, (shape, dt) in self.static[L].items():
                a[i] = np.broadcast_to(np.zeros(1, dt), shape)
            a = [a[i] for i in range(len(a))]
        else:
            n1, q, k, v, o, qn, kn = self.weights(L)
            bf = lambda m: np.asarray(m, np.float32).astype(bfloat16)  # noqa: E731
            lw = LayerWeights(
                attn_norm=bf(n1),
                wq=bf(np.asarray(q).T),
                wk=bf(np.asarray(k).T),
                wv=bf(np.asarray(v).T),
                wo=bf(np.asarray(o).T),
                ffn_norm=None,
                w_gate=None,
                w_up=None,
                w_down=None,
            )
            lw.q_norm, lw.k_norm = bf(qn), bf(kn)
            lut, c = self._lut(), self.config
            a = _bfp16_layer_args(shapes, lw, lut, c)
            # the largest bucket's tables (a shorter kernel reads their leading rows), as every bucket's kernel
            # finds them in the layer's buffers
            a[3] = np.repeat(lut, c.n_heads, axis=0).ravel()
            a[4] = np.repeat(lut, c.n_kv_heads, axis=0).ravel()
        self.args[(S, L)] = a
        return a

    def _lut(self):
        """The RoPE table at the largest bucket, [rows][dh] cos | sin (dh / 2 of each)."""
        S, dh = max(self.buckets), self.config.head_dim
        inv = 1.0 / self.theta ** (np.arange(0, dh, 2) / dh)
        ang = np.arange(S)[:, None] * inv[None, :]
        return np.concatenate([np.cos(ang), np.sin(ang)], 1).astype(bfloat16)

    def run(self, L, x):
        """Layer L's attention half on the n rows of x (float32 [n, d], the residual stream before the layer):
        (O projection float32 [n, d], K normed and roped, V [n, kv_heads * dh] bf16)."""
        from llama32_1b_prefill import _bfp16_attn_call, _bfp16_kv_heads
        from air_examples.llms.shared.builders import attn_o_bfp16 as A

        n, d = x.shape
        S = self.bucket(n)
        name, shapes = self.buckets[S]
        a = self._args(S, L)
        xb = np.zeros((S, d), bfloat16)
        xb[:n] = x.astype(bfloat16)
        a[0] = xb
        r = _bfp16_attn_call(self.cache, a, L, name)
        static = A.STATIC | {A.PRM}
        if (
            L not in self.static
        ):  # now in the layer's device buffers: keep their sizes only
            self.static[L] = {i: (a[i].shape, a[i].dtype) for i in static}
        for i in static:
            a[i] = np.broadcast_to(np.zeros(1, a[i].dtype), a[i].shape)
        k, v = _bfp16_kv_heads(shapes, r[A.KVB], self.config)
        kv = [
            h[:, :n].transpose(1, 0, 2).reshape(n, -1).astype(bfloat16) for h in (k, v)
        ]
        o = np.asarray(r[A.PROJ], np.float32).reshape(S, d)[:n]
        return o, kv[0], kv[1]

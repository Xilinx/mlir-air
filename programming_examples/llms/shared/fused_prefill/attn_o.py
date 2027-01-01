# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The attention half of a MoE model's layers on one kernel per layer (shared/builders/attn_o_bfp16.py: RMSNorm,
QKV, QK-norm, RoPE, causal flash attention and the O projection over the whole prompt in bfp16), for prompts of more
than FROM and at most ROWS tokens, which it pads to ROWS rows. The MoE half stays on the model's fused prefill, a
hardware context of its own: every layer switches to the kernel's context and back, and for shorter prompts those
switches cost more than the kernel saves over the fused prefill's 128-row chunks (Qwen3-Coder-30B-A3B, prefill
of 512 / 1024 / 1536 / 2048 tokens: 1.03 / 1.40 / 1.85 / 2.13 s against 0.90 / 1.37 / 1.96 / 2.59 s).

A layer's attention weights are dequantized and packed on its first prompt, written to its device buffers and
dropped from the host. The kernel is compiled when the model loads, in the directory of its cache, under a name
that hashes its shapes and the sources it is built from.
"""

import hashlib
import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

from . import hostops as H
from ..infra.cache import bfp16_sources_digest
from .layer import _cwd

ROWS, FROM = 2048, 1024

_LLMS = Path(__file__).resolve().parents[2]
if str(_LLMS / "llama32_1b") not in sys.path:
    sys.path.insert(0, str(_LLMS / "llama32_1b"))


class AttnO:
    """The attention half of the layers of a model with d-wide rows, `heads` query and `kv_heads` key / value heads
    of width dh (QK-norm, RoPE over the whole head at base theta, norms of epsilon eps), for prompts of at most
    ROWS tokens. weights(L) gives layer L's (input norm, q [heads * dh][d], k, v, o
    [d][heads * dh], q_norm, k_norm) as the model stores them (y = W x)."""

    def __init__(
        self, cache_dir, d, heads, kv_heads, dh, eps, theta, weights, elf=None
    ):
        """elf: the model's prefill ELF (elf_ctx.ElfCtx) with this kernel's func (module()) in it: the kernel runs
        there, after the ELF's resident device is torn down (its segments configure themselves and end torn down).
        """
        from air_examples.llms.shared.infra.cache import KernelCache
        from llama32_1b_prefill import _bfp16_layer, _compile_bfp16_layer
        from llama32_1b_weights import LlamaConfig

        self.elf = elf
        c = self.config = LlamaConfig()
        c.emb_dim, c.n_heads, c.n_kv_heads, c.head_dim = d, heads, kv_heads, dh
        c.hidden_dim = None  # no dense FFN: attn_o_bfp16
        self.theta, self.weights = theta, weights
        self.buckets = {}  # rows -> (kernel name, shapes)
        cache_dir = Path(cache_dir).resolve()
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache = KernelCache(cache_dir=str(cache_dir))
        self.cache.load_manifest()
        key = repr((d, heads, kv_heads, dh, eps))
        digest = hashlib.sha256((key + bfp16_sources_digest()).encode()).hexdigest()[
            :16
        ]
        # the compiler's objects and scratch go beside the cache, apart for each digest: an object of other
        # sources is never linked
        build = cache_dir / f"build_{digest}"
        build.mkdir(exist_ok=True)
        with _cwd(build):
            S = ROWS
            shapes = _bfp16_layer(c, S, False, "norm")
            if shapes:
                name = f"attn_o_bfp16_s{S}_{digest}"
                if name not in self.cache.artifacts:
                    _compile_bfp16_layer(self.cache, c, S, "norm", name, eps)
                    self.cache._save_manifest()
                self.buckets[S] = (name, shapes)
        self.build_dir, self.eps = build, eps
        # layer -> {index: (shape, dtype)} of its args written to its device buffers
        self.static = {}
        self.args = {}  # (rows, layer) -> the kernel's args
        # rows -> the kernel's bf16 input (the prompt's rows, zeros past them)
        self.x = {}
        # layer -> (its K | V blocks, rows, prompt length) of the last run
        self.kvb = {}

    def module(self):
        """The kernel's module, for the prefill ELF (build.build_elf), with the directory of the objects its cores link
        and the aircc options it is built with beyond the ELF's."""
        from llama32_1b_prefill import _bfp16_backend, _bfp16_layer_config
        from air_examples.llms.shared.builders.attn_o_bfp16 import build_attn_o_bfp16
        from air_examples.llms.shared.builders.bfp16_parts import kernel_objects

        q, o = self.buckets[ROWS][1]
        c = _bfp16_layer_config(self.config)
        with _cwd(self.build_dir):
            kernel_objects(c.emb_dim, o.tiles | q.tiles)
            mod = build_attn_o_bfp16(
                ROWS, c.emb_dim, c.n_heads, c.n_kv_heads, c.head_dim, "norm", self.eps
            )
        opts = _bfp16_backend("layer")
        opts = {k: opts[k] for k in ("runtime_loop_tiling_sizes", "omit_pingpong")}
        return str(mod), self.build_dir, opts

    def suspend(self):
        """Release the kernel's hardware context (its weights stay on the device): the decode runs faster with
        no other context open. The next run reloads it."""
        self.cache.unload()

    def bucket(self, n):
        """The rows of the kernel that runs an n-token prompt, or None (the fused prefill runs it)."""
        return ROWS if ROWS in self.buckets and FROM < n <= ROWS else None

    def _args(self, S, L):
        """The args of layer L at S rows: its first call packs its weights and RoPE tables; later calls pass
        placeholders of their sizes for its resident buffers."""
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
            a = _bfp16_layer_args(shapes, lw, self._lut(S), self.config)
        self.args[(S, L)] = a
        return a

    def _lut(self, S):
        """The RoPE table of S rows, [S][dh] cos | sin (dh / 2 of each)."""
        dh = self.config.head_dim
        inv = 1.0 / self.theta ** (np.arange(0, dh, 2) / dh)
        ang = np.arange(S)[:, None] * inv[None, :]
        return np.concatenate([np.cos(ang), np.sin(ang)], 1).astype(bfloat16)

    def run(self, L, x):
        """Layer L's attention half on the n rows of x (float32 [n, d], the residual stream before the layer): its O
        projection, float32 [n, d]; kv(L) gives its K and V."""
        from llama32_1b_prefill import _bfp16_attn_call
        from air_examples.llms.shared.builders import attn_o_bfp16 as A

        n, d = x.shape
        S = self.bucket(n)
        name, shapes = self.buckets[S]
        a = self._args(S, L)
        if self.x.get(S) is None:
            self.x[S] = np.zeros((S, d), bfloat16)
        H.f32_to_bf16(np.ascontiguousarray(x, np.float32), self.x[S][:n])
        a[0] = self.x[S]
        if self.elf is not None:
            if name not in self.cache._loaded:
                self.cache.adopt(name, self.elf.dev, self.elf.kernel("layer"))
            self.elf.free()
        r = _bfp16_attn_call(self.cache, a, L, name)
        static = A.STATIC | {A.PRM}
        if (
            L not in self.static
        ):  # now in the layer's device buffers: keep their sizes only
            self.static[L] = {i: (a[i].shape, a[i].dtype) for i in static}
        # every arg but x is in the layer's device buffers now (weights) or written there by the kernel: keep
        # their sizes only, not 50-odd MB of host arrays per layer
        for i in range(1, len(a)):
            a[i] = np.broadcast_to(np.zeros(1, a[i].dtype), a[i].shape)
        # the K | V blocks as they are (the buffer is the next layer's): kv() lays them out
        self.kvb[L] = (np.array(r[A.KVB]), S, n)
        return H.bf16_to_f32(np.asarray(r[A.PROJ]).reshape(S, d), n, d)

    def kv(self, L):
        """Layer L's K (normed and roped) and V of the last run, [n, kv_heads * dh] bf16 each."""
        from llama32_1b_prefill import _bfp16_kv_heads

        kvb, S, n = self.kvb[L]
        k, v = _bfp16_kv_heads(self.buckets[S][1], kvb, self.config)
        return tuple(h[:, :n].transpose(1, 0, 2).reshape(n, -1) for h in (k, v))

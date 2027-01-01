# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""A fused prefill's prompts on the bfp16 layer kernel (llama32_1b_prefill's _bfp16_layer*): one kernel per layer,
compiled for the smallest of BUCKETS rows that holds the prompt. LayerPrefill wraps a loaded fused prefill, whose
embedding and LM head stay in use, as does the fused prefill itself for prompts longer than the largest bucket.

A layer's weights are dequantized and packed on its first prompt, written to its device buffers and dropped from the
host: the kernels of every bucket share each layer's weight buffers (one bo_key per layer); their RoPE tables are
the largest bucket's, of which a shorter kernel reads the leading rows. Scalar multipliers fold into the weights:
the attention's q scale into the Q projection (RoPE is linear), the residual scale into the O and down projections.
A layer without RoPE takes the table of cos 1, sin 0. With the norms after the sublayers (OLMo2) the kernel's
attn_norm and ffn_norm hold the post-attention and post-FFN norms. The kernels are compiled when the prefill loads, in the
directory of their cache, under names that hash their shapes, norm eps and the sources they are built from.
"""

import contextlib
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

from . import device as D
from .dense import DensePrefill
from ..infra.cache import bfp16_sources_digest as _sources_digest

_LLMS = Path(__file__).resolve().parents[2]
if str(_LLMS / "llama32_1b") not in sys.path:
    sys.path.insert(0, str(_LLMS / "llama32_1b"))

BUCKETS = (512, 1024, 2048)
FUSED = "shared fused prefill, 128-row chunks, one hardware context"  # last_path after the fused prefill


def _config(pf):
    """The llama32_1b config of pf's shapes (rope_dim set when RoPE covers part of a head)."""
    from llama32_1b_weights import LlamaConfig

    e, c = pf.desc, LlamaConfig()
    c.emb_dim, c.head_dim, c.n_heads, c.n_kv_heads = e.d, e.dh, e.heads, e.kv_heads
    c.hidden_dim, c.n_layers, c.vocab_size = e.inter, e.layers, e.vocab
    c.rope_dim = pf.rot if pf.rot != e.dh else None
    c.post_norm = e.post_norm
    return c


def _fix(desc):
    if desc.qk_norm:
        return "rows" if desc.qk_norm_rows else "norm"
    return "bias" if desc.qkv_bias else None


def supports(pf):
    """Whether the layer kernel computes pf's layers: an affine-Q4 decoder (OpenELM's layers zero-padded to its
    widest, as pf runs them) with RMSNorms before the sublayers or after them (OLMo2's, without a residual
    multiplier, which a norm after the sublayer would undo), SwiGLU, full attention, one RoPE table and QK-norm per
    head or over all heads if any, at shapes the kernel takes for some bucket.
    """
    from llama32_1b_prefill import _bfp16_layer

    e = pf.desc
    if e.family not in ("affine", "openelm") or e.gemma:
        return False
    if e.post_norm and pf.res_scale != 1.0:
        return False
    if e.window or e.attn_dh or len(getattr(pf, "inv_freq", {})) != 1:
        return False
    return any(_bfp16_layer(_config(pf), S, False, _fix(e)) for S in BUCKETS)


def _dequant(t):
    """[K, rows] float32 (x @ W orientation) of a Q4 triple (q [rows, K], scale and min [rows, K / 32])."""
    q, scale, mn = t
    w = q.astype(np.float32) * np.repeat(scale, 32, axis=1) + np.repeat(mn, 32, axis=1)
    return np.ascontiguousarray(w.T)


@contextlib.contextmanager
def _cwd(d):
    old = os.getcwd()
    os.chdir(d)
    try:
        yield
    finally:
        os.chdir(old)


class WrappedPrefill:
    """A prefill on other kernels around pf, a loaded fused prefill, whose embedding and LM head stay in use (and
    whose prefill a subclass falls back to): pf's KV interface on the subclass's kv, and its other attributes.
    """

    def __init__(self, pf):
        self.pf = pf
        self.kv = []
        self.current_context_length = 0
        self.last_path = None

    def __getattr__(self, name):
        return getattr(self.pf, name)

    def fall_back(self, ids, logits_from, past=0):
        """pf's prefill of ids (past: as RtLayerPrefill's, only a prefill that continues takes it)."""
        z = (
            self.pf.prefill(ids, logits_from, past=past)
            if past
            else self.pf.prefill(ids, logits_from)
        )
        self.kv, self.current_context_length = self.pf.kv, len(ids)
        self.last_path = getattr(self.pf, "last_path", None) or FUSED
        return z

    def logits(self, x, n, logits_from):
        """pf.prefill's result from the last layer's rows x of an n-token prompt: the last token's logits, or with
        logits_from those of every row from there on, through pf's head."""
        rows = x[n - 1 : n] if logits_from is None else x[:n][logits_from:]
        rows = np.asarray(rows, np.float32)
        self.pf.resume()
        z = np.concatenate(
            [self.pf._logits(rows[r : r + D.M]) for r in range(0, len(rows), D.M)]
        )
        z = z / getattr(self.pf, "logit_scale", 1.0)
        return z[0] if logits_from is None else z

    kv_view = DensePrefill.kv_view
    kv_stack = DensePrefill.kv_stack
    get_k_cache = DensePrefill.get_k_cache
    get_v_cache = DensePrefill.get_v_cache

    def kv_bf16(self):
        return tuple(
            np.stack([np.concatenate(kv[i]) for kv in self.kv]) for i in range(2)
        )

    def get_current_context_length(self):
        return self.current_context_length

    def clear_context(self):
        self.current_context_length = 0
        self.kv = []
        self.pf.clear_context()


class LayerPrefill(WrappedPrefill):
    """pf's prefill (prefill, with logits_from too, and its KV) for prompts of at most BUCKETS[-1] tokens on the
    bfp16 layer kernel; everything else is pf's. last_path says what ran the last prefill.
    """

    def __init__(self, pf, cache_dir):
        from air_examples.llms.shared.infra.cache import KernelCache
        from llama32_1b_prefill import _bfp16_layer, _compile_bfp16_layer

        super().__init__(pf)
        e = pf.desc
        self.fix, self.config = _fix(e), _config(pf)
        self.buckets = {}  # rows -> (kernel name, shapes)
        cache_dir = Path(cache_dir).resolve()
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache = KernelCache(cache_dir=str(cache_dir))
        self.cache.load_manifest()
        c = self.config
        key = repr(
            (
                e.d,
                e.dh,
                e.heads,
                e.kv_heads,
                e.inter,
                self.fix,
                pf.eps,
                c.rope_dim,
                e.post_norm,
            )
        )
        digest = hashlib.sha256((key + _sources_digest()).encode()).hexdigest()[:16]
        # the compiler's objects and scratch go beside the cache, apart for each digest: an object of other
        # sources is never linked
        build = Path(cache_dir) / f"build_{digest}"
        build.mkdir(exist_ok=True)
        with _cwd(build):
            for S in BUCKETS:
                shapes = _bfp16_layer(c, S, False, self.fix)
                if not shapes or S > pf.max_len:
                    continue
                name = f"layer_bfp16_s{S}_{digest}"
                if name not in self.cache.artifacts:
                    _compile_bfp16_layer(self.cache, c, S, self.fix, name, pf.eps)
                    self.cache._save_manifest()
                self.buckets[S] = (name, shapes)
        self.static = (
            {}
        )  # layer -> {index: (shape, dtype)} of its args written to its device buffers
        self.args = {}  # (rows, layer) -> the kernel's args

    def _layer(self, L):
        """Layer L's weights in bf16, x @ W orientation, multipliers folded in."""
        from llama32_1b_weights import LayerWeights

        pf, e = self.pf, self.pf.desc
        w = pf.layer_tensors(pf.bundle, L)
        q, k, v = (_dequant(t) for t in w["qkv"])
        o, gate, up, down = (_dequant(w[n]) for n in ("o", "gate", "up", "down"))
        q *= pf.q_scale
        o *= pf.res_scale
        down *= pf.res_scale
        bf = lambda a: np.asarray(a, np.float32).astype(bfloat16)  # noqa: E731
        nm = w["norms"]
        # after the sublayers: the attention's norm in attn_norm, the FFN's in ffn_norm (o_ffn_bfp16)
        pre, post = ("post_attn", "post_ffn") if e.post_norm else ("input", "post_attn")
        lw = LayerWeights(
            attn_norm=bf(nm[pre]),
            wq=bf(q),
            wk=bf(k),
            wv=bf(v),
            wo=bf(o),
            ffn_norm=bf(nm[post]),
            w_gate=bf(gate),
            w_up=bf(up),
            w_down=bf(down),
        )
        if e.qk_norm:
            lw.q_norm, lw.k_norm = w["norms"]["q_norm"], w["norms"]["k_norm"]
        if e.qkv_bias:
            dq, dk = e.heads * e.dh, e.kv_heads * e.dh
            b = np.asarray(w["bias"], np.float32)
            lw.bq = bf(b[:dq] * pf.q_scale)
            lw.bk, lw.bv = bf(b[dq : dq + dk]), bf(b[dq + dk :])
        return lw

    def _lut(self, L):
        """Layer L's RoPE table at the largest bucket, [rows][head_dim] cos | sin (rot / 2 of each), scaled as pf
        scales it; cos 1, sin 0 for a layer without RoPE."""
        pf, e = self.pf, self.pf.desc
        S, h = max(self.buckets), pf.rot // 2
        lut = np.zeros((S, e.dh), np.float32)
        if pf.rope_layers is None or pf.rope_layers[L]:
            ang = np.arange(S)[:, None] * next(iter(pf.inv_freq.values()))[None, :]
            lut[:, :h] = np.cos(ang) * pf.rope_scale
            lut[:, h : 2 * h] = np.sin(ang) * pf.rope_scale
        else:
            lut[:, :h] = 1.0
        return lut.astype(bfloat16)

    def _args(self, S, L):
        """The args of layer L at S rows. A layer's first call packs its weights (and the largest bucket's RoPE
        tables); later calls, at any length, pass placeholders of their sizes for its resident buffers.
        """
        from llama32_1b_prefill import (
            _bfp16_layer_args,
            _bfp16_layer_config,
            _bfp16_layer_scratch,
            _bfp16_rope_table,
        )

        if (S, L) in self.args:
            return self.args[(S, L)]
        shapes = self.buckets[S][1]
        if L in self.static:
            a = _bfp16_layer_scratch(shapes)
            for i, (shape, dt) in self.static[L].items():
                a[i] = np.broadcast_to(np.zeros(1, dt), shape)
            a = [a[i] for i in range(len(a))]
        else:
            lut = self._lut(L)
            a = _bfp16_layer_args(shapes, self._layer(L), lut, self.config)
            c, t = _bfp16_layer_config(self.config), _bfp16_rope_table(lut, self.config)
            a[3] = np.repeat(t, c.n_heads, axis=0).ravel()
            a[4] = np.repeat(t, c.n_kv_heads, axis=0).ravel()
        self.args[(S, L)] = a
        return a

    def prefill(self, ids, logits_from=None, past=0):
        """As pf.prefill: the last token's logits, or with logits_from the logits of every row from there on. A
        continuation (past) is pf's."""
        from llama32_1b_prefill import _bfp16_kv_heads, _bfp16_layer_call
        from air_examples.llms.shared.builders import layer_bfp16 as LB

        ids = [int(t) for t in np.asarray(ids).reshape(-1)]
        n = len(ids)
        if n > self.pf.max_len:
            raise ValueError(f"prompt of {n} tokens exceeds max_len {self.pf.max_len}")
        S = min((S for S in self.buckets if S >= n), default=None)
        if S is None or past:
            return self.fall_back(ids, logits_from, past)
        # the context moves on without pf's kept keys and values
        forget = getattr(self.pf, "forget", None)
        if forget:
            forget()
        name, shapes = self.buckets[S]
        static = LB.STATIC | ({LB.PRM} if self.fix else set())
        x = np.zeros((S, self.desc.d), bfloat16)
        x[:n] = np.asarray(self.pf._embed(ids), np.float32).astype(bfloat16)
        self.kv = []
        for L in range(self.desc.layers):
            a = self._args(S, L)
            a[0] = x
            r = _bfp16_layer_call(self.cache, a, L, name)
            if (
                L not in self.static
            ):  # now in the layer's device buffers: keep their sizes only
                self.static[L] = {i: (a[i].shape, a[i].dtype) for i in static}
            # every arg but x is in the layer's device buffers now (weights) or written there by the kernel:
            # keep their sizes only, not the host arrays
            for i in range(1, len(a)):
                a[i] = np.broadcast_to(np.zeros(1, a[i].dtype), a[i].shape)
            k, v = _bfp16_kv_heads(shapes, r[LB.KVB], self.config)
            self.kv.append(
                tuple(
                    [h[:, :n].transpose(1, 0, 2).reshape(n, -1).astype(bfloat16)]
                    for h in (k, v)
                )
            )
            x = r[LB.OUT].reshape(S, self.desc.d)
        self.current_context_length = n
        self.last_path = f"bfp16 layer kernel, one per layer, {S} rows (fused prefill's embedding and LM head)"
        return self.logits(x, n, logits_from)

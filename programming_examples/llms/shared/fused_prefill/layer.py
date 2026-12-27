# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""A fused prefill's prompts on the bfp16 layer kernel (llama32_1b_prefill's _bfp16_layer*): one kernel per layer,
compiled for the smallest of BUCKETS rows that holds the prompt. LayerPrefill wraps a loaded fused prefill: its
weights are dequantized to bf16 once and packed for the kernel, while its embedding and its LM head stay in use,
as does the fused prefill itself for prompts longer than the largest bucket.

The kernels of the buckets share each layer's weight buffers (one bo_key per layer, written by the first call);
their RoPE tables are the largest bucket's, of which a shorter kernel reads the leading rows. Scalar multipliers fold into the weights: the
attention's q scale into the Q projection (RoPE is linear), the residual scale into the O and down projections. A
layer without RoPE takes the table of cos 1, sin 0.
"""

import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

from . import device as D
from .dense import DensePrefill

_LLAMA1B = Path(__file__).resolve().parents[2] / "llama32_1b"
if str(_LLAMA1B) not in sys.path:
    sys.path.insert(0, str(_LLAMA1B))

BUCKETS = (512, 1024, 2048)


def _config(desc):
    """The llama32_1b config of desc's shapes."""
    from llama32_1b_weights import LlamaConfig

    c = LlamaConfig()
    c.emb_dim, c.head_dim, c.n_heads, c.n_kv_heads = (
        desc.d,
        desc.dh,
        desc.heads,
        desc.kv_heads,
    )
    c.hidden_dim, c.n_layers, c.vocab_size = desc.inter, desc.layers, desc.vocab
    return c


def _fix(desc):
    return "norm" if desc.qk_norm else "bias" if desc.qkv_bias else None


def supports(pf):
    """Whether the layer kernel computes pf's layers: an affine-Q4 decoder with pre-norm sublayers, SwiGLU, full
    attention and per-head QK-norm if any, at shapes the kernel takes for some bucket.
    """
    from llama32_1b_prefill import _bfp16_layer

    e = pf.desc
    if e.family != "affine" or e.gemma or e.post_norm or e.qk_norm_rows:
        return False
    if e.window or e.attn_dh or len(getattr(pf, "inv_freq", {})) != 1:
        return False
    c = _config(e)
    c.rope_dim = pf.rot if pf.rot != e.dh else None
    return any(_bfp16_layer(c, S, False, _fix(e)) for S in BUCKETS)


def _dequant(t):
    """[K, rows] float32 (x @ W orientation) of a Q4 triple (q [rows, K], scale and min [rows, K / 32])."""
    q, scale, mn = t
    w = q.astype(np.float32) * np.repeat(scale, 32, axis=1) + np.repeat(mn, 32, axis=1)
    return np.ascontiguousarray(w.T)


class LayerPrefill:
    """pf's prefill (prefill, prefill with logits_from, kv) with prompts of at most BUCKETS[-1] tokens on the bfp16
    layer kernel; everything else is pf's."""

    def __init__(self, pf, cache_dir):
        from air_examples.llms.shared.infra.cache import KernelCache
        from llama32_1b_prefill import _bfp16_layer

        self.pf = pf
        e = pf.desc
        self.fix = _fix(e)
        self.config = c = _config(e)
        c.rope_dim = pf.rot if pf.rot != e.dh else None
        self.buckets = [S for S in BUCKETS if _bfp16_layer(c, S, False, self.fix)]
        self.cache = KernelCache(cache_dir=str(cache_dir))
        self.cache.load_manifest()
        self.layers = [self._layer(L) for L in range(e.layers)]
        self.luts = [self._lut(L) for L in range(e.layers)]
        self.args = {}  # (bucket, layer) -> the kernel's args
        self.kv = []
        self.current_context_length = 0

    def __getattr__(self, name):
        return getattr(self.pf, name)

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
        lw = LayerWeights(
            attn_norm=bf(w["norms"]["input"]),
            wq=bf(q),
            wk=bf(k),
            wv=bf(v),
            wo=bf(o),
            ffn_norm=bf(w["norms"]["post_attn"]),
            w_gate=bf(gate),
            w_up=bf(up),
            w_down=bf(down),
        )
        if e.qk_norm:
            lw.q_norm, lw.k_norm = w["norms"]["q_norm"], w["norms"]["k_norm"]
        if e.qkv_bias:
            dq, dk = e.heads * e.dh, e.kv_heads * e.dh
            b = np.asarray(w["bias"], np.float32)
            lw.bq, lw.bk, lw.bv = (
                bf(b[:dq] * pf.q_scale),
                bf(b[dq : dq + dk]),
                bf(b[dq + dk :]),
            )
        return lw

    def _lut(self, L):
        """Layer L's RoPE table at the largest bucket, [rows][head_dim] cos | sin (rot / 2 of each), scaled as pf
        scales it; cos 1, sin 0 for a layer without RoPE."""
        pf, e = self.pf, self.pf.desc
        S, h = self.buckets[-1], pf.rot // 2
        lut = np.zeros((S, e.dh), np.float32)
        if pf.rope_layers is None or pf.rope_layers[L]:
            ang = np.arange(S)[:, None] * next(iter(pf.inv_freq.values()))[None, :]
            lut[:, :h] = np.cos(ang) * pf.rope_scale
            lut[:, h : 2 * h] = np.sin(ang) * pf.rope_scale
        else:
            lut[:, :h] = 1.0
        return lut.astype(bfloat16)

    def _kernel(self, S):
        """The layer kernel for S rows (compiled on first use) and its shapes."""
        from llama32_1b_prefill import _bfp16_layer, _compile_bfp16_layer

        name = f"layer_bfp16_s{S}"
        if name not in self.cache.artifacts:
            _compile_bfp16_layer(self.cache, self.config, S, self.fix, name)
            self.cache._save_manifest()
        return name, _bfp16_layer(self.config, S, False, self.fix)

    def _args(self, S, shapes, L):
        """The args of layer L at bucket S, its RoPE tables the largest bucket's."""
        from llama32_1b_prefill import (
            _bfp16_layer_args,
            _bfp16_layer_config,
            _bfp16_rope_table,
        )

        if (S, L) not in self.args:
            a = _bfp16_layer_args(shapes, self.layers[L], self.luts[L], self.config)
            c, lut = _bfp16_layer_config(self.config), _bfp16_rope_table(
                self.luts[L], self.config
            )
            a[3] = np.repeat(lut, c.n_heads, axis=0).ravel()
            a[4] = np.repeat(lut, c.n_kv_heads, axis=0).ravel()
            self.args[(S, L)] = a
        return self.args[(S, L)]

    def prefill(self, ids, logits_from=None):
        """As pf.prefill: the last token's logits, or with logits_from the logits of every row from there on."""
        from llama32_1b_prefill import _bfp16_layer_call
        from air_examples.llms.shared.builders import layer_bfp16 as LB

        ids = [int(t) for t in np.asarray(ids).reshape(-1)]
        n = len(ids)
        S = next((S for S in self.buckets if S >= n), None)
        if S is None:
            z = self.pf.prefill(ids, logits_from)
            self.kv, self.current_context_length = self.pf.kv, n
            return z
        name, shapes = self._kernel(S)
        q = shapes[0]
        x = np.zeros((S, self.desc.d), bfloat16)
        x[:n] = np.asarray(self.pf._embed(ids), np.float32).astype(bfloat16)
        self.kv = []
        for L in range(self.desc.layers):
            a = self._args(S, shapes, L)
            a[0] = x
            r = _bfp16_layer_call(self.cache, a, L, name)
            # the layer's weights are in its device buffers (bo_key per layer, every bucket's): keep their sizes only
            for i in LB.STATIC | ({LB.PRM} if len(a) > LB.PRM else set()):
                a[i] = np.broadcast_to(np.zeros(1, a[i].dtype), a[i].shape)
            blocks = np.asarray(r[LB.KVB]).reshape(q.NKVH, S // 64, 2, 64, q.HD)
            k, v = (
                blocks[:, :, i].reshape(q.NKVH, S, q.HD)[:, :n].transpose(1, 0, 2)
                for i in range(2)
            )
            self.kv.append(
                (
                    [k.reshape(n, -1).astype(bfloat16)],
                    [v.reshape(n, -1).astype(bfloat16)],
                )
            )
            x = r[LB.OUT].reshape(S, self.desc.d)
        self.current_context_length = n
        rows = np.asarray(
            x[n - 1 : n] if logits_from is None else x[logits_from:n], np.float32
        )
        self.pf.resume()
        z = np.concatenate(
            [self.pf._logits(rows[r : r + D.M]) for r in range(0, len(rows), D.M)]
        )
        z = z / getattr(self.pf, "logit_scale", 1.0)
        return z[0] if logits_from is None else z

    kv_view = DensePrefill.kv_view
    kv_stack = DensePrefill.kv_stack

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

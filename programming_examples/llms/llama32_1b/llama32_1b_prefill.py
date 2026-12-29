# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""LLAMA-3.2-1B Prefill on MLIR-AIR (NPU2)

Orchestrates sequential NPU kernel invocations for a LLAMA-3.2-1B prefill
(seq_len=2048). Supports kernel caching (compile once, run many) and profiling.

Architecture:
  1. Compile phase: Build MLIR for each unique kernel config, compile via
     aircc, save binaries to prefill_kernel_cache/ directory.
  2. Run phase: Construct XRTCompileArtifact from cached binary paths,
     load via XRTBackend.load(), execute on NPU.

There are only 8 unique kernel configs across 16 layers (176 invocations):
  - 1 RMSNorm config
  - 1 GEMM config (O projection)
  - 1 Attention GEMMs multi-launch (Q+K+V in one ELF, 3 air.launch ops)
  - 1 FFN multi-launch (Gate+Up+SiLU*mul+Down in one ELF, 4 air.launch ops)
  - 2 RoPE configs (Q heads, K heads)
  - 1 Flash Attention config
  - 1 Eltwise Add config

Usage:
  python3 llama32_1b_prefill.py --model ... --seq-len 2048 --n-layers 16
    --compile-only    # Just compile kernels to cache
    --run-only        # Run using cached kernels (skip compilation)
    --profile         # Enable timing instrumentation
"""

import copy
import os
import sys
import time
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

# llms/ for the sibling LLM packages (shared.infra).

from llama32_1b_weights import LlamaConfig, load_weights, generate_rope_lut
from llama32_1b_cpu_helpers import attention_reference

# programming_examples/ is published as the air_examples package rather than put
# on sys.path: every directory under it would otherwise become a top-level
# module name and shadow any installed package that shares it. Registered
# before the first air_examples import below, which needs it.
import types

sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(Path(__file__).resolve().parents[2])
]

from air_examples.llms.shared.infra.cache import KernelCache, Profiler
from air_examples.llms.shared.infra.backend_presets import (
    SIMPLE_BACKEND,
    RMS_GEMMS_ROPE_BACKEND,
    O_FFN_BACKEND,
)

import types

# ---------------------------------------------------------------------------
# Kernel compilation definitions
# ---------------------------------------------------------------------------

# Prefill GEMM is always the external high-precision path, registry-driven: every
# GEMM's method (fused-cast vs drain) + tile sizes come from the kernel_registry JSON
# per shape (gemm_registry_config), and fused-cast (mm_m64.o) and drain (mm_m32.o)
# GEMMs mix in one ELF. All GPU-standard 9.3e-3 precision. The external GEMM herds
# need BD-ID-recycling tiling [2,2].


def _o_ffn_run_backend(bfp16=False):
    from air_examples.llms.shared.infra.backend_presets import O_FFN_BACKEND as _base

    # the bfp16 kernel double-buffers its cores' A and B through AIR's L1 ping-pong; its memtile buffers are its own
    extra = {"omit_pingpong": "L2"} if bfp16 else {}
    return {**_base, "runtime_loop_tiling_sizes": [2, 2], **extra}


def _bfp16_offn_shapes(config, seq_len, emb_dim, hidden_dim):
    """The GEMM shapes of the bfp16 O + FFN kernel (shared/builders/o_ffn_bfp16.py), or None where its tiles do not
    divide the problem or the model needs what only the bf16 kernel (o_ffn_multi.py) has (a residual multiplier, its
    own RMSNorm builder); that kernel runs there."""
    from air_examples.llms.shared.builders.o_ffn_bfp16 import Shapes

    if getattr(config, "residual_multiplier", 1.0) != 1.0 or getattr(
        config, "rms_builder", None
    ):
        return None
    try:
        return Shapes(
            seq_len,
            emb_dim,
            hidden_dim,
            config.n_heads * config.head_dim,
            post_norm=getattr(config, "post_norm", False),
        )
    except AssertionError:
        return None


def _bfp16_backend(instance):
    """aircc options of the bfp16 layer kernel; its devices are configured by control packets."""
    return {
        "omit_while_true_loop": False,
        "output_format": "elf",
        "instance_name": instance,
        "runtime_loop_tiling_sizes": [2, 2],
        "omit_pingpong": "L2",
        "ctrl_pkt_configure": True,
    }


def _bfp16_attention_fits(config):
    """Whether flash_attn_bfp16 takes the model's heads: head dim 64 with MHA or GQA 4, or head dim 128 with any
    GQA ratio (kv heads split over its two segment instances, steps in pairs)."""
    nh, nkv, hd = config.n_heads, config.n_kv_heads, config.head_dim
    if hd == 64:
        return nh in (nkv, 4 * nkv) and nkv % (2 if nh > nkv else 4) == 0
    return (
        hd == 128 and nh % nkv == 0 and nkv % 2 == 0 and nkv // 2 * nh // nkv % 2 == 0
    )


def _bfp16_layer_config(config):
    """config as the bfp16 layer kernel runs it. At head dim 64 flash attention takes GQA 4 only (or MHA): a larger
    GQA ratio runs as GQA 4 over each kv head repeated r times, its q heads followed by zero heads up to 4 r (GQA 7:
    two copies of each kv head, eight q heads, the last zero). A zero head's attention output meets zero rows of the
    O projection. _bfp16_spread_heads lays the weights out to match."""
    nh, nkv = config.n_heads, config.n_kv_heads
    if config.head_dim != 64 or _bfp16_attention_fits(config) or nh % nkv:
        return config
    r = -(-nh // nkv // 4)
    c = copy.copy(config)
    c.n_heads, c.n_kv_heads = 4 * r * nkv, r * nkv
    return c


def _bfp16_spread_heads(m, config, c, kv, axis):
    """m (heads of config along axis, head_dim each) laid out as c's (_bfp16_layer_config): a q matrix's heads with
    zero heads after each kv head's, in the order flash attention holds them (flash_attn_bfp16.q_order), a kv
    matrix's heads repeated."""
    from air_examples.llms.shared.builders.flash_attn_bfp16 import q_order

    nkv, hd = config.n_kv_heads, config.head_dim
    order = None if kv else q_order(c.n_heads, c.n_kv_heads, hd)
    if c is config and order is None:
        return m
    a = np.moveaxis(np.asarray(m), axis, -1)
    lead = a.shape[:-1]
    if c is config:
        a = a.reshape(*lead, -1, hd)
    elif kv:
        a = np.repeat(a.reshape(*lead, nkv, 1, hd), c.n_kv_heads // nkv, axis=-2)
    else:
        a = a.reshape(*lead, nkv, -1, hd)
        pad = c.n_heads // nkv - a.shape[-2]
        a = np.pad(a, [(0, 0)] * (a.ndim - 2) + [(0, pad), (0, 0)])
        a = a.reshape(*lead, -1, hd)
    if order is not None:
        a = a.reshape(*lead, -1, hd)[..., order, :]
    return np.moveaxis(a.reshape(*lead, -1), -1, axis)


def _bfp16_rope_order(config):
    """The order of head-dim columns the bfp16 layer kernel runs q and k heads in, or None (the model's own). Its
    RoPE pairs column j with j + head_dim / 2 and rotates all of them; a model rotating only its first rope_dim
    columns (config.rope_dim; pairs j, j + rope_dim / 2) runs with those pairs moved apart to j, j + head_dim / 2
    and the columns it does not rotate in the gaps, where the table holds cos 1, sin 0. q and k move alike, so the
    scores do not change."""
    r, hd = getattr(config, "rope_dim", None), config.head_dim
    if r in (None, hd):
        return None
    h, gap = r // 2, (hd - r) // 2
    return np.r_[0:h, r : r + gap, h:r, r + gap : hd]


def _bfp16_rope_table(lut, config):
    """lut ([S][head_dim]: rope_dim / 2 cos, then as many sin, then zeros) as the kernel reads it in
    _bfp16_rope_order's columns: [S][head_dim / 2] cos then sin, unrotated columns cos 1, sin 0.
    """
    if _bfp16_rope_order(config) is None:
        return lut
    h, H = config.rope_dim // 2, config.head_dim // 2
    one = np.ones((lut.shape[0], H - h), dtype=lut.dtype)
    return np.concatenate([lut[:, :h], one, lut[:, h : 2 * h], 0 * one], axis=1)


def _bfp16_layer(config, seq_len, cpu_attn, fix=None):
    """(qkv shapes, o_ffn shapes) when the whole layer runs on the bfp16 kernels -- RMSNorm + QKV + RoPE writing
    flash attention's packed operands (qkv_bfp16), flash attention writing the O GEMM's packed A
    (flash_attn_bfp16), O + FFN (o_ffn_bfp16) -- else None (the bf16 kernels, or CPU attention). fix: the QKV
    heads' fix-up, "norm" (QK-norm per head), "rows" (over all heads) or "bias" (QKV bias), as qkv_bfp16.Shapes;
    config.post_norm, if set, puts the norms after the sublayers (o_ffn_bfp16.Shapes). A config without a dense FFN
    (hidden_dim None, a MoE) gets the O projection's shapes (o_ffn_bfp16.OShapes) for attn_o_bfp16 instead.
    """
    from air_examples.llms.shared.builders.qkv_bfp16 import Shapes

    # TEMPORAL_CAUSAL_SKIP=1 opts in to the temporal flash attention of the bf16 kernels
    if cpu_attn or os.environ.get("TEMPORAL_CAUSAL_SKIP") == "1":
        return None
    post_norm = getattr(config, "post_norm", False)
    c = _bfp16_layer_config(config)
    # a norm over all heads' columns would take in the heads a padded layout adds
    if fix == "rows" and c is not config:
        return None
    config = c
    if config.hidden_dim is None:  # no dense FFN: the attention half (attn_o_bfp16)
        if post_norm:
            return None
        from air_examples.llms.shared.builders.o_ffn_bfp16 import OShapes

        try:
            o = OShapes(seq_len, config.emb_dim, config.n_heads * config.head_dim)
        except AssertionError:
            o = None
    else:
        o = _bfp16_offn_shapes(config, seq_len, config.emb_dim, config.hidden_dim)
    # Longer sequences need more BD ids on one memtile channel than it has once control packets share it.
    if o is None or seq_len > 2048 or not _bfp16_attention_fits(config):
        return None
    try:
        q = Shapes(
            seq_len,
            config.emb_dim,
            config.n_heads,
            config.n_kv_heads,
            config.head_dim,
            fix,
            post_norm=post_norm,
        )
    except AssertionError:
        return None
    return q, o


def _built_bfp16_layer(cache, config, seq_len, cpu_attn, rope_lut_bf16, fix=None):
    """_bfp16_layer's shapes if the cache holds the bfp16 layer kernel and the layers share one RoPE table, else
    None: the kernels that run are the ones compile_all_kernels built."""
    if "layer_bfp16" not in cache.artifacts or np.ndim(rope_lut_bf16) != 2:
        return None
    return _bfp16_layer(config, seq_len, cpu_attn, fix)


def _compile_bfp16_offn(cache, config, seq_len):
    """Compile the bfp16 O + FFN kernel when its shape checks accept the model's shapes; whether it did. A shape
    they accept that the compiler then cannot place raises: there is no bf16 fallback for that.
    """
    sh = _bfp16_offn_shapes(config, seq_len, config.emb_dim, config.hidden_dim)
    if not sh:
        return False
    from air_examples.llms.shared.builders.o_ffn_bfp16 import (
        build_o_ffn_bfp16,
        kernel_objects,
    )

    kernel_objects(config.emb_dim, sh.tiles)
    cache.compile_and_cache(
        "o_ffn_bfp16",
        build_o_ffn_bfp16(seq_len, config.emb_dim, config.hidden_dim, q_dim=sh.Q),
        {"verbose": cache.verbose, **_o_ffn_run_backend(True)},
    )
    return True


def _run_bfp16_offn(
    cache, config, layer_weights, attn_out, x_bf16, layer_idx, arg_cache
):
    """O + FFN of one layer on the bfp16 kernel if it was compiled (its output), else None."""
    sh = _built_bfp16_offn(cache, config, x_bf16.shape[0])
    if not sh:
        return None
    key = f"o_ffn_L{layer_idx}"
    # the packed weights preload_prefill_weights made, if it ran
    args = getattr(cache, "_prefill_args", {}).get(key) or arg_cache.get(key)
    if args is None or (
        key not in cache._cached_bos and args[min(_BFP16_OFFN_STATIC)].strides == (0,)
    ):  # none yet, or released below and the device buffers gone since
        args = arg_cache[key] = _bfp16_offn_args(sh, layer_weights)
    args[0] = np.asarray(attn_out, dtype=bfloat16).reshape(sh.S, sh.Q)
    args[2] = x_bf16.reshape(sh.S, sh.E).astype(bfloat16, copy=False)
    results = cache.load_and_run(
        "o_ffn_bfp16",
        _o_ffn_run_backend(True),
        *args,
        output_indices=[_BFP16_OFFN_OUT],
        static_input_indices=_BFP16_OFFN_STATIC,
        intermediate_indices=_BFP16_OFFN_INTER,
        bo_key=key,
        shared_nonstatic=True,
    )
    # the packed weights are now in the layer's device buffers and are not written again: keep only their size;
    # drop this call's activations too (both are set again on the next call)
    for i in (*_BFP16_OFFN_STATIC, 0, 2):
        a = args[i].reshape(-1)
        args[i] = np.broadcast_to(np.zeros(1, a.dtype), a.shape)
    return results[_BFP16_OFFN_OUT].reshape(sh.S, sh.E)


def _built_bfp16_offn(cache, config, seq_len):
    """The bfp16 O + FFN kernel's shapes if the cache holds it, else None."""
    if "o_ffn_bfp16" not in cache.artifacts:
        return None
    return _bfp16_offn_shapes(config, seq_len, config.emb_dim, config.hidden_dim)


def _compile_bfp16_layer(
    cache, config, seq_len, fix=None, name="layer_bfp16", eps=1e-5
):
    """Compile the bfp16 layer kernel for these shapes (attn_o_bfp16 for a config without a dense FFN) into cache
    as `name`; eps: its RMSNorms'."""
    from air_examples.llms.shared.builders import layer_bfp16
    from air_examples.llms.shared.builders.attn_o_bfp16 import build_attn_o_bfp16
    from air_examples.llms.shared.builders.bfp16_parts import kernel_objects

    c = _bfp16_layer_config(config)
    q, o = shapes = _bfp16_layer(config, seq_len, False, fix)
    kernel_objects(c.emb_dim, o.tiles | q.tiles)
    heads = (c.n_heads, c.n_kv_heads, c.head_dim, fix, eps)
    if _bfp16_kernel(shapes) is layer_bfp16:
        mod = layer_bfp16.build_layer_bfp16(
            seq_len, c.emb_dim, c.hidden_dim, *heads, post_norm=q.post_norm
        )
    else:
        mod = build_attn_o_bfp16(seq_len, c.emb_dim, *heads)
    cache.compile_and_cache(
        name, mod, {"verbose": cache.verbose, **_bfp16_backend("layer")}
    )


def _bfp16_kernel(shapes):
    """The builder module of the kernel of these shapes: layer_bfp16 (o_ffn_bfp16.Shapes), or attn_o_bfp16 (an
    OShapes: the FFN runs elsewhere)."""
    from air_examples.llms.shared.builders import attn_o_bfp16, layer_bfp16
    from air_examples.llms.shared.builders.o_ffn_bfp16 import Shapes

    return layer_bfp16 if isinstance(shapes[1], Shapes) else attn_o_bfp16


def _bfp16_by_index(shapes, named):
    """named (arg name -> array) by the index of each name among the args of the kernel of these shapes."""
    names = _bfp16_kernel(shapes).ARGS
    return {names.index(n): a for n, a in named.items()}


def _bfp16_layer_scratch(shapes):
    """The args of the kernel of these shapes (layer_bfp16 or attn_o_bfp16) it does not read from the host, by
    index (see its docstring): zeros."""
    from air_examples.llms.shared.builders.bfp16_parts import PS, STRIP
    from air_examples.llms.shared.builders.o_ffn_bfp16 import Shapes

    q, o = shapes
    S, E, Q = o.S, o.E, o.Q
    bf = lambda *shape: np.zeros(shape, dtype=bfloat16)  # noqa: E731
    i8 = lambda n: np.zeros(n, dtype=np.int8)  # noqa: E731
    a = dict(
        x=bf(S, E),  # dynamic
        px=i8(S * E * 9 // 8),
        qkv=bf(S, q.N),
        qp=i8(q.NH * (S // 64) * q.HD // 64 * STRIP),
        kvb=bf(q.NKVH * S * 2 * q.HD),
        kvp=i8(q.NKVH * (S // 64) * 2 * q.HD // 64 * STRIP),
        pa=i8(S * Q * 9 // 8),
        proj=bf(S, E),
    )
    if isinstance(o, Shapes):
        H = o.H
        a |= dict(
            res1=bf(S, E),
            pn=i8(S * E * 9 // 8),
            ps=bf(S // 64, H // 64, PS),
            down=bf(S, E),
            out=bf(S * E),
        )
    if q.fix:
        a["qkf"] = bf(S, q.fix_heads * q.HD)
    return _bfp16_by_index(shapes, a)


def _bfp16_layer_args(shapes, lw, rope_lut_bf16, config):
    """The args of the kernel of these shapes (layer_bfp16, or attn_o_bfp16 without lw's FFN) for one layer (see
    its docstring): weights packed once on the host, the rest zeros."""
    from air_examples.llms.shared.builders import o_ffn_bfp16, qkv_bfp16

    q, o = shapes
    S, E = o.S, o.E
    lut = _bfp16_rope_table(rope_lut_bf16[:S], config)
    c = _bfp16_layer_config(config)
    order = _bfp16_rope_order(config)

    def rope_order(m, axis):  # every head's columns along axis in RoPE order
        if m is None or order is None:
            return m
        a = np.moveaxis(np.asarray(m), axis, -1)
        a = a.reshape(*a.shape[:-1], -1, config.head_dim)[..., order]
        return np.moveaxis(a.reshape(*a.shape[:-2], -1), -1, axis)

    def heads(m, kv, axis, rope=False):  # m's heads as the kernel runs them
        if m is None:
            return None
        m = _bfp16_spread_heads(m, config, c, kv, axis)
        return rope_order(m, axis) if rope else m

    wo = heads(lw.wo, False, 0)
    a = dict(
        attn_norm=np.asarray(lw.attn_norm, dtype=bfloat16).reshape(E),
        wqkv=qkv_bfp16.pack_weights(
            q,
            heads(lw.wq, False, 1, True),
            heads(lw.wk, True, 1, True),
            heads(lw.wv, True, 1),
        ),
        lut_q=np.repeat(lut, c.n_heads, axis=0).flatten(),
        lut_k=np.repeat(lut, c.n_kv_heads, axis=0).flatten(),
    )
    if isinstance(o, o_ffn_bfp16.Shapes):
        w = o_ffn_bfp16.pack_weights(o, wo, lw.w_gate, lw.w_up, lw.w_down)
        a |= dict(zip(("wo", "wgu0", "wgu1", "wd"), w))
        a["ffn_norm"] = np.asarray(lw.ffn_norm, dtype=bfloat16).reshape(E)
    else:
        a["wo"] = o_ffn_bfp16.pack_o(o, wo)
    if q.fix == "rows":  # norms of all heads' columns, laid out as the heads
        qn, kn = heads(lw.q_norm, False, 0, True), heads(lw.k_norm, True, 0, True)
    else:
        qn = rope_order(getattr(lw, "q_norm", None), 0)
        kn = rope_order(getattr(lw, "k_norm", None), 0)
    if q.fix:
        a["prm"] = np.asarray(
            qkv_bfp16.fix_rows(
                q,
                qn,
                kn,
                *(
                    heads(getattr(lw, n, None), n != "bq", 0, n != "bv")
                    for n in ("bq", "bk", "bv")
                ),
            ),
            dtype=bfloat16,
        )
    a = _bfp16_layer_scratch(shapes) | _bfp16_by_index(shapes, a)
    return [a[i] for i in range(len(a))]


def _bfp16_layer_call(cache, args, layer_idx, name="layer_bfp16"):
    """Dispatch the layer kernel `name` for layer `layer_idx` (the first call per layer allocates its BOs and writes
    its weights; kernels of other lengths share them, bo_key being the layer's). x and out are one device buffer: a
    layer's output stays there as the next layer's input (the layer reads x before its last launch writes out); only
    layer 0's embeddings come from the host, and out's placeholder is never written (resident_alias), or it would
    clobber them."""
    from air_examples.llms.shared.builders import layer_bfp16 as L

    return cache.load_and_run(
        name,
        _bfp16_backend("layer"),
        *args,
        output_indices=[L.KVB, L.OUT],
        static_input_indices=L.STATIC | ({L.PRM} if len(args) > L.PRM else set()),
        intermediate_indices=L.INTER
        | ({0} if layer_idx > 0 else set())
        | ({L.QKF} if len(args) > L.QKF else set()),
        bo_key=f"layer_bfp16_L{layer_idx}",
        shared_nonstatic=True,
        shared_alias={0: "bfp16_hidden", L.OUT: "bfp16_hidden"},
        resident_alias=True,
    )


def _bfp16_attn_call(cache, args, layer_idx, name):
    """Dispatch attn_o_bfp16 `name` for layer `layer_idx`; returns its outputs (K | V, O projection). The first call
    per layer allocates its BOs and writes its weights; kernels of other lengths share them (bo_key the layer's).
    """
    from air_examples.llms.shared.builders import attn_o_bfp16 as A

    return cache.load_and_run(
        name,
        _bfp16_backend("layer"),
        *args,
        output_indices=[A.KVB, A.PROJ],
        static_input_indices=A.STATIC | ({A.PRM} if len(args) > A.PRM else set()),
        intermediate_indices=A.INTER | ({A.QKF} if len(args) > A.QKF else set()),
        bo_key=f"attn_o_bfp16_L{layer_idx}",
        shared_nonstatic=True,
    )


def _bfp16_kv_heads(shapes, kvb, config):
    """(K, V) [n_kv][S][HD] of the model's kv heads from the layer kernel's K | V output: the first of each head's
    copies (_bfp16_layer_config), K back in the model's column order (_bfp16_rope_order).
    """
    q, o = shapes
    S = o.S
    # K | V blocks of 64 positions per head: per head, the K (V) blocks in order are the cache's [S][HD] rows
    blocks = np.asarray(kvb).reshape(q.NKVH, S // 64, 2, 64, q.HD)
    blocks = blocks[:: q.NKVH // config.n_kv_heads]
    k = blocks[:, :, 0]
    order = _bfp16_rope_order(config)
    if order is not None:
        # copied as whole runs of columns: a gather would leave the columns strided, and the KV cache's copy from
        # them slow
        inv = np.argsort(order)
        runs = np.split(inv, np.flatnonzero(np.diff(inv) != 1) + 1)
        k = np.concatenate([k[..., r[0] : r[-1] + 1] for r in runs], axis=-1)
    return k.reshape(-1, S, q.HD), blocks[:, :, 1].reshape(-1, S, q.HD)


def _run_bfp16_layer(cache, shapes, x_bf16, layer_idx, intermediates, config):
    """One layer on the bfp16 layer kernel (one dispatch); returns its output and fills the K / V intermediates the
    KV cache is taken from, per head (k_heads / v_heads [n_kv][S][HD], views of the shared K | V buffer).
    """
    from air_examples.llms.shared.builders import layer_bfp16 as L

    S = shapes[1].S
    o = shapes[1]
    args = cache._prefill_args[f"bfp16_L{layer_idx}"]
    args[0] = np.asarray(x_bf16, dtype=bfloat16).reshape(S, o.E)
    r = _bfp16_layer_call(cache, args, layer_idx)
    intermediates["k_heads"], intermediates["v_heads"] = _bfp16_kv_heads(
        shapes, r[L.KVB], config
    )
    out = r[L.OUT].reshape(S, o.E)
    intermediates["ffn_out"] = out
    return out, intermediates


def _bfp16_layer_block(
    cache, config, x_bf16, layer_weights, rope_lut_bf16, layer_idx, cpu_attn, fix=None
):
    """A model's run_transformer_block on the bfp16 layer kernel when compile_all_kernels built it: (output,
    intermediates as _run_bfp16_layer), else None. fix as _bfp16_layer."""
    seq_len = x_bf16.shape[0]
    bfp16 = _built_bfp16_layer(cache, config, seq_len, cpu_attn, rope_lut_bf16, fix)
    if not bfp16:
        return None
    args = getattr(cache, "_prefill_args", {})
    cache._prefill_args = args
    if f"bfp16_L{layer_idx}" not in args:
        args[f"bfp16_L{layer_idx}"] = _bfp16_layer_args(
            bfp16, layer_weights, rope_lut_bf16, config
        )
    return _run_bfp16_layer(cache, bfp16, x_bf16, layer_idx, {}, config)


def _preload_bfp16_layers(cache, weights, config, seq_len, rope_lut_bf16, fix=None):
    """A model's preload_prefill_weights on the bfp16 layer kernel: every layer's args made (for _bfp16_layer_block)
    and its weights written to its device buffers. Whether the kernel was built (else nothing is done).
    """
    bfp16 = _built_bfp16_layer(cache, config, seq_len, False, rope_lut_bf16, fix)
    if not bfp16:
        return False
    args = getattr(cache, "_prefill_args", {})
    cache._prefill_args = args
    enabled, cache.profiler.enabled = cache.profiler.enabled, False
    for layer_idx in range(config.n_layers):
        a = _bfp16_layer_args(bfp16, weights.layers[layer_idx], rope_lut_bf16, config)
        args[f"bfp16_L{layer_idx}"] = a
        _bfp16_layer_call(cache, a, layer_idx)
    cache.profiler.enabled = enabled
    return True


# bfp16 o_ffn args: attn, wo, x, ffn_norm, wgu0, wgu1, wd, then pa, proj, res1, pn, ps, down (intermediates), out,
# then with post norms post_attn_norm, post_ffn_norm (_BFP16_OFFN_POST, static as well)
_BFP16_OFFN_STATIC = {1, 3, 4, 5, 6}
_BFP16_OFFN_POST = {14, 15}
_BFP16_OFFN_INTER = {7, 8, 9, 10, 11, 12, 13}
_BFP16_OFFN_OUT = 13


def _bfp16_offn_args(sh, lw):
    """The bfp16 o_ffn kernel's args for one layer: its weights packed once (host), the rest zero-filled; with post
    norms (sh.sandwich) lw's post_attn_norm and post_ffn_norm last."""
    from air_examples.llms.shared.builders.o_ffn_bfp16 import PS, pack_weights

    S, E, H, Q = sh.S, sh.E, sh.H, sh.Q
    wo, wgu0, wgu1, wd = pack_weights(sh, lw.wo, lw.w_gate, lw.w_up, lw.w_down)
    bf = lambda *shape: np.zeros(shape, dtype=bfloat16)  # noqa: E731
    return [
        bf(S, Q),  # attn (dynamic)
        wo,
        bf(S, E),  # x (dynamic)
        np.asarray(lw.ffn_norm, dtype=bfloat16).reshape(E),
        wgu0,
        wgu1,
        wd,
        np.zeros(S * Q * 9 // 8, dtype=np.int8),  # pa
        bf(S, E),  # proj
        bf(S, E),  # res1
        np.zeros(S * E * 9 // 8, dtype=np.int8),  # pn
        bf(S // 64, H // 64, PS),  # ps
        bf(S, E),  # down
        bf(S * E),  # out
    ] + [
        np.asarray(getattr(lw, n), dtype=bfloat16).reshape(E)
        for n in ("post_attn_norm", "post_ffn_norm")
        if sh.sandwich
    ]


def _rms_gemms_rope_run_backend():
    from air_examples.llms.shared.infra.backend_presets import (
        RMS_GEMMS_ROPE_BACKEND as _base,
    )

    return {**_base, "runtime_loop_tiling_sizes": [2, 2]}


def _rms_scratch_specs(seq_len, emb_dim, kv_dim):
    """Registry-driven f32 C-scratch args for the Q/K/V GEMMs of rms_gemms_rope,
    in builder order (Q, K, V). Returns (list_of_scratch_arrays, set_of_indices).

    One scratch array per GEMM whose registry method is fused-cast; indices start
    at 13. This MUST mirror build_rms_gemms_rope_module's own per-shape
    gemm_registry_config lookup (same shapes, same Q->K->V order) so the args we
    pass match the scratch args the compiled ELF declares. For GQA
    (kv_dim<emb_dim) that resolves to Q only (arg13); for MHA (kv_dim==emb_dim)
    to Q,K,V (arg13,14,15). Hardcoding "Q only" was the GQA assumption that
    produced zero K/V at kv_dim==emb_dim.
    """
    from air_examples.llms.shared.builders.gemm_builder import gemm_registry_config

    q_spec = gemm_registry_config(seq_len, emb_dim, emb_dim, "bf16", "high")
    k_spec = gemm_registry_config(seq_len, emb_dim, kv_dim, "bf16", "high")
    v_spec = gemm_registry_config(seq_len, emb_dim, kv_dim, "bf16", "high")
    arrays, inter = [], set()
    nxt = 13
    for spec, cols in ((q_spec, emb_dim), (k_spec, kv_dim), (v_spec, kv_dim)):
        if spec["needs_f32_scratch"]:
            arrays.append(np.zeros((seq_len, cols), dtype=np.float32))
            inter.add(nxt)
            nxt += 1
    return arrays, inter


def _o_ffn_scratch_plan(seq_len, emb_dim, hidden_dim):
    """Registry-driven f32 C-scratch PLAN for o_ffn's four GEMMs, in builder
    order (O, Gate, Up, Down). Returns (list_of_shapes, set_of_indices) and
    allocates nothing -- callers that only need the index set must not pay for
    the arrays, which are up to seq_len*hidden_dim*4 bytes each (64 MB at
    2048x8192) and would otherwise be built and dropped on every layer call.

    The o_ffn twin of _rms_scratch_specs, and it MUST mirror
    build_o_ffn_module's own alloc_gemm_scratch call (same shapes, same order,
    base index 15) so the args we pass match the scratch args the compiled ELF
    declares. These four resolve to fused-cast at seq_len 2048 -- which is why
    the host used to hardcode four f32 args -- but not at every length: at 512
    and 1024 the registry measures drain faster for Gate/Up, the ELF then
    declares two scratch args instead of four, and the hardcoded list overran
    it by two (`set_arg(16) >= size 16`).
    """
    from air_examples.llms.shared.builders.gemm_builder import gemm_registry_config

    o_spec = gemm_registry_config(seq_len, emb_dim, emb_dim, "bf16", "high")
    g_spec = gemm_registry_config(seq_len, emb_dim, hidden_dim, "bf16", "high")
    d_spec = gemm_registry_config(seq_len, hidden_dim, emb_dim, "bf16", "high")
    shapes, inter = [], set()
    nxt = 15
    for spec, cols in (
        (o_spec, emb_dim),
        (g_spec, hidden_dim),  # gate
        (g_spec, hidden_dim),  # up (same shape/spec as gate)
        (d_spec, emb_dim),  # down
    ):
        if spec["needs_f32_scratch"]:
            shapes.append((seq_len, cols))
            inter.add(nxt)
            nxt += 1
    return shapes, inter


# Each kernel config is defined as a dict with:
#   build_fn: callable that returns an MLIR module
#   backend_kwargs: dict for XRTBackend constructor
#   output_binary_name: base name for output (optional)


def prefill_kernel_names(
    config, seq_len, cpu_attn=False, fix=None, qkv="rms_gemms_rope", offn=("o_ffn",)
):
    """The kernels compile_all_kernels builds for these shapes: a cache holding them all needs no compile. fix as
    _bfp16_layer; a model with other bf16 kernels names its QKV stage (qkv) and O + FFN stages (offn).
    """
    if _bfp16_layer(config, seq_len, cpu_attn, fix):
        return {"layer_bfp16"}
    o = _bfp16_offn_shapes(config, seq_len, config.emb_dim, config.hidden_dim)
    return {qkv, *(("o_ffn_bfp16",) if o else offn)} | (
        set() if cpu_attn else {"flash_attn"}
    )


def compile_all_kernels(cache, config, seq_len, cpu_attn=True):
    """Pre-compile all unique kernel configs to cache.

    Args:
        cache: KernelCache instance
        config: LlamaConfig
        seq_len: Sequence length (e.g. 2048)
        cpu_attn: If True, skip flash attention compilation (use CPU fallback)
    """
    emb_dim = config.emb_dim
    n_heads = config.n_heads
    n_kv_heads = config.n_kv_heads
    head_dim = config.head_dim
    hidden_dim = config.hidden_dim
    kv_dim = n_kv_heads * head_dim

    print(f"\n{'='*60}")
    # Wording is load-bearing: bench/sweep_prefill.py reads the built length off
    # this line to reject a point whose engines came out at some other seq_len.
    print(f"Compiling prefill kernels (seq_len={seq_len})...")
    print(f"{'='*60}\n")

    if _bfp16_layer(config, seq_len, cpu_attn):
        _compile_bfp16_layer(cache, config, seq_len)
        cache._save_manifest()
        print(
            f"\nAll {len(cache.artifacts)} kernels compiled and cached to {cache.cache_dir}/"
        )
        return

    # External GEMM objects, compiled before any compile_and_cache so every ELF
    # that links one finds it. One object per distinct GEMM spec.
    from air_examples.llms.shared.builders.gemm_builder import compile_gemm_objects
    from air_examples.llms.shared.builders.rms_gemms_rope_multi import (
        rms_gemms_rope_gemm_specs,
    )
    from air_examples.llms.shared.builders.o_ffn_multi import o_ffn_gemm_specs

    compile_gemm_objects(
        rms_gemms_rope_gemm_specs(seq_len, emb_dim, kv_dim)
        + o_ffn_gemm_specs(seq_len, emb_dim, hidden_dim)
    )

    # Fused-cast GEMM requires seq_len % (tile_m * herd_m) == 0 with tile_m<=64.
    # Small contexts (seq_len < 512) can't use herd_m=8 (64*8=512 > seq_len), so
    # pick the largest herd_m in {8,4,2,1} that divides. seq_len>=512 -> 8 (default,
    # unchanged behavior).
    if seq_len % 64 != 0:
        raise ValueError(
            f"seq_len={seq_len} must be a multiple of 64 for the fused-cast GEMM "
            f"(tile_m<=64); got remainder {seq_len % 64}"
        )
    gemm_herd_m = next(h for h in (8, 4, 2, 1) if seq_len % (64 * h) == 0)

    # 1. RMSNorm + QKV GEMMs + RoPE Q+K: one ELF (registry-driven per-GEMM method).
    from air_examples.llms.shared.builders.rms_gemms_rope_multi import (
        build_rms_gemms_rope_module,
    )

    cache.compile_and_cache(
        "rms_gemms_rope",
        build_rms_gemms_rope_module(
            seq_len,
            emb_dim,
            kv_dim,
            n_heads,
            n_kv_heads,
            head_dim,
            herd_m=gemm_herd_m,
            rms_builder=getattr(config, "rms_builder", None),
        ),
        {"verbose": cache.verbose, **_rms_gemms_rope_run_backend()},
    )

    # 3. O GEMM + Residual Add + FFN (registry-driven fused-cast GEMMs).
    from air_examples.llms.shared.builders.o_ffn_multi import build_o_ffn_module

    if not _compile_bfp16_offn(cache, config, seq_len):
        cache.compile_and_cache(
            "o_ffn",
            build_o_ffn_module(
                seq_len,
                emb_dim,
                hidden_dim,
                herd_m=gemm_herd_m,
                residual_multiplier=getattr(config, "residual_multiplier", 1.0),
                rms_builder=getattr(config, "rms_builder", None),
            ),
            {"verbose": cache.verbose, **_o_ffn_run_backend()},
        )

    # 8. Flash Attention GQA (skip if using CPU attention fallback)
    if not cpu_attn:
        lkp = getattr(config, "attn_lkp", head_dim)
        enable_shared_buffers = lkp == head_dim
        # TEMPORAL_CAUSAL_SKIP=1 (opt-in, gated): use the reference-faithful
        # single-dispatch-per-kv-head temporal FlashAttention (column-block
        # mapping, no spatial cascade) with lever-A causal DMA-triangle skip,
        # instead of the shipped seqfirst cascade. Requires lqp=512 /
        # num_q_tiles=8 (8 physical columns), so seq_len must be a multiple of
        # 512; otherwise fall back to seqfirst.
        import os as _os

        _temporal_skip = (
            _os.environ.get("TEMPORAL_CAUSAL_SKIP") == "1" and seq_len % 512 == 0
        )
        if _temporal_skip:
            # Lever A: causal DMA-triangle skip (round lx streams only its
            # (lx+1)*NQ K-block prefix), reference-faithful in-core temporal reduction
            # with double-buffered output.
            from air_examples.flash_attention.kernel_fusion_based.attn_npu2_temporal_causal import (
                build_module as build_attn,
            )

            print(
                "  flash_attn: reference-faithful TEMPORAL + CAUSAL-SKIP (TEMPORAL_CAUSAL_SKIP=1)"
            )
            _attn_mod = build_attn(
                lk=seq_len,
                lkp=lkp,
                lq=seq_len,
                lqp=512,
                dk=head_dim,
                dv=head_dim,
                num_q_tiles=8,
                num_heads=n_heads,
                num_kv_heads=n_kv_heads,
                causal=True,
                num_heads_per_unroll=1,
                causal_skip=False,
            )
        else:
            from air_examples.flash_attention.kernel_fusion_based.attn_npu2_seqfirst import (
                build_module as build_attn,
            )

            _attn_mod = build_attn(
                lk=seq_len,
                lkp=lkp,
                lq=seq_len,
                lqp=256,
                dk=head_dim,
                dv=head_dim,
                num_q_tiles=4,
                num_cascade_stages=4,
                num_heads=n_heads,
                num_kv_heads=n_kv_heads,
                causal=True,
            )
        cache.compile_and_cache(
            "flash_attn",
            _attn_mod,
            {
                "verbose": cache.verbose,
                "omit_while_true_loop": getattr(
                    config, "attn_omit_while_true_loop", not enable_shared_buffers
                ),
                "omit_pingpong": "all",
                "runtime_loop_tiling_sizes": [1, 1, 1] if head_dim > lkp else [1, 1],
                "output_format": "elf",
                "instance_name": "attention_bf16",
            },
        )
    else:
        print("  Skipping flash_attn compilation (using CPU attention fallback)")

    # Note: no separate LM Head GEMM ELF in prefill — the unified inference
    # flow reuses the decode-side `lm_head_gemv.elf` for the single-position
    # last-token projection (autoregressive generation only needs that row).

    # Save manifest for --run-only
    cache._save_manifest()

    print(
        f"\nAll {len(cache.artifacts)} kernels compiled and cached to {cache.cache_dir}/"
    )
    if cache.profiler.enabled:
        total = sum(cache.profiler.compile_times.values())
        print(f"Total compilation time: {total:.1f}s")


# ---------------------------------------------------------------------------
# Transformer block execution
# ---------------------------------------------------------------------------


_ATTN_BACKEND_KWARGS = {
    "omit_while_true_loop": False,
    "omit_pingpong": "all",
    "runtime_loop_tiling_sizes": [1, 1],
    "output_format": "elf",
    "instance_name": "attention_bf16",
}


def run_transformer_block(
    x_bf16,
    layer_weights,
    rope_lut_bf16,
    config,
    cache,
    layer_idx=0,
    cpu_attn=True,
    verbose=False,
):
    """Execute a single transformer block on NPU using cached kernels.

    Args:
        x_bf16: (seq_len, emb_dim) bfloat16 input
        layer_weights: LayerWeights for this layer
        rope_lut_bf16: (seq_len, head_dim) bfloat16 RoPE LUT
        config: LlamaConfig
        cache: KernelCache instance (kernels must be pre-compiled)
        layer_idx: Layer index for logging
        cpu_attn: If True, use CPU attention fallback instead of NPU kernel
        verbose: If True, print per-step progress

    Returns:
        (output_bf16, npu_intermediates_dict)
    """
    seq_len = x_bf16.shape[0]
    emb_dim = config.emb_dim
    n_heads = config.n_heads
    n_kv_heads = config.n_kv_heads
    head_dim = config.head_dim
    hidden_dim = config.hidden_dim
    n_total = seq_len * emb_dim

    intermediates = {}

    # Cache key for pre-built input arrays (avoids reconstructing weight/buffer
    # arrays on every call — the BO data is already pre-loaded via static_input_indices)
    _arg_cache = getattr(cache, "_prefill_args", {})
    cache._prefill_args = _arg_cache

    if verbose:
        print(f"  Layer {layer_idx}: Running transformer block...")

    bfp16 = _built_bfp16_layer(cache, config, seq_len, cpu_attn, rope_lut_bf16)
    if cpu_attn and not bfp16 and "rms_gemms_rope" not in cache.artifacts:
        raise RuntimeError(
            "the prefill kernels were compiled for NPU attention; compile with cpu_attn to run with it"
        )
    if bfp16:
        if f"bfp16_L{layer_idx}" not in _arg_cache:
            _arg_cache[f"bfp16_L{layer_idx}"] = _bfp16_layer_args(
                bfp16, layer_weights, rope_lut_bf16, config
            )
        return _run_bfp16_layer(cache, bfp16, x_bf16, layer_idx, intermediates, config)

    # 1-6. RMSNorm + Q/K/V Projection + RoPE Q+K [6-launch multi-launch ELF]
    kv_dim = n_kv_heads * head_dim  # 512
    if verbose:
        print(
            f"    Steps 1-6: RMSNorm + QKV + RoPE [6-launch ELF] "
            f"(Q: {seq_len}x{emb_dim}, K/V: {seq_len}x{kv_dim})"
        )
    _rms_key = f"rms_gemms_rope_L{layer_idx}"
    if _rms_key not in _arg_cache:
        # First call: build all arrays and cache static/intermediate ones
        _rms_args = [
            None,  # arg0: x_in (dynamic, replaced each call)
            np.asarray(layer_weights.attn_norm, dtype=bfloat16).reshape(emb_dim),
            np.zeros((seq_len, emb_dim), dtype=bfloat16),  # normed_buf
            np.asarray(layer_weights.wq, dtype=bfloat16).reshape(emb_dim, emb_dim),
            np.zeros((seq_len, emb_dim), dtype=bfloat16),  # q_buf
            np.asarray(layer_weights.wk, dtype=bfloat16).reshape(emb_dim, kv_dim),
            np.zeros((seq_len, kv_dim), dtype=bfloat16),  # k_buf
            np.asarray(layer_weights.wv, dtype=bfloat16).reshape(emb_dim, kv_dim),
            np.zeros((seq_len, kv_dim), dtype=bfloat16),  # v_buf
            np.repeat(rope_lut_bf16[:seq_len], n_heads, axis=0).flatten(),
            np.repeat(rope_lut_bf16[:seq_len], n_kv_heads, axis=0).flatten(),
            np.zeros((seq_len, emb_dim), dtype=bfloat16),  # q_roped_buf
            np.zeros((seq_len, kv_dim), dtype=bfloat16),  # k_roped_buf
        ]
        # Registry-driven f32 C-scratch args, in builder order (Q,K,V). One per
        # fused-cast GEMM (indices from 13). GQA (kv_dim<emb_dim) → Q only (arg13);
        # MHA (kv_dim==emb_dim) → Q,K,V (arg13,14,15). Mirrors the builder's own
        # gemm_registry_config so the args match the ELF's declared scratch slots.
        _scratch_arrays, _scratch_inter = _rms_scratch_specs(seq_len, emb_dim, kv_dim)
        _rms_args.extend(_scratch_arrays)
        _arg_cache[_rms_key] = (_rms_args, _scratch_inter)
    cached_args, _scratch_inter = _arg_cache[_rms_key]
    cached_args[0] = np.asarray(x_bf16, dtype=bfloat16).reshape(seq_len, emb_dim)

    _rms_inter = {2, 4, 6, 8, 11, 12} | _scratch_inter
    results = cache.load_and_run(
        "rms_gemms_rope",
        _rms_gemms_rope_run_backend(),
        *cached_args,
        output_indices=[8, 11, 12],
        static_input_indices={1, 3, 5, 7, 9, 10},  # weights + LUTs
        intermediate_indices=_rms_inter,
        bo_key=_rms_key,
        shared_nonstatic=True,
    )
    v = results[8].reshape(seq_len, kv_dim)
    q_roped = results[11].reshape(seq_len, n_heads * head_dim)
    k_roped = results[12].reshape(seq_len, n_kv_heads * head_dim)
    # Store per-probe intermediates — used by KV-cache extraction (v, k_roped)
    # AND by verify/runners/npu_runner.py to capture per-probe NPU outputs.
    intermediates["v"] = v
    intermediates["k_roped"] = k_roped
    intermediates["q_roped"] = q_roped

    # 7. Flash Attention GQA
    if cpu_attn:
        if verbose:
            print(
                f"    Step 7: Attention GQA [CPU fallback] ({n_heads}Q/{n_kv_heads}KV heads)"
            )
        with cache.profiler.time_cpu("prefill_cpu_attention"):
            attn_out = attention_reference(
                q_roped.astype(np.float32),
                k_roped.astype(np.float32),
                v.astype(np.float32),
                n_heads,
                n_kv_heads,
            ).astype(bfloat16)
    else:
        if verbose:
            print(
                f"    Step 7: Flash Attention GQA [NPU, seq-first] ({n_heads}Q/{n_kv_heads}KV heads)"
            )
        q_attn = np.ascontiguousarray(q_roped)
        k_attn = np.ascontiguousarray(k_roped)
        v_attn = np.ascontiguousarray(v)
        attn_output = np.zeros((seq_len, n_heads * head_dim), dtype=bfloat16)
        results = cache.load_and_run(
            "flash_attn",
            _ATTN_BACKEND_KWARGS,
            q_attn,
            k_attn,
            v_attn,
            attn_output,
        )
        attn_out = results[-1].reshape(seq_len, n_heads * head_dim)
    intermediates["attn_out"] = attn_out

    # 8-15. O GEMM + Residual Add + FFN [8-launch multi-launch ELF]
    if verbose:
        print(
            f"    Steps 8-15: O+FFN [8-launch ELF] "
            f"(O: {seq_len}x{emb_dim}, FFN: {seq_len}x{emb_dim}x{hidden_dim})"
        )
    output_bf16 = _run_bfp16_offn(
        cache, config, layer_weights, attn_out, x_bf16, layer_idx, _arg_cache
    )
    if output_bf16 is not None:
        intermediates["ffn_out"] = output_bf16
        return output_bf16, intermediates
    _offn_key = f"o_ffn_L{layer_idx}"
    # o_ffn layout: all outward buffers bf16 (the fused-cast GEMM's own cast
    # launch writes bf16); output arg14; then one f32 C-scratch arg per
    # fused-cast GEMM from arg15, per the registry (see _o_ffn_scratch_plan).
    if _offn_key not in _arg_cache:
        # First call: build all arrays and cache static/intermediate ones
        offn_args = [
            None,  # arg0: attn_out (dynamic)
            np.asarray(layer_weights.wo, dtype=bfloat16).reshape(emb_dim, emb_dim),
            np.zeros((seq_len, emb_dim), dtype=bfloat16),  # proj_buf
            None,  # arg3: x_residual (dynamic)
            np.zeros((seq_len, emb_dim), dtype=bfloat16),  # res1_buf
            np.asarray(layer_weights.ffn_norm, dtype=bfloat16).reshape(emb_dim),
            np.zeros((seq_len, emb_dim), dtype=bfloat16),  # normed2_buf
            np.asarray(layer_weights.w_gate, dtype=bfloat16).reshape(
                emb_dim, hidden_dim
            ),
            np.zeros((seq_len, hidden_dim), dtype=bfloat16),  # gate_buf
            np.asarray(layer_weights.w_up, dtype=bfloat16).reshape(emb_dim, hidden_dim),
            np.zeros((seq_len, hidden_dim), dtype=bfloat16),  # up_buf
            np.zeros((seq_len, hidden_dim), dtype=bfloat16),  # swiglu_buf
            np.asarray(layer_weights.w_down, dtype=bfloat16).reshape(
                hidden_dim, emb_dim
            ),
            np.zeros((seq_len, emb_dim), dtype=bfloat16),  # down_buf
            np.zeros(n_total, dtype=bfloat16),  # output_buf (arg14)
        ]
        # arg15..: per-GEMM f32 C-scratch, only for the fused-cast ones.
        offn_args.extend(
            np.zeros(shape, dtype=np.float32)
            for shape in _o_ffn_scratch_plan(seq_len, emb_dim, hidden_dim)[0]
        )
        _arg_cache[_offn_key] = offn_args
    cached_args = _arg_cache[_offn_key]
    cached_args[0] = np.asarray(attn_out, dtype=bfloat16).reshape(seq_len, emb_dim)
    # `copy=False` makes .astype a no-op when x_bf16 is already bf16 (which
    # it always is in production: layer 0 starts as cast embed table, then
    # each subsequent layer is the previous o_ffn output). Saves ~12 MB
    # heap alloc per layer call → ~190 MB churn per inference run on
    # llama3.2-1B's 16 layers, eliminating the bulk of the trial-1 perf gradient.
    cached_args[3] = x_bf16.reshape(seq_len, emb_dim).astype(bfloat16, copy=False)

    _out_idx = 14
    # Index set only -- _o_ffn_scratch_plan allocates nothing, so this stays a
    # registry lookup (itself cached) rather than tens of MB of churn per call.
    _inter = {2, 4, 6, 8, 10, 11, 13, 14} | _o_ffn_scratch_plan(
        seq_len, emb_dim, hidden_dim
    )[1]
    results = cache.load_and_run(
        "o_ffn",
        _o_ffn_run_backend(),
        *cached_args,
        output_indices=[_out_idx],
        static_input_indices={1, 5, 7, 9, 12},  # wo, ffn_norm_w, w_gate, w_up, w_down
        intermediate_indices=_inter,
        bo_key=_offn_key,
        shared_nonstatic=True,
    )
    output_bf16 = results[_out_idx].reshape(seq_len, emb_dim)
    intermediates["ffn_out"] = output_bf16

    return output_bf16, intermediates


# ---------------------------------------------------------------------------
# Full model forward pass
# ---------------------------------------------------------------------------


def preload_prefill_weights(weights, config, cache, seq_len, rope_lut_bf16):
    """Pre-load all transformer block weights into per-layer BOs.

    Like IRON's prepare_runtime(): writes all weight data once before timing
    starts. During inference, static_input_indices skips weight writes.
    """
    if hasattr(weights, "_prefill_weights_preloaded"):
        return

    emb_dim = config.emb_dim
    n_heads = config.n_heads
    n_kv_heads = config.n_kv_heads
    head_dim = config.head_dim
    hidden_dim = config.hidden_dim
    kv_dim = n_kv_heads * head_dim
    n_total = seq_len * emb_dim

    print("Pre-loading transformer block weights (per-layer BOs)...")
    profiler_enabled = cache.profiler.enabled
    cache.profiler.enabled = False

    # Accept either one shared table or explicitly layer-indexed tables.
    # SmolLM3 uses identity tables in the layers that omit rotary embedding.
    per_layer_rope = rope_lut_bf16.ndim == 3
    if per_layer_rope:
        assert rope_lut_bf16.shape == (config.n_layers, seq_len, head_dim)
    else:
        rope_lut_q = np.repeat(rope_lut_bf16[:seq_len], n_heads, axis=0).flatten()
        rope_lut_k = np.repeat(rope_lut_bf16[:seq_len], n_kv_heads, axis=0).flatten()

    # Also populate run_transformer_block's arg cache so the inference pass
    # can reuse these arrays instead of reconstructing them (~500ms saved).
    _arg_cache = getattr(cache, "_prefill_args", {})
    cache._prefill_args = _arg_cache

    bfp16 = _built_bfp16_layer(cache, config, seq_len, False, rope_lut_bf16)
    for layer_idx in range(config.n_layers):
        lw = weights.layers[layer_idx]
        if bfp16:
            args = _bfp16_layer_args(bfp16, lw, rope_lut_bf16, config)
            _arg_cache[f"bfp16_L{layer_idx}"] = args
            _bfp16_layer_call(cache, args, layer_idx)
            continue
        if per_layer_rope:
            rope_lut_q = np.repeat(rope_lut_bf16[layer_idx], n_heads, axis=0).flatten()
            rope_lut_k = np.repeat(
                rope_lut_bf16[layer_idx], n_kv_heads, axis=0
            ).flatten()

        # rms_gemms_rope: warmup to allocate + write weights
        rms_args = [
            np.zeros((seq_len, emb_dim), dtype=bfloat16),  # arg0: x_in (dynamic)
            np.asarray(lw.attn_norm, dtype=bfloat16).reshape(emb_dim),  # arg1
            np.zeros((seq_len, emb_dim), dtype=bfloat16),  # arg2
            np.asarray(lw.wq, dtype=bfloat16).reshape(emb_dim, emb_dim),  # arg3
            np.zeros((seq_len, emb_dim), dtype=bfloat16),  # arg4
            np.asarray(lw.wk, dtype=bfloat16).reshape(emb_dim, kv_dim),  # arg5
            np.zeros((seq_len, kv_dim), dtype=bfloat16),  # arg6
            np.asarray(lw.wv, dtype=bfloat16).reshape(emb_dim, kv_dim),  # arg7
            np.zeros((seq_len, kv_dim), dtype=bfloat16),  # arg8
            rope_lut_q,  # arg9
            rope_lut_k,  # arg10
            np.zeros((seq_len, emb_dim), dtype=bfloat16),  # arg11
            np.zeros((seq_len, kv_dim), dtype=bfloat16),  # arg12
        ]
        # Registry-driven f32 C-scratch (Q,K,V order). Allocates the per-layer BO
        # set with the SAME arg count the block uses at inference time — must match
        # run_transformer_block above or the bo_key-reused BO set would be missing
        # MHA's K/V scratch (the original GQA-hardcoded bug). GQA → 1; MHA → 3.
        scratch_arrays, scratch_inter = _rms_scratch_specs(seq_len, emb_dim, kv_dim)
        rms_args.extend(scratch_arrays)
        _arg_cache[f"rms_gemms_rope_L{layer_idx}"] = (rms_args, scratch_inter)
        _rms_inter_warm = {2, 4, 6, 8, 11, 12} | scratch_inter
        cache.load_and_run(
            "rms_gemms_rope",
            _rms_gemms_rope_run_backend(),
            *rms_args,
            output_indices=[8, 11, 12],
            static_input_indices={1, 3, 5, 7, 9, 10},
            intermediate_indices=_rms_inter_warm,
            bo_key=f"rms_gemms_rope_L{layer_idx}",
            shared_nonstatic=True,
        )

        bfp16_offn = _built_bfp16_offn(cache, config, seq_len)
        if bfp16_offn:
            offn_args = _bfp16_offn_args(bfp16_offn, lw)
            _arg_cache[f"o_ffn_L{layer_idx}"] = offn_args
            cache.load_and_run(
                "o_ffn_bfp16",
                _o_ffn_run_backend(True),
                *offn_args,
                output_indices=[_BFP16_OFFN_OUT],
                static_input_indices=_BFP16_OFFN_STATIC,
                intermediate_indices=_BFP16_OFFN_INTER,
                bo_key=f"o_ffn_L{layer_idx}",
                shared_nonstatic=True,
            )
            continue
        # o_ffn warmup (allocate + write weights). All-bf16 buffers + output
        # arg14 + one f32 C-scratch arg per fused-cast GEMM from arg15 (the
        # registry decides how many). Matches run_transformer_block's
        # _offn_key cache.
        offn_args = [
            np.zeros((seq_len, emb_dim), dtype=bfloat16),  # arg0: attn_out (dynamic)
            np.asarray(lw.wo, dtype=bfloat16).reshape(emb_dim, emb_dim),  # arg1: wo
            np.zeros((seq_len, emb_dim), dtype=bfloat16),  # arg2: proj
            np.zeros((seq_len, emb_dim), dtype=bfloat16),  # arg3: x_residual (dynamic)
            np.zeros((seq_len, emb_dim), dtype=bfloat16),  # arg4
            np.asarray(lw.ffn_norm, dtype=bfloat16).reshape(emb_dim),  # arg5
            np.zeros((seq_len, emb_dim), dtype=bfloat16),  # arg6
            np.asarray(lw.w_gate, dtype=bfloat16).reshape(emb_dim, hidden_dim),  # arg7
            np.zeros((seq_len, hidden_dim), dtype=bfloat16),  # arg8: gate
            np.asarray(lw.w_up, dtype=bfloat16).reshape(emb_dim, hidden_dim),  # arg9
            np.zeros((seq_len, hidden_dim), dtype=bfloat16),  # arg10: up
            np.zeros((seq_len, hidden_dim), dtype=bfloat16),  # arg11: swiglu
            np.asarray(lw.w_down, dtype=bfloat16).reshape(hidden_dim, emb_dim),  # arg12
            np.zeros((seq_len, emb_dim), dtype=bfloat16),  # arg13: down
            np.zeros(n_total, dtype=bfloat16),  # arg14: output
        ]
        offn_scratch_shapes, offn_scratch_inter = _o_ffn_scratch_plan(
            seq_len, emb_dim, hidden_dim
        )
        # arg15..: f32 C-scratch, fused-cast GEMMs only.
        offn_args.extend(
            np.zeros(shape, dtype=np.float32) for shape in offn_scratch_shapes
        )
        _arg_cache[f"o_ffn_L{layer_idx}"] = offn_args
        cache.load_and_run(
            "o_ffn",
            _o_ffn_run_backend(),
            *offn_args,
            output_indices=[14],
            static_input_indices={1, 5, 7, 9, 12},
            intermediate_indices={2, 4, 6, 8, 10, 11, 13, 14} | offn_scratch_inter,
            bo_key=f"o_ffn_L{layer_idx}",
            shared_nonstatic=True,
        )

    cache.profiler.enabled = profiler_enabled
    weights._prefill_weights_preloaded = True
    total_mb = (
        config.n_layers
        * (
            emb_dim * emb_dim * 2  # wq
            + emb_dim * kv_dim * 2 * 2  # wk + wv
            + emb_dim * emb_dim * 2  # wo
            + emb_dim * hidden_dim * 2 * 2  # w_gate + w_up
            + hidden_dim * emb_dim * 2  # w_down
        )
        // 1024
        // 1024
    )
    print(f"  Pre-loaded {config.n_layers} layers ({total_mb}MB)")

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""RMSNorm + QKV projection + RoPE with a bfp16 GEMM, writing flash attention's packed operands: one air.api kernel
of 5 launches.

  1. rmsp   RMSNorm(x) * attn_norm, packed      -> px, the GEMM's bfp16 A
  2. GEMM   px x [wq | wk | wv]                 -> qkv [S][NQ + 2 NKV] bf16
  3. RoPE Q (x log2e / sqrt(hd))                -> qp  [head][q block][PS], flash attention's packed A
  4. RoPE K                                     -> kvb (bf16 [kv head][block][K | V][64][hd], the decode cache's
                                                   source) and kvp (packed [kv head][block][K | V^T][PS])
  5. V                                          -> kvb, kvp (packed V^T)

Args, in order: x, attn_norm, wqkv, lut_q, lut_k (inputs), px, qkv, qp, kvb, kvp.
"""

import sys
import types
from pathlib import Path

import numpy as np

sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(Path(__file__).resolve().parents[3])
]

from air import api as air  # noqa: E402
from air.api.types import bf16, i8  # noqa: E402

from air_examples.matrix_multiplication.bfp16_generated_asm import (
    gemm as bg,
)  # noqa: E402
from air_examples.llms.shared.builders.bfp16_parts import (  # noqa: E402
    PS,
    emit_rmsp,
    emit_rope,
    externs,
    rmsp_fits,
)


class Shapes:
    """The QKV GEMM of a layer with sequence S, embedding E, n_heads query and n_kv key / value heads of width hd."""

    def __init__(self, seq, emb, n_heads, n_kv, hd):
        self.S, self.E, self.NH, self.NKVH, self.HD = seq, emb, n_heads, n_kv, hd
        self.NQ, self.NKV = n_heads * hd, n_kv * hd
        self.N = self.NQ + 2 * self.NKV
        assert hd == 64 and seq % 512 == 0 and emb % 64 == 0 and rmsp_fits(emb)
        self.g = bg.Config(seq, emb, self.N, tm=64, tn=128, nch=3)


def tensors(sh):
    """The kernel's tensors, in argument order (a namespace)."""
    from types import SimpleNamespace

    S, E, g = sh.S, sh.E, sh.g
    return SimpleNamespace(
        x=air.tensor([S, E], bf16, name="x"),
        attn_norm=air.tensor([E], bf16, name="attn_norm"),
        wqkv=air.tensor([g.gn, g.hn, g.kt * g.b_tile], i8, name="wqkv"),
        lut_q=air.tensor([S * sh.NQ], bf16, name="lut_q"),
        lut_k=air.tensor([S * sh.NKV], bf16, name="lut_k"),
        px=air.tensor([S * E * 9 // 8], i8, name="px"),
        qkv=air.tensor([S, sh.N], bf16, name="qkv"),
        qp=air.tensor([sh.NH * (S // 64) * PS], bf16, name="qp"),
        kvb=air.tensor([sh.NKVH * S * 2 * sh.HD], bf16, name="kvb"),
        kvp=air.tensor([sh.NKVH * (S // 64) * 2 * PS], bf16, name="kvp"),
    )


def bodies(launch, sh, t, k):
    """Register the 5 launch bodies on `launch`: tensors t (as `tensors`), kernels k (bfp16_parts.externs)."""
    S, E, g = sh.S, sh.E, sh.g

    @launch.body
    def _():
        emit_rmsp(t.x, t.attn_norm, t.px, S, E, k.rmsp, prefix="arp")

    @launch.body
    def _():
        pxv = t.px.reshape(S // 64, g.kt, g.a_strip)
        bg.emit(
            g,
            t.px,
            t.wqkv,
            t.qkv,
            k.mm,
            crow=True,
            prefix="qkv",
            a_row=lambda r: pxv[r : r + 1, :, :],
        )

    @launch.body
    def _():
        emit_rope(t.qkv, t.lut_q, None, t.qp, S, sh.NH, sh.HD, 0, "q", k.rope_q)

    @launch.body
    def _():
        # 4 cores: 8 would need more packet ids than a column has for its flows
        emit_rope(
            t.qkv,
            t.lut_k,
            t.kvb,
            t.kvp,
            S,
            sh.NKVH,
            sh.HD,
            sh.NQ,
            "k",
            k.rope_k,
            herd_x=4,
        )

    @launch.body
    def _():
        emit_rope(
            t.qkv, None, t.kvb, t.kvp, S, sh.NKVH, sh.HD, sh.NQ + sh.NKV, "v", k.pack_v
        )


def build_qkv_bfp16(seq=2048, emb=2048, n_heads=32, n_kv=8, hd=64):
    """The kernel (an air.api launch of 5 bodies) as an MLIR module; objects from bfp16_parts.kernel_objects(emb)."""
    sh = Shapes(seq, emb, n_heads, n_kv, hd)
    k = externs(emb)
    t = tensors(sh)
    with air.launch(name="qkv") as launch:
        bodies(launch, sh, t, k)
    return launch.build(target="npu2")


def pack_weights(sh, wq, wk, wv):
    """Host packing, once per layer: wq [E][NQ], wk / wv [E][NKV] (x @ W orientation) -> the QKV GEMM's packed B."""
    w = np.concatenate([np.asarray(m, dtype=np.float32) for m in (wq, wk, wv)], axis=1)
    return bg.pack_b(sh.g, w).view(np.int8).reshape(sh.g.gn, sh.g.hn, -1)

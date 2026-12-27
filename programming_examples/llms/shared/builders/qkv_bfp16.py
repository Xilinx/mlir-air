# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""RMSNorm + QKV projection + RoPE with a bfp16 GEMM, writing flash attention's packed operands: one air.api kernel
of 5 launches (6 with a fix-up of the heads).

  1. RMSNorm(x) * attn_norm (or LayerNorm), packed -> px, the GEMM's bfp16 A (x packed as it is in a post-norm
     layer)
  2. GEMM   px x [wq | wk | wv]                 -> qkv [S][NQ + 2 NKV] bf16 (N rounded up to a GEMM column group)
     with a fix-up of its heads into qkf: qwen3's QK-norm (Q and K, per head), OLMo2's ("rows": over all of Q's
     columns and all of K's) or qwen2's QKV bias (all), from prm
  3. RoPE Q (x log2e / sqrt(hd))                -> qp  [head][q block][PS], flash attention's packed A
  4. RoPE K                                     -> kvb (bf16 [kv head][block][K | V][64][hd], the decode cache's
                                                   source) and kvp (packed [kv head][block][K | V^T][PS])
  5. V                                          -> kvb, kvp (packed V^T)

Args, in order: x, attn_norm, wqkv, lut_q, lut_k (inputs), px, qkv, qp, kvb, kvp, then prm (input) and qkf with a
fix-up.
"""

import math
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
    STRIP,
    emit_head_fix,
    emit_pack,
    emit_rmsp,
    emit_row_norm,
    emit_rope,
    externs,
    fitting,
    rmsp_supports,
)


class Shapes:
    """The QKV GEMM of a layer with sequence S, embedding E, n_heads query and n_kv key / value heads of width hd;
    fix "norm" (QK-norm of the Q and K heads) or "bias" (bias of every head) as emit_head_fix, or None.
    """

    def __init__(
        self,
        seq,
        emb,
        n_heads,
        n_kv,
        hd,
        fix=None,
        eps=1e-5,
        post_norm=False,
        qk_eps=1e-6,
        layer_norm=False,
    ):
        self.S, self.E, self.NH, self.NKVH, self.HD = seq, emb, n_heads, n_kv, hd
        self.eps = eps  # the norm's (and a "rows" fix-up's)
        self.qk_eps = qk_eps  # the QK-norm's (fix "norm")
        self.post_norm = post_norm  # no norm before the QKV GEMM: x packed as it is
        # LayerNorm (attn_norm its weight then bias) instead of RMSNorm
        self.layer_norm = layer_norm
        self.NQ, self.NKV = n_heads * hd, n_kv * hd
        self.N = -(-(self.NQ + 2 * self.NKV) // 1024) * 1024  # zero columns past V
        assert fix in (None, "norm", "rows", "bias")
        self.fix = fix
        self.fix_heads = {
            None: 0,
            "norm": n_heads + n_kv,
            "rows": n_heads + n_kv,
            "bias": n_heads + 2 * n_kv,
        }[fix]
        assert (
            hd in (64, 128) and seq % 512 == 0 and emb % 64 == 0 and rmsp_supports(emb)
        )
        # 128 columns per core where the memtile holds a column's B slice at this K, else 64; as the fewest GEMMs
        # (parts) of at most 8 column groups, as o_ffn_bfp16's gate|up
        gemm = lambda n, tn: bg.Config(seq, emb, n, tm=64, tn=tn, nch=3)  # noqa: E731
        self.g = fitting(lambda tn: gemm(self.N, tn), (128, 64))
        n = -(-self.g.gn // 8)
        self.parts = [self.g.gn // n + (q < self.g.gn % n) for q in range(n)]
        self.gp = {
            p: gemm(p * self.g.hn * self.g.tn, self.g.tn) for p in set(self.parts)
        }
        self.tiles = {(64, self.g.tn)}


def tensors(sh):
    """The kernel's tensors, in argument order (a namespace)."""
    from types import SimpleNamespace

    S, E, g = sh.S, sh.E, sh.g
    return SimpleNamespace(
        x=air.tensor([S, E], bf16, name="x"),
        attn_norm=air.tensor([E * (1 + sh.layer_norm)], bf16, name="attn_norm"),
        wqkv=air.tensor([g.gn, g.hn, g.kt * g.b_tile], i8, name="wqkv"),
        lut_q=air.tensor([S * sh.NQ], bf16, name="lut_q"),
        lut_k=air.tensor([S * sh.NKV], bf16, name="lut_k"),
        px=air.tensor([S * E * 9 // 8], i8, name="px"),
        qkv=air.tensor([S, sh.N], bf16, name="qkv"),
        qp=air.tensor([sh.NH * (S // 64) * sh.HD // 64 * STRIP], i8, name="qp"),
        kvb=air.tensor([sh.NKVH * S * 2 * sh.HD], bf16, name="kvb"),
        kvp=air.tensor([sh.NKVH * (S // 64) * 2 * sh.HD // 64 * STRIP], i8, name="kvp"),
    )


def bodies(launch, sh, t, k):
    """Register the launch bodies on `launch`: tensors t (as `tensors`, plus add_fix_tensors'), kernels k
    (bfp16_parts.externs)."""
    S, E, g = sh.S, sh.E, sh.g

    @launch.body
    def _():
        if sh.post_norm:
            emit_pack(t.x, t.px, S, E, kc=math.gcd(E, 256), prefix="apk")
        else:
            emit_rmsp(
                t.x,
                t.attn_norm,
                t.px,
                S,
                E,
                prefix="arp",
                eps=sh.eps,
                layer_norm=sh.layer_norm,
            )

    pxv = t.px.reshape(S // 64, g.kt, g.a_strip)
    cv = t.qkv.reshape(g.gm, g.hm * g.tm, g.gn, g.hn, g.tn)

    def qkv(q):
        # column groups g0 .. of the QKV GEMM
        g0, gp = sum(sh.parts[:q]), sh.gp[sh.parts[q]]

        def body():
            bg.emit(
                gp,
                t.px,
                t.wqkv[g0 : g0 + gp.gn, :, :],
                t.qkv,
                k.mm if g.tn == 128 else k.gemm(g.tm, g.tn),
                prefix=f"qkv{q}" if len(sh.parts) > 1 else "qkv",
                a_row=lambda r: pxv[r : r + 1, :, :],
                c_pass=lambda gg, x, r: cv[
                    r : r + 1, :, g0 + gg : g0 + gg + 1, x : x + 1, :
                ],
            )

        return body

    for q in range(len(sh.parts)):
        launch.body(qkv(q))

    if sh.fix == "rows":  # one RMSNorm over all of Q's columns, one over K's

        def row_norm(c0, w, pre):
            return lambda: emit_row_norm(t.qkv, t.qkf, t.prm, S, c0, w, sh.eps, pre)

        launch.body(row_norm(0, sh.NQ, "rnq"))
        launch.body(row_norm(sh.NQ, sh.NKV, "rnk"))
    elif sh.fix:

        @launch.body
        def _():
            emit_head_fix(
                t.qkv,
                t.qkf,
                t.prm,
                S,
                sh.fix_heads,
                sh.HD,
                sh.fix,
                eps=sh.qk_eps,
                prefix="qkf",
            )

    # the heads RoPE reads: the fixed-up ones from qkf
    qk = t.qkf if sh.fix else t.qkv
    v = t.qkf if sh.fix == "bias" else t.qkv

    @launch.body
    def _():
        emit_rope(qk, t.lut_q, None, t.qp, S, sh.NH, sh.HD, 0, "q")

    @launch.body
    def _():
        emit_rope(
            qk,
            t.lut_k,
            t.kvb,
            t.kvp,
            S,
            sh.NKVH,
            sh.HD,
            sh.NQ,
            "k",
        )

    @launch.body
    def _():
        emit_rope(v, None, t.kvb, t.kvp, S, sh.NKVH, sh.HD, sh.NQ + sh.NKV, "v")


def build_qkv_bfp16(seq=2048, emb=2048, n_heads=32, n_kv=8, hd=64, fix=None):
    """The kernel (an air.api launch) as an MLIR module; objects from bfp16_parts.kernel_objects(emb)."""
    sh = Shapes(seq, emb, n_heads, n_kv, hd, fix)
    k = externs(emb)
    t = tensors(sh)
    add_fix_tensors(t, sh)
    with air.launch(name="qkv") as launch:
        bodies(launch, sh, t, k)
    return launch.build(target="npu2")


def add_fix_tensors(t, sh):
    """Declare the fix-up's tensors on t (after the kernel's other tensors): prm, its per-head rows, and qkf, the
    fixed-up heads; None without a fix-up."""
    t.prm = t.qkf = None
    if sh.fix:  # one row of all heads' norm weights for "rows"
        shape = [sh.fix_heads * sh.HD] if sh.fix == "rows" else [sh.fix_heads, sh.HD]
        t.prm = air.tensor(shape, bf16, name="prm")
        t.qkf = air.tensor([sh.S, sh.fix_heads * sh.HD], bf16, name="qkf")


def fix_rows(sh, q_norm=None, k_norm=None, bq=None, bk=None, bv=None):
    """prm's rows: q_norm for each Q head then k_norm for each K head, or the biases of Q, K and V head by head; with
    the "rows" fix-up the Q and K norms' weights over all heads (prm is one row)."""
    if sh.fix == "rows":
        return np.concatenate(
            [np.asarray(w, np.float32).reshape(-1) for w in (q_norm, k_norm)]
        )
    if sh.fix == "norm":
        rows = [
            np.tile(np.asarray(w, np.float32).reshape(1, sh.HD), (n, 1))
            for w, n in ((q_norm, sh.NH), (k_norm, sh.NKVH))
        ]
    else:
        rows = [np.asarray(b, np.float32).reshape(-1, sh.HD) for b in (bq, bk, bv)]
    return np.concatenate(rows)


def pack_weights(sh, wq, wk, wv):
    """Host packing, once per layer: wq [E][NQ], wk / wv [E][NKV] (x @ W orientation) -> the QKV GEMM's packed B."""
    w = np.concatenate([np.asarray(m, dtype=np.float32) for m in (wq, wk, wv)], axis=1)
    w = np.pad(w, ((0, 0), (0, sh.N - w.shape[1])))
    return bg.pack_b(sh.g, w).view(np.int8).reshape(sh.g.gn, sh.g.hn, -1)

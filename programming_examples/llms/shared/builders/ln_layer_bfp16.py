# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A pre-LayerNorm transformer layer with a GELU MLP and biases on every projection (whisper's encoder layer) on the
bfp16 kernels as ONE air.api kernel (one dispatch): LayerNorm + QKV + per-head biases + RoPE (qkv_bfp16; a table of
cos 1, sin 0 for a layer without rotation), attention over the first `keys` keys (flash_attn_bfp16, not causal),
the O projection and its bias, the residual add, LayerNorm, fc1, its bias and GELU, fc2, its bias, the residual
add.

  1-6. qkv_bfp16 (LayerNorm)                 -> qp, kvp (kvb: K | V blocks), qkf (the biased heads)
  7.   flash attention                        -> pa
  8.   O GEMM                                 -> proj
  9-10. adds                proj + x, + bo    -> res1, proj (no add writes the tensor it reads)
  11.  LayerNorm(proj), packed                -> pn
  12.  fc1 GEMM            pn x w1            -> h [S][F] bf16
  13.  pack               GELU(h + b1)        -> ps, fc2's packed A
  14.  fc2 GEMM            ps x w2            -> down
  15-16. adds          down + proj, + b2      -> res1, out

Args, in order: x, ln1 (weight | bias), wqkv, lut_q, lut_k (inputs), px, qkv, qp, kvb, kvp, pa (intermediates), wo,
bo (inputs), proj, res1 (intermediates), ln2, w1, b1 (inputs), pn, h, ps (intermediates), w2, b2 (inputs), down
(intermediate), out (output), prm (input: the q | k | v biases by head), qkf (intermediate).
"""

import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(Path(__file__).resolve().parents[3])
]

from air import api as air  # noqa: E402
from air.api.types import bf16, i8  # noqa: E402

from air_examples.matrix_multiplication.bfp16_generated_asm import (
    gemm as bg,
)  # noqa: E402
from air_examples.llms.shared.builders import (  # noqa: E402
    flash_attn_bfp16,
    o_ffn_bfp16,
    qkv_bfp16,
)
from air_examples.llms.shared.builders.bfp16_parts import (  # noqa: E402
    emit_pack,
    emit_rmsp,
    externs,
    fitting,
)
from air_examples.llms.shared.builders.o_ffn_multi import _emit_add  # noqa: E402

ARGS = (
    "x ln1 wqkv lut_q lut_k px qkv qp kvb kvp pa wo bo proj res1 ln2 w1 b1 pn h ps w2 b2 down out prm qkf"
).split()
STATIC = {1, 2, 3, 4, 11, 12, 15, 16, 17, 21, 22, 25}  # weights, norms, biases, tables
# intermediates, and out: the kernel writes all of it
INTER = {5, 6, 7, 8, 9, 10, 13, 14, 18, 19, 20, 23, 24, 26}
# RES1: the residual after attention (+ bo), which the layer leaves in proj (13); the res1 tensor (14) ends holding
# the FFN's residual sum before its bias
KVB, RES1, OUT, PRM = 8, 13, 24, 25


class Shapes:
    """The layer's GEMMs: qkv_bfp16.Shapes (LayerNorm, biases), the O projection (o_ffn_bfp16.OShapes), fc1 (E ->
    F) and fc2 (F -> E), each as the fewest parts of at most 5 column groups, its B slice held in the memtiles.
    keys: the keys the attention reads (all by default)."""

    def __init__(self, seq, emb, n_heads, hd, ffn, keys=None, eps=1e-5):
        self.S, self.E, self.F, self.eps = seq, emb, ffn, eps
        self.keys = seq if keys is None else keys
        # head dim 64 only: at 128 flash attention holds the q heads in its own order (flash_attn_bfp16.q_order),
        # which pack_weights does not lay Q and O out in
        assert hd == 64, f"ln_layer_bfp16 takes head dim 64, got {hd}"
        self.q = qkv_bfp16.Shapes(
            seq, emb, n_heads, n_heads, hd, "bias", eps, layer_norm=True
        )
        self.o = o_ffn_bfp16.OShapes(seq, emb, n_heads * hd)
        assert ffn % 1024 == 0
        gemm = lambda k, n, tn, nch: bg.Config(  # noqa: E731
            seq, k, n, tm=64, tn=tn, nch=nch, order="b"
        )
        tns = [tn for tn in (128, 112, 96, 80, 64) if emb % (8 * tn) == 0]
        self.f1 = gemm(emb, ffn, 128, 2)
        self.f2 = fitting(lambda tn: gemm(ffn, emb, tn, 3), tns)
        self.parts = {}
        for name, c in (("f1", self.f1), ("f2", self.f2)):
            parts = o_ffn_bfp16.column_parts(c)
            pc = {p: gemm(c.K, p * c.hn * c.tn, c.tn, c.nch) for p in set(parts)}
            self.parts[name] = (parts, pc)
        self.tiles = self.q.tiles | self.o.tiles | {(64, 128), (64, self.f2.tn)}


def build_ln_layer_bfp16(seq, emb, n_heads, hd, ffn, keys=None, eps=1e-5):
    """The kernel as an MLIR module; its objects come from bfp16_parts.kernel_objects(emb, Shapes(...).tiles)."""
    sh = Shapes(seq, emb, n_heads, hd, ffn, keys, eps)
    S, E, F = seq, emb, ffn
    k = externs(emb)
    tq = qkv_bfp16.tensors(sh.q)
    tf = SimpleNamespace(
        qp=tq.qp,
        kvp=tq.kvp,
        pa=air.tensor([S * n_heads * hd * 9 // 8], i8, name="pa"),
    )
    o = sh.o.o
    wo = air.tensor([o.gn, o.hn, o.kt * o.b_tile], i8, name="wo")
    bo = air.tensor([E], bf16, name="bo")
    proj = air.tensor([S, E], bf16, name="proj")
    res1 = air.tensor([S, E], bf16, name="res1")
    ln2 = air.tensor([2 * E], bf16, name="ln2")
    f1, f2 = sh.f1, sh.f2
    w1 = air.tensor([f1.gn, f1.hn, f1.kt * f1.b_tile], i8, name="w1")
    b1 = air.tensor([F], bf16, name="b1")
    pn = air.tensor([S * E * 9 // 8], i8, name="pn")
    h = air.tensor([S, F], bf16, name="h")
    ps = air.tensor([S * F * 9 // 8], i8, name="ps")
    w2 = air.tensor([f2.gn, f2.hn, f2.kt * f2.b_tile], i8, name="w2")
    b2 = air.tensor([E], bf16, name="b2")
    down = air.tensor([S, E], bf16, name="down")
    out = air.tensor([S * E], bf16, name="out")
    qkv_bfp16.add_fix_tensors(tq, sh.q)

    def add(a, b, dst, out_2d, name, b_row=False):
        n = S * E
        _emit_add(
            a,
            b,
            dst,
            n,
            E,
            n // 8,
            bf16,
            16,
            8,
            1,
            out_2d,
            name + "_seg",
            name + "_herd",
            b_row=b_row,
        )

    with air.launch(
        name="layer"
    ) as launch:  # the instance name of _bfp16_backend("layer")
        qkv_bfp16.bodies(launch, sh.q, tq, k)
        flash_attn_bfp16.bodies(
            launch, tf, k, S, n_heads, n_heads, hd, causal=False, keys=sh.keys
        )
        o_ffn_bfp16.gemm_parts(
            launch, o, sh.o.o_parts, sh.o.op, tf.pa, wo, proj, k, "o"
        )
        # each bias add writes a tensor other than the one it reads (proj is free once the residual add has read it,
        # res1 once the next residual add has): an add in place cost ~6 ms of a ~17 ms layer at 2560 x 768
        launch.body(lambda: add(proj, tq.x, res1, True, "radd"))
        launch.body(lambda: add(res1, bo, proj, True, "rbias", b_row=True))
        launch.body(
            lambda: emit_rmsp(
                proj, ln2, pn, S, E, prefix="frp", eps=eps, layer_norm=True
            )
        )
        parts, pc = sh.parts["f1"]
        o_ffn_bfp16.gemm_parts(launch, f1, parts, pc, pn, w1, h, k, "fc1")
        launch.body(lambda: emit_pack(h, ps, S, F, prefix="gk", bias=b1, gelu=True))
        parts, pc = sh.parts["f2"]
        o_ffn_bfp16.gemm_parts(launch, f2, parts, pc, ps, w2, down, k, "fc2")
        launch.body(lambda: add(down, proj, res1, True, "fadd"))
        launch.body(lambda: add(res1, b2, out, False, "fbias", b_row=True))
    return launch.build(target="npu2")


def pack_weights(sh, wqkv, wo, w1, w2):
    """Host packing, once per layer (x @ W orientation): wqkv ([E][3 NQ]: q | k | v), wo [NQ][E], w1 [E][F], w2
    [F][E] -> the GEMMs' packed B operands (int8 views)."""
    f32 = lambda w: np.asarray(w, dtype=np.float32)  # noqa: E731
    q = sh.q
    nq = q.NQ
    wqkv = f32(wqkv)
    pk = (
        lambda c, w: bg.pack_b(c, f32(w)).view(np.int8).reshape(c.gn, c.hn, -1)
    )  # noqa: E731
    return (
        qkv_bfp16.pack_weights(
            q, wqkv[:, :nq], wqkv[:, nq : 2 * nq], wqkv[:, 2 * nq :]
        ),
        o_ffn_bfp16.pack_o(sh.o, wo),
        pk(sh.f1, w1),
        pk(sh.f2, w2),
    )

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""One llama-style transformer layer on the bfp16 kernels as ONE air.api kernel (one dispatch): the launches of
qkv_bfp16 (RMSNorm + QKV + RoPE), flash_attn_bfp16 and o_ffn_bfp16 (O + residual + FFN) on one set of tensors, so
the packed operands they hand each other stay in device memory.

Args, in order: x, attn_norm, wqkv, lut_q, lut_k (inputs), px, qkv, qp, kvb, kvp, pa (intermediates; kvb holds the
layer's K | V blocks for the decode cache), wo, ffn_norm, wgu0, wgu1, wd (inputs), proj, res1, pn, ps, down
(intermediates), out, then prm (input) and qkf (intermediate) when the QKV heads get a fix-up (qkv_bfp16.Shapes'
fix).
"""

import sys
import types
from pathlib import Path
from types import SimpleNamespace

sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(Path(__file__).resolve().parents[3])
]

from air import api as air  # noqa: E402
from air.api.types import bf16, i8  # noqa: E402

from air_examples.llms.shared.builders import (  # noqa: E402
    flash_attn_bfp16,
    o_ffn_bfp16,
    qkv_bfp16,
)
from air_examples.llms.shared.builders.bfp16_parts import PS, externs  # noqa: E402

ARGS = (
    "x attn_norm wqkv lut_q lut_k px qkv qp kvb kvp pa wo ffn_norm wgu0 wgu1 wd proj res1 pn ps down out prm qkf"
).split()
# argument indices (see the module docstring)
STATIC = {1, 2, 3, 4, 11, 12, 13, 14, 15}  # weights, norms, RoPE tables
INTER = {5, 6, 7, 8, 9, 10, 16, 17, 18, 19, 20, 21}
KVB, OUT, PRM, QKF = 8, 21, 22, 23


def build_layer_bfp16(
    seq=2048,
    emb=2048,
    hidden=8192,
    n_heads=32,
    n_kv=8,
    hd=64,
    fix=None,
    eps=1e-5,
    post_norm=False,
):
    """The kernel as an MLIR module; its objects come from bfp16_parts.kernel_objects(emb, o_ffn_bfp16.Shapes'
    tiles). eps: the RMSNorms'. post_norm: the norms after the sublayers, attn_norm the attention's, ffn_norm the
    FFN's (OLMo2), as o_ffn_bfp16."""
    qsh = qkv_bfp16.Shapes(seq, emb, n_heads, n_kv, hd, fix, eps, post_norm)
    osh = o_ffn_bfp16.Shapes(
        seq, emb, hidden, q_dim=n_heads * hd, eps=eps, post_norm=post_norm
    )
    S, E, H, o, d = seq, emb, osh.H, osh.o, osh.d
    k = externs(emb)
    tq = qkv_bfp16.tensors(qsh)
    tf = SimpleNamespace(
        qp=tq.qp,
        kvp=tq.kvp,
        pa=air.tensor([S * n_heads * hd * 9 // 8], i8, name="pa"),
    )
    to = SimpleNamespace(attn=None, pa=tf.pa, x=tq.x, attn_norm=tq.attn_norm)
    to.wo = air.tensor([o.gn, o.hn, o.kt * o.b_tile], i8, name="wo")
    to.ffn_norm = air.tensor([E], bf16, name="ffn_norm")
    gf = osh.gufull
    to.wgu = [
        air.tensor([gf.gn, gf.hn, gf.kt * gf.b_tile], i8, name=f"wgu{h}")
        for h in range(2)
    ]
    df = osh.dfull
    to.wd = air.tensor([df.gn, df.hn, df.kt * df.b_tile], i8, name="wd")
    to.proj = air.tensor([S, E], bf16, name="proj")
    to.res1 = air.tensor([S, E], bf16, name="res1")
    to.pn = air.tensor([S * E * 9 // 8], i8, name="pn")
    to.ps = air.tensor([S // 64, H // 64, PS], bf16, name="ps")
    to.down = air.tensor([S, E], bf16, name="down")
    to.out = air.tensor([S * E], bf16, name="out")
    qkv_bfp16.add_fix_tensors(tq, qsh)
    with air.launch(name="layer") as launch:
        qkv_bfp16.bodies(launch, qsh, tq, k)
        flash_attn_bfp16.bodies(launch, tf, k, seq, n_heads, n_kv, hd)
        o_ffn_bfp16.bodies(launch, osh, to, k)
    return launch.build(target="npu2")

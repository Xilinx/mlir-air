# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The attention half of layer_bfp16 as ONE air.api kernel (one dispatch), for a layer whose FFN runs elsewhere (a
MoE): the launches of qkv_bfp16 (RMSNorm + QKV + RoPE), flash_attn_bfp16 and o_ffn_bfp16's O projection. It writes
the O projection, not the residual sum: the caller adds it to its own copy of the residual stream.

Args, in order: x, attn_norm, wqkv, lut_q, lut_k (inputs), px, qkv, qp, kvb, kvp, pa (intermediates; kvb holds the
layer's K | V blocks for the decode cache), wo (input), proj (output), then prm (input) and qkf (intermediate) when
the QKV heads get a fix-up (qkv_bfp16.Shapes' fix). The first 12 are layer_bfp16's.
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
from air_examples.llms.shared.builders.bfp16_parts import externs  # noqa: E402

ARGS = ("x attn_norm wqkv lut_q lut_k px qkv qp kvb kvp pa wo proj prm qkf").split()
# argument indices (see the module docstring)
STATIC = {1, 2, 3, 4, 11}  # weights, norm, RoPE tables
INTER = {5, 6, 7, 8, 9, 10, 12}  # written by the kernel (kvb and proj read back)
KVB, PROJ, PRM, QKF = 8, 12, 13, 14


def build_attn_o_bfp16(
    seq=2048, emb=2048, n_heads=32, n_kv=8, hd=64, fix=None, eps=1e-5
):
    """The kernel as an MLIR module; its objects come from bfp16_parts.kernel_objects(emb, the tiles of
    qkv_bfp16.Shapes and o_ffn_bfp16.OShapes). eps: the RMSNorm's and the QK-norm's."""
    qsh = qkv_bfp16.Shapes(seq, emb, n_heads, n_kv, hd, fix, eps, qk_eps=eps)
    osh = o_ffn_bfp16.OShapes(seq, emb, q_dim=n_heads * hd)
    S, o = seq, osh.o
    k = externs(emb)
    tq = qkv_bfp16.tensors(qsh)
    tf = SimpleNamespace(
        qp=tq.qp,
        kvp=tq.kvp,
        pa=air.tensor([S * n_heads * hd * 9 // 8], i8, name="pa"),
    )
    to = SimpleNamespace(attn=None, pa=tf.pa)
    to.wo = air.tensor([o.gn, o.hn, o.kt * o.b_tile], i8, name="wo")
    to.proj = air.tensor([S, emb], bf16, name="proj")
    qkv_bfp16.add_fix_tensors(tq, qsh)
    with air.launch(
        name="layer"
    ) as launch:  # the instance name of _bfp16_backend("layer")
        qkv_bfp16.bodies(launch, qsh, tq, k)
        flash_attn_bfp16.bodies(launch, tf, k, seq, n_heads, n_kv, hd)
        o_ffn_bfp16.o_bodies(launch, osh, to, k)
    return launch.build(target="npu2")

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# q/k RMSNorm and RoPE over the whole 128-wide head on one core, through
# fused_decode's rope core, on a layer's real projections. A full-attention
# layer has no RoPE: the host hands the core the identity table (cos 1, sin 0),
# so both kinds of layer run the same core. The q/k norm weights are the
# bundle's (qk_scale_factor for q, ones for k): the model's weightless norm,
# q scaled.
import argparse
import os
import sys
import tempfile
from pathlib import Path

import filelock
import numpy as np
import torch
from ml_dtypes import bfloat16

import common
import muse_glimmer15_30b_q4nx_weights as W
from air import api as air
from air.api import bf16
from air.backend.xrt import XRTBackend
from reference import rmsnorm, rope

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "fused_decode"))
from rope_core import rope_compute  # noqa: E402

# the element-wise atol, over max |want| (qwen38's, whose worst measured was
# 1.1e-3)
ATOL = 3e-3

DH, NQ, NKV = W.DH, W.NQ, W.NKV
DQ, DK = NQ * DH, NKV * DH
QKV = DQ + 2 * DK
QH = NQ // NKV  # 16 query heads per KV head, no padding


def build_module():
    X = air.tensor([QKV], bf16)
    RW = air.tensor([3 * DH], bf16)
    Q = air.tensor([DQ], bf16)
    K = air.tensor([DK], bf16)
    V = air.tensor([DK], bf16)
    # the qkv slab, then the rope weights, on the core's one inbound flow
    # k then v share an outbound flow: a core has two
    x_in, q_out, kv_out = (air.channel(n) for n in ("XIn", "QO", "KVO"))
    k_out = v_out = kv_out

    with air.launch(name="rope") as launch:

        @launch.body
        def _():
            x_in.put(X)
            x_in.put(RW)
            q_out.get(Q)
            k_out.get(K)
            v_out.get(V)
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    with air.herd(
                        [range(1)],
                        name="rope",
                        shape=(1,),
                        rounding_mode="to_nearest_even",
                    ) as he:

                        @he.body
                        def _(tx):
                            p = he.private()
                            qkv, rw, q, k, v = (
                                air.alloc([n], bf16, scope=p, vector=16)
                                for n in (QKV, 3 * DH, DQ, DK, DK)
                            )
                            x_in.get(qkv)
                            x_in.get(rw)
                            rope_compute(
                                q,
                                k,
                                v,
                                qkv,
                                rw,
                                p,
                                dh=DH,
                                rope_dim=DH,
                                kv_heads=NKV,
                                q_per_group=QH,
                                q_pad=0,
                                qk_norm="head",
                                eps=W.EPS,
                            )
                            q_out.put(q)
                            k_out.put(k)
                            v_out.put(v)

    return launch.build(target="npu2")


def rope_weights(pos, qn, kn, full):
    """[cos 64 | sin 64 | q_norm DH | k_norm DH] at position pos; for a
    full-attention layer (no RoPE) cos 1 and sin 0."""
    rw = np.zeros(3 * DH, np.float32)
    if full:
        rw[: DH // 2] = 1.0
    else:
        inv = 1.0 / (W.THETA ** (np.arange(0, DH, 2) / DH))
        rw[: DH // 2], rw[DH // 2 : DH] = np.cos(pos * inv), np.sin(pos * inv)
    rw[DH : 2 * DH], rw[2 * DH :] = qn, kn
    return rw.astype(bfloat16)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="0,3", help="a sliding and a full layer")
    ap.add_argument("--pos", type=int, default=1234)
    a = ap.parse_args()
    w = W.MuseQ4nx()
    x = w.embed([42])[0]
    x = x / np.sqrt((x * x).mean() + W.EPS)
    be = XRTBackend(instance_name="rope")
    art = be.compile(build_module())
    t = lambda v: torch.from_numpy(v.astype(np.float32))  # noqa: E731
    ok = True
    for l in (int(s) for s in a.layers.split(",")):
        q_w, _, k_w, v_w, _, qn, kn = w.attn(l)
        qkv = np.concatenate([q_w @ x, k_w @ x, v_w @ x]).astype(bfloat16)
        full = W.is_full(l)
        with filelock.FileLock(os.path.join(tempfile.gettempdir(), "npu.lock")):
            run = be.load(art)
            out = run(
                qkv,
                rope_weights(a.pos, qn, kn, full),
                *(np.zeros(n, bfloat16) for n in (DQ, DK, DK)),
            )
            be.unload()
        pos = torch.tensor([a.pos])
        q = rmsnorm(t(qkv[:DQ]).view(1, NQ, DH), t(qn))
        k = rmsnorm(t(qkv[DQ : DQ + DK]).view(1, NKV, DH), t(kn))
        if not full:
            q, k = rope(q, pos), rope(k, pos)
        kind = "full, no RoPE" if full else "sliding, RoPE"
        for n, g, wnt in (
            ("q", out[2], q[0].numpy()),
            ("k", out[3], k[0].numpy()),
            ("v", out[4], qkv[DQ + DK :]),
        ):
            # v passes through unchanged
            if n == "v":
                ok &= common.check(f"layer {l} ({kind}) v", g, wnt, 0.0, rtol=0.0)
            else:
                ok &= common.check(f"layer {l} ({kind}) {n}", g, wnt, ATOL)
    print("PASS!" if ok else "failed.")
    raise SystemExit(0 if ok else 1)

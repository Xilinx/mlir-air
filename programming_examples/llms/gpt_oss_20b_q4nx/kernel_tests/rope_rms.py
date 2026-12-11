# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# The rope and rms cores' ops the other LLMs use, for gpt-oss-20b: rope_compute
# (q/k/v bias, then half-split RoPE with a YaRN table whose attention scale is
# folded into cos/sin) and rms_norm / residual_add (eps 1e-5).
import argparse
import os
import tempfile

import filelock
import numpy as np
import torch
from ml_dtypes import bfloat16

import common  # noqa: F401  (sets sys.path)
import gpt_oss_20b_q4nx_weights as g
from air import api as air
from air.api import bf16
from air.backend.xrt import XRTBackend
from air.backend.xrt_runner import XRTRunner
from attn_block import ROPE
from rms_core import residual_add, rms_norm
from rope_core import rope_compute

DQ, DK = g.N_Q_HEADS * g.DH, g.N_KV_HEADS * g.DH
QKV = DQ + 2 * DK
ROPE_W = g.DH + QKV  # cos[32] sin[32], then the q|k|v bias


def build_rope():
    QKVT = air.tensor([QKV], bf16)
    RW = air.tensor([ROPE_W], bf16)
    OUT = air.tensor([QKV], bf16)  # q | k | v
    out = air.channel("Out")
    with air.launch(name="rope") as launch:

        @launch.body
        def _():
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    out.get(OUT[0:DQ])
                    out.get(OUT[DQ : DQ + DK])
                    out.get(OUT[DQ + DK : QKV])
                    with air.herd(
                        [range(1)],
                        name="rope",
                        shape=(1,),
                        rounding_mode="downward",
                    ) as h:

                        @h.body
                        def _(tx):
                            p = h.private()
                            qkv = air.alloc([QKV], bf16, scope=p, vector=16)
                            rw = air.alloc([ROPE_W], bf16, scope=p, vector=16)
                            q = air.alloc([DQ], bf16, scope=p, vector=16)
                            k = air.alloc([DK], bf16, scope=p, vector=16)
                            v = air.alloc([DK], bf16, scope=p, vector=16)
                            air.ops.load(qkv, QKVT[:])
                            air.ops.load(rw, RW[:])
                            rope_compute(q, k, v, qkv, rw, p, **ROPE)
                            out.put(q)
                            out.put(k)
                            out.put(v)

    return launch.build(target="npu2")


def build_rms():
    IN = air.tensor([3, g.D], bf16)  # x, branch, norm weight
    OUT = air.tensor([2, g.D], bf16)  # x + branch, rmsnorm(x + branch) * w
    a_in = air.channel("AIn")
    out = air.channel("Out")
    with air.launch(name="rms") as launch:

        @launch.body
        def _():
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    for i in range(3):
                        a_in.put(IN[i, :])
                    out.get(OUT[0, :])
                    out.get(OUT[1, :])
                    with air.herd(
                        [range(1)],
                        name="rms",
                        shape=(1,),
                        rounding_mode="to_nearest_even",
                    ) as h:

                        @h.body
                        def _(tx):
                            p = h.private()
                            x, br, nw, s, y = (
                                air.alloc([g.D], bf16, scope=p, vector=16)
                                for _ in range(5)
                            )
                            a_in.get(x)
                            a_in.get(br)
                            a_in.get(nw)
                            residual_add(s, x, br, g.D)
                            rms_norm(y, s, nw, g.D, g.RMS_EPS, p)
                            out.put(s)
                            out.put(y)

    return launch.build(target="npu2")


def bf(t):
    return t.to(torch.bfloat16).float()


def run_rope(layer, pos, seed):
    w = g.GptOssQ4nx()
    a = w.attn(layer)
    qkv = bf(3 * torch.randn(QKV, generator=torch.Generator().manual_seed(seed)))
    bias = bf(torch.cat((a["bq"], a["bk"], a["bv"])))
    cos, sin = g.rope_cos_sin([pos])
    rw = torch.cat((bf(cos[0]), bf(sin[0]), bias))
    x = bf(qkv + bias)
    q = g.apply_rope(x[:DQ].reshape(-1, g.DH), bf(cos), bf(sin)).ravel()
    k = g.apply_rope(x[DQ : DQ + DK].reshape(-1, g.DH), bf(cos), bf(sin)).ravel()
    want = torch.cat((q, k, x[DQ + DK :]))
    return XRTRunner(instance_name="rope").run_test(
        build_rope(),
        inputs=[qkv.numpy().astype(bfloat16), rw.numpy().astype(bfloat16)],
        expected_outputs=[want.numpy().astype(bfloat16)],
        rtol=2e-2,
        atol=5e-2,
        min_correlation=0.9999,
    )


def run_rms(layer, seed):
    w = g.GptOssQ4nx()
    gen = torch.Generator().manual_seed(seed)
    x, br = bf(torch.randn(g.D, generator=gen)), bf(
        0.3 * torch.randn(g.D, generator=gen)
    )
    nw = bf(w.norms(layer)[1])
    s = bf(x + br)
    want = g.rmsnorm(s, nw)
    backend = XRTBackend(instance_name="rms")
    compiled = backend.compile(build_rms())
    # The device is held from load to unload, as XRTRunner holds it.
    with filelock.FileLock(os.path.join(tempfile.gettempdir(), "npu.lock")):
        run = backend.load(compiled)
        out = run(
            torch.stack((x, br, nw)).numpy().astype(bfloat16),
            np.zeros((2, g.D), bfloat16),
        )[1]
        backend.unload()
    got = torch.from_numpy(out.view(bfloat16).astype(np.float32).reshape(2, g.D))
    # the residual add is the fp32 sum rounded once, to nearest: bit-exact
    exact = int((got[0] != s).sum())
    cos = float(torch.nn.functional.cosine_similarity(got[1], want, dim=0))
    rel = float((got[1] - want).norm() / want.norm())
    print(
        f"residual add: {exact} of {g.D} differ; rmsnorm: cos {cos:.6f} rel {rel:.4f}"
    )
    ok = exact == 0 and cos > 0.9999 and rel < 2e-2
    print("PASS!" if ok else "failed.")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["rope", "rms"])
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--pos", type=int, default=37)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rc = (
        run_rope(a.layer, a.pos, a.seed)
        if a.what == "rope"
        else run_rms(a.layer, a.seed)
    )
    raise SystemExit(rc)

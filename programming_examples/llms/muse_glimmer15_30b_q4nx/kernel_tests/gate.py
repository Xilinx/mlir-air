# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# The gate core's two products on one core, at Muse Glimmer's attention width
# (32 heads x 128): sigmoid(gate) * o, the attention output o_proj reads, and
# silu(a) * b, the GLU's form (Qwen3.6's kernels/gate.cc).
import os
import tempfile

import filelock
import numpy as np
import torch
import torch.nn.functional as F
from ml_dtypes import bfloat16

import common
import muse_glimmer15_30b_q4nx_weights as W
from air import api as air
from air.api import bf16, i32
from air.backend.xrt import XRTBackend

# the element-wise atol, over max |want| (qwen38's: twice its worst, 1.1e-2)
ATOL = 2e-2

N = W.NQ * W.DH


def build_module():
    sig = air.extern("gate_sigmoid", link_with="gate.o", scalars=[i32])
    slu = air.extern("gate_silu", link_with="gate.o", scalars=[i32])
    IN = air.tensor([4, N], bf16)
    OUT = air.tensor([2, N], bf16)
    x_in, y_out = air.channel("XIn"), air.channel("YOut")

    with air.launch(name="gate") as launch:

        @launch.body
        def _():
            x_in.put(IN)
            y_out.get(OUT)
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    with air.herd([range(1)], name="gate", shape=(1,)) as he:

                        @he.body
                        def _(tx):
                            p = he.private()
                            a = air.alloc([N], bf16, scope=p)
                            b = air.alloc([N], bf16, scope=p)
                            y = air.alloc([N], bf16, scope=p)
                            for f in (sig, slu):
                                x_in.get(a)
                                x_in.get(b)
                                f(y, a, b, N)
                                y_out.put(y)

    return launch.build(target="npu2")


if __name__ == "__main__":
    common.compile_kernel("gate")
    rng = np.random.default_rng(0)
    x = rng.standard_normal((4, N)).astype(bfloat16)  # gate, o, a, b
    be = XRTBackend(instance_name="gate")
    art = be.compile(build_module())
    with filelock.FileLock(os.path.join(tempfile.gettempdir(), "npu.lock")):
        run = be.load(art)
        out = run(x, np.zeros((2, N), bfloat16))[1].reshape(2, N)
        be.unload()
    t = torch.from_numpy(x.astype(np.float32))
    ok = True
    for n, g, wnt in (
        ("sigmoid(gate) * o", out[0], torch.sigmoid(t[0]) * t[1]),
        ("silu(a) * b", out[1], F.silu(t[2]) * t[3]),
    ):
        ok &= common.check(n, g, wnt.double().numpy(), ATOL)
    print("PASS!" if ok else "failed.")
    raise SystemExit(0 if ok else 1)

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# The mixer output's gate on one core: sigmoid(gate) * o for a full-attention
# layer, RMSNorm(o) * w * SiLU(z) per value head for a Gated DeltaNet layer
# (shared/gdn/gate.py, or with --cc gate.cc as Qwen4 builds it).
import argparse
import os
import sys
import tempfile
import types
from pathlib import Path

import filelock
import numpy as np
import torch
import torch.nn.functional as F
from ml_dtypes import bfloat16

import common
import qwen36_35b_a3b_q4nx_weights as W
from air import api as air
from air.api import bf16, f32, i32
from air.backend.xrt import XRTBackend

# llms/ is imported as the air_examples package, not through sys.path
sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(Path(__file__).resolve().parents[3])
]
from air_examples.llms.shared.gdn import gate as GG  # noqa: E402

# a check's bound on the relative L2 error
TOL = 0.03

N = W.NVH * W.DV  # = NQ * DH


def build_module(cc=False):
    """With cc, gate.o's kernels in place of gate.py's."""
    if cc:
        sig = air.extern("gate_sigmoid", link_with="gate.o", scalars=[i32])
        slu = air.extern("gate_silu", link_with="gate.o", scalars=[i32])
        nrm = air.extern("dn_norm_rhv", link_with="gate.o")
    IN = air.tensor([4, N], bf16)
    WN = air.tensor([W.DV], bf16)
    OUT = air.tensor([2, N], bf16)
    x_in, w_in, y_out = (air.channel(n) for n in ("XIn", "WIn", "YOut"))

    with air.launch(name="gate") as launch:

        @launch.body
        def _():
            x_in.put(IN)
            w_in.put(WN)
            y_out.get(OUT)
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    with air.herd(
                        [range(1)],
                        name="gate",
                        shape=(1,),
                        rounding_mode=None if cc else "downward",
                    ) as he:

                        @he.body
                        def _(tx):
                            p = he.private()
                            vec = None if cc else 16
                            a = air.alloc([N], bf16, scope=p, vector=vec)
                            b = air.alloc([N], bf16, scope=p, vector=vec)
                            y = air.alloc([N], bf16, scope=p, vector=vec)
                            yn = air.alloc([N], bf16, scope=p, vector=vec)
                            w = air.alloc([W.DV], bf16, scope=p, vector=vec)
                            acc = air.alloc([16], f32, scope=p, vector=16)
                            st = air.alloc([16], f32, scope=p, vector=16)
                            x_in.get(a)
                            x_in.get(b)
                            if cc:
                                sig(y, a, b, N)
                            else:
                                GG.gate_sigmoid(y, a, b)
                            y_out.put(y)
                            w_in.get(w)
                            x_in.get(a)
                            x_in.get(b)
                            if cc:
                                nrm(yn, b, w)
                                slu(y, a, yn, N)
                            else:
                                GG.dn_norm_rhv(yn, b, w, acc, st)
                                GG.gate_silu(y, a, yn)
                            y_out.put(y)

    return launch.build(target="npu2")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cc",
        help="test gate.cc built with these flags instead (Qwen4: -DDECODE_F32_ACT)",
    )
    a = ap.parse_args()
    if a.cc is not None:
        common.compile_kernel("gate", a.cc.split())
    w = W.Qwen36Q4nx()
    rng = np.random.default_rng(0)
    x = rng.standard_normal((4, N)).astype(bfloat16)  # gate, o, z, o
    nw = w.gdn(0)[6].astype(bfloat16)
    # the norm's o as the step cores send it: [4 cores][heads][32 values]
    xr = x.copy()
    xr[3] = x[3].reshape(-1, 4, 32).transpose(1, 0, 2).reshape(-1)
    be = XRTBackend(instance_name="gate")
    art = be.compile(build_module(a.cc is not None))
    with filelock.FileLock(os.path.join(tempfile.gettempdir(), "npu.lock")):
        run = be.load(art)
        out = run(xr, nw, np.zeros((2, N), bfloat16))[2].reshape(2, N)
        be.unload()
    t = torch.from_numpy(x.astype(np.float32))
    want_a = torch.sigmoid(t[0]) * t[1]
    o = t[3].view(-1, W.DV)
    normed = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + W.EPS)
    want_g = (normed * torch.from_numpy(nw.astype(np.float32))).flatten() * F.silu(t[2])
    ok = True
    for n, g, wnt in (("attention", out[0], want_a), ("gdn", out[1], want_g)):
        c, l2, e = common.compare(g, wnt.double().numpy())
        good = c > 0.999 and l2 < TOL
        ok &= good
        print(
            f"{n}: corr {c:.6f} rel L2 {l2:.2e} max rel err {e:.2e}"
            f" {'ok' if good else 'BAD'}"
        )
    print("PASS!" if ok else "failed.")
    raise SystemExit(0 if ok else 1)

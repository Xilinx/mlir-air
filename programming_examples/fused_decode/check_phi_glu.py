# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Phi-2's GLU (glu_core.phi_glu) on one NPU2 core against a numpy model of
its kernel, every output lane: every bf16 bit pattern as the first half's
input (the second half 0), so every lane of gelu_new's table and both of its
bounds; random pairs, for the sum; and the slices past the intermediate size.

The model is the kernel's arithmetic at the core's rounding, toward -inf:
f32 subnormals flush to zero, and a NaN is compared as a NaN."""

import os
import sys
import tempfile
from pathlib import Path

import filelock
import numpy as np
from ml_dtypes import bfloat16

sys.path.insert(0, str(Path(__file__).resolve().parent))
import act_lut  # noqa: E402
import glu_core as G  # noqa: E402
from air import api as air  # noqa: E402
from air.api import types as T  # noqa: E402
from air.backend.xrt import XRTBackend  # noqa: E402

N, H = 2 * G.PHI_SLICE, G.PHI_SLICE
TABLE = np.array(act_lut.PHI_GELU_BITS, np.uint16)


def ftz(f):
    u = np.asarray(f, np.float32).view(np.uint32)
    return np.where((u & 0x7F800000) == 0, u & 0x80000000, u).view(np.float32)


def bf16_down(f):
    """f32 to bf16 bits, rounded toward -inf."""
    u = np.asarray(f, np.float32).view(np.uint32)
    up = ((u >> 31) == 1) & ((u & 0xFFFF) != 0) & ~np.isnan(f)
    return ((u >> 16) + up).astype(np.uint16)


def model(x, slc):
    """The kernel's y bits [256] for slice slc of x [512] bf16."""
    if slc >= G.PHI_I // H:
        y = np.zeros(H, np.uint16)
        y[0] = 0x3F80 if slc == G.PHI_I // H else 0
        return y
    with np.errstate(invalid="ignore"):
        s = bf16_down(
            ftz(ftz(x[:H].astype(np.float32)) + ftz(x[H:].astype(np.float32)))
        )
        half = bf16_down(
            ftz(ftz(s.view(bfloat16).astype(np.float32)) * np.float32(0.5))
        )
    m, neg = s & 0x7FFF, (s & 0x8000) != 0
    at = m.astype(np.int32) - G.PHI_LO + np.where(neg, G.PHI_NEG, 0)
    t = TABLE[np.clip(at, 0, len(TABLE) - 1)]
    return np.where(
        m < G.PHI_LO, half, np.where(m > G.PHI_HI, np.where(neg, 0, s), t)
    ).astype(np.uint16)


def build(n):
    xi = air.tensor([n * N], T.bf16)
    si = air.tensor([n + (-n) % 16], T.i32)
    yo = air.tensor([n * H], T.bf16)
    cx, cs, cy = (air.channel(c) for c in ("X", "S", "Y"))
    with air.launch(name="phi_glu") as launch:

        @launch.body
        def _():
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    cs.put(si[:])
                    for c in range(n):
                        cx.put(xi[c * N : (c + 1) * N])
                        cy.get(yo[c * H : (c + 1) * H])
                    with air.herd(
                        [range(1)], name="glu", shape=(1,), rounding_mode="downward"
                    ) as h:

                        @h.body
                        def _(tx):
                            from air.api._index import coerce_index

                            p = h.private()
                            xb = air.alloc([N], T.bf16, scope=p, vector=32)
                            yb = air.alloc([H], T.bf16, scope=p, vector=32)
                            sb = air.alloc([n + (-n) % 16], T.i32, scope=p, vector=16)
                            cs.get(sb)
                            for c in air.sequential(0, n):
                                cx.get(xb)
                                G.phi_glu(yb, xb, coerce_index(sb[c]), p)
                                cy.put(yb)

    return launch.build(target="npu2")


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    every = np.arange(1 << 16, dtype=np.uint32).astype(np.uint16).view(bfloat16)
    xs, slices = [], []
    for c in range((1 << 16) // H):
        xs.append(np.concatenate([every[c * H : (c + 1) * H], np.zeros(H, bfloat16)]))
        slices.append(c % (G.PHI_I // H))
    for c in range(64):
        scale = 10.0 ** rng.uniform(-4, 1.5)
        xs.append((rng.standard_normal(N) * scale).astype(bfloat16))
        slices.append(int(rng.integers(0, G.PHI_I // H)))
    for s in (G.PHI_I // H, G.PHI_I // H + 1):
        xs.append(rng.standard_normal(N).astype(bfloat16))
        slices.append(s)
    n = len(xs)
    be = XRTBackend(instance_name="phi_glu")
    art = be.compile(build(n))
    sl = np.zeros(n + (-n) % 16, np.int32)
    sl[:n] = slices
    with filelock.FileLock(os.path.join(tempfile.gettempdir(), "npu.lock")):
        run = be.load(art)
        got = run(np.concatenate(xs), sl, np.zeros(n * H, bfloat16))
        be.unload()
    y = np.asarray(got[2]).view(np.uint16).reshape(n, H)
    want = np.stack([model(x, s) for x, s in zip(xs, slices)])
    nan = np.isnan(want.view(bfloat16).astype(np.float32))
    ok = (y == want) | (nan & np.isnan(y.view(bfloat16).astype(np.float32)))
    print(f"{int((~ok).sum())} of {ok.size} lanes differ")
    print("PASS!" if ok.all() else "failed.")

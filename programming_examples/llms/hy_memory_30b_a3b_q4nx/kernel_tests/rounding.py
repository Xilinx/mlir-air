# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# The rounding mode and RMSNorm epsilon of the decode's GLU / RMS cores: the
# MoE output (shared/moe/glu.py), the Q4_K GEMV's output (q4k_mvm.o), and the
# inline residual add and RMSNorm, each built twice:
#
#   nearest  this example's flags (-DDECODE_ROUND_NEAREST) and the herds'
#            to_nearest_even, with its epsilon: every bf16 output must equal
#            round-to-nearest-even of the exact value, bit for bit, and the
#            norm must use this model's epsilon
#   default  neither flag, the herds downward and the 1e-6 epsilon: every
#            bf16 output must equal the exact value floored, bit for bit
#
# The inputs carry bits below bf16's last place in both signs, so the two
# modes give different outputs; the residual add mixes values in the hundreds
# with small updates, where flooring loses most of an update.
import os
import sys
import tempfile
import types
from pathlib import Path

import filelock
import numpy as np
from ml_dtypes import bfloat16

import common
from air import api as air
from air.api import bf16, f32
from air.backend.xrt import XRTBackend

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "fused_decode"))
from rms_core import moe_residual_add, moe_rms_norm  # noqa: E402

# llms/ is imported as the air_examples package, not through sys.path
sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(Path(__file__).resolve().parents[3])
]
from air_examples.llms.shared.moe import glu as MG  # noqa: E402

N = 2048  # one hidden vector
Q = 32  # q4k_flush's rows
DEFAULT_EPS = 1e-6


def build_module(rounding, eps):
    def ext(obj, name, scalars=()):
        return air.extern(name, link_with=f"{obj}.o", scalars=list(scalars))

    flush = ext("q4k_mvm", "q4k_flush")
    # host side, packed: [acc | qa] float32, [xb, x, xs, wn] and the three
    # vector outputs bf16, then q4k_flush's output
    FI = air.tensor([N + 2 * Q], f32)
    BI = air.tensor([4, N], bf16)
    BO = air.tensor([3, N], bf16)
    YQ = air.tensor([3 * 16], bf16)
    ch = [air.channel(f"In{i}") for i in range(6)]
    out = [air.channel(f"Out{i}") for i in range(4)]

    with air.launch(name="rounding") as launch:

        @launch.body
        def _():
            ch[0].put(FI[0:N])
            for i in range(4):
                ch[1 + i].put(BI[i, :])
            ch[5].put(FI[N : N + 2 * Q])
            for i in range(3):
                out[i].get(BO[i, :])
            out[3].get(YQ)
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    # two cores: one core's locks cover seven DMA buffers
                    with air.herd(
                        [range(1)], name="narrow", shape=(1,), rounding_mode=rounding
                    ) as h:

                        @h.body
                        def _(tx):
                            p = h.private()
                            acc = air.alloc([N], f32, scope=p, vector=16)
                            xb = air.alloc([N], bf16, scope=p, vector=16)
                            x = air.alloc([N], bf16, scope=p, vector=16)
                            qa = air.alloc([2 * Q], f32, scope=p)
                            y0 = air.alloc([N], bf16, scope=p, vector=16)
                            y1 = air.alloc([N], bf16, scope=p, vector=16)
                            yq = air.alloc([3 * 16], bf16, scope=p)
                            for i, b in zip((0, 1, 2, 5), (acc, xb, x, qa)):
                                ch[i].get(b)
                            MG.moe_out_routed(y0, acc)
                            moe_residual_add(y1, xb, x, N)
                            flush(qa, yq)
                            for i, b in zip((0, 1, 3), (y0, y1, yq)):
                                out[i].put(b)

                    # the norm's frame is past the 2 KiB default stack
                    with air.herd(
                        [range(1)],
                        name="norm",
                        shape=(1,),
                        rounding_mode=rounding,
                        stack_size=4096,
                    ) as h:

                        @h.body
                        def _(tx):
                            p = h.private()
                            xs, wn, y2 = (
                                air.alloc([N], bf16, scope=p, vector=16)
                                for _ in range(3)
                            )
                            ch[3].get(xs)
                            ch[4].get(wn)
                            moe_rms_norm(y2, xs, wn, N, eps, p)
                            out[2].put(y2)

    return launch.build(target="npu2")


def floor_bf16(v):
    """float32 -> bf16, rounded toward -inf."""
    v = np.ascontiguousarray(v, np.float32)
    bits = v.view(np.uint32)
    hi = (bits >> 16).astype(np.uint16)  # toward zero
    # a negative value with bits dropped is one bf16 step further from zero
    hi += ((v < 0) & ((bits & 0xFFFF) != 0)).astype(np.uint16)
    return hi.view(bfloat16)


def inputs(rng):
    # float32 values with bits below bf16's last place, both signs
    acc = (rng.standard_normal(N) * 3).astype(np.float32)
    # a residual stream in the hundreds and small updates: the sum of two bf16
    # values this close in scale is exact in float32
    xb = (rng.uniform(256, 640, N) * rng.choice([-1, 1], N)).astype(bfloat16)
    x = (rng.uniform(1 / 16, 6, N) * rng.choice([-1, 1], N)).astype(bfloat16)
    # a mean square near the epsilon, so 1e-5 and 1e-6 give different norms
    xs = (rng.standard_normal(N) * 2e-3).astype(bfloat16)
    wn = rng.uniform(0.5, 1.5, N).astype(bfloat16)
    qa = np.zeros(2 * Q, np.float32)
    qa[:Q] = (rng.standard_normal(Q) * 5).astype(np.float32)
    return acc, xb, x, xs, wn, qa


def expect(rnd, acc, xb, x, qa):
    """The exact values, rounded with rnd: (routed, residual add, flush)."""
    s = xb.astype(np.float32) + x.astype(np.float32)
    assert np.array_equal(
        s.astype(np.float64), xb.astype(np.float64) + x.astype(np.float64)
    )
    return rnd(acc), rnd(s), rnd(qa[:Q] + qa[Q:])


def rms_ref(xs, wn, eps):
    xf = xs.astype(np.float64)
    return xf / np.sqrt(np.mean(xf * xf) + eps) * wn.astype(np.float64)


def run(build_dir, flags, rounding, eps, args):
    build_dir.mkdir(parents=True, exist_ok=True)
    here = os.getcwd()
    os.chdir(build_dir)
    try:
        common.q36_common.compile_kernel("q4k_mvm", flags)
        be = XRTBackend(instance_name="rounding")
        art = be.compile(build_module(rounding, eps))
        outs = [np.zeros((3, N), bfloat16), np.zeros(48, bfloat16)]
        with filelock.FileLock(os.path.join(tempfile.gettempdir(), "npu.lock")):
            res = be.load(art)(*args, *outs)
            be.unload()
    finally:
        os.chdir(here)
    bo = np.asarray(res[-2]).view(bfloat16).reshape(3, N)
    return [bo[0], bo[1], bo[2], np.asarray(res[-1]).view(bfloat16).reshape(48)]


def check(tag, got, want, xs, wn, eps, other_eps):
    names = ("moe_out_routed", "residual_add", "q4k_flush")
    ok = True
    for name, g, w in zip(names, got[:2] + [got[3][16:48]], want):
        bad = int(np.sum(g.view(np.uint16) != w.view(np.uint16)))
        print(f"{tag}: {name}: {bad} of {w.size} outputs differ")
        ok &= bad == 0
    y = got[2].astype(np.float64)
    err = lambda e: float(  # noqa: E731
        np.linalg.norm(y - rms_ref(xs, wn, e)) / np.linalg.norm(rms_ref(xs, wn, e))
    )
    e_own, e_other = err(eps), err(other_eps)
    print(
        f"{tag}: rms_norm rel err {e_own:.2e} at eps {eps:g}, {e_other:.2e} at {other_eps:g}"
    )
    ok &= e_own < 1e-2 and e_other > 10 * e_own
    return ok


def main():
    rng = np.random.default_rng(0)
    acc, xb, x, xs, wn, qa = inputs(rng)
    want_near = expect(
        lambda v: np.asarray(v, np.float32).astype(bfloat16), acc, xb, x, qa
    )
    want_floor = expect(floor_bf16, acc, xb, x, qa)
    # the inputs must tell the modes apart, or a kernel ignoring the flag
    # would pass
    for a, b in zip(want_near, want_floor):
        apart = int(np.sum(a.view(np.uint16) != b.view(np.uint16)))
        if apart < a.size // 4:
            sys.exit(
                f"inputs too weak: nearest and floor differ on {apart} of {a.size}"
            )
    args = [np.concatenate([acc, qa]), np.stack([xb, x, xs, wn])]
    here = Path.cwd()
    eps = float(common.W.EPS)
    nearest = run(here / "nearest", common.SIZES, "to_nearest_even", eps, args)
    default = run(here / "default", [], "downward", DEFAULT_EPS, args)
    ok = check("nearest", nearest, want_near, xs, wn, eps, DEFAULT_EPS)
    ok &= check("default", default, want_floor, xs, wn, DEFAULT_EPS, eps)
    print("PASS!" if ok else "failed.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# The router logits as the decode wave computes them: the GEMV array's phase
# "rt" (mvm.cc bf16_step16: each core 16 of the 256 logits over all of x,
# emitted as bf16 hi / lo pairs) to a sink core, which adds the pairs back
# (router.cc router_logits_round); against float64 on the bundle's router.
# The egress needs two or more destinations: the phase runs a second time
# into a draining sink.
import argparse
import os
import sys
import tempfile
import types
from pathlib import Path

import filelock
import numpy as np
from ml_dtypes import bfloat16

import common
import qwen4_35b_a3b_q4nx_weights as W

HERE = Path(__file__).resolve().parent
sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(HERE.parents[2])
]
sys.path.insert(0, str(HERE.parent))
import qwen4_35b_a3b_q4nx_decode as Q  # noqa: E402
from air import api as air  # noqa: E402
from air.api import bf16, f32, i32, ui8  # noqa: E402
from air.backend.xrt import XRTBackend  # noqa: E402
from air_examples.llms.shared.decode.array import MvmArray, Phase  # noqa: E402


def build_module():
    step = air.extern("bf16_step16", link_with="mvm.o", scalars=[i32])
    flush = air.extern("q4k_flush", link_with="mvm.o")
    rnd = air.extern("router_logits_round", link_with="router.o")
    arr = MvmArray(
        row_block=32,
        block_bytes=Q.BB,
        assemble_col=Q.ASM,
        acc_words=64,
        columns=Q.COLUMNS,
        shared_x=True,
    )
    WQ = air.tensor([Q.NCOL, Q.NU_RT, Q.R, Q.BB], ui8)
    X = air.tensor([Q.DQ], bf16)
    LG = air.tensor([W.N_EXPERTS], f32)
    x_l2, lg_out = air.channel("XL2"), air.channel("LgOut")
    arr.channels(n_dests=2)

    with air.launch(name="rta") as launch:

        @launch.body
        def _():
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    x_l2.put(X)
                    lg_out.get(LG)
                    for _ in range(2):
                        arr.put_weights(lambda i, h: [WQ[i, :, 2 * h : 2 * h + 2, :]])
                    xa = air.alloc([Q.DQ], bf16, scope=seg.private(), column=Q.ASM)
                    x_l2.get(xa)
                    arr.broadcast(lambda i: [xa, xa])
                    arr.gather(seg, 2 * Q.RG_RT)
                    arr.feed(seg, 2 * Q.NU_RT)
                    with air.herd(
                        [range(1)], name="sink", shape=(1,), at=Q.ROUTER_AT
                    ) as h:

                        @h.body
                        def _(tx):
                            p = h.private()
                            u = air.alloc([arr.round], bf16, scope=p)
                            lg = air.alloc([W.N_EXPERTS], f32, scope=p)
                            arr.out_y.get(u, indices=[0, 0])
                            rnd(u, lg)
                            lg_out.put(lg)

                    with air.herd([range(1)], name="drain", shape=(1,), at=(5, 5)) as h:

                        @h.body
                        def _(tx):
                            u = air.alloc([arr.round], bf16, scope=h.private())
                            arr.out_y.get(u, indices=[0, 1])

                    arr.herd(
                        [Q.DQ],
                        flush,
                        lambda: [
                            Phase(Q.DQ, Q.NU_RT // 2, Q.NU_RT, step, 0),
                            Phase(Q.DQ, Q.NU_RT // 2, Q.NU_RT, step, 1),
                        ],
                    )

    return launch.build(target="npu2")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=0)
    a = ap.parse_args()
    common.compile_kernel("mvm", ["-DDECODE_ROUND_NEAREST"])
    common.compile_kernel("router")
    w = W.Qwen4Q4nx()
    router = np.asarray(w.router(a.layer)[0], np.float32)
    x = np.zeros(Q.DQ, bfloat16)
    x[: W.D] = (np.random.default_rng(a.layer).standard_normal(W.D) * 3).astype(
        bfloat16
    )
    want = router.astype(bfloat16).astype(np.float64) @ x[: W.D].astype(np.float64)
    be = XRTBackend(instance_name="rta")
    art = be.compile(build_module())
    with filelock.FileLock(os.path.join(tempfile.gettempdir(), "npu.lock")):
        run = be.load(art)
        got = run(Q.router_units(w, a.layer), x, np.zeros(W.N_EXPERTS, np.float32))[2]
        be.unload()
    ok = common.check("logits", got, want, atol=1e-4, rtol=1e-4)
    top = lambda v: list(np.argsort(-np.asarray(v))[: W.TOP_K])  # noqa: E731
    same = top(got) == top(want)
    print(f"top-{W.TOP_K} {'equal' if same else 'DIFFERS'}: {top(got)}")
    print("PASS!" if ok and same else "failed.")
    raise SystemExit(0 if ok and same else 1)

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# The decode's GEMV array (shared MvmArray) alone, on columns 0, 1, 6, 7 with
# the assemble memtile in column 2, through one Q8 projection of the bundle:
# x into the assemble memtile and broadcast (to every column at once with
# --shared-x, else column by column), the weights on the columns' shim
# channels, the rounds gathered to two sink cores (its first half to one, the
# second to the other: the gather's egress selects among two or more).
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
from air.api import bf16, i32, ui8  # noqa: E402
from air.backend.xrt import XRTBackend  # noqa: E402
from air_examples.llms.shared.decode.array import MvmArray, Phase  # noqa: E402

R, BB, NCOL = Q.R, Q.BB, Q.NCOL


def build_module(rounds, nu, K, shared_x):
    q8 = air.extern("q8h_step", link_with="mvm.o", scalars=[i32])
    flush = air.extern("q4k_flush", link_with="mvm.o")
    arr = MvmArray(
        row_block=32,
        block_bytes=BB,
        assemble_col=Q.ASM,
        acc_words=64,
        columns=Q.COLUMNS,
        shared_x=shared_x,
    )
    WQ = air.tensor([NCOL, rounds * nu, R, BB], ui8)
    X = air.tensor([K], bf16)
    Y = air.tensor([2, rounds // 2, 512], bf16)
    x_l2 = air.channel("XL2")
    y_out = air.channel("YOut", size=[2])
    arr.channels(n_dests=2)

    with air.launch(name="arr") as launch:

        @launch.body
        def _():
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    x_l2.put(X)
                    for d in range(2):
                        y_out.get(Y[d, :, :], indices=[d])
                    arr.put_weights(lambda i, h: [WQ[i, :, 2 * h : 2 * h + 2, :]])
                    xa = air.alloc([K], bf16, scope=seg.private(), column=Q.ASM)
                    x_l2.get(xa)
                    arr.broadcast(lambda i: [xa])
                    arr.gather(seg, rounds)
                    arr.feed(seg, rounds * nu)

                    def sink(d):
                        with air.herd(
                            [range(1)], name=f"sink{d}", shape=(1,), at=(2, 2 + d)
                        ) as h:

                            @h.body
                            def _(tx):
                                u = air.alloc([arr.round], bf16, scope=h.private())
                                for _r in air.sequential(0, rounds // 2):
                                    arr.out_y.get(u, indices=[0, d])
                                    y_out.put(u, indices=[d])

                    sink(0)
                    sink(1)
                    half = rounds // 2 * nu // 2
                    arr.herd(
                        [K],
                        flush,
                        lambda: [
                            Phase(K, half, nu, q8, 0),
                            Phase(K, half, nu, q8, 1, fresh=False),
                        ],
                    )

    return launch.build(target="npu2")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shared-x", action="store_true")
    ap.add_argument("--rows", type=int, default=2048)
    a = ap.parse_args()
    common.compile_kernel("mvm", ["-DDECODE_ROUND_NEAREST"])
    w = W.Qwen4Q4nx()
    name = w.name(0, "linear_attn.qkv_proj.weight")
    u = w.q8_units(name)[: a.rows // 32]
    rounds, nu, K = a.rows // 512, 2 * W.D // 256, W.D
    wq = Q.phase_units(u)
    x = np.random.default_rng(0).standard_normal(K).astype(bfloat16)
    y = w.dequant_rows(name, 0, a.rows, K).astype(np.float64) @ x.astype(np.float64)
    be = XRTBackend(instance_name="arr")
    art = be.compile(build_module(rounds, nu, K, a.shared_x))
    with filelock.FileLock(os.path.join(tempfile.gettempdir(), "npu.lock")):
        run = be.load(art)
        got = run(wq, x, np.zeros((2, rounds // 2, 512), bfloat16))[2]
        be.unload()
    ok = common.check("y", got.ravel(), y, atol=2e-2)
    print("PASS!" if ok else "failed.")
    raise SystemExit(0 if ok else 1)

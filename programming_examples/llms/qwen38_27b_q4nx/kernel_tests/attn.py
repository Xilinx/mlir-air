# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Decode attention for one KV head and its 8 query heads (one CU, 1x8x1, head
# dim 256), as the decode runs it: the qk core scores each 16-key block into
# L1 it shares with the kv core above it, which accumulates the values and
# normalizes at the end.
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
import qwen38_27b_q4nx_weights as W
from air import api as air
from air.api import bf16
from air.backend.xrt import XRTBackend

# llms/ is imported as the air_examples package, not through sys.path
sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(Path(__file__).resolve().parents[3])
]
from air_examples.llms.shared.decode import attention as AT  # noqa: E402

# the element-wise atol, over max |want|: twice the worst measured (2.1e-2,
# L = 16; two BFP16 matmuls and a bf16 softmax)
ATOL = 4e-2

# 8 query heads per KV head, Qwen3.8's 6 padded with zero heads; o comes back
# packed: the 6 only
DH, QH, QREAL = W.DH, 8, W.NQ // W.NKV
S_BLK = ((QH * 16 + 16 + 63) // 64) * 64
BLK = 16 * DH


def build_module(nb, L):
    Q = air.tensor([QH * DH], bf16)
    K = air.tensor([nb, BLK], bf16)
    V = air.tensor([nb, BLK], bf16)
    # o comes out packed: the real query heads only
    O = air.tensor([QREAL * DH], bf16)
    # q, then the k blocks, on the qk core's one inbound flow
    qk_in, v_in, o_out = (air.channel(n) for n in ("QKIn", "VIn", "OOut"))
    q_in = k_in = qk_in

    with air.launch(name="attn") as launch:

        @launch.body
        def _():
            q_in.put(Q)
            k_in.put(K)
            v_in.put(V)
            o_out.get(O)
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    s = air.alloc([S_BLK], bf16, scope=seg.shared())
                    # qk holds empty -> full around each block's scores, kv full -> empty
                    empty, full = air.counting_token(s, init=1), air.counting_token(s)
                    with AT.herd("qk", (3, 2)) as hq:

                        @hq.body
                        def _(tx):
                            p = hq.private()
                            q = air.alloc([QH * DH], bf16, scope=p)
                            kb = air.alloc([BLK], bf16, scope=p)
                            m = AT.running_max(p)
                            sc = AT.scratch(p, DH, QH, QREAL, "qk")
                            q_in.get(q)
                            for b in air.sequential(0, nb):
                                k_in.get(kb)
                                empty.acquire()
                                AT.qk_blk(q, kb, m, s, b, L, sc)
                                full.release()

                    with AT.herd("kv", (3, 3)) as hk:

                        @hk.body
                        def _(tx):
                            p = hk.private()
                            vb = air.alloc([BLK], bf16, scope=p)
                            sc = AT.scratch(p, DH, QH, QREAL, "kv")
                            y, l = AT.kv_state(p, sc)
                            o = AT.o_buffer(p, sc)
                            for b in air.sequential(0, nb):
                                v_in.get(vb)
                                full.acquire()
                                AT.kv_blk(s, vb, y, l, b, L, sc)
                                empty.release()
                            AT.kv_fin(y, l, o, sc)
                            o_out.put(o.reshape(DH // 8, QH, 8)[:, 0:QREAL, :])

    return launch.build(target="npu2")


def pack(q, k, v):
    """q [QH, DH], k / v [nb * 16, DH] -> the kernels' layouts: q and o
    [DH/8][QH][8], a k block [DH/8][16][8], a v block [2][DH/8][8][8]."""
    nb = k.shape[0] // 16
    qp = q.reshape(QH, DH // 8, 8).transpose(1, 0, 2)
    kp = k.reshape(nb, 16, DH // 8, 8).transpose(0, 2, 1, 3)
    vp = v.reshape(nb, 2, 8, DH // 8, 8).transpose(0, 1, 3, 2, 4)
    c = lambda a: np.ascontiguousarray(a.astype(bfloat16))  # noqa: E731
    return c(qp).reshape(-1), c(kp).reshape(nb, BLK), c(vp).reshape(nb, BLK)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-p", "--print-module-only", action="store_true")
    ap.add_argument("--L", type=str, default="1,16,37,100")
    a = ap.parse_args()
    lengths = [int(x) for x in a.L.split(",")]
    if a.print_module_only:
        print(build_module(-(-lengths[0] // 16), lengths[0]))
        raise SystemExit(0)
    rng = np.random.default_rng(0)
    ok = True
    for L in lengths:
        nb = -(-L // 16)
        q = rng.standard_normal((QH, DH)).astype(bfloat16)
        q[QREAL:] = 0  # the padding heads
        k = np.zeros((nb * 16, DH), bfloat16)
        v = np.zeros((nb * 16, DH), bfloat16)
        k[:L] = rng.standard_normal((L, DH))
        v[:L] = rng.standard_normal((L, DH))
        be = XRTBackend(instance_name="attn")
        art = be.compile(build_module(nb, L))
        with filelock.FileLock(os.path.join(tempfile.gettempdir(), "npu.lock")):
            run = be.load(art)
            qp, kp, vp = pack(q, k, v)
            out = run(qp, kp, vp, np.zeros(QREAL * DH, bfloat16))[3]
            be.unload()
        o = out.reshape(DH // 8, QREAL, 8).transpose(1, 0, 2).reshape(QREAL, DH)
        s = q.astype(np.float64) @ k[:L].astype(np.float64).T * W.DH**-0.5
        p = np.exp(s - s.max(1, keepdims=True))
        want = (p / p.sum(1, keepdims=True)) @ v[:L].astype(np.float64)
        ok &= common.check(f"L={L}", o, want[:QREAL], ATOL)
    print("PASS!" if ok else "failed.")
    raise SystemExit(0 if ok else 1)

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Decode attention for one KV head and 8 of its query heads (one CU, 1x8x1,
# head dim 128), on llms/shared/decode/attention.py's units: the qk core scores
# each 16-key block into L1 it shares with the kv core above it, which
# accumulates the values and normalizes at the end. Muse Glimmer's KV heads
# serve 16 query heads each, taken 8 at a time. A sliding window rides in the
# L word (bits 20-30, in 16-key units; decode_attn_ops.L_BITS): the keys kept are
# those with query - key < window.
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
import muse_glimmer15_30b_q4nx_weights as W
from air import api as air
from air.api import bf16
from air.backend.xrt import XRTBackend

sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(Path(__file__).resolve().parents[3])
]
from air_examples.llms.shared.decode import attention as AT  # noqa: E402

# the element-wise atol, over max |want| (qwen38's: two BFP16 matmuls and a
# bf16 softmax)
ATOL = 4e-2

DH, QH = W.DH, 8
S_BLK = ((QH * 16 + 16 + 63) // 64) * 64
BLK = 16 * DH


def rtp(L, window):
    """The cores' L word: L, and the window in 16-key units above it."""
    assert window % 16 == 0 and window // 16 < 2048
    return L | (window // 16) << 20


def build_module(nb, word):
    Q = air.tensor([QH * DH], bf16)
    K = air.tensor([nb, BLK], bf16)
    V = air.tensor([nb, BLK], bf16)
    O = air.tensor([QH * DH], bf16)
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
                            sc = AT.scratch(p, DH, QH, QH, "qk", window=True)
                            q_in.get(q)
                            for b in air.sequential(0, nb):
                                k_in.get(kb)
                                empty.acquire()
                                AT.qk_blk(q, kb, m, s, b, word, sc)
                                full.release()

                    with AT.herd("kv", (3, 3)) as hk:

                        @hk.body
                        def _(tx):
                            p = hk.private()
                            vb = air.alloc([BLK], bf16, scope=p)
                            sc = AT.scratch(p, DH, QH, QH, "kv", window=True)
                            y, l = AT.kv_state(p, sc)
                            o = AT.o_buffer(p, sc)
                            for b in air.sequential(0, nb):
                                v_in.get(vb)
                                full.acquire()
                                AT.kv_blk(s, vb, y, l, b, word, sc)
                                empty.release()
                            AT.kv_fin(y, l, o, sc)
                            o_out.put(o)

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


def want(q, k, v, L, window):
    """softmax(q k^T / sqrt(DH)) v of the query at position L - 1 over the
    keys it keeps: L - 1 - key < window (all of them when window is 0)."""
    lo = L - window if window and L > window else 0
    s = q.astype(np.float64) @ k[lo:L].astype(np.float64).T * W.DH**-0.5
    p = np.exp(s - s.max(1, keepdims=True))
    return (p / p.sum(1, keepdims=True)) @ v[lo:L].astype(np.float64)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-p", "--print-module-only", action="store_true")
    ap.add_argument(
        "--cases",
        default="1:0,16:0,37:0,100:0,100:32,37:16,2100:2048",
        help="L:window pairs (window 0: full attention)",
    )
    a = ap.parse_args()
    cases = [tuple(int(x) for x in c.split(":")) for c in a.cases.split(",")]
    if a.print_module_only:
        L, wnd = cases[0]
        print(build_module(-(-L // 16), rtp(L, wnd)))
        raise SystemExit(0)
    rng = np.random.default_rng(0)
    ok = True
    for L, wnd in cases:
        nb = -(-L // 16)
        q = rng.standard_normal((QH, DH)).astype(bfloat16)
        k = np.zeros((nb * 16, DH), bfloat16)
        v = np.zeros((nb * 16, DH), bfloat16)
        k[:L] = rng.standard_normal((L, DH))
        v[:L] = rng.standard_normal((L, DH))
        be = XRTBackend(instance_name="attn")
        art = be.compile(build_module(nb, rtp(L, wnd)))
        with filelock.FileLock(os.path.join(tempfile.gettempdir(), "npu.lock")):
            run = be.load(art)
            qp, kp, vp = pack(q, k, v)
            out = run(qp, kp, vp, np.zeros(QH * DH, bfloat16))[3]
            be.unload()
        o = out.reshape(DH // 8, QH, 8).transpose(1, 0, 2).reshape(QH, DH)
        ok &= common.check(f"L={L} window={wnd}", o, want(q, k, v, L, wnd), ATOL)
        if wnd and L > wnd:
            # the case tells the window apart: the full-attention answer fails
            full = common.check(
                "  (full attention instead)", o, want(q, k, v, L, 0), ATOL
            )
            ok &= not full
    print("PASS!" if ok else "failed.")
    raise SystemExit(0 if ok else 1)

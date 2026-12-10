# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Decode attention under the sparse-attention indexer's selection, for one KV
# head and its 8 query heads (one CU, 1x8x1, head dim 256), as Qwen3.6's
# attention test: attn_qk_blk_sel scores each 16-key block with the keys of
# the dropped pools masked (sel[p] == 0: keys 4 p .. 4 p + 3), and
# attn_kv_blk_sel accumulates the values (a block of dropped pools only comes
# as zeros; the kv core needs no selection). Against a softmax over the
# selected keys.
import argparse
import os
import tempfile

import filelock
import numpy as np
from ml_dtypes import bfloat16

import common
import qwen4_35b_a3b_q4nx_weights as W
from air import api as air
from air.api import bf16, f32, i32, ui8
from air.backend.xrt import XRTBackend

# a check's bound on the relative L2 error
TOL = 0.08

DH, QH = W.DH, W.NQ // W.NKV
S_BLK = ((QH * 16 + 16 + 63) // 64) * 64
BLK = 16 * DH


def build_module(nb, L):
    qk = air.extern("attn_qk_blk_sel", link_with="attn_qk.o", scalars=[i32, i32])
    kv = air.extern("attn_kv_blk_sel", link_with="attn_kv_sel.o", scalars=[i32, i32])
    fin = air.extern("attn_kv_fin", link_with="attn_kv_sel.o")
    Q = air.tensor([QH * DH], bf16)
    K = air.tensor([nb, BLK], bf16)
    V = air.tensor([nb, BLK], bf16)
    SEL = air.tensor([4 * nb], ui8)
    O = air.tensor([QH * DH], bf16)
    # sel, q, then the k blocks, on the qk core's inbound flows
    names = ("QKIn", "VIn", "OOut", "SelQ")
    qk_in, v_in, o_out, sel_q = (air.channel(n) for n in names)
    q_in = k_in = qk_in

    with air.launch(name="attn") as launch:

        @launch.body
        def _():
            # in the order the cores take them: a shim channel may carry several
            sel_q.put(SEL)
            q_in.put(Q)
            k_in.put(K)
            v_in.put(V)
            o_out.get(O)
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    s = air.alloc([S_BLK], bf16, scope=seg.shared())
                    with air.herd([range(1)], name="qk", shape=(1,), at=(3, 2)) as hq:

                        @hq.body
                        def _(tx):
                            p = hq.private()
                            q = air.alloc([QH * DH], bf16, scope=p)
                            kb = air.alloc([BLK], bf16, scope=p)
                            m = air.alloc([16], bf16, scope=p)
                            cc = air.alloc([8], f32, scope=p)
                            sl = air.alloc([4 * nb], ui8, scope=p)
                            sel_q.get(sl)
                            q_in.get(q)
                            for b in air.sequential(0, nb):
                                k_in.get(kb)
                                qk(q, kb, m, cc, sl, s, b, L)

                    with air.herd([range(1)], name="kv", shape=(1,), at=(3, 3)) as hk:

                        @hk.body
                        def _(tx):
                            p = hk.private()
                            vb = air.alloc([BLK], bf16, scope=p)
                            y = air.alloc([QH * DH], f32, scope=p)
                            l = air.alloc([16], f32, scope=p)
                            o = air.alloc([QH * DH], bf16, scope=p)
                            for b in air.sequential(0, nb):
                                v_in.get(vb)
                                kv(s, vb, y, l, b, L)
                            fin(y, l, o)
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


def selection(L, rng, kind):
    """sel [4 nb] for a query at position L - 1: as idx_select leaves it."""
    nb = -(-L // 16)
    nv = L // 4  # complete pools
    sel = np.ones(4 * nb, np.uint8)
    if kind == "topk":  # 512 of the nv complete pools
        sel[:nv] = 0
        sel[rng.choice(nv, 512, replace=False)] = 1
    elif kind == "first":  # the first block's pools dropped, the rest kept
        sel[:4] = 0
    elif kind == "half":  # a random half, blocks partly and wholly dropped
        sel[:nv] = rng.integers(0, 2, nv)
    return sel


CASES = (("all", 100), ("topk", 2100), ("first", 2100), ("half", 777))

if __name__ == "__main__":
    common.compile_kernel("attn_qk", engine=True)
    common.compile_kernel("attn_kv_sel", engine=True)
    rng = np.random.default_rng(0)
    ok = True
    for kind, L in CASES:
        nb = -(-L // 16)
        q = rng.standard_normal((QH, DH)).astype(bfloat16)
        k = np.zeros((nb * 16, DH), bfloat16)
        v = np.zeros((nb * 16, DH), bfloat16)
        k[:L] = rng.standard_normal((L, DH))
        v[:L] = rng.standard_normal((L, DH))
        sel = selection(L, rng, kind)
        be = XRTBackend(instance_name="attn")
        art = be.compile(build_module(nb, L))
        with filelock.FileLock(os.path.join(tempfile.gettempdir(), "npu.lock")):
            run = be.load(art)
            qp, kp, vp = pack(q, k, v)
            out = run(qp, kp, vp, sel, np.zeros(QH * DH, bfloat16))[4]
            be.unload()
        o = out.reshape(DH // 8, QH, 8).transpose(1, 0, 2).reshape(QH, DH)
        keep = np.repeat(sel, 4)[:L].astype(bool)
        s = q.astype(np.float64) @ k[:L][keep].astype(np.float64).T * W.DH**-0.5
        p = np.exp(s - s.max(1, keepdims=True))
        want = (p / p.sum(1, keepdims=True)) @ v[:L][keep].astype(np.float64)
        c, l2, e = common.compare(o, want)
        good = c > 0.999 and l2 < TOL
        ok &= good
        print(
            f"{kind} L={L} ({int(keep.sum())} keys): corr {c:.6f} rel L2 {l2:.2e}"
            f" max rel err {e:.2e} {'ok' if good else 'BAD'}"
        )
    print("PASS!" if ok else "failed.")
    raise SystemExit(0 if ok else 1)

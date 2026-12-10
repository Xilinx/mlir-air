# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# The sparse-attention indexer's kernels (kernels/indexer.cc), one core each,
# on a full-attention layer's indexer norms: pooling four raw keys
# (idx_pool), the query heads (idx_q), the scores of NV pools (idx_score) and
# the top-512 selection (idx_select), against float64 on the same inputs.
# The raw keys and the query projection are the host's products rounded to
# bf16, as the GEMV array hands them over.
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

DH, NH, HALF = W.IDX_DH, W.IDX_NH, 32
NP = 4  # pools to make
KW = DH + 2 * HALF  # [norm | cos | sin]


def build_module(nv):
    nb = -(-nv // 16)
    n = nb * 16
    k = lambda f, s=(): air.extern(
        f, link_with="indexer.o", scalars=list(s)
    )  # noqa: E731
    pool, qk, score, select = (
        k("idx_pool"),
        k("idx_q"),
        k("idx_score", [i32]),
        k("idx_select", [i32, i32]),
    )
    # f32 in: the pool cases' raw keys, their kw, then qw, q, the pools, s
    FI = air.tensor([NP * 4 * DH + NP * KW + KW + NH * DH + n * DH + n], f32)
    QR = air.tensor([NH * DH], bf16)
    FO = air.tensor([NP * DH + NH * DH + n], f32)
    SO = air.tensor([n], ui8)
    names = "PoolIn KwIn PoolOut QwIn QrIn QOut ScQIn ScPIn ScOut SelIn SelOut".split()
    ch = {c: air.channel(c) for c in names}

    with air.launch(name="idx") as launch:

        @launch.body
        def _():
            o = 0
            for c, sz in (
                ("PoolIn", NP * 4 * DH),
                ("KwIn", NP * KW),
                ("QwIn", KW),
                ("ScQIn", NH * DH),
                ("ScPIn", n * DH),
                ("SelIn", n),
            ):
                ch[c].put(FI[o : o + sz])
                o += sz
            ch["QrIn"].put(QR)
            o = 0
            for c, sz in (("PoolOut", NP * DH), ("QOut", NH * DH), ("ScOut", n)):
                ch[c].get(FO[o : o + sz])
                o += sz
            ch["SelOut"].get(SO)
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    with air.herd([range(1)], name="h_pool", shape=(1,)) as he:

                        @he.body
                        def _(tx):
                            p = he.private()
                            # every raw-key set first, then each case's kw
                            raw = [air.alloc([4 * DH], f32, scope=p) for _ in range(NP)]
                            kw = air.alloc([KW], f32, scope=p)
                            bo = [air.alloc([DH], f32, scope=p) for _ in range(NP)]
                            for j in range(NP):
                                ch["PoolIn"].get(raw[j])
                            for j in range(NP):
                                ch["KwIn"].get(kw)
                                pool(bo[j], raw[j], kw)
                                ch["PoolOut"].put(bo[j])

                    with air.herd([range(1)], name="h_q", shape=(1,)) as he:

                        @he.body
                        def _(tx):
                            p = he.private()
                            qr = air.alloc([NH * DH], bf16, scope=p)
                            qw = air.alloc([KW], f32, scope=p)
                            q = air.alloc([NH * DH], f32, scope=p)
                            ch["QrIn"].get(qr)
                            ch["QwIn"].get(qw)
                            qk(q, qr, qw)
                            ch["QOut"].put(q)

                    with air.herd([range(1)], name="h_score", shape=(1,)) as he:

                        @he.body
                        def _(tx):
                            p = he.private()
                            q = air.alloc([NH * DH], f32, scope=p)
                            pb = air.alloc([16 * DH], f32, scope=p)
                            s = air.alloc([n], f32, scope=p)
                            ch["ScQIn"].get(q)
                            for b in air.sequential(0, nb):
                                ch["ScPIn"].get(pb)
                                score(s, q, pb, b)
                            ch["ScOut"].put(s)

                    with air.herd([range(1)], name="h_sel", shape=(1,)) as he:

                        @he.body
                        def _(tx):
                            p = he.private()
                            s = air.alloc([n], f32, scope=p)
                            sel = air.alloc([n], ui8, scope=p)
                            ch["SelIn"].get(s)
                            select(sel, s, nv, n)
                            ch["SelOut"].put(sel)

    return launch.build(target="npu2")


def rms(a):
    return a / np.sqrt((a * a).mean(-1, keepdims=True) + W.EPS)


def rope(x, pos):
    inv = 1.0 / (W.THETA ** (np.arange(0, 64, 2) / 64))
    f = pos * inv
    c, s = np.cos(f), np.sin(f)
    y = x.copy()
    y[..., :HALF] = x[..., :HALF] * c - x[..., HALF:64] * s
    y[..., HALF:64] = x[..., HALF:64] * c + x[..., :HALF] * s
    return y, np.concatenate([c, s]).astype(np.float32)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=3)
    ap.add_argument(
        "--nv", type=int, default=800, help="complete pools (> 512: a selection)"
    )
    a = ap.parse_args()
    common.compile_kernel("indexer")
    w = W.Qwen4Q4nx()
    iq_w, ik_w, iqn, ikn = (t.astype(np.float64) for t in w.indexer(a.layer))
    rng = np.random.default_rng(0)
    nb = -(-a.nv // 16)
    n = nb * 16
    # pools from raw keys of random inputs
    xs = rng.standard_normal((NP * 4, W.D))
    raw = (xs @ ik_w.T).astype(bfloat16).astype(np.float32).reshape(NP, 4, DH)
    kws, pwant = [], []
    for j in range(NP):
        pos = 4 * (100 + 37 * j)
        want, cs = rope(rms(raw[j].astype(np.float64).mean(0)) * ikn, pos)
        kws.append(np.concatenate([ikn.astype(np.float32), cs]))
        pwant.append(want)
    # the query heads at position P
    P = 4 * a.nv + 2
    qr = (rng.standard_normal(W.D) @ iq_w.T).astype(bfloat16)
    qwant, qcs = rope(rms(qr.astype(np.float64).reshape(NH, DH)) * iqn, P)
    qw = np.concatenate([iqn.astype(np.float32), qcs])
    # scores of n pools (past nv: padding) and the selection
    pools = np.zeros((n, DH), np.float32)
    pools[: a.nv] = rms(rng.standard_normal((a.nv, DH))) * ikn
    q32 = qwant.astype(np.float32)
    swant = np.maximum(q32.astype(np.float64) @ pools.astype(np.float64).T, 0).sum(
        0
    ) / np.sqrt(DH)
    s_in = swant.astype(np.float32)
    s_in[a.nv :] = 0
    order = np.argsort(-s_in[: a.nv], kind="stable")
    selwant = np.ones(n, np.uint8)
    if a.nv > 512:
        selwant[: a.nv] = 0
        selwant[order[:512]] = 1
    fi = np.concatenate(
        [raw.ravel(), np.concatenate(kws), qw, q32.ravel(), pools.ravel(), s_in]
    )
    be = XRTBackend(instance_name="idx")
    art = be.compile(build_module(a.nv))
    with filelock.FileLock(os.path.join(tempfile.gettempdir(), "npu.lock")):
        run = be.load(art)
        got = run(
            fi, qr, np.zeros(NP * DH + NH * DH + n, np.float32), np.zeros(n, np.uint8)
        )
        be.unload()
    fo, so = got[2], got[3]
    ok = common.check("pool", fo[: NP * DH], np.ravel(pwant), atol=1e-3)
    ok &= common.check("q", fo[NP * DH : NP * DH + NH * DH], qwant.ravel(), atol=1e-3)
    ok &= common.check(
        "score", fo[NP * DH + NH * DH :][: a.nv], swant[: a.nv], atol=1e-3
    )
    same = bool((so == selwant).all())
    print(
        f"select: {int(so[: a.nv].sum())} of {a.nv} pools, {'same set' if same else 'DIFFERENT'}"
        f" ({int((so != selwant).sum())} differ)"
    )
    ok &= same
    print("PASS!" if ok else "failed.")
    raise SystemExit(0 if ok else 1)

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# The sparse-attention indexer's kernels (kernels/indexer.cc), one core each,
# on a full-attention layer's indexer norms: pooling four raw keys
# (idx_pool), the query heads (idx_q), the scores of NV pools (idx_score) and
# the top-512 selection (idx_select), against float64 on the same inputs.
# The raw keys and the query projection are the host's products rounded to
# bf16, as the GEMV array hands them over. The decode wave's indexer core
# completes the pool of a token at a pool's fourth key itself (idx_pool_cur,
# its three earlier keys from the host's weight block) and scores it in its
# block (idx_score_blk): checked at L = LC, past the dense range.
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
LC = 4 * (512 + 6)  # completes pool 517 (block 16, row 5)
NSC = 32 * ((LC // 4 - 1) // 32 + 1)  # the scores up to that pool's block


def build_module(nv):
    nb = -(-nv // 16)
    n = nb * 16
    k = lambda f, s=(): air.extern(
        f, link_with="indexer.o", scalars=list(s)
    )  # noqa: E731
    pool, qk, score, select, cur_k, score_blk = (
        k("idx_pool"),
        k("idx_q"),
        k("idx_score", [i32]),
        k("idx_select", [i32, i32]),
        k("idx_pool_cur", [i32]),
        k("idx_score_blk", [i32, i32]),
    )
    # f32 in: the pool cases' raw keys, their kw, then qw, q, the pools, s,
    # then the completing token's weight block and its pool block
    FI = air.tensor(
        [NP * 4 * DH + NP * KW + KW + NH * DH + n * DH + n + 7 * DH + 32 * DH], f32
    )
    QR = air.tensor([NH * DH], bf16)
    FO = air.tensor([NP * DH + NH * DH + n + DH + NSC], f32)
    # the selection of the given scores, then of the device's own
    SO = air.tensor([2 * n], ui8)
    U = air.tensor([DH], bf16)  # the completing token's raw key
    names = "PoolIn KwIn PoolOut QwIn QrIn QOut ScQIn ScPIn ScOut ScSel SelIn SelOut"
    names += " CurW CurU CurQ CurP CurOut CurSc"
    names = names.split()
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
                ("CurW", 7 * DH),
                ("CurP", 32 * DH),
            ):
                ch[c].put(FI[o : o + sz])
                o += sz
            oq = NP * 4 * DH + NP * KW + KW  # q32, as ScQIn's
            ch["CurQ"].put(FI[oq : oq + NH * DH])
            ch["QrIn"].put(QR)
            ch["CurU"].put(U)
            o = 0
            for c, sz in (
                ("PoolOut", NP * DH),
                ("QOut", NH * DH),
                ("ScOut", n),
                ("CurOut", DH),
                ("CurSc", NSC),
            ):
                ch[c].get(FO[o : o + sz])
                o += sz
            ch["SelOut"].get(SO[0:n])
            ch["ScSel"].get(SO[n : 2 * n])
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
                            sel = air.alloc([n], ui8, scope=p)
                            for b in air.sequential(0, nb):
                                ch["ScPIn"].get(pb)
                                score(s, q, pb, b)
                            ch["ScOut"].put(s)
                            select(sel, s, nv, n)
                            ch["ScSel"].put(sel)

                    with air.herd([range(1)], name="h_sel", shape=(1,)) as he:

                        @he.body
                        def _(tx):
                            p = he.private()
                            s = air.alloc([n], f32, scope=p)
                            sel = air.alloc([n], ui8, scope=p)
                            ch["SelIn"].get(s)
                            select(sel, s, nv, n)
                            ch["SelOut"].put(sel)

                    with air.herd([range(1)], name="h_cur", shape=(1,)) as he:

                        @he.body
                        def _(tx):
                            p = he.private()
                            w = air.alloc([7 * DH], f32, scope=p)
                            u = air.alloc([DH], bf16, scope=p)
                            q = air.alloc([NH * DH], f32, scope=p)
                            cur = air.alloc([DH], f32, scope=p)
                            pb = air.alloc([32 * DH], f32, scope=p)
                            s = air.alloc([NSC], f32, scope=p)
                            ch["CurW"].get(w)
                            ch["CurU"].get(u)
                            ch["CurQ"].get(q)
                            ch["CurP"].get(pb)
                            cur_k(cur, w, u, LC)
                            ch["CurOut"].put(cur)
                            score_blk(s, q, cur, pb, (LC // 4 - 1) // 32, LC)
                            ch["CurSc"].put(s)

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
    if a.nv > 512:
        # pools at the top-512 cutoff: copies of the cutoff pool scaled by
        # 1 +- 1e-4 and 3e-4 (its score scales with it), far closer than bf16
        # products resolve, and two exact copies, one on each side of it
        # (ties go to the lower pool)
        sc = np.maximum(q32.astype(np.float64) @ pools[: a.nv].T, 0).sum(0)
        rank = np.argsort(-sc, kind="stable")
        cut = int(rank[511])
        below = [int(i) for i in rank[512:]]
        for f in (1 + 3e-4, 1 - 3e-4, 1 + 1e-4, 1 - 1e-4):
            pools[below.pop(0)] = pools[cut] * np.float32(f)
        pools[next(i for i in below if i < cut)] = pools[cut]
        pools[next(i for i in below if i > cut)] = pools[cut]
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
    # the completing token: its pool's three earlier raw keys in the weight
    # block, its own key u; its pool block holds other pools and a stale slot
    bc = LC // 4 - 1
    # keys whose pool the query scores above 0, so that its score tells the
    # completed record from the slot's zeros
    while True:
        raw_c = (rng.standard_normal((4, W.D)) @ ik_w.T).astype(bfloat16)
        cwant, ccs = rope(rms(raw_c.astype(np.float64).mean(0)) * ikn, LC - 4)
        if np.maximum(q32.astype(np.float64) @ cwant, 0).sum() > 1.0:
            break
    wblk = np.zeros((7, DH), np.float32)
    wblk[2:5] = raw_c[:3].astype(np.float32)
    wblk[5] = ikn
    wblk[6, :64] = ccs
    pblk = (rms(rng.standard_normal((32, DH))) * ikn).astype(np.float32)
    pblk[bc % 32] = 0  # the slot the host has not filled yet
    pblk_want = pblk.astype(np.float64)
    pblk_want[bc % 32] = cwant
    scw = np.maximum(q32.astype(np.float64) @ pblk_want.T, 0).sum(0) / np.sqrt(DH)
    fi = np.concatenate(
        [raw.ravel(), np.concatenate(kws), qw, q32.ravel(), pools.ravel(), s_in]
        + [wblk.ravel(), pblk.ravel()]
    )
    be = XRTBackend(instance_name="idx")
    art = be.compile(build_module(a.nv))
    with filelock.FileLock(os.path.join(tempfile.gettempdir(), "npu.lock")):
        run = be.load(art)
        got = run(
            fi,
            qr,
            np.zeros(NP * DH + NH * DH + n + DH + NSC, np.float32),
            np.zeros(2 * n, np.uint8),
            raw_c[3],
        )
        be.unload()
    fo, so, own = got[2], got[3][:n], got[3][n:]
    ok = common.check("pool", fo[: NP * DH], np.ravel(pwant), atol=1e-3)
    ok &= common.check("q", fo[NP * DH : NP * DH + NH * DH], qwant.ravel(), atol=1e-3)
    ok &= common.check(
        "score", fo[NP * DH + NH * DH :][: a.nv], swant[: a.nv], atol=1e-3
    )
    oc = NP * DH + NH * DH + n
    ok &= common.check("completed pool", fo[oc : oc + DH], cwant, atol=1e-3)
    ok &= common.check(
        "its block's scores", fo[oc + DH :][32 * (bc // 32) :][:32], scw, atol=1e-3
    )
    same = bool((so == selwant).all())
    print(
        f"select: {int(so[: a.nv].sum())} of {a.nv} pools, {'same set' if same else 'DIFFERENT'}"
        f" ({int((so != selwant).sum())} differ)"
    )
    ok &= same
    same = bool((own == selwant).all())
    print(
        f"select on its own scores: {'same set' if same else 'DIFFERENT'}"
        f" ({int((own != selwant).sum())} differ)"
    )
    ok &= same
    print("PASS!" if ok else "failed.")
    raise SystemExit(0 if ok else 1)

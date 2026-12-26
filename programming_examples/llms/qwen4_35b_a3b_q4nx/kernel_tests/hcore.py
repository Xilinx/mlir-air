# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# The HC core's kernels (hc_core.py) on one core, through one mixer, a
# sublayer's combine and the n-gram block, as the decode wave runs them: the
# streams in; xn two streams to a buffer; the inject dots; the down
# projection's two rounds summed and its SiLU; the 16 mix rounds (the up projection's gates) with the
# inject sums; the shared-gate logit; a dense output's 4 rounds and two
# routed-expert row groups combined; then the n-gram block's gates and
# chunks. The rounds are the host's products rounded to bf16, as the GEMV
# array hands them over; against float64.
import argparse
import os
import sys
import tempfile
from pathlib import Path

import filelock
import numpy as np
from ml_dtypes import bfloat16

import common
import qwen4_35b_a3b_q4nx_weights as W

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hc_host as H  # noqa: E402
import hc_core as HK  # noqa: E402
from air import api as air  # noqa: E402
from air.api import bf16, f32  # noqa: E402
from air.backend.xrt import XRTBackend  # noqa: E402

D, HC, REC, DQ = W.D, W.HC, H.REC, 2 * W.D
N_EXP_RG = 2  # routed-expert row groups to combine
N_FREC = HC + H.N_MIX + H.N_PLE  # the streams, the mixer's, the n-gram block's
N_BREC = 2 + H.ROUNDS + 4 + N_EXP_RG  # down's two, the gates, a dense output, experts


def build_module():
    FI = air.tensor([N_FREC * REC], f32)
    BI = air.tensor([N_BREC * 512], bf16)
    BO = air.tensor([5 * DQ], bf16)  # xn x 2, the SiLU, x, the logit
    FO = air.tensor([2 * HC * D], f32)  # res after the combines, after PLE
    f_in, b_in, b_out, f_out = (air.channel(n) for n in ("FIn", "BIn", "BOut", "FOut"))

    with air.launch(name="hcore") as launch:

        @launch.body
        def _():
            f_in.put(FI)
            b_in.put(BI)
            b_out.get(BO)
            f_out.get(FO)
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    with air.herd(
                        [range(1)],
                        name="hc",
                        shape=(1,),
                        rounding_mode="to_nearest_even",
                        stack_size=HK.STACK_SIZE,
                    ) as he:

                        @he.body
                        def _(tx):
                            p = he.private()
                            res = air.alloc([HC * D], f32, scope=p)
                            rec = air.alloc([REC], f32, scope=p)
                            u = air.alloc([512], bf16, scope=p)
                            ob = air.alloc([DQ], bf16, scope=p)
                            lo = air.alloc([256], f32, scope=p)
                            st = air.alloc([16], f32, scope=p)
                            sc = HK.Scratch(p)
                            for s in air.sequential(0, HC):
                                f_in.get(rec)
                                HK.hc_load(res, rec, s, sc)
                            for pp in air.sequential(0, HC // 2):
                                for q in range(2):
                                    f_in.get(rec)
                                    HK.hc_norm(ob, res, rec, st, pp * 2 + q, sc)
                                b_out.put(ob)
                            for s in air.sequential(0, HC // 2):
                                b_in.get(u)
                                HK.hc_down_acc(ob, u, lo, s, sc)
                            b_out.put(ob)
                            for r4 in air.sequential(0, H.N_MXR):
                                f_in.get(rec)
                                for q in air.sequential(0, H.MIX_PER_REC):
                                    b_in.get(u)
                                    HK.hc_mix(
                                        ob, u, res, rec, st, r4 * H.MIX_PER_REC + q, sc
                                    )
                            b_out.put(ob)
                            f_in.get(rec)
                            HK.hc_sgate(ob, rec, sc)
                            b_out.put(ob)
                            for j in air.sequential(0, H.N_INJ):
                                f_in.get(rec)
                                HK.hc_inject(res, rec, st, j, sc)
                            for r in air.sequential(0, 4):
                                b_in.get(u)
                                HK.hc_combine(res, u, st, r, sc)
                            for rg in air.sequential(0, N_EXP_RG):
                                b_in.get(u)
                                HK.hc_combine_experts(res, u, st, rg, sc)
                            f_out.put(res)
                            for i in air.sequential(0, H.N_PLE):
                                f_in.get(rec)
                                HK.ple_step(res, rec, st, i, sc)
                            f_out.put(res)

    return launch.build(target="npu2")


def sig(v):
    return 1 / (1 + np.exp(-v))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=W.PLE_LAYER)
    ap.add_argument("--mixer", default="hc_ffn", choices=["hc_attn", "hc_ffn"])
    ap.add_argument("--pos", type=int, default=20)
    a = ap.parse_args()
    w = W.Qwen4Q4nx()
    norm, down, up, inject = (t.astype(np.float64) for t in w.mixer(a.layer, a.mixer))
    wsg = w.router(a.layer)[1].astype(np.float64)
    rng = np.random.default_rng(0)
    e = w.embed(rng.integers(0, W.VOCAB, HC)).astype(np.float64)
    res = (e * rng.uniform(5, 40, (HC, 1)) + rng.standard_normal((HC, D))).astype(
        np.float32
    )
    r64 = res.astype(np.float64)
    xn = H.rms(r64) * norm.reshape(HC, D)

    # the down projection's two rounds as the array sends them (hc_host.mixer_units):
    # group g of round s = rows 128 (g // 2) .. on stream 2 s + g % 2 alone, rounded
    def part(s, g):
        r, k = 128 * (g // 2), 2 * s + g % 2
        return (down[r : r + 128, k * D : (k + 1) * D] @ xn[k] / HC).astype(bfloat16)

    halves = [np.concatenate([part(s, g) for g in range(4)]) for s in range(2)]
    lo = sum(h.astype(np.float64).reshape(2, 2, 128).sum(1).ravel() for h in halves)
    s_want = lo * sig(lo)
    gate = (up @ s_want.astype(bfloat16).astype(np.float64)).astype(bfloat16)
    x_want = (xn * sig(gate.astype(np.float64).reshape(HC, D))).mean(0)
    inj = 2 * sig(inject @ xn.ravel() / HC)
    logit = float(x_want.astype(bfloat16).astype(np.float64) @ wsg)
    out = (rng.standard_normal(D) * 3).astype(bfloat16)
    exps = (rng.standard_normal((N_EXP_RG, 512)) * 2).astype(bfloat16)
    res2 = r64 + inj[:, None] * out.astype(np.float64)[None]
    for rg in range(N_EXP_RG):
        ysum = exps[rg].astype(np.float64).reshape(4, 128).sum(0)
        res2[:, 128 * rg : 128 * (rg + 1)] += inj[:, None] * ysum[None]
    # the up projection's rounds as the array sends them: sigmoid(gate) (gemv.q8h_step_sig)
    sg = sig(gate.astype(np.float64)).astype(bfloat16)
    g_rounds = (
        sg.reshape(HC, H.ROUNDS, H.COLS).transpose(1, 0, 2).reshape(H.ROUNDS, 512)
    )
    ple = H.Ple(w)
    toks = [int(t) for t in rng.integers(1000, 100000, a.pos + 1)]
    for t in toks[:-1]:  # a history from random layer inputs
        ple.records(t)
        ple.advance(rng.standard_normal((HC, D)) * 10)
    prec = ple.records(toks[-1])
    # float64 n-gram block on the combined streams (forward.cpp ple_block)
    key, value, conv, nk, nq, nc = (t.astype(np.float64) for t in w.ple(W.PLE_LAYER))
    emb = w.ngram.embed(toks, a.pos, 1)[0].astype(np.float64)
    kq = H.rms((key @ emb).reshape(HC, D)) * nk.reshape(HC, D)
    qq = H.rms(res2) * nq.reshape(HC, D)
    sc = (kq * qq).sum(-1) / np.sqrt(D)
    g = sig(np.sign(sc) * np.sqrt(np.maximum(np.abs(sc), 1e-6)))
    gated = (value @ emb)[None] * g[:, None]
    n = H.rms(gated) * nc.reshape(HC, D)
    hist = ple.hist.astype(np.float64)
    acc = conv[:, 3].reshape(HC, D) * n + sum(
        conv[:, j].reshape(HC, D) * hist[3 * j].reshape(HC, D) for j in range(3)
    )
    res3 = res2 + gated + acc * sig(acc)

    fi = np.concatenate(
        [
            H.stream_records(res).ravel(),
            H.mixer_records(norm, inject, wsg).ravel(),
            prec.ravel(),
        ]
    ).astype(np.float32)
    bi = np.concatenate([*halves, g_rounds.ravel(), out, exps.ravel()])
    be = XRTBackend(instance_name="hcore")
    art = be.compile(build_module())
    with filelock.FileLock(os.path.join(tempfile.gettempdir(), "npu.lock")):
        run = be.load(art)
        got = run(fi, bi, np.zeros(5 * DQ, bfloat16), np.zeros(2 * HC * D, np.float32))
        be.unload()
    bo, fo = got[2].reshape(5, DQ), got[3]
    ok = common.check("xn", bo[:2].ravel(), xn.ravel(), atol=1e-2)
    ok &= common.check("silu", bo[2, : W.HC_RANK], s_want, atol=1e-2)
    ok &= common.check("x", bo[3, :D], x_want, atol=1e-2)
    ok &= common.check("logit", [float(bo[4, 0])], [logit], atol=2e-2)
    ok &= common.check(
        "combine", fo[: HC * D].reshape(HC, D) - res, res2 - r64, atol=1e-2
    )
    ok &= common.check(
        "ple",
        fo[HC * D :].reshape(HC, D) - fo[: HC * D].reshape(HC, D),
        res3 - res2,
        atol=1e-2,
    )
    print("PASS!" if ok else "failed.")
    raise SystemExit(0 if ok else 1)

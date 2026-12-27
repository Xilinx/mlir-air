# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# One hyper-connection mixer of the decode wave, alone, on its cores, NL
# times in runtime loops as the wave runs its layers: the streams and the
# mixer's records from the host through memtile 5 to the HC core (2, 2); the
# streams' xn two to a buffer through the assemble memtile to the GEMV array
# (the down projection a pair of streams a round, a stream a column, the HC
# core summing the partials), the SiLU the same way to the up projection; the mixed x through the assemble
# memtile to the array's qkv projection, whose rounds go to a sink core
# (2, 3), and a second time on to the host. The HC core sends all of it in
# one buffer, as the decode wave does. Against float64 on layer 0's hc_attn
# weights.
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
import gemv  # noqa: E402
import hc_host as H  # noqa: E402
import hc_core as HK  # noqa: E402
import qwen4_35b_a3b_q4nx_decode as Q  # noqa: E402
from air import api as air  # noqa: E402
from air.api import bf16, f32, ui8  # noqa: E402
from air.backend.xrt import XRTBackend  # noqa: E402
from air_examples.llms.shared.decode.array import MvmArray, Phase  # noqa: E402

R, BB, NCOL, D, HC = Q.R, Q.BB, Q.NCOL, Q.D, Q.HC
HCC, SINK = 0, 1
N_REC = HC + H.N_MIX
NL = 2
UNITS = 2 * Q.RG_HD * Q.NU_HD + Q.RG_HU * Q.NU_HU + Q.RG_QKV * Q.NU_X


def build_module():
    q8, flush = gemv.q8h_step, gemv.flush
    q8p, q8sig = gemv.q8h_step_p, gemv.q8h_step_sig
    arr = MvmArray(
        row_block=32,
        block_bytes=BB,
        assemble_col=Q.ASM,
        acc_words=64,
        columns=Q.COLUMNS,
        shared_x=True,
        **gemv.ARRAY,
    )
    REC = air.tensor([NL, N_REC, H.REC], f32)
    WQ = air.tensor([NCOL, UNITS, R, BB], ui8)
    Y = air.tensor([NL, Q.RG_QKV, 512], bf16)
    XO = air.tensor([NL, D], bf16)
    ch = air.channel
    m_in, to_hc, xn_ch, out_ch, y_out = (
        ch(n) for n in ("MIn", "ToHc", "XN", "Out", "YOut")
    )
    arr.channels(n_dests=2)

    with air.launch(name="hcs") as launch:

        @launch.body
        def _():
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    m_in.put(REC)
                    out_ch.get(XO)
                    y_out.get(Y)
                    for _ in range(NL):
                        arr.put_weights(lambda i, h: [WQ[i, :, 2 * h : 2 * h + 2, :]])
                    l2 = lambda shape, col, dt=bf16: air.alloc(  # noqa: E731
                        shape, dt, scope=seg.private(), column=col
                    )
                    rec5 = l2([H.REC], 5, f32)
                    for _j in air.sequential(0, NL):
                        for _r in air.sequential(0, N_REC):
                            m_in.get(rec5)
                            to_hc.put(rec5)
                    # as Qwen3.6's assemble memtile: a layer's fills listed,
                    # then its broadcasts, no inner loops (a memtile loop over
                    # one buffer is rewritten into a rotation of buffers)
                    xnb, sb, xb, xob = (l2([Q.DQ], Q.ASM) for _ in range(4))
                    for _j in air.sequential(0, NL):
                        for _s in range(HC // 2):
                            xn_ch.get(xnb)
                        xn_ch.get(sb)
                        xn_ch.get(xb)
                        xn_ch.get(xob)
                        arr.broadcast(lambda i: [xnb] * (HC // 2) + [sb, xb])
                        out_ch.put(xob[0:D])
                    arr.gather(seg, NL * (2 * Q.RG_HD + Q.RG_HU + Q.RG_QKV))
                    arr.feed(seg, NL * UNITS)

                    with air.herd(
                        [range(1)],
                        name="hc",
                        shape=(1,),
                        at=Q.HC_AT,
                        rounding_mode="to_nearest_even",
                        stack_size=HK.STACK_SIZE,
                    ) as h:

                        @h.body
                        def _(tx):
                            p = h.private()
                            res = air.alloc([HC * D], f32, scope=p)
                            rec = air.alloc([H.REC], f32, scope=p)
                            u = air.alloc([arr.round], bf16, scope=p)
                            ob = air.alloc([Q.DQ], bf16, scope=p)
                            st = air.alloc([16], f32, scope=p)
                            lo = air.alloc([256], f32, scope=p)
                            sc = HK.Scratch(p)
                            for _j in air.sequential(0, NL):
                                for s in air.sequential(0, HC):
                                    to_hc.get(rec)
                                    HK.hc_load(res, rec, s, sc)
                                for pp in air.sequential(0, HC // 2):
                                    for q in range(2):
                                        to_hc.get(rec)
                                        HK.hc_norm(ob, res, rec, st, pp * 2 + q, sc)
                                    xn_ch.put(ob)
                                for s in air.sequential(0, HC // 2):
                                    arr.out_y.get(u, indices=[0, HCC])
                                    HK.hc_down_acc(ob, u, lo, s, sc)
                                xn_ch.put(ob)
                                for r4 in air.sequential(0, H.N_MXR):
                                    to_hc.get(rec)
                                    for q in air.sequential(0, H.MIX_PER_REC):
                                        arr.out_y.get(u, indices=[0, HCC])
                                        HK.hc_mix(
                                            ob,
                                            u,
                                            res,
                                            rec,
                                            st,
                                            r4 * H.MIX_PER_REC + q,
                                            sc,
                                        )
                                xn_ch.put(ob)
                                xn_ch.put(ob)
                                # the gate-weight record (zeros here), then the inject dots
                                to_hc.get(rec)
                                for j in air.sequential(0, H.N_INJ):
                                    to_hc.get(rec)
                                    HK.hc_inject(res, rec, st, j, sc)

                    with air.herd([range(1)], name="sink", shape=(1,), at=(2, 3)) as h:

                        @h.body
                        def _(tx):
                            u = air.alloc([arr.round], bf16, scope=h.private())
                            for _r in air.sequential(0, NL * Q.RG_QKV):
                                arr.out_y.get(u, indices=[0, SINK])
                                y_out.put(u)

                    def phases(j):
                        for _h in range(HC // 2):
                            yield Phase(
                                Q.DQ, Q.RG_HD * Q.NU_HD // 2, Q.NU_HD, q8p, HCC, col_x=1
                            )
                        yield Phase(Q.DQ, Q.RG_HU * Q.NU_HU // 2, Q.NU_HU, q8sig, HCC)
                        yield Phase(Q.DQ, Q.RG_QKV * Q.NU_X // 2, Q.NU_X, q8, SINK)

                    arr.herd([Q.DQ], flush, phases, layers=NL)

    return launch.build(target="npu2")


def sig(v):
    return 1 / (1 + np.exp(-v))


if __name__ == "__main__":
    w = W.Qwen4Q4nx()
    norm, down, up, inject = (t.astype(np.float64) for t in w.mixer(0, "hc_attn"))
    hd, hu = H.mixer_units(w, 0, "hc_attn")
    qkv = w.q8_units(w.name(0, "linear_attn.qkv_proj.weight"))
    wq = np.concatenate([Q.phase_units(t) for t in (*hd, hu, qkv)], 1)
    rng = np.random.default_rng(0)
    e = w.embed(rng.integers(0, W.VOCAB, HC)).astype(np.float64)
    res = (e * rng.uniform(5, 40, (HC, 1)) + rng.standard_normal((HC, D))).astype(
        np.float32
    )
    xn = H.rms(res.astype(np.float64)) * norm.reshape(HC, D)
    lo = down @ xn.ravel() / HC
    gate = up @ (lo * sig(lo))
    x = (xn * sig(gate.reshape(HC, D))).mean(0)
    y = (
        w.dequant(w.name(0, "linear_attn.qkv_proj.weight"), W.QKV, D).astype(np.float64)
        @ x
    )
    # the streams, then the mixer's records
    recs = np.concatenate([H.stream_records(res), H.mixer_records(norm, inject)])
    be = XRTBackend(instance_name="hcs")
    art = be.compile(build_module())
    with filelock.FileLock(os.path.join(tempfile.gettempdir(), "npu.lock")):
        run = be.load(art)
        got = run(
            np.stack([recs] * NL),
            wq,
            np.zeros((NL, Q.RG_QKV, 512), bfloat16),
            np.zeros((NL, D), bfloat16),
        )
        be.unload()
    ok = True
    for j in range(NL):
        ok &= common.check(f"x {j}", got[3].reshape(NL, D)[j], x, atol=2e-2)
        ok &= common.check(f"qkv {j}", got[2].reshape(NL, -1)[j], y, atol=2e-2)
    print("PASS!" if ok else "failed.")
    raise SystemExit(0 if ok else 1)

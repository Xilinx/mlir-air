# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# The Hy-Memory router on one core, two ways:
#
#   --real   a layer's router weights against x, its bias block through
#            router_bias, then the top 8 by sigmoid + bias and their weights
#            (the decode's path), against the float32 host computation
#   default  router_sig.topk alone on random logits and biases scaled like
#            the model's, many trials, plus a dense layer's flag: the picks
#            must equal the float64 ones wherever the 8th and 9th selection
#            scores are apart by more than float32 noise, and the weights
#            match to 1e-5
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
import hy_memory_30b_a3b_q4nx_weights as W
from air import api as air
from air.api import bf16, f32, i8, i32
from air.backend.xrt import XRTBackend

# llms/ is imported as the air_examples package, not through sys.path
sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(Path(__file__).resolve().parents[3])
]
from air_examples.llms.shared.moe import router as MR  # noqa: E402
import router_sig as RS  # noqa: E402

E, D, RB, CB, K = W.N_EXPERTS, W.D, 32, 256, W.TOP_K
NRB, NCB = E // RB, D // CB
NL = 2 * E + 16  # logits | bias | flag


def bias_block(bias, dense=False):
    """A layer's bias block: [bias | flag | 0 ...] float32 in CB * RB bf16
    slots."""
    f = np.zeros(CB * RB // 2, np.float32)
    f[:E] = bias
    f[E] = 1.0 if dense else 0.0
    return f.view(bfloat16)


def build_topk(n):
    """n trials of router_sig.topk on host-given [logits | bias | flag]."""
    LG = air.tensor([n, NL], f32)
    IDX = air.tensor([n, 16], i32)
    SC = air.tensor([n, 16], f32)
    l_in, i_out, s_out = air.channel("LIn"), air.channel("IOut"), air.channel("SOut")
    with air.launch(name="router") as launch:

        @launch.body
        def _():
            l_in.put(LG)
            i_out.get(IDX)
            s_out.get(SC)
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    with air.herd(
                        [range(1)],
                        name="router",
                        shape=(1,),
                        rounding_mode="downward",
                        stack_size=RS.STACK_SIZE,
                    ) as h:

                        @h.body
                        def _(tx):
                            p = h.private()
                            lg = air.alloc([NL], f32, scope=p)
                            idx = air.alloc([16], i32, scope=p)
                            sc = air.alloc([16], f32, scope=p)
                            scr = RS.Scratch(p)
                            for _t in air.sequential(0, n):
                                l_in.get(lg)
                                RS.topk(lg, idx, sc, scr, 0, 0)
                                i_out.put(idx)
                                s_out.put(sc)

    return launch.build(target="npu2")


def build_real():
    Wt = air.tensor([NRB * NCB + 1, CB * RB], bf16)  # bias block, then router
    X = air.tensor([D], bf16)
    IDX = air.tensor([16], i32)
    SC = air.tensor([16], f32)
    w_in, x_in = air.channel("WIn"), air.channel("XIn")
    i_out, s_out = air.channel("IOut"), air.channel("SOut")
    with air.launch(name="router") as launch:

        @launch.body
        def _():
            x_in.put(X)
            w_in.put(Wt)
            i_out.get(IDX)
            s_out.get(SC)
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    with air.herd(
                        [range(1)],
                        name="router",
                        shape=(1,),
                        rounding_mode="downward",
                        stack_size=RS.STACK_SIZE,
                    ) as h:

                        @h.body
                        def _(tx):
                            p = h.private()
                            raw = air.alloc([2 * CB * RB], i8, scope=p)
                            w = raw.view_as(bf16, [CB * RB], vector=16)
                            x = air.alloc([D], bf16, scope=p, vector=16)
                            lg = air.alloc([NL], f32, scope=p, vector=16)
                            idx = air.alloc([16], i32, scope=p)
                            sc = air.alloc([16], f32, scope=p)
                            xs = air.alloc([16], bf16, scope=p, vector=16)
                            x_in.get(x)
                            w_in.get(raw)
                            RS.bias(raw, lg)
                            MR.router_zero(lg, E)
                            for rb in air.sequential(0, NRB):
                                for cb in air.sequential(0, NCB):
                                    w_in.get(raw)
                                    MR.router_mvm(w, x, lg, xs, rb, cb)
                            RS.topk(lg, idx, sc, RS.Scratch(p), 0, 0)
                            i_out.put(idx)
                            s_out.put(sc)

    return launch.build(target="npu2")


def router_blocks(router):
    """router [E, D] -> bf16 [NRB * NCB, 256 x 32 column-major]."""
    wr = router.reshape(NRB, RB, NCB, CB).transpose(0, 2, 3, 1)
    return np.ascontiguousarray(wr.astype(bfloat16)).reshape(NRB * NCB, CB * RB)


def want(z, bias):
    """(picks sorted by selection score, weights, gap between the 8th and 9th
    selection scores), float64."""
    s = 1 / (1 + np.exp(-z.astype(np.float64)))
    sel = s + bias
    order = np.argsort(-sel, kind="stable")
    top = order[:K]
    wts = s[top] / (s[top].sum() + 1e-20) * W.ROUTER_SCALE
    return top, wts, sel[order[K - 1]] - sel[order[K]]


def run(module, args, n_out):
    be = XRTBackend(instance_name="router")
    art = be.compile(module)
    with filelock.FileLock(os.path.join(tempfile.gettempdir(), "npu.lock")):
        r = be.load(art)(*args)
        be.unload()
    # the outputs come back flat
    return [np.asarray(o).reshape(a.shape) for o, a in zip(r[-n_out:], args[-n_out:])]


def check_picks(idx, sc, z, bias):
    top, wts, gap = want(z, bias)
    if not np.all(np.isfinite(sc[:K])):
        return False, False, np.inf
    got = dict(zip(idx[:K].tolist(), sc[:K].tolist()))
    ok_set = set(got) == set(top.tolist())
    # a tie below float32 resolution may go either way
    tie = gap < 1e-6
    werr = max(abs(got[e] - w) for e, w in zip(top.tolist(), wts)) if ok_set else np.inf
    return ok_set, tie, werr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--trials", type=int, default=64)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    if a.real:
        w = W.HyMemoryQ4nx()
        r, bias = w.router(a.layer)
        x = rng.standard_normal(D).astype(bfloat16)
        wt = np.concatenate([bias_block(bias)[None], router_blocks(r)])
        idx, sc = run(
            build_real(), [wt, x, np.zeros(16, np.int32), np.zeros(16, np.float32)], 2
        )
        z = r.astype(bfloat16).astype(np.float64) @ x.astype(np.float64)
        ok, tie, werr = check_picks(idx, sc, z, bias)
        print(
            f"layer {a.layer}: picks {'match' if ok else 'DIFFER'}{' (tie)' if tie else ''}, max weight err {werr:.2e}"
        )
        good = (ok or tie) and werr < 1e-5
        print("PASS!" if good else "failed.")
        return 0 if good else 1
    n = a.trials
    lg = np.zeros((n, NL), np.float32)
    cases = []
    for i in range(n):
        # logits over a wide range (the clamp included), biases like the
        # checkpoint's (a few hundredths) so they decide the picks
        scale = [0.5, 2.0, 8.0, 40.0][i % 4]
        z = (rng.standard_normal(E) * scale).astype(np.float32)
        bias = (rng.standard_normal(E) * 0.03).astype(np.float32)
        lg[i, :E], lg[i, E : 2 * E] = z, bias
        cases.append((z, bias))
    lg[-1, 2 * E] = 1.0  # the last trial a dense layer
    idx, sc = run(
        build_topk(n),
        [lg, np.zeros((n, 16), np.int32), np.zeros((n, 16), np.float32)],
        2,
    )
    bad = 0
    worst = 0.0
    for i, (z, bias) in enumerate(cases[:-1]):
        ok, tie, werr = check_picks(idx[i], sc[i], z, bias)
        if not (ok or tie) or (ok and werr > 1e-5):
            bad += 1
            print(f"trial {i}: picks {'ok' if ok else 'DIFFER'} weight err {werr:.2e}")
        if ok:
            worst = max(worst, werr)
    dense_ok = idx[-1][:K].tolist() == list(range(K)) and np.all(sc[-1][:K] == 1.0)
    print(
        f"{n - 1} trials: {bad} bad, max weight err {worst:.2e}; dense flag {'ok' if dense_ok else 'WRONG'}"
    )
    good = bad == 0 and dense_ok
    print("PASS!" if good else "failed.")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())

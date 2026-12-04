# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# The MoE planner on one core against real activations: the post-attention
# normed rows of an 8-token prompt at several layers, the layer's router, and
# NLIVE 8 and 5. Checks the router logits, each row's top 4, their scores,
# the plan (union, turns, empty slots) and the bfp16 tiles of the rows.
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import model_b8 as M  # noqa: E402
from air import api as air  # noqa: E402
from air.api import bf16, f32, ui8  # noqa: E402

g = M.g
TOK, NB = M.TOK, M.ROUTER_BLOCKS
STEP = 512 + 2048
XT_TILES = M.D_PAD // 8
XT = XT_TILES * 72


def compile_kernel():
    peano = os.environ["PEANO_INSTALL_DIR"]
    inc = Path(os.environ["MLIR_AIE_INSTALL_DIR"]) / "include"
    subprocess.run(
        [
            f"{peano}/bin/clang++",
            "-O2",
            "-std=c++20",
            "--target=aie2p-none-unknown-elf",
            "-DNDEBUG",
            "-D__AIE_API_AIE_ADF_HPP__",
            f"-I{inc}",
            "-c",
            str(HERE.parent / "kernels" / "plan_b8.cc"),
            "-o",
            "plan_b8.o",
        ],
        check=True,
    )


def build_module(ebase, nlive):
    k_ = lambda n, s=(): air.extern(
        n, link_with="plan_b8.o", scalars=list(s)
    )  # noqa: E731
    from air.api import i32

    init, blk = k_("rt_b8_init"), k_("rt_b8_blk")
    tiles, pad, plan = (
        k_("pl_tiles", [i32]),
        k_("pl_pad", [i32, i32]),
        k_("pl_plan", [i32, i32]),
    )
    BIAS = air.tensor([32], bf16)
    STEPS = air.tensor([NB, STEP], bf16)
    LG = air.tensor([256], f32)
    PLAN = air.tensor([M.PLAN_BYTES], ui8)
    XTO = air.tensor([XT], ui8)
    b_in, s_in = air.channel("BIn"), air.channel("SIn")
    lg_out, pl_out, xt_out = (
        air.channel("LgOut"),
        air.channel("PlOut"),
        air.channel("XtOut"),
    )

    with air.launch(name="plan_b8") as launch:

        @launch.body
        def _():
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    b_in.put(BIAS)
                    for j in air.sequential(0, NB):
                        s_in.put(STEPS[j, :])
                    lg_out.get(LG)
                    pl_out.get(PLAN)
                    xt_out.get(XTO)
                    with air.herd([range(1)], name="pl", shape=(1,)) as h:

                        @h.body
                        def _(tx):
                            p = h.private()
                            bias = air.alloc([32], bf16, scope=p)
                            st = air.alloc([STEP], bf16, scope=p)
                            lg = air.alloc([256], f32, scope=p)
                            pb = air.alloc([M.PLAN_BYTES], ui8, scope=p)
                            xt = air.alloc([XT], ui8, scope=p)
                            b_in.get(bias)
                            init(bias, lg)
                            for j in air.sequential(0, NB):
                                s_in.get(st)
                                blk(st, lg)
                                tiles(st, xt, j)
                            pad(xt, NB * 8, XT_TILES)
                            plan(lg, pb, ebase, nlive)
                            lg_out.put(lg)
                            pl_out.put(pb)
                            xt_out.put(xt)

    return launch.build(target="npu2")


def normed_rows(w, layers):
    """x2 (the MoE's input) of an 8-token prompt at each of `layers`, float64."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(w.path.parent / "tokenizer.json"))
    ids = tok.encode("The router picks four experts for every token it sees.").ids[:TOK]
    assert len(ids) == TOK
    h = w.embed(torch.tensor(ids)).double().numpy()
    empty = (np.zeros((0, M.NKV, M.DH)), np.zeros((0, M.NKV, M.DH)))
    out = {}
    for layer in range(max(layers) + 1):
        n1, n2 = w.norms(layer)
        o, _ = M.attention_reference(w.attn(layer), layer, M.rmsnorm(h, n1), empty, 0)
        x2 = M.rmsnorm(h + o, n2)
        if layer in layers:
            out[layer] = x2
        h, _, _ = M.layer_reference(w, layer, h, empty, 0)
    return out


def check(dev, x2, wr, br, ebase, nlive):
    lg_dev, (turns, u, ids, sc) = dev
    xb = x2.astype(np.float32).astype(bfloat16).astype(np.float64)
    wb = np.asarray(wr, np.float32).astype(bfloat16).astype(np.float64)
    bb = np.asarray(br, np.float32).astype(bfloat16).astype(np.float64)
    lg = xb @ wb.T + bb  # [8, 32]
    got_lg = lg_dev.reshape(4, TOK, 8).transpose(1, 0, 2).reshape(TOK, 32)
    _, lg_rel = M.compare(got_lg, lg)
    top, wts = M.route(xb, wb, bb)
    ex, want_sc = M.plan(top, wts, nlive)
    res = dict(logits_rel=lg_rel, near_ties=0, rows_wrong=0)
    n = int((ids >= 0).sum())
    for r in range(nlive):
        # the device's picks for row r: the slots whose score column has it
        got = {int(ids[j]) - ebase: float(sc[j, r]) for j in range(n) if sc[j, r] > 0}
        want = dict(zip(top[r].tolist(), wts[r].tolist()))
        srt = np.sort(lg[r])[::-1]
        tol = 1e-3 * max(1.0, abs(srt[3]))
        if srt[3] - srt[4] < tol:
            # the fourth pick may be any expert tied with it; the others and
            # the scores' sum are fixed
            res["near_ties"] += 1
            sure = {e for e in want if lg[r, e] > srt[3] + tol}
            tied = set(np.nonzero(np.abs(lg[r] - srt[3]) <= tol)[0].tolist())
            ok = (
                len(got) == 4
                and sure <= set(got)
                and set(got) - sure <= tied
                and abs(sum(got.values()) - 1) < 1e-3
            )
        else:
            ok = set(got) == set(want) and all(
                abs(got[e] - want[e]) < 1e-4 for e in want
            )
        res["rows_wrong"] += not ok
    # the plan: ids in first-use order, -1 padded, the turns
    want_ids = np.full(32, -1, np.int32)
    want_ids[: (ex >= 0).sum()] = ex[ex >= 0] + ebase
    res["ids_equal"] = bool(np.array_equal(ids, want_ids))
    res["turns_consistent"] = bool(
        turns == -(-max(n, 1) // 4)
        and u == n
        and len(set(ids[:n].tolist())) == n
        and np.all(ids[n:] < 0)
    )
    res["union"] = int(u)
    res["passed"] = bool(
        lg_rel < 1e-4
        and res["rows_wrong"] == 0
        and (res["ids_equal"] or res["near_ties"])
        and res["turns_consistent"]
    )
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--layers", default="0,5,12,23")
    ap.add_argument("--output")
    a = ap.parse_args()
    layers = [int(x) for x in a.layers.split(",")]
    w = g.GptOssQ4nx()
    x2s = normed_rows(w, layers)
    compile_kernel()
    from air.backend.xrt import XRTBackend

    rows, ok = [], True
    for nlive in (8, 5):
        ebase = 32 * 3
        be = XRTBackend(instance_name="plan_b8", output_format="elf", stack_size=4096)
        run = be.load(be.compile(build_module(ebase, nlive)))
        for layer in layers:
            wr, br = w.router(layer)
            steps = np.concatenate(
                [
                    M.x_pieces(x2s[layer]).reshape(M.ROUTER_BLOCKS, -1),
                    M.router_blocks(wr.numpy()).reshape(M.ROUTER_BLOCKS, -1),
                ],
                1,
            )
            bias = np.asarray(br.numpy(), np.float32).astype(bfloat16)
            out = run(
                bias,
                np.ascontiguousarray(steps),
                np.zeros(256, np.float32),
                np.zeros(M.PLAN_BYTES, np.uint8),
                np.zeros(XT, np.uint8),
            )
            res = check(
                (out[2], M.read_plan(out[3])),
                x2s[layer],
                wr.numpy(),
                br.numpy(),
                ebase,
                nlive,
            )
            want_xt = M.to_tiles(x2s[layer])
            res["tiles_equal_fraction"] = float((out[4] == want_xt).mean())
            # The cores' conversion sometimes takes one exponent less than the
            # host encoder (a negative largest value at -128), so compare by
            # value: every value within half a step of its group's exponent.
            dv = M.from_tiles(out[4], M.D_PAD)[:, : M.D]
            src = np.asarray(x2s[layer], np.float32).astype(bfloat16).astype(np.float32)
            ge = np.asarray(out[4], np.uint8).reshape(-1, 8, 9)[:, :, 0]  # [ktile, tok]
            step = np.ldexp(1.0, ge.astype(np.int32) - 127 - M.BFP_SHIFT)
            step = np.repeat(step.T, 8, 1)[:, : M.D]  # [tok, D]
            res["tiles_within_half_step"] = bool(
                np.all(np.abs(dv - src) <= step / 2 + 1e-12)
            )
            res["passed"] &= res["tiles_within_half_step"]
            res.update(layer=layer, nlive=nlive)
            rows.append(res)
            ok &= res["passed"]
            print(
                f"layer {layer:2d} nlive {nlive}: logits rel {res['logits_rel']:.1e}, "
                f"plan ids {'=' if res['ids_equal'] else '!='} (near ties {res['near_ties']}), "
                f"union {res['union']}, rows wrong {res['rows_wrong']}, "
                f"tiles bytes equal {res['tiles_equal_fraction']:.4f}, "
                f"within half a step {res['tiles_within_half_step']}"
            )
        be.unload()
    if a.output:
        Path(a.output).write_text(
            json.dumps(dict(passed=bool(ok), cases=rows), indent=2) + "\n"
        )
    print("PASS!" if ok else "failed.")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# A projection from the bundle through the decode GEMV array's steps
# (gemv.py) on one column of four cores, as Qwen3.6's q4k_mvm test:
# each core takes one 32-row block of a group of four and x whole. A Q8 tensor
# goes as two half-block units per block (q8h_step, FLM's Qwen4 unit), a Q4_K
# tensor (the routed experts) as its blocks as stored (q4k_step), a bf16
# tensor (n-gram block, indexer) as four quarter-block units (bf16_step); all
# end a row block with the flush.
import argparse
import sys
import types
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

import common
import qwen4_35b_a3b_q4nx_weights as W
from air import api as air
from air.api import bf16, f32, ui8
from air.backend.xrt_runner import XRTRunner

# llms/ is imported as the air_examples package, not through sys.path
sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(Path(__file__).resolve().parents[3])
]
import gemv  # noqa: E402

R, RB, CB = 4, 32, 256


def build_module(nrg, nst, K, kind):
    """nst steps (units) per row block of a core, x of K."""
    step = gemv.STEPS[kind]
    Wt = air.tensor([nrg, nst, R, W.UNIT], ui8)
    X = air.tensor([K], bf16)
    Y = air.tensor([nrg, R, RB], bf16)
    w_l2 = air.channel("WL2")
    w_l1 = air.channel("WL1", size=[1, R])
    x_l1 = air.channel("XL1", size=[1, 1], broadcast_shape=[1, R])
    y_out = air.channel("YOut", size=[1, R])

    with air.launch(name="mvm") as launch:

        @launch.body
        def _():
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    x_l1.put(X)
                    l2w = air.alloc([R, W.UNIT], ui8, scope=seg.private())
                    for rg in air.sequential(0, nrg):
                        for s in air.sequential(0, nst):
                            w_l2.put(Wt[rg, s, :, :])
                            w_l2.get(l2w)
                            for r in range(R):
                                w_l1.put(l2w[r, :], indices=[0, r])
                    for r in range(R):
                        y_out.get(Y[:, r, :], indices=[0, r])

                    with air.herd(
                        [range(1), range(R)],
                        name="mvm",
                        shape=(1, R),
                        rounding_mode=gemv.ARRAY["rounding_mode"],
                    ) as h:

                        @h.body
                        def _(tx, ty):
                            p = h.private()
                            words = W.UNIT * 8 // gemv.BLOCK_DTYPE.bits
                            w = air.alloc([words], gemv.BLOCK_DTYPE, scope=p, vector=32)
                            x = air.alloc([K], bf16, scope=p, vector=32)
                            acc = air.alloc([2 * RB], f32, scope=p, vector=32)
                            y = air.alloc([16 + RB], bf16, scope=p, vector=16)
                            sc = gemv.Scratch(p)
                            x_l1.get(x, indices=[tx, ty])
                            for rg in air.sequential(0, nrg):
                                for s in air.sequential(0, nst):
                                    w_l1.get(w, indices=[tx, ty])
                                    step(x, w, acc, s, scratch=sc)
                                gemv.flush(acc, y)
                                y_out.put(y[16 : 16 + RB], indices=[tx, ty])

    return launch.build(target="npu2")


# (layer, part, mHC down scale): a Q8 tensor of each dense kind, and an expert
TENSORS = {
    "qkv": (0, "linear_attn.qkv_proj.weight", 1.0),
    "ssm_out": (0, "linear_attn.ssm_out_proj.weight", 1.0),
    "hc_down": (0, "hc_attn.down.weight", 0.25),
    "hc_up": (0, "hc_attn.up.weight", 1.0),
    "shared_down": (0, "mlp.share_down_exps_proj.weight", 1.0),
    "o": (3, "self_attn.o_proj.weight", 1.0),
    "lm_head": (None, "lm_head.weight", 1.0),
    "gate_exps": (0, "mlp.gate_exps_proj.weight", 1.0),
    "ple_key": (W.PLE_LAYER, "ple.key_proj.weight", 1.0),
    "ple_value": (W.PLE_LAYER, "ple.value_proj.weight", 1.0),
    "idx_q": (3, "self_attn.indexer.q_proj.weight", 1.0),
    "idx_k": (3, "self_attn.indexer.k_proj.weight", 1.0),
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-p", "--print-module-only", action="store_true")
    ap.add_argument("--tensor", choices=list(TENSORS), default="qkv")
    ap.add_argument("--rows", type=int, default=0, help="first N rows only")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    layer, part, ds = TENSORS[a.tensor]
    w = W.Qwen4Q4nx()
    name = part if layer is None else w.name(layer, part)
    if w.hdr[name]["dtype"] == "BF16":
        kind, (N, K) = "bf16", w.shape(name)
        nbi, ncb = N // RB, K // CB
    else:
        kind = w.kind(name)
        nbi, ncb, _ = w.shape(name)
    if a.rows:
        nbi = a.rows // RB
    nrg, K = nbi // R, ncb * CB
    nst = {"q8": 2, "q4k": 1, "bf16": 4}[kind] * ncb
    module = build_module(nrg, nst, K, kind)
    if a.print_module_only:
        print(module)
        raise SystemExit(0)
    rows = nrg * R * RB
    if kind == "q8":  # [rb, cb, h, UNIT] -> [rg, step = 2 cb + h, core, UNIT]
        u = w.q8_units(name, ds)[: nrg * R].reshape(nrg, R, nst, W.UNIT)
        wf = w.dequant_rows(name, 0, rows, K).astype(np.float64) * ds
    elif kind == "bf16":  # [rb, cb, q, UNIT] -> [rg, step = 4 cb + q, core, UNIT]
        wf = w.bf16(name)[:rows].astype(np.float64)
        u = w.bf16_units(wf).reshape(nrg, R, nst, W.UNIT)
    else:  # [rb, cb, UNIT] -> [rg, step = cb, core, UNIT]
        u = (
            np.asarray(w.raw(name))
            .reshape(-1, ncb, W.UNIT)[: nrg * R]
            .reshape(nrg, R, nst, W.UNIT)
        )
        wf = w.dequant_rows(name, 0, rows, K).astype(np.float64)
    blocks = u.transpose(0, 2, 1, 3).copy()
    x = np.random.default_rng(a.seed).standard_normal(K).astype(bfloat16)
    y = (wf @ x.astype(np.float64)).reshape(nrg, R, RB)
    runner = XRTRunner(instance_name="mvm")
    raise SystemExit(
        runner.run_test(
            module,
            inputs=[blocks, x],
            expected_outputs=[y.astype(bfloat16)],
            rtol=2e-2,
            atol=2e-2 * float(np.abs(y).max()),
            min_correlation=0.9999,
        )
    )

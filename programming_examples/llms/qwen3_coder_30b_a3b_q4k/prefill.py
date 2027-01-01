# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Qwen3-Coder-30B-A3B prefill on the shared fused prefill device
(fused_spec.py): the projections and the attention are ops of the device;
the norms, RoPE and router run on the host.

A layer is its attention over the prompt's 128-token chunks, then the MoE over
every row: the q | k | v GEMM, q / k norm and RoPE on the host, attention, the
o GEMM; the router on the host, then the routed experts on the shared experts
device (shared/moe/experts.py, the row-split GEMM on all 32 cores:
a layer's experts in one up | gate run whose SiLU GLU drain writes the down's
input, then one down run). The GEMMs read the bundle's Q4_K blocks: the dense
ones from this engine's copy, the experts from the experts device's buffer,
laid out as the decode's WE with the up | gate row groups as the GLU drain
takes them (Experts.pack).

A prompt of 1025 to 2048 tokens runs each layer's attention half (input
norm, q | k | v, q / k norm, RoPE, attention, o) over the whole prompt in one
dispatch of the bfp16 kernel instead (shared/fused_prefill/attn_o.py; its
weights dequantized and packed on the first such prompt), the MoE as above.

prefill(ids) keeps each layer's K and V for the decode.
"""

import sys
import time
import types
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(HERE.parents[1])
]

import moe_block as MB  # noqa: E402
import qwen3_coder_30b_a3b_q4k_weights as W  # noqa: E402
from air_examples.llms.qwen3_coder_30b_a3b_q4k import fused_spec as S  # noqa: E402
from air_examples.llms.shared.moe.prefill import BB, MoEPrefill  # noqa: E402

SPEC = "air_examples.llms.qwen3_coder_30b_a3b_q4k.fused_spec"


def experts_we(w, layer):
    """A layer's experts as the decode's WE holds them, [E, groups, 4, BB]."""
    wgu, wdn, _ = MB.weights(w, layer)
    return np.concatenate(
        [wgu.reshape(MB.E, -1, 4, BB), wdn.reshape(MB.E, -1, 4, BB)], axis=1
    )


class Q3CPrefill(MoEPrefill):
    """MoEPrefill of Qwen3-Coder-30B-A3B: the softmax router over the
    routed experts, no shared expert."""

    W, S, MB, SPEC, SLOTS = W, S, MB, SPEC, MB.E

    def layer_experts(self, L):
        return experts_we(self.w, L)

    def router(self, L):
        return dict(
            router=torch.from_numpy(
                np.ascontiguousarray(self.w.router(L).T, np.float32)
            )
        )

    def route(self, p, h):
        ht = torch.from_numpy(h)
        # softmax over every expert, the top k renormalized, their weights bf16
        probs = (ht @ p["router"]).softmax(-1)
        top_v, top_i = probs.topk(W.TOP_K, -1)
        top_v = (top_v / top_v.sum(-1, keepdim=True)).to(torch.bfloat16).float()
        return top_i.numpy(), top_v.numpy()


def main():
    """The prefill of a prompt against the CPU reference: the last position's
    logits, by cosine and next token. The experts are streamed in a layer at a
    time unless --resident."""
    import argparse
    import os
    import tempfile

    import filelock
    import reference as R

    ap = argparse.ArgumentParser()
    ap.add_argument("build_dir", help="the fused prefill build (fused_build.py)")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--prompt-len", type=int, default=0, help="repeat to N tokens")
    ap.add_argument("--layers", type=int, default=W.N_LAYERS)
    ap.add_argument("--resident", action="store_true")
    ap.add_argument("--no-ref", action="store_true")
    ap.add_argument("--runs", type=int, default=1)
    args = ap.parse_args()

    w = W.Qwen3CoderQ4k()
    ids = w.tokenizer().encode(args.prompt).ids
    if args.prompt_len:
        ids = (ids * (args.prompt_len // len(ids) + 1))[: args.prompt_len]
    layers = list(range(args.layers))
    t0 = time.perf_counter()
    # the device is held from the first context to the last dispatch
    with filelock.FileLock(os.path.join(tempfile.gettempdir(), "npu.lock")):
        pf = Q3CPrefill(args.build_dir, w, layers, None if args.resident else "stream")
        print(f"load {time.perf_counter() - t0:.1f} s")
        for _ in range(args.runs):
            pf.times, pf.by_op, pf.dev_t = {}, {}, 0.0
            pf.xeng.by_op, pf.xeng.dev_t = {}, 0.0
            t0 = time.perf_counter()
            x = pf.prefill(ids)
            dt = time.perf_counter() - t0
            ops = {
                k: round(v, 3) for k, v in sorted({**pf.by_op, **pf.xeng.by_op}.items())
            }
            tms = {k: round(v, 3) for k, v in sorted(pf.times.items())}
            print(f"{len(ids)} tokens: {dt:.3f} s; device {ops}; host {tms}")
        del pf
    if args.no_ref:
        return 0
    fn = torch.from_numpy(np.asarray(w.final_norm(), np.float32))
    head = torch.from_numpy(w.lm_head)
    got = R.rmsnorm(torch.from_numpy(x[-1]), fn) @ head.T
    ref = R.Reference(w, layers)
    want = R.rmsnorm(ref.forward(ids, lm=False)[-1], fn) @ head.T
    cos = torch.nn.functional.cosine_similarity(got, want, dim=0)
    a, b = int(got.argmax()), int(want.argmax())
    print(f"{len(ids)} tokens: logits cos {cos:.5f}; next token {a} vs ref {b}")
    ok = a == b and cos > 0.98
    print("PASS!" if ok else "failed.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

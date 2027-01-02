# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Hy-Memory-30B-A3B prefill on the shared fused prefill device
(fused_spec.py): the projections and the attention are ops of the device;
the norms, RoPE and router run on the host.

A layer is its attention over the prompt's 128-token chunks, then the MoE over
every row: the q | k | v GEMM, q / k norm and RoPE on the host, attention, the
o GEMM; the router on the host (sigmoid, the top 8 by sigmoid + bias), then
the routed experts on the shared experts device (shared/moe/experts.py,
the row-split GEMM on all 32 cores: a layer's experts in one
up | gate run whose SiLU GLU drain writes the down's input, then one down
run). The shared
expert is one more expert, slot N_EXPERTS, every row's with weight 1; layer
0's dense FFN is its chunks in slots 0-7 and N_EXPERTS, all weight 1. The
GEMMs read the bundle's Q4_K blocks: the dense ones from this engine's copy,
the experts from the experts device's buffer, laid out as the decode's WE
with the up | gate row groups as the GLU drain takes them (Experts.pack),
plus the shared slot.

A prompt of 1025 to 2048 tokens runs each layer's attention half (input
norm, q | k | v, q / k norm, RoPE, attention, o) over the whole prompt in one
dispatch of the bfp16 kernel instead (shared/fused_prefill/attn_o.py; its
weights dequantized and packed on the first such prompt), the MoE as above.

prefill(ids) keeps each layer's K and V for the decode.
"""

import os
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
import hy_memory_30b_a3b_q4nx_weights as W  # noqa: E402
from air_examples.llms.hy_memory_30b_a3b_q4nx import fused_spec as S  # noqa: E402
from air_examples.llms.shared.moe.prefill import BB, MoEPrefill  # noqa: E402

SPEC = "air_examples.llms.hy_memory_30b_a3b_q4nx.fused_spec"


def experts_we(w, layer):
    """A layer's expert slots as the decode's WE holds experts, [SLOTS,
    groups, 4, BB]: the routed experts, then the shared one."""
    gate, up, dn, (sg, su, sd) = w.ffn_blocks(layer)
    gu = np.concatenate([MB.interleave(up, gate, MB.E), MB.interleave(su, sg, 1)])
    d = np.concatenate([MB.down(dn, MB.E), MB.down(sd, 1)])
    return np.concatenate(
        [gu.reshape(S.SLOTS, -1, 4, BB), d.reshape(S.SLOTS, -1, 4, BB)], axis=1
    )


class HyPrefill(MoEPrefill):
    """MoEPrefill of Hy-Memory-30B-A3B: the sigmoid router with its bias,
    the shared expert in the last slot of every row; a dense layer's FFN in
    the same slots."""

    W, S, MB, SPEC, SLOTS = W, S, MB, SPEC, S.SLOTS

    def layer_experts(self, L):
        return experts_we(self.w, L)

    def router(self, L):
        router = bias = None
        if not W.is_dense(L):
            r, b = self.w.router(L)
            router = torch.from_numpy(np.ascontiguousarray(r.T, np.float32))
            bias = torch.from_numpy(np.ascontiguousarray(b, np.float32))
        return dict(router=router, bias=bias)

    def route(self, p, h):
        n = h.shape[0]
        top_i = np.empty((n, S.ROW_SLOTS), np.int64)
        top_v = np.ones((n, S.ROW_SLOTS), np.float32)
        # every row's last slot: the shared expert (a dense layer's chunk 8)
        top_i[:, W.TOP_K] = MB.E
        if p["router"] is None:  # a dense layer: chunks 0-7, weight 1
            top_i[:, : W.TOP_K] = np.arange(W.TOP_K)
        else:
            # transformers' HYV3TopKRouter: float32 sigmoid scores, the top
            # k by score + bias, their unbiased scores renormalized and scaled
            s = torch.sigmoid(torch.from_numpy(h) @ p["router"])
            _, ti = torch.topk(s + p["bias"], W.TOP_K, -1)
            tv = s.gather(1, ti)
            tv = tv / (tv.sum(-1, keepdim=True) + 1e-20) * W.ROUTER_SCALE
            top_i[:, : W.TOP_K], top_v[:, : W.TOP_K] = ti.numpy(), tv.numpy()
        return top_i, top_v


def _ref_logits(build_dir, w, ids, layers, fn, head):
    """The CPU reference's last-position logits for ids, kept in build_dir/ref_cache under a key of the bundle
    (path, size, modification time), the sources the logits come from (the reference module and the modules it
    imports, the modules of the weights' class and its bases), the layers and the ids: the reference runs float32
    over every layer (minutes at 2048 tokens) and gives the same logits every time.
    """
    import hashlib
    import inspect

    import reference as R

    mods = {R, *(sys.modules[c.__module__] for c in type(w).__mro__)}
    mods |= {m for m in vars(R).values() if inspect.ismodule(m)}
    mods |= {
        sys.modules[v.__module__]
        for v in vars(R).values()
        if hasattr(v, "__module__") and v.__module__ in sys.modules
    }
    srcs = sorted({m.__file__ for m in mods if getattr(m, "__file__", None)})
    st = os.stat(w.path)
    h = hashlib.sha256(repr((str(w.path), st.st_size, st.st_mtime_ns, layers)).encode())
    for src in srcs:
        h.update(Path(src).read_bytes())
    h.update(np.asarray(ids, np.int64).tobytes())
    path = Path(build_dir) / "ref_cache" / f"{h.hexdigest()[:24]}.npy"
    if path.exists():
        return np.load(path)
    ref = R.Reference(w, layers)
    want = (R.rmsnorm(ref.forward(ids, lm=False)[-1], fn) @ head.T).numpy()
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp.npy")
    np.save(tmp, want)
    os.replace(tmp, path)
    return want


def main():
    """The prefill of a prompt against the CPU reference: the last position's
    logits, by cosine and next token. The experts are streamed in a layer at a
    time unless --resident."""
    import argparse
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

    w = W.HyMemoryQ4nx()
    ids = w.tokenizer().encode(args.prompt).ids
    if args.prompt_len:
        ids = (ids * (args.prompt_len // len(ids) + 1))[: args.prompt_len]
    layers = list(range(args.layers))
    t0 = time.perf_counter()
    # the device is held from the first context to the last dispatch
    with filelock.FileLock(os.path.join(tempfile.gettempdir(), "npu.lock")):
        pf = HyPrefill(args.build_dir, w, layers, None if args.resident else "stream")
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
    want = torch.from_numpy(_ref_logits(args.build_dir, w, ids, layers, fn, head))
    cos = torch.nn.functional.cosine_similarity(got, want, dim=0)
    a, b = int(got.argmax()), int(want.argmax())
    print(f"{len(ids)} tokens: logits cos {cos:.5f}; next token {a} vs ref {b}")
    ok = a == b and cos > 0.98
    print("PASS!" if ok else "failed.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

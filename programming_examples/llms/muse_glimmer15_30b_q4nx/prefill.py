# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Muse Glimmer 1.5 30B prefill on the run-time shape GEMM prefill
(shared/fused_prefill/rt_prefill.py): this model's weights and norms, and its
attention hooks: the q | gate | k | v GEMM's K pieces summed, q / k norms and
RoPE (none on a full layer) into the attention's packed operands
(qkv_post_fa); the output gate on the attention's output into the o GEMM's A
(fa_o_pack).

prefill(ids) keeps what the decode takes: each layer's K and V.
"""

import ctypes
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(HERE.parents[1])
]

import muse_glimmer15_30b_q4nx_weights as W  # noqa: E402
from air_examples.llms.qwen38_27b_q4nx import prefill as Q38  # noqa: E402
from air_examples.llms.shared.fused_prefill import hostops as H  # noqa: E402
from air_examples.llms.shared.fused_prefill import rt_attn as FA  # noqa: E402
from air_examples.llms.shared.fused_prefill import rt_prefill as RP  # noqa: E402
from air_examples.llms.shared.fused_prefill.rt_gemm import Q4K_BYTES  # noqa: E402
from air_examples.llms.shared.fused_prefill.rt_models import MODELS  # noqa: E402

# Qwen3.8's prefill puts its own directory first on sys.path (its reference.py
# and kernels share this one's module names): this model's goes back in front
sys.path.insert(0, str(HERE))

DESC = MODELS["muse_glimmer15_30b_q4nx"]
MAX_LEN = DESC.max_len
HOST_THREADS = Q38.HOST_THREADS
DQ = W.NQ * W.DH  # q's width (and the output gate's)


class MusePrefill(RP.RtPrefill):
    """Muse Glimmer on rt_prefill.RtPrefill: the builds in BUILD_DIR
    (fused_build.py)."""

    eps, post_eps = W.EPS, W.POST_EPS

    def __init__(self, build_dir, w, layers=None, threads=HOST_THREADS):
        torch.set_num_threads(threads)
        self.w = w
        super().__init__(build_dir, DESC, None, layers, threads)
        inv = 1.0 / W.THETA ** (np.arange(0, W.DH, 2) / W.DH)
        ang = np.arange(MAX_LEN)[:, None] * inv[None]
        self.cs = np.ascontiguousarray(np.cos(ang), np.float32)
        self.sn = np.ascontiguousarray(np.sin(ang), np.float32)
        self.qg = np.zeros((MAX_LEN, RP.spec(DESC).rt["qgkv"][2]), bfloat16)
        self.load()

    # ---- the model ----

    def _raw(self, L, part, k):
        return np.asarray(self.w.raw(self.w.name(L, part))).reshape(
            -1, k // 256, Q4K_BYTES
        )

    def layer_weights(self, L):
        sa, m_ = "self_attn.", "mlp."
        qkv = [
            self._raw(L, sa + f"{n}_proj.weight", W.D) for n in ("q", "gate", "k", "v")
        ]
        return dict(
            qkv=np.concatenate(qkv),
            o=self._raw(L, sa + "o_proj.weight", DQ),
            gate=self._raw(L, m_ + "gate_proj.weight", W.D),
            up=self._raw(L, m_ + "up_proj.weight", W.D),
            down=self._raw(L, m_ + "down_proj.weight", W.I),
        )

    def layer_norms(self, L):
        n_in, n_pa, n_pf, n_po = (
            np.ascontiguousarray(v, np.float32) for v in self.w.norms(L)
        )
        vec = lambda part: np.ascontiguousarray(self.w.vec(L, part), np.float32)
        return dict(
            attn=n_in, attn_post=n_pa, ffn=n_pf, ffn_post=n_po,
            qn=vec("self_attn.q_norm.weight"), kn=vec("self_attn.k_norm.weight"),
        )  # fmt: skip

    def embed(self, ids):
        # the embedding's weightless norm
        return H.rms(np.ascontiguousarray(self.w.embed(ids), np.float32), None, W.EPS)

    def windowed(self, L):
        return not W.is_full(L)

    def prefill(self, ids, past=0):
        """RtPrefill.prefill; the decode's kept keys and values (kv) start
        over, or with past (a continuation) keep their rows before the row it
        runs from (resume_row) and take its rows."""
        ids = [int(t) for t in np.asarray(ids).reshape(-1)]
        self.check(len(ids), past)
        keep = self.resume_row(ids, past)
        self.kv = {
            j: ([np.concatenate(k)[:keep]], [np.concatenate(v)[:keep]])
            for j, (k, v) in (self.kv.items() if keep else ())
        }
        return super().prefill(ids, past)

    def attention_pre(self, j, h, cs, rc, r0, t):
        """Rows [r0, r0 + t) (rows rc on of the half's C buffers cs) of the q |
        gate | k | v GEMM summed into qg; their q (normed, roped but on a full
        layer, scaled to log2 units by log2e / sqrt(dh)) and K (likewise) and
        V into the attention's operands, K and V also into the layer's kept
        rows (the decode's history)."""
        L, DH, nm = self.layers[j], W.DH, self.norms[j]
        nkv = W.NKV * DH
        kb = np.empty((t, nkv), bfloat16)
        vb = np.empty((t, nkv), bfloat16)
        full = W.is_full(L)
        fa = self.fa
        self.lib.qkv_post_fa(
            *self._srcs(cs), self.g.M, rc, r0, t, self.qg.shape[1], W.NQ, W.NKV,
            DH, 2 * DQ, None, nm["qn"].ctypes.data, nm["kn"].ctypes.data, 0, W.EPS,
            None if full else self.cs[r0:].ctypes.data,
            None if full else self.sn[r0:].ctypes.data, DH // 2,
            float(np.log2(np.e) / np.sqrt(DH)), None, None, 0, fa.nb,
            fa.qp.ctypes.data,
            fa.kvp[j].ctypes.data, self.qg[r0:].ctypes.data, self.qg.shape[1],
            kb.ctypes.data, vb.ctypes.data,
        )  # fmt: skip
        kv = self.kv.setdefault(j, ([], []))
        kv[0].append(kb)
        kv[1].append(vb)

    def attention_post(self, j, h, A):
        """The output gate on the attention's output, straight into the o
        GEMM's A."""
        R0, t = self.rows[h]
        dsts = (ctypes.c_void_p * len(A))(*[a[1].ctypes.data for a in A])
        qg = self.qg[R0 : R0 + t]
        self.lib.fa_o_pack(
            self.fa.pa.ctypes.data, self.fa.nb, W.NQ, W.DH, FA.PA_QMAP, R0, t,
            qg[:, DQ:].ctypes.data, qg.shape[1], 0, DQ, len(A), dsts,
        )  # fmt: skip


def main():
    """The prefill of a prompt against the CPU reference: the last position's
    logits, by cosine and next token."""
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
    ap.add_argument("--no-ref", action="store_true")
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument(
        "--lengths",
        help="comma-separated prompt lengths: time each (a warm-up, then --runs "
        "timed prefills) and print bench/sweep_prefill.py's [bench] lines",
    )
    args = ap.parse_args()

    w = W.MuseQ4nx()
    base = w.tokenizer().encode(args.prompt).ids

    def prompt(n):  # the prompt's tokens repeated to n
        return (base * (n // len(base) + 1))[:n]

    ids = prompt(args.prompt_len) if args.prompt_len else base
    if args.lengths:
        with filelock.FileLock(os.path.join(tempfile.gettempdir(), "npu.lock")):
            pf = MusePrefill(args.build_dir, w)
            lengths = [int(v) for v in args.lengths.split(",") if v.strip()]
            RP.bench(pf, prompt, lengths, max(args.runs, 1))
        return 0
    layers = list(range(args.layers))
    t0 = time.perf_counter()
    # the device is held from the first context to the last dispatch
    with filelock.FileLock(os.path.join(tempfile.gettempdir(), "npu.lock")):
        pf = MusePrefill(args.build_dir, w, layers)
        print(f"load {time.perf_counter() - t0:.1f} s")
        for _ in range(args.runs):
            pf.times, pf.dev_t = {}, 0.0
            pf.fa.dev_t = 0.0
            t0 = time.perf_counter()
            x = pf.prefill(ids)
            dt = time.perf_counter() - t0
            ops = {"attn": round(pf.fa.dev_t, 3)}
            tms = {k: round(v, 3) for k, v in sorted(pf.times.items())}
            print(
                f"{len(ids)} tokens: {dt:.3f} s ({len(ids) / dt:.1f} tok/s); "
                f"device {ops}; host {tms}"
            )
        del pf
    if args.no_ref:
        return 0
    ref = R.Reference(w, layers, cache_layers=0)
    fn = torch.from_numpy(np.asarray(w.final_norm(), np.float32))
    got = ref.lm_head(R.rmsnorm(torch.from_numpy(x[-1]), fn))
    want = ref.lm_head(R.rmsnorm(ref.forward(ids, lm=False)[-1], fn))
    cos = torch.nn.functional.cosine_similarity(got, want, dim=0)
    a, b = int(got.argmax()), int(want.argmax())
    print(f"{len(ids)} tokens: logits cos {cos:.5f}; next token {a} vs ref {b}")
    ok = a == b and cos > 0.98
    print("PASS!" if ok else "failed.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

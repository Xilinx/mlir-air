# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Qwen2.5-3B Q4_0 prefill in mlir-air.
#
# Structural port of llama32_1b_q4nx_prefill.py to Qwen2.5-3B: 4-bit weights,
# host dequant at load, then op-by-op bf16 GEMM / RMSNorm / QKV-bias / RoPE /
# SwiGLU / causal-GQA flash attention all ON THE NPU with RESIDENT weight BOs,
# and the final LM head as an on-device GEMV. The whole transformer block runs
# through the qwen25_3b prefill builders (rms_qkv_bias_rope, flash_attn,
# o_res_norm, gate, up, swiglu, down_add) driven by KernelCache.load_and_run
# with per-layer resident BOs (weights written once).
#
# Deltas vs the Llama Q4NX example, all model-driven:
#   codec   Q4_0 (signed nibbles, w = q*scale, the block's `mins` unused), read
#           from FastFlowLM's shipped model.q4nx -- the .q4nx CONTAINER carries
#           the Q4_0 variant for this model, which is why the kernels are built
#           -DQ4_0. Same values the fused_decode weight cache uses, so prefill
#           and decode agree. See qwen25_3b_q4_weights.py's header.
#   shape   36 layers, 16 heads x head_dim 128, 2 kv heads (GQA group 8),
#           hidden 11008, vocab 151936, rope_theta 1e6, tied lm_head.
#   bias    q/k/v projection bias (bf16, unquantized), fused into the NPU
#           rms_qkv_bias_rope ELF.
#   attn    head_dim=128 -> head-first flash attention (host seq<->head
#           transposes), see qwen25_3b/ARCHITECTURE.md.
#
# The qwen25_3b GEMM registry shapes exist at M=2048, so the whole prefill runs
# at seq_len=2048 (pad the prompt, read the last real token's row for the
# logit) -- same constraint as the Llama Q4NX example.
#
# Weight source (env-overridable):
#   Q4NX_MODEL_SOURCE : model.q4nx bundle (repo id / dir / path), or a
#                       full-precision HF checkpoint, quantized on load. Named
#                       for the .q4nx container it points at, shared with the
#                       other q4nx examples -- not for the codec inside it.
import argparse
import os
import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

_HERE = Path(__file__).resolve().parent
_QWEN = str(_HERE.parent / "qwen25_3b")  # prefill builders + block runner
for _p in (_QWEN, str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# programming_examples/ is published as the air_examples package rather than put
# on sys.path: every directory under it would otherwise become a top-level
# module name and shadow any installed package that shares it. Registered
# before the first air_examples import below, which needs it.
import types

sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(Path(__file__).resolve().parents[2])
]

from air_examples.llms.shared.infra.cache import KernelCache  # noqa: E402

from qwen25_3b_q4_weights import (  # noqa: E402
    D,
    DK,
    DV,
    DH,
    N_Q_HEADS,
    N_KV_HEADS,
    VOCAB,
    load_q4_weights,
)

import types

MODEL_DEFAULT = os.environ.get(
    "Q4NX_MODEL_SOURCE",
    os.environ.get("QWEN_Q4_MODEL_SOURCE", "FastFlowLM/Qwen2.5-3B-Instruct-NPU2"),
)
EPS = 1e-6

# On-device LM head GEMV: 19 partitions of M=8192 (19*8192=155648 >= VOCAB).
# Matches qwen25_3b_decode._LM_N_PARTITIONS / _LM_N_PART.
_LM_N_PART = 8192
_LM_N_PARTITIONS = 19

# "The capital of France is" (Qwen2.5 BPE). Gate: the next token is " Paris".
PROMPT = [785, 6722, 315, 9625, 374]
EXPECT_FIRST = 12095  # " Paris"


class Qwen25Q4Prefill:
    """AIR realization of the Q4NX causal-LM prefill interface (Qwen2.5-3B)."""

    def __init__(self, seq_len=2048, n_layers=36, cache_dir=None, verbose=False):
        self.seq = seq_len
        self.n_layers = n_layers
        self.MAX_L = seq_len
        self.current_context_length = 0
        # seq_len-specific cache: the stitcher/flash-attn ELFs are compiled for
        # this padded context length but KernelCache is keyed by kernel NAME
        # only, so a shorter-context build would be silently reused for a longer
        # request (-> zero logits beyond the built length). Isolate by seq_len.
        cache_dir = cache_dir or str(_HERE / f"_q4_cache_seq{seq_len}")
        self.cache = KernelCache(cache_dir=cache_dir, verbose=verbose)

        from qwen25_3b_weights import LlamaConfig, generate_rope_lut
        from qwen25_3b_prefill import _BFP16_FIX, _bfp16_layer, compile_all_kernels
        from llama32_1b_prefill import _bfp16_offn_shapes
        from qwen25_3b_decode import _lm_gemv_backend

        self.config = LlamaConfig(n_layers=n_layers)
        self._rope_lut = generate_rope_lut(self.config, seq_len=seq_len)  # theta 1e6
        self._lm_backend = dict(_lm_gemv_backend())

        # Compile (or reuse cached) the 6 prefill ELFs + flash_attn, plus the
        # 19-partition lm_head GEMV. QWEN_Q4_FORCE_COMPILE=1 forces a rebuild.
        force = os.environ.get("QWEN_Q4_FORCE_COMPILE") == "1"
        if not force:
            self.cache.load_manifest()
        cached = set() if force else set(self.cache.artifacts)
        # the kernels compile_all_kernels builds: the whole layer as one bfp16 kernel, else the QKV stage, O + FFN
        # (one bfp16 kernel, or five bf16 stages) and flash attention
        c = self.config
        if _bfp16_layer(c, seq_len, False, _BFP16_FIX):
            need = {"layer_bfp16"}
        elif _bfp16_offn_shapes(c, seq_len, c.emb_dim, c.hidden_dim):
            need = {"rms_qkv_bias_rope", "o_ffn_bfp16", "flash_attn"}
        else:
            need = {
                "rms_qkv_bias_rope",
                "flash_attn",
                "o_res_norm",
                "gate",
                "up",
                "swiglu",
                "down_add",
            }
        if not need.issubset(cached):
            compile_all_kernels(self.cache, self.config, seq_len, cpu_attn=False)
        else:
            print(
                "[qwen_q4_prefill] using cached prefill ELFs (skip compile)", flush=True
            )
        if "lm_head_gemv" not in cached:
            from qwen25_3b_decode import build_lm_head_gemv_qwen_module

            self.cache.compile_and_cache(
                "lm_head_gemv",
                build_lm_head_gemv_qwen_module(D),
                {"verbose": self.cache.verbose, **self._lm_backend},
            )
            self.cache._save_manifest()

        # Per-layer KV cache (roped K + biased raw V), [MAX_L, n_kv*head_dim].
        self.kv_k = [np.zeros((self.MAX_L, DK), bfloat16) for _ in range(n_layers)]
        self.kv_v = [np.zeros((self.MAX_L, DV), bfloat16) for _ in range(n_layers)]
        self._weights = None
        self._dev_t = 0.0  # accumulated NPU dispatch time (s)
        self._op_t = {}  # per-op NPU dispatch time (s)

    def _dev(self, fn, *a, tag="?"):
        import time

        t = time.time()
        r = fn(*a)
        dt = time.time() - t
        self._dev_t += dt
        self._op_t[tag] = self._op_t.get(tag, 0.0) + dt
        return r

    # ---- causal_lm interface ----
    def load_weights(self, model=None):
        """Load the Q4NX weights (bundle, or an HF checkpoint quantized on load),
        dequant to bf16 on the host, and pre-load every projection into resident
        per-layer BOs."""
        model = model or MODEL_DEFAULT
        self._weights = load_q4_weights(
            model, config=self.config, n_layers=self.n_layers
        )
        self._preload()

    def _preload(self):
        """Resident BOs: prefill block weights (written once, then skipped via
        static_input_indices) + the 19 LM-head partitions."""
        from qwen25_3b_prefill import preload_prefill_weights

        for i, lw in enumerate(self._weights.layers):
            lw._layer_idx = i  # per-layer BO isolation
        preload_prefill_weights(
            self._weights, self.config, self.cache, self.seq, self._rope_lut
        )
        self._preload_lm_head_gemv()

    def _preload_lm_head_gemv(self):
        """Build the 19 padded bf16 lm_head partitions [8192, D] and write them
        into resident BOs once (static; skipped thereafter)."""
        self._lm_parts = []
        for p in range(_LM_N_PARTITIONS):
            n0 = p * _LM_N_PART
            n1 = min(n0 + _LM_N_PART, VOCAB)
            w = np.zeros((_LM_N_PART, D), bfloat16)
            if n1 > n0:
                w[: n1 - n0] = np.asarray(self._weights.lm_head[n0:n1], bfloat16)
            self._lm_parts.append(w)
        self._lm_head_npu(np.zeros(D, bfloat16))  # warm/allocate resident BOs

    def _lm_head_npu(self, hidden_bf16):
        """On-device final logits from a single bf16 hidden row [D] -> [VOCAB]."""
        lm_inputs = [np.ascontiguousarray(hidden_bf16, bfloat16)]
        for p in range(_LM_N_PARTITIONS):
            lm_inputs.append(self._lm_parts[p])
            lm_inputs.append(np.zeros(_LM_N_PART, bfloat16))
        res = self.cache.load_and_run(
            "lm_head_gemv",
            self._lm_backend,
            *lm_inputs,
            output_indices=[2 + 2 * p for p in range(_LM_N_PARTITIONS)],
            static_input_indices={1 + 2 * p for p in range(_LM_N_PARTITIONS)},
            intermediate_indices={2 + 2 * p for p in range(_LM_N_PARTITIONS)},
        )
        return np.concatenate(
            [np.asarray(res[2 + 2 * p], np.float32) for p in range(_LM_N_PARTITIONS)]
        )[:VOCAB]

    def _run_layer(self, x, k, N):
        """One Qwen2.5 transformer block fully on-device. Captures roped-K and
        biased-V into the KV cache (the decode hand-off)."""
        from qwen25_3b_prefill import run_transformer_block_qwen25

        out, inter = self._dev(
            run_transformer_block_qwen25,
            x,
            self._weights.layers[k],
            self._rope_lut,
            self.config,
            self.cache,
            k,
            False,  # cpu_attn=False -> NPU flash attention
            False,  # verbose
            tag="layer",
        )
        if "k_heads" in inter:  # per head [n_kv][S][hd] (the bfp16 layer)
            for dst, src in (
                (self.kv_k[k], inter["k_heads"]),
                (self.kv_v[k], inter["v_heads"]),
            ):
                dst[:N] = src[:, :N].transpose(1, 0, 2).reshape(N, -1)
        else:
            self.kv_k[k][:N] = np.asarray(inter["k_roped"], bfloat16).reshape(-1, DK)[
                :N
            ]
            self.kv_v[k][:N] = np.asarray(inter["v"], bfloat16).reshape(-1, DV)[:N]
        return out

    def prefill(self, ids, payload=None):
        assert self._weights is not None, "call load_weights() first"
        N = len(ids)
        assert N <= self.seq, (N, self.seq)
        # Single-shot prefill only: the embedding write and every layer's KV
        # write below are indexed from row 0, so a second call would silently
        # overwrite the cache from the start while current_context_length kept
        # accumulating. Fail loudly instead of corrupting.
        base = self.current_context_length
        assert base == 0, (
            f"incremental prefill is not supported (already prefilled {base} "
            f"tokens); construct a new instance or reset_context() first"
        )
        x = np.zeros((self.seq, D), bfloat16)
        x[:N] = np.asarray(self._weights.embed_table[list(ids)], bfloat16)
        for k in range(self.n_layers):
            x = self._run_layer(x, k, N)
        self.current_context_length = base + N
        # Final RMSNorm on the single prediction row (host, <1ms) + NPU LM head.
        xf = np.asarray(x[N - 1], np.float32)
        xn = (
            xf
            / np.sqrt((xf * xf).mean() + EPS)
            * np.asarray(self._weights.final_norm, np.float32)
        )
        self._last_hidden = xf
        return self._dev(self._lm_head_npu, np.asarray(xn, bfloat16), tag="lm_head")

    # ---- KV cache (causal_lm) ----
    def get_k_cache(self, layer_idx, idx):
        """Roped-K vector at position idx of a layer."""
        return self.kv_k[layer_idx][idx]

    def get_v_cache(self, layer_idx, idx):
        """Biased raw-V vector at position idx of a layer."""
        return self.kv_v[layer_idx][idx]

    def kv_view(self, layer_idx):
        """(roped_K, biased_V) for the filled context [0:ctx] -> decode hand-off."""
        c = self.current_context_length
        return self.kv_k[layer_idx][:c], self.kv_v[layer_idx][:c]

    def clear_context(self):
        self.current_context_length = 0
        for k in range(self.n_layers):
            self.kv_k[k][:] = 0
            self.kv_v[k][:] = 0

    def get_current_context_length(self):
        return self.current_context_length

    def set_context_length(self, L):
        self.current_context_length = L


def _main():
    ap = argparse.ArgumentParser(description="Qwen2.5-3B Q4_0 prefill on NPU2")
    ap.add_argument(
        "--compile-only",
        action="store_true",
        help="build/cache the prefill ELFs and exit (no weights, no NPU dispatch)",
    )
    ap.add_argument(
        "--n-layers", type=int, default=int(os.environ.get("NLAYERS", "36"))
    )
    ap.add_argument(
        "--seq-len",
        type=int,
        default=int(os.environ.get("QWEN_Q4_SEQ_LEN", "2048")),
        help="padded prefill length",
    )
    ap.add_argument("--cache-dir", default=os.environ.get("QWEN_Q4_CACHE_DIR") or None)
    ap.add_argument(
        "--bench-l",
        type=int,
        default=int(os.environ.get("QWEN_Q4_BENCH_L", "0")),
        help="warm TTFT benchmark at this context length",
    )
    ap.add_argument("--prompt", default=None, help="text prompt (needs transformers)")
    ap.add_argument(
        "--dump-kv",
        default=None,
        metavar="PATH.npz",
        help="write the prefill KV cache (roped K + biased V, per layer) plus the "
        "prompt ids to PATH.npz -- the hand-off to the fused NPU decode. Written "
        "as raw uint16 so the bf16 payload survives np.savez unchanged.",
    )
    ap.add_argument("--model", default=MODEL_DEFAULT)
    args = ap.parse_args()

    print(
        f"[qwen_q4_prefill] constructing seq_len={args.seq_len} "
        f"n_layers={args.n_layers} (compiling engines)...",
        flush=True,
    )
    model = Qwen25Q4Prefill(
        seq_len=args.seq_len, n_layers=args.n_layers, cache_dir=args.cache_dir
    )
    if args.compile_only:
        print("Compilation passed.", flush=True)
        return 0

    print("[qwen_q4_prefill] loading Q4_0 weights (host dequant)...", flush=True)
    model.load_weights(model=args.model)

    ids = PROMPT
    tok = None
    if args.prompt:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.model)
        ids = tok(args.prompt, return_tensors=None)["input_ids"]
    print(f"[qwen_q4_prefill] prefill prompt N={len(ids)} ...", flush=True)
    logits = model.prefill(ids)
    top = int(np.asarray(logits).argmax())
    txt = f" ({tok.decode([top])!r})" if tok else ""
    print(f"[qwen_q4_prefill] first-token argmax={top}{txt}", flush=True)
    ok = True
    if ids == PROMPT:
        ok = top == EXPECT_FIRST
        print(
            (
                "[qwen_q4_prefill] *** PARIS ***"
                if ok
                else f"[qwen_q4_prefill] MISS (expect {EXPECT_FIRST})"
            ),
            flush=True,
        )

    if args.dump_kv:
        c = model.get_current_context_length()
        np.savez(
            args.dump_kv,
            ids=np.asarray(ids, np.int64),
            ctx=np.int64(c),
            # bf16 payloads move as raw uint16: np.savez does not round-trip the
            # ml_dtypes bf16 dtype tag.
            k=np.stack([model.kv_k[l][:c] for l in range(model.n_layers)]).view(
                np.uint16
            ),
            v=np.stack([model.kv_v[l][:c] for l in range(model.n_layers)]).view(
                np.uint16
            ),
            hidden=np.asarray(model._last_hidden, np.float32),
        )
        print(
            f"[qwen_q4_prefill] KV dumped -> {args.dump_kv} "
            f"({model.n_layers} layers x {c} tokens)",
            flush=True,
        )

    if args.bench_l:
        import time

        model.clear_context()
        bench_ids = [int(t % VOCAB) for t in range(args.bench_l)]  # timing only
        print(f"[bench] warmup prefill L={args.bench_l}...", flush=True)
        model.prefill(bench_ids)
        model.clear_context()
        model._dev_t = 0.0
        model._op_t.clear()
        model.cache.profiler.enabled = True
        for d in (
            model.cache.profiler.kernel_times,
            model.cache.profiler.cpu_times,
            model.cache.profiler.kernel_breakdowns,
        ):
            d.clear()
        model.cache.profiler.layer_times.clear()
        print(f"[bench] timed prefill L={args.bench_l}...", flush=True)
        t0 = time.time()
        model.prefill(bench_ids)
        wall = time.time() - t0
        npu = model._dev_t
        print(
            f"\n[bench] L={args.bench_l}: WALL={wall*1000:.0f}ms "
            f"{args.bench_l/wall:.0f} tok/s prefill  |  "
            f"NPU-dispatch={npu*1000:.0f}ms {args.bench_l/npu:.0f} tok/s  |  "
            f"host={(wall-npu)*1000:.0f}ms",
            flush=True,
        )
        print(f"Time to first token (TTFT): {wall:.3f}s", flush=True)
        print(
            "[bench] per-op NPU: "
            + "  ".join(
                f"{k}={v*1000:.0f}ms"
                for k, v in sorted(model._op_t.items(), key=lambda x: -x[1])
            ),
            flush=True,
        )
        model.cache.profiler.report()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(_main())

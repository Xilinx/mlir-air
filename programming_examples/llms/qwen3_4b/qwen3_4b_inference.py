# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Qwen3-4B BF16 Inference on MLIR-AIR (NPU2).

Unified driver: NPU prefill (36 layers) + NPU decode (KV cache) + NPU LM-head.
Qwen3 deltas: QK-norm enabled (per-head RMSNorm q_norm/k_norm fused into the
NPU rms_qkv_qknorm_rope ELF), NO qkv bias, eps=1e-6, tied embeddings,
vocab=151936 LM-head per-partition. 4B dims: emb=2560, q_dim=4096 (32*128,
DECOUPLED o_proj), kv_dim=1024 (8*128), hidden=9728, head_dim=128, 36 layers.

Usage:
    cd build_peano
    python3 ../qwen3_4b_inference.py --compile-only
    python3 ../qwen3_4b_inference.py --run-only --n-tokens 32 --prompt "..."
    python3 ../qwen3_4b_inference.py --run-only --n-tokens 32 --profile
"""

import argparse
import os
import sys
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from ml_dtypes import bfloat16


from qwen3_4b_weights import LlamaConfig, load_weights, generate_rope_lut
from qwen3_4b_cpu_helpers import rms_norm

# programming_examples/ is published as the air_examples package rather than put
# on sys.path: every directory under it would otherwise become a top-level
# module name and shadow any installed package that shares it. Registered
# before the first air_examples import below, which needs it.
import types
from pathlib import Path

sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(Path(__file__).resolve().parents[2])
]

from air_examples.llms.shared.infra.cache import KernelCache, Profiler
from air_examples.llms.shared.infra.decode_bench import (  # noqa: E402
    bench_contexts as _bench_contexts,
    bench_rope_len as _bench_rope_len,
    bench_decode as _bench_decode,
)
from air_examples.llms.shared.infra.prefill_bench import (  # noqa: E402
    bench_prefill as _bench_prefill,
)
from qwen3_4b_prefill import (
    compile_all_kernels,
    run_transformer_block_qwen3,
    preload_prefill_weights,
)
from qwen3_4b_decode import (
    compile_decode_kernels,
    run_decode_block,
    _rms_qkv_qknorm_rope_gemv_backend,
    _gemv_backend,
    _lm_gemv_backend,
    _LM_N_PARTITIONS,
    _LM_N_PART,
)

import types
from pathlib import Path

EPS = 1e-6


# ---------------------------------------------------------------------------
# Streaming-decode helpers (BPE-safe incremental output)
# ---------------------------------------------------------------------------


class _StreamState:
    def __init__(self) -> None:
        self.printed_len: int = 0


def _delta_text(tokenizer: Any, ids: list, state: _StreamState) -> str:
    decoded = tokenizer.decode(ids, skip_special_tokens=True)
    delta = decoded[state.printed_len :]
    state.printed_len = len(decoded)
    return delta


# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------


@dataclass
class Session:
    config: Any
    seq_len: int
    weights: Any
    tokenizer: Any
    prefill_cache: Any
    decode_cache: Any
    rope_lut_bf16: np.ndarray
    model_variant: str


# ---------------------------------------------------------------------------
# Runtime preparation
# ---------------------------------------------------------------------------


def prepare_runtime(
    prefill_cache, decode_cache, weights, config, seq_len, rope_lut_bf16
):
    """One-time runtime init: transpose decode GEMV weights, tag layer idx,
    pre-load prefill + decode + LM-head BOs."""
    print(f"\n{'='*60}")
    print("Preparing runtime (one-time init, outside profiling scope)...")
    print(f"{'='*60}")
    t0 = time.time()

    emb_dim = config.emb_dim
    n_heads = config.n_heads
    n_kv_heads = config.n_kv_heads
    head_dim = config.head_dim
    hidden_dim = config.hidden_dim
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim

    # 1. Pre-transpose decode GEMV weights. GEMV expects W[out, in]; HF/our
    #    loader stores projections as (in, out) (y = x @ W), so transpose.
    if not hasattr(weights, "_decode_weights_transposed"):
        print("  Pre-transposing weights for decode GEMV...")
        for lw in weights.layers:
            lw._wq_t = np.ascontiguousarray(
                lw.wq.astype(bfloat16).reshape(emb_dim, q_dim).T
            )  # (q_dim, emb)
            lw._wk_t = np.ascontiguousarray(
                lw.wk.astype(bfloat16).reshape(emb_dim, kv_dim).T
            )  # (kv_dim, emb)
            lw._wv_t = np.ascontiguousarray(
                lw.wv.astype(bfloat16).reshape(emb_dim, kv_dim).T
            )  # (kv_dim, emb)
            lw._wo_t = np.ascontiguousarray(
                lw.wo.astype(bfloat16).reshape(q_dim, emb_dim).T
            )  # (emb, q_dim)
            lw._wgate_t = np.ascontiguousarray(
                lw.w_gate.astype(bfloat16).reshape(emb_dim, hidden_dim).T
            )  # (hidden, emb)
            lw._wup_t = np.ascontiguousarray(
                lw.w_up.astype(bfloat16).reshape(emb_dim, hidden_dim).T
            )  # (hidden, emb)
            lw._wdown_t = np.ascontiguousarray(
                lw.w_down.astype(bfloat16).reshape(hidden_dim, emb_dim).T
            )  # (emb, hidden)
        weights._decode_weights_transposed = True

    # 2. Tag layer index for per-layer BO isolation.
    for i, lw in enumerate(weights.layers):
        lw._layer_idx = i

    # 3. Pre-load prefill block weights into per-layer BOs (skipped on the real
    #    prefill pass via static_input_indices).
    preload_prefill_weights(weights, config, prefill_cache, seq_len, rope_lut_bf16)

    # 3b. Originals are now resident in the prefill per-layer BOs. The prefill
    #    block runner still rebuilds its arg lists via np.asarray(lw.wX).reshape,
    #    so we cannot drop the attributes outright — instead swap each for a
    #    zero-stride broadcast of the same shape. reshape stays a no-op view and
    #    load_and_run skips the static re-write, but the backing buffer collapses
    #    to a single element (~7 GB reclaimed on 4B).
    _free_original_weight_numpy(weights, config)

    # 4. Pre-load decode weights into per-layer BOs + LM-head GEMV.
    _preload_decode_weights(decode_cache, weights, config)

    # 5. Decode weights are resident in per-layer BOs; drop the host
    #    GEMV-transposed copies (passed via static_input_indices at inference,
    #    so only their dtype is read afterward). Originals stay because the
    #    prefill block runner rebuilds its arg lists from them each pass.
    _free_transposed_weight_numpy(weights, config)

    t_prep = time.time() - t0
    print(f"  Runtime prepared in {t_prep:.1f}s")
    prefill_cache.profiler.preprocessing_s = t_prep
    decode_cache.profiler.preprocessing_s = t_prep


def _free_original_weight_numpy(weights, config):
    """Collapse the host numpy *originals* to zero-stride broadcasts after
    prefill preload.

    The prefill block runner rebuilds its arg lists each pass with
    np.asarray(lw.wX).reshape(...); a broadcast of the same shape keeps that a
    no-op view while dropping the buffer to one element. The weights are already
    resident in the prefill per-layer BOs and passed via static_input_indices,
    so the placeholder is never read for data.
    """
    import gc

    z = np.zeros((), dtype=bfloat16)
    for layer_idx in range(config.n_layers):
        lw = weights.layers[layer_idx]
        for attr in ("wq", "wk", "wv", "wo", "w_gate", "w_up", "w_down"):
            a = getattr(lw, attr, None)
            if a is not None and getattr(a, "size", 0) > 1:
                setattr(lw, attr, np.broadcast_to(z, a.shape))
    gc.collect()


def _free_transposed_weight_numpy(weights, config):
    """Release the host numpy GEMV-transposed decode weights after preload.

    They are resident in the decode per-layer BOs and passed via
    static_input_indices at inference, so `load_and_run` only reads their dtype.
    Replacing each with a 0-element bf16 stand-in frees a full weight set
    (scales with model size).
    """
    import gc

    for layer_idx in range(config.n_layers):
        lw = weights.layers[layer_idx]
        for attr in (
            "_wq_t",
            "_wk_t",
            "_wv_t",
            "_wo_t",
            "_wgate_t",
            "_wup_t",
            "_wdown_t",
        ):
            if hasattr(lw, attr):
                setattr(lw, attr, np.empty(0, dtype=bfloat16))
    gc.collect()


def _preload_decode_weights(decode_cache, weights, config):
    """Pre-load all decode block weights into per-layer BOs (skipped on
    subsequent calls via static_input_indices)."""
    if hasattr(weights, "_decode_weights_preloaded_to_bos"):
        return

    emb_dim = config.emb_dim
    n_heads = config.n_heads
    n_kv_heads = config.n_kv_heads
    head_dim = config.head_dim
    hidden_dim = config.hidden_dim
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    vocab_size = weights.lm_head.shape[0]

    print("  Pre-loading decode weights into per-layer BOs...")
    _was = decode_cache.profiler.enabled
    decode_cache.profiler.enabled = False

    lut_q_dummy = np.zeros(n_heads * head_dim, dtype=bfloat16)
    lut_k_dummy = np.zeros(n_kv_heads * head_dim, dtype=bfloat16)

    for li in range(config.n_layers):
        lw = weights.layers[li]

        # Fused decode ELF warmup (RMSNorm+QKV GEMV+QK-norm+RoPE). LUTs
        # (args 13/14) are position-dependent -> NOT static.
        decode_cache.load_and_run(
            "rms_qkv_qknorm_rope_gemv",
            _rms_qkv_qknorm_rope_gemv_backend(),
            np.zeros(emb_dim, dtype=bfloat16),  # 0 x_in
            lw.attn_norm.reshape(emb_dim).astype(bfloat16),  # 1 norm_w (static)
            np.zeros(emb_dim, dtype=bfloat16),  # 2 normed
            lw._wq_t,  # 3 wq (static)
            np.zeros(q_dim, dtype=bfloat16),  # 4 q
            lw._wk_t,  # 5 wk (static)
            np.zeros(kv_dim, dtype=bfloat16),  # 6 k
            lw._wv_t,  # 7 wv (static)
            np.zeros(kv_dim, dtype=bfloat16),  # 8 v
            np.asarray(lw.q_norm, bfloat16).reshape(head_dim),  # 9 q_norm (static)
            np.asarray(lw.k_norm, bfloat16).reshape(head_dim),  # 10 k_norm (static)
            np.zeros(q_dim, dtype=bfloat16),  # 11 q_n
            np.zeros(kv_dim, dtype=bfloat16),  # 12 k_n
            lut_q_dummy,  # 13 lut_q (dynamic)
            lut_k_dummy,  # 14 lut_k (dynamic)
            np.zeros(q_dim, dtype=bfloat16),  # 15 q_roped
            np.zeros(kv_dim, dtype=bfloat16),  # 16 k_roped
            output_indices=[8, 15, 16],
            static_input_indices={1, 3, 5, 7, 9, 10},
            intermediate_indices={2, 4, 6, 8, 11, 12, 15, 16},
            bo_key=f"rms_qkv_qknorm_rope_gemv_L{li}",
        )

        # o_gemv: weight static {0}.
        decode_cache.load_and_run(
            "o_gemv",
            _gemv_backend(False, "o_gemv"),
            lw._wo_t,
            np.zeros(q_dim, dtype=bfloat16),
            np.zeros(emb_dim, dtype=bfloat16),
            output_indices=[2],
            static_input_indices={0},
            intermediate_indices={2},
            bo_key=f"o_gemv_L{li}",
        )
        # gate_gemv / up_gemv: weight static {0}.
        decode_cache.load_and_run(
            "gate_gemv",
            _gemv_backend(False, "gate_gemv"),
            lw._wgate_t,
            np.zeros(emb_dim, dtype=bfloat16),
            np.zeros(hidden_dim, dtype=bfloat16),
            output_indices=[2],
            static_input_indices={0},
            intermediate_indices={2},
            bo_key=f"gate_gemv_L{li}",
        )
        decode_cache.load_and_run(
            "up_gemv",
            _gemv_backend(False, "up_gemv"),
            lw._wup_t,
            np.zeros(emb_dim, dtype=bfloat16),
            np.zeros(hidden_dim, dtype=bfloat16),
            output_indices=[2],
            static_input_indices={0},
            intermediate_indices={2},
            bo_key=f"up_gemv_L{li}",
        )
        # down_gemv: M=emb=2560, K=hidden=9728. Standalone GEMV ELF on NPU (only
        # the fused cascade overflowed L1). Weight static {0}.
        decode_cache.load_and_run(
            "down_gemv",
            _gemv_backend(False, "down_gemv", omit_pingpong=True),
            lw._wdown_t,
            np.zeros(hidden_dim, dtype=bfloat16),
            np.zeros(emb_dim, dtype=bfloat16),
            output_indices=[2],
            static_input_indices={0},
            intermediate_indices={2},
            bo_key=f"down_gemv_L{li}",
        )

    # LM-head GEMV weights (19 partitions, n_part=8192).
    weights._lm_weight_parts_gemv = []
    for p in range(_LM_N_PARTITIONS):
        n_start = p * _LM_N_PART
        n_end = min(n_start + _LM_N_PART, vocab_size)
        w = np.zeros((_LM_N_PART, emb_dim), dtype=bfloat16)
        if n_end > n_start:
            w[: n_end - n_start, :] = np.ascontiguousarray(
                weights.lm_head[n_start:n_end, :]
            ).astype(bfloat16)
        weights._lm_weight_parts_gemv.append(w)

    lm_inputs = [np.zeros(emb_dim, dtype=bfloat16)]
    for p in range(_LM_N_PARTITIONS):
        lm_inputs.append(weights._lm_weight_parts_gemv[p])
        lm_inputs.append(np.zeros(_LM_N_PART, dtype=bfloat16))
    decode_cache.load_and_run(
        "lm_head_gemv",
        _lm_gemv_backend(),
        *lm_inputs,
        output_indices=[2 + 2 * p for p in range(_LM_N_PARTITIONS)],
        static_input_indices={1 + 2 * p for p in range(_LM_N_PARTITIONS)},
        intermediate_indices={2 + 2 * p for p in range(_LM_N_PARTITIONS)},
    )

    decode_cache.profiler.enabled = _was
    weights._decode_weights_preloaded_to_bos = True
    print(f"  Pre-loaded {config.n_layers} decode layers + LM Head.")


# ---------------------------------------------------------------------------
# NPU LM-head (19-partition GEMV) — shared by prefill end + decode.
# ---------------------------------------------------------------------------


def _run_lm_head(decode_cache, weights, x_normed_bf16, vocab_size):
    lm_inputs = [x_normed_bf16.flatten().astype(bfloat16)]
    out_idx = []
    for p in range(_LM_N_PARTITIONS):
        lm_inputs.append(weights._lm_weight_parts_gemv[p])
        lm_inputs.append(np.zeros(_LM_N_PART, dtype=bfloat16))
        out_idx.append(2 + 2 * p)
    res = decode_cache.load_and_run(
        "lm_head_gemv",
        _lm_gemv_backend(),
        *lm_inputs,
        output_indices=out_idx,
        static_input_indices={1 + 2 * p for p in range(_LM_N_PARTITIONS)},
        intermediate_indices={2 + 2 * p for p in range(_LM_N_PARTITIONS)},
    )
    logits = np.zeros(vocab_size, dtype=np.float32)
    for p in range(_LM_N_PARTITIONS):
        n_start = p * _LM_N_PART
        n_end = min(n_start + _LM_N_PART, vocab_size)
        logits[n_start:n_end] = res[2 + 2 * p][: n_end - n_start].astype(np.float32)
    return logits


# ---------------------------------------------------------------------------
# NPU Prefill with KV cache extraction
# ---------------------------------------------------------------------------


def run_npu_prefill(
    token_ids,
    weights,
    config,
    prefill_cache,
    decode_cache,
    rope_lut_bf16,
    max_seq,
    tokenizer,
    cpu_attn=True,
    profile=False,
    quiet=False,
    logits_from=None,
    prompt_len=None,
):
    """Run NPU prefill (36 Qwen3 layers) and extract KV cache.

    Returns: (prefill_token, logits_row, k_cache, v_cache, prompt_len).
    With logits_from, logits_row is [prompt_len - logits_from, vocab].
    K cache stores k_roped (AFTER bias AND RoPE); V stores bias-added projection.
    """
    if prompt_len is None:
        # Counting non-EOS tokens would stop short of a prompt that holds EOS,
        # as a chat template's turn ends do; the caller knows where it ends.
        raise ValueError("run_npu_prefill needs prompt_len, the unpadded length")
    seq_len = len(token_ids)
    emb_dim = config.emb_dim
    n_kv_heads = config.n_kv_heads
    head_dim = config.head_dim
    vocab_size = weights.lm_head.shape[0]

    k_cache = np.zeros((config.n_layers, n_kv_heads, max_seq, head_dim), dtype=bfloat16)
    v_cache = np.zeros((config.n_layers, n_kv_heads, max_seq, head_dim), dtype=bfloat16)

    with prefill_cache.profiler.time_cpu("embed_lookup"):
        x_bf16 = weights.embed_table[token_ids].astype(np.float32).astype(bfloat16)

    if not quiet:
        print(f"Running NPU prefill ({config.n_layers} layers, seq_len={seq_len})...")
    t_start = time.time()

    for layer_idx in range(config.n_layers):
        t0 = prefill_cache.profiler.start_layer()
        x_bf16, inter = run_transformer_block_qwen3(
            x_bf16,
            weights.layers[layer_idx],
            rope_lut_bf16,
            config,
            prefill_cache,
            layer_idx=layer_idx,
            cpu_attn=cpu_attn,
            verbose=profile,
        )
        with prefill_cache.profiler.time_cpu("kv_cache_extract"):
            if "k_heads" in inter:  # already per head (the bfp16 layer)
                k_cache[layer_idx, :, :seq_len, :] = inter["k_heads"]
                v_cache[layer_idx, :, :seq_len, :] = inter["v_heads"]
                prefill_cache.profiler.end_layer(layer_idx, t0)
                continue
            k_roped = inter["k_roped"]
            v_biased = inter["v"]
            k_cache[layer_idx, :, :seq_len, :] = (
                k_roped.astype(bfloat16)
                .reshape(seq_len, n_kv_heads, head_dim)
                .transpose(1, 0, 2)
            )
            v_cache[layer_idx, :, :seq_len, :] = (
                v_biased.astype(bfloat16)
                .reshape(seq_len, n_kv_heads, head_dim)
                .transpose(1, 0, 2)
            )
        prefill_cache.profiler.end_layer(layer_idx, t0)

    # Final RMSNorm (eps=1e-6) on the prediction-position row + NPU LM-head.
    pred_pos = prompt_len - 1
    with prefill_cache.profiler.time_cpu("final_rms_norm"):
        last_hidden = np.asarray(x_bf16, dtype=np.float32)[pred_pos : pred_pos + 1]
        last_normed = (
            rms_norm(last_hidden, weights.final_norm, eps=EPS)
            .flatten()
            .astype(bfloat16)
        )

    logits_row = _run_lm_head(decode_cache, weights, last_normed, vocab_size)
    prefill_token = int(np.argmax(logits_row))
    if logits_from is not None:
        # Every row from logits_from on, through the same final norm and
        # NPU LM head as the prediction row.
        hidden = np.asarray(x_bf16, dtype=np.float32)
        logits_row = np.stack(
            [
                _run_lm_head(
                    decode_cache,
                    weights,
                    rms_norm(hidden[r : r + 1], weights.final_norm, eps=EPS)
                    .flatten()
                    .astype(bfloat16),
                    vocab_size,
                )
                for r in range(logits_from, prompt_len)
            ]
        )

    t_prefill = time.time() - t_start
    if not quiet:
        print(f"NPU prefill done in {t_prefill:.2f}s. First token: {prefill_token}")
    return prefill_token, logits_row, k_cache, v_cache, prompt_len


# ---------------------------------------------------------------------------
# Single decode step
# ---------------------------------------------------------------------------


def run_npu_decode_step(
    x_decode_bf16,
    weights,
    config,
    decode_cache,
    rope_lut_bf16,
    k_cache,
    v_cache,
    current_pos,
):
    """Run one NPU decode step: 36 blocks + final RMSNorm + LM-head."""
    vocab_size = weights.lm_head.shape[0]
    x = x_decode_bf16.copy()
    for layer_idx in range(config.n_layers):
        t0 = decode_cache.profiler.start_layer()
        x, _ = run_decode_block(
            x,
            weights.layers[layer_idx],
            decode_cache,
            config,
            k_cache[layer_idx],
            v_cache[layer_idx],
            current_pos,
            rope_lut_bf16,
        )
        decode_cache.profiler.end_layer(layer_idx, t0)

    with decode_cache.profiler.time_cpu("final_rms_norm"):
        x_normed = rms_norm(
            x.astype(np.float32).reshape(1, config.emb_dim), weights.final_norm, eps=EPS
        )
    logits = _run_lm_head(
        decode_cache, weights, x_normed.flatten().astype(bfloat16), vocab_size
    )
    next_token = int(np.argmax(logits))
    return next_token, logits


# ---------------------------------------------------------------------------
# Full generation
# ---------------------------------------------------------------------------


def generate(
    prompt_tokens,
    weights,
    config,
    prefill_cache,
    decode_cache,
    rope_lut_bf16,
    tokenizer,
    n_tokens=10,
    profile=False,
    cpu_attn=True,
    on_token=None,
    ttft_start=None,
    prompt_len=None,
):
    seq_len = len(prompt_tokens)
    max_seq = seq_len + n_tokens
    streaming = on_token is not None
    if ttft_start is None:
        ttft_start = time.perf_counter()

    if not streaming:
        print(f"\n{'='*60}")
        print(f"Qwen3 Inference: prompt_len={seq_len}, n_tokens={n_tokens}")
        print(f"{'='*60}\n")

    prefill_token, _logits, k_cache, v_cache, prompt_len = run_npu_prefill(
        prompt_tokens,
        weights,
        config,
        prefill_cache,
        decode_cache,
        rope_lut_bf16,
        max_seq,
        tokenizer=tokenizer,
        cpu_attn=cpu_attn,
        profile=profile,
        quiet=True,
        prompt_len=prompt_len,
    )

    ttft = time.perf_counter() - ttft_start
    if not streaming:
        print(f"Time to first token (TTFT): {ttft:.2f}s. First token: {prefill_token}")

    generated_tokens = [prefill_token]
    current_pos = prompt_len
    x_decode = weights.embed_table[prefill_token].astype(bfloat16)

    stream_state = _StreamState() if streaming else None
    if streaming:
        on_token(prefill_token, _delta_text(tokenizer, generated_tokens, stream_state))

    if not streaming:
        print(f"\nDecoding {n_tokens} tokens...")
    t_dec = time.time()

    eos_ids = {tokenizer.eos_token_id}
    eot = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(eot, int) and eot >= 0:
        eos_ids.add(eot)

    for _ in range(n_tokens):
        next_token, _ = run_npu_decode_step(
            x_decode,
            weights,
            config,
            decode_cache,
            rope_lut_bf16,
            k_cache,
            v_cache,
            current_pos,
        )
        generated_tokens.append(next_token)
        current_pos += 1
        with decode_cache.profiler.time_cpu("embed_lookup"):
            x_decode = weights.embed_table[next_token].astype(bfloat16)
        if streaming:
            on_token(next_token, _delta_text(tokenizer, generated_tokens, stream_state))
        if next_token in eos_ids:
            break

    t_decode = time.time() - t_dec
    n_gen = len(generated_tokens) - 1
    if not streaming and n_gen > 0:
        print(
            f"\nGenerated {n_gen} tokens in {t_decode:.2f}s ({n_gen / t_decode:.2f} tok/s)"
        )

    if prefill_cache.profiler.enabled:
        print(f"\n{'='*60}\nPREFILL detail")
        prefill_cache.profiler.report()
    if decode_cache.profiler.enabled:
        print(f"\n{'='*60}\nDECODE detail")
        decode_cache.profiler.report()

    return generated_tokens


# ---------------------------------------------------------------------------
# Session lifecycle
# ---------------------------------------------------------------------------

MODEL_CHOICES = {"base": "Qwen/Qwen3-4B", "instruct": "Qwen/Qwen3-4B"}


def build_session(args) -> Session:
    config = LlamaConfig()
    seq_len = args.seq_len

    # Cache entries are keyed on kernel name alone, so two seq_lens must not
    # share a directory: the second would silently load the first's ELFs.
    prefill_cache = KernelCache(
        args.cache_dir or "prefill_kernel_cache",
        verbose=args.verbose,
        profiler=Profiler(enabled=args.profile),
    )
    decode_cache = KernelCache(
        "decode_kernel_cache",
        verbose=args.verbose,
        profiler=Profiler(enabled=args.profile),
    )

    if not args.run_only:
        print("Compiling prefill kernels...")
        compile_all_kernels(
            prefill_cache, config, seq_len, verbose=args.verbose, cpu_attn=args.cpu_attn
        )
        print("\nCompiling decode kernels...")
        compile_decode_kernels(decode_cache, config, verbose=args.verbose)

    if args.compile_only:
        print("\nCompilation passed.")
        sys.exit(0)

    if args.run_only:
        prefill_cache.load_manifest()
        decode_cache.load_manifest()

    model_id = MODEL_CHOICES.get(args.model, args.model)
    print(f"\nLoading weights ({model_id})...")
    weights = load_weights(model_id, config=config)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    # The decode sweep attends from positions far past the prefill length, so
    # the LUT is sized to the deepest benched context when there is one.
    rope_lut_bf16 = generate_rope_lut(
        config=config, seq_len=max(seq_len + args.n_tokens, _bench_rope_len(args))
    ).astype(bfloat16)

    prepare_runtime(
        prefill_cache, decode_cache, weights, config, seq_len, rope_lut_bf16
    )

    return Session(
        config=config,
        seq_len=seq_len,
        weights=weights,
        tokenizer=tokenizer,
        prefill_cache=prefill_cache,
        decode_cache=decode_cache,
        rope_lut_bf16=rope_lut_bf16,
        model_variant=args.model,
    )


def _tokenize_prompt(session: Session, prompt_text: str) -> list:
    if session.model_variant == "instruct":
        messages = [{"role": "user", "content": prompt_text}]
        chat_text = session.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return session.tokenizer.encode(chat_text)
    return session.tokenizer.encode(prompt_text)


def run_once(
    session, prompt_text, *, n_tokens, profile=False, cpu_attn=True, on_token=None
):
    ttft_start = time.perf_counter()
    with session.prefill_cache.profiler.time_cpu("tokenize"):
        tokens = _tokenize_prompt(session, prompt_text)
    prompt_len_actual = len(tokens)
    with session.prefill_cache.profiler.time_cpu("eos_pad"):
        if len(tokens) < session.seq_len:
            tokens = tokens + [session.tokenizer.eos_token_id] * (
                session.seq_len - len(tokens)
            )
    generated = generate(
        tokens,
        session.weights,
        session.config,
        session.prefill_cache,
        session.decode_cache,
        session.rope_lut_bf16,
        tokenizer=session.tokenizer,
        n_tokens=n_tokens,
        profile=profile,
        cpu_attn=cpu_attn,
        on_token=on_token,
        ttft_start=ttft_start,
        prompt_len=prompt_len_actual,
    )
    return generated, prompt_len_actual


def bench_prefill(session, cpu_attn=False):
    """Warm prefill TTFT at session.seq_len, via the shared bench."""
    _bench_prefill(session, run_npu_prefill, cpu_attn=cpu_attn)


def bench_decode(session, contexts):
    """Decode tok/s at each KV depth, via the shared host-attention bench."""
    _bench_decode(session, contexts, run_npu_decode_step)


def _print_one_shot_output(session, prompt_text, generated, prompt_len_actual):
    print(f"\n{'='*60}")
    if session.model_variant == "instruct":
        response = session.tokenizer.decode(generated, skip_special_tokens=True).strip()
        print(f"Q: {prompt_text}")
        print(f"A: {response}")
    else:
        prompt_tokens = _tokenize_prompt(session, prompt_text)
        all_tokens = prompt_tokens[:prompt_len_actual] + generated
        print("Generated text:")
        print(session.tokenizer.decode(all_tokens))


def repl_loop(session, args):
    print("\nInteractive mode — Ctrl-D or /quit to exit.\n")

    def _cb(_tid, delta):
        sys.stdout.write(delta)
        sys.stdout.flush()

    while True:
        try:
            prompt = input("Prompt> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not prompt:
            continue
        if prompt in ("/quit", "/exit"):
            return
        sys.stdout.write("\nResponse: ")
        sys.stdout.flush()
        try:
            run_once(
                session,
                prompt,
                n_tokens=args.n_tokens,
                profile=False,
                cpu_attn=args.cpu_attn,
                on_token=_cb,
            )
        except KeyboardInterrupt:
            print("\n[interrupted]")
            continue
        print("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Qwen3-4B Inference (NPU)")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--run-only", action="store_true")
    parser.add_argument("--n-tokens", type=int, default=10)
    parser.add_argument("--profile", action="store_true")
    # Default: NPU head-first FlashAttention. Pass --cpu-attn to fall back to
    # the FP32 host attention reference.
    parser.add_argument("--cpu-attn", action="store_true", default=False)
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--prompt", type=str, default="What is the capital of France?")
    parser.add_argument(
        "--model", type=str, choices=["base", "instruct"], default="instruct"
    )
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument(
        "--seq-len",
        type=int,
        default=int(os.environ.get("LLM_SEQ_LEN", "2048")),
        help="Padded prompt length the prefill engines are built for "
        "(multiple of 256; default: 2048)",
    )
    parser.add_argument(
        "--cache-dir",
        default=os.environ.get("LLM_CACHE_DIR") or None,
        help="Prefill kernel cache directory. Must differ per --seq-len: cache "
        "entries are keyed on kernel name, not on shape",
    )
    parser.add_argument(
        "--bench-prefill",
        action="store_true",
        help="Warm prefill-only TTFT at --seq-len on a synthetic prompt, then "
        "exit (latency only, not a correctness gate)",
    )
    parser.add_argument(
        "--bench-decode",
        default="",
        help="Comma-separated KV depths to measure decode tok/s at, in one "
        "session, then exit (latency only, not a correctness gate)",
    )
    args = parser.parse_args()

    if args.interactive:
        if args.compile_only:
            parser.error("--interactive cannot be combined with --compile-only")
        if not args.run_only:
            parser.error("--interactive requires --run-only")
        args.profile = False

    session = build_session(args)

    if args.bench_decode:
        bench_decode(session, _bench_contexts(args))
    elif args.bench_prefill:
        bench_prefill(session, cpu_attn=args.cpu_attn)
    elif args.interactive:
        repl_loop(session, args)
    else:
        generated, plen = run_once(
            session,
            args.prompt,
            n_tokens=args.n_tokens,
            profile=args.profile,
            cpu_attn=args.cpu_attn,
        )
        _print_one_shot_output(session, args.prompt, generated, plen)

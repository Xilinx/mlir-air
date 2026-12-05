# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Verify adapter for the Hy-Memory-30B-A3B example.

Drives the decode `make run` uses: the 48 layers in one dispatch and the LM
head in a second, per token. The prompt goes through the decode a token at a
time. prefill_logits() (accuracy.py --path prefill, lm_eval loglikelihood)
runs the prompt on the fused prefill device instead (FUSED_PREFILL_DIR) and
every requested row through the decode's LM head. The NPU runs FastFlowLM's
bundle (Q4_K projections and experts, Q8 LM head, quantized from the
checkpoint below); the gate compares it against that checkpoint's bf16
forward, and build_dequant_hf_model gives accuracy.py that checkpoint with the
bundle's values in place of its own.

The decode builds in ./build_verify. Pointed at via
`--runner=hy_memory_30b_a3b_q4nx.verify_adapter`.
"""

from __future__ import annotations

import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

_THIS_DIR = Path(__file__).resolve().parent
_VERIFY = _THIS_DIR.parent / "verify"
for _p in (str(_VERIFY), str(_THIS_DIR)):
    while _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

from runners._records import DecodeStepRecord, PrefillRecord  # noqa: E402

import hy_memory_30b_a3b_q4nx_weights as _w  # noqa: E402


@dataclass
class HyMemoryConfig:
    n_layers: int = _w.N_LAYERS
    emb_dim: int = _w.D
    n_heads: int = _w.NQ
    head_dim: int = _w.DH
    n_kv_heads: int = _w.NKV
    vocab_size: int = _w.VOCAB


# one instruction-tuned checkpoint
MODEL_CHOICES = {"base": _w.HF_REPO, "instruct": _w.HF_REPO}
DEFAULT_MODEL = "instruct"
# the quantized weights, as bundle_path() resolves them; a dequant reference's
# cache is keyed on it (accuracy.py reads every *MODEL_SOURCE)
BUNDLE_MODEL_SOURCE = os.environ.get("Q4NX_MODEL_SOURCE") or _w.REPO


def build_config():
    return HyMemoryConfig()


def resolve_model(model_choice_or_id: str) -> str:
    """The checkpoint at the revision the bundle was quantized from, as a
    local snapshot, so the tokenizer and the bf16 reference load that one."""
    name = MODEL_CHOICES.get(model_choice_or_id, model_choice_or_id)
    if name != _w.HF_REPO:
        return name
    from huggingface_hub import snapshot_download

    return snapshot_download(_w.HF_REPO, revision=_w.HF_REVISION)


def hf_reference(npu_model_name: str) -> str:
    return npu_model_name


def load_bf16(hf_ref_model: str):
    """The checkpoint in bf16 on the CPU. Its config.json gives the experts'
    (and the shared expert's) width as expert_hidden_dim, which Transformers'
    hy_v3 does not read: it sizes them by moe_intermediate_size, so the
    checkpoint loads only with that set to the former."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(hf_ref_model)
    cfg.moe_intermediate_size = cfg.expert_hidden_dim
    return AutoModelForCausalLM.from_pretrained(
        hf_ref_model, config=cfg, dtype=torch.bfloat16, low_cpu_mem_usage=True
    )


def build_hf_model(npu_model_name: str, hf_ref_model: str, config):
    """The `make verify` reference: the bf16 checkpoint (load_bf16)."""
    return load_bf16(hf_ref_model)


def q4k_values(reader, name, rows, K, path):
    """The values the NPU's GEMMs take for the Q4_K tensor `name` on `path`.
    The decode reads the blocks as stored, w = d * sc * q + dmin * m exactly.
    The prefill device holds each group's d * sc and dmin * m rounded to bf16
    (hostops q4k_prefill) and dequantizes from those."""
    if path == "decode":
        return reader.dequant(name, rows, K)
    q, sc, mn = reader.q4(name, rows, K)
    return q * np.repeat(sc, _w.G, 1) + np.repeat(mn, _w.G, 1)


def expert_values(Wt, layer, parts, shape, path):
    """HF's stacked [experts, rows, K] parameter from the bundle's per-layer
    expert tensors, one expert at a time: gate_up_proj joins an expert's gate
    and up rows, down_proj is its down rows."""
    E, rows, K = shape
    n = rows // len(parts)
    out = np.empty(shape, np.float32)
    for e in range(E):
        for i, p in enumerate(parts):
            name = _w.name(layer, f"mlp.{p}_exps_proj.weight")
            sub = Wt.rows(name, e * n, (e + 1) * n)
            out[e, i * n : (i + 1) * n] = q4k_values(sub, name, n, K, path)
    return out


# HF parameter suffix -> bundle tensor suffix, per layer kind
_ATTN = {
    f"self_attn.{p}.weight": f"self_attn.{p}.weight"
    for p in ("q_proj", "k_proj", "v_proj", "o_proj")
}
_DENSE = {
    f"mlp.{p}_proj.weight": f"mlp.{p}_proj.weight" for p in ("gate", "up", "down")
}
_SHARED = {
    f"mlp.shared_experts.{p}_proj.weight": f"mlp.share_{p}_exps_proj.weight"
    for p in ("gate", "up", "down")
}
_EXPERTS = {
    "mlp.experts.gate_up_proj": ("gate", "up"),
    "mlp.experts.down_proj": ("down",),
}


def dequant_weights(Wt, n_layers, path):
    """(HF parameter, fn(shape) -> values) for every tensor the NPU runs from
    the bundle `Wt` in a form other than the checkpoint's: the attention
    projections, dense FFN, shared expert and experts (Q4_K, q4k_values) and
    the LM head (Q8, the same on both paths: prefill rows go through the
    decode's LM head). The embedding, norms, router and expert bias are the
    checkpoint's values unchanged."""
    from dequant_reference import LM_HEAD

    weights = [(LM_HEAD, lambda shape: Wt.dequant("lm_head.weight", *shape))]
    for l in range(n_layers):
        L = f"model.layers.{l}."
        tensors = dict(_ATTN, **(_DENSE if _w.is_dense(l) else _SHARED))
        for hf, part in tensors.items():
            name = _w.name(l, part)
            weights.append(
                (L + hf, lambda shape, n=name: q4k_values(Wt, n, *shape, path))
            )
        if _w.is_dense(l):
            continue
        for hf, parts in _EXPERTS.items():
            weights.append(
                (
                    L + hf,
                    lambda shape, l=l, parts=parts: expert_values(
                        Wt, l, parts, shape, path
                    ),
                )
            )
    return weights


def build_dequant_hf_model(
    npu_model_name: str, hf_ref_model: str, config, path: str = "decode"
):
    """The `make accuracy ACC_REF=dequant` reference: the bf16 checkpoint
    (load_bf16) with the values the NPU runs on `path` (dequant_weights)."""
    from dequant_reference import dequantized_reference

    weights = dequant_weights(_w.HyMemoryQ4nx(), config.n_layers, path)
    return dequantized_reference(hf_ref_model, weights, model=load_bf16(hf_ref_model))


def build_runner(
    model_name: str,
    config,
    max_seq: int,
    tokenizer,
    *,
    npu_attn: bool = True,
    lite_mode: bool = False,
):
    # the decode's cache length is a multiple of 16
    return NpuRunner(-(-max_seq // 16) * 16)


class NpuRunner:
    name = "npu_q4k"

    def __init__(self, maxl):
        import filelock

        import hy_memory_30b_a3b_q4nx_decode as dec

        self._w = _w.HyMemoryQ4nx()
        self._pf = None
        self._lock = filelock.FileLock(os.path.join(tempfile.gettempdir(), "npu.lock"))
        self._lock.acquire()
        build = (Path.cwd() / "build_verify").resolve()
        build.mkdir(parents=True, exist_ok=True)
        here = os.getcwd()
        os.chdir(build)
        try:
            self.dec = dec.load(self._w, maxl)
            self.maxl = maxl
        finally:
            os.chdir(here)

    def __del__(self):
        # the prefill's hardware contexts go before the lock that covers them
        self._pf = None
        lock = getattr(self, "_lock", None)
        if lock is not None and lock.is_locked:
            lock.release()

    def _step(self, tok, pos):
        # position pos writes cache row pos
        if pos >= self.maxl:
            raise SystemExit(
                f"position {pos} is past the decode's {self.maxl}-position cache"
            )
        x = np.asarray(self._w.embed([int(tok)])[0]).astype(bfloat16)
        return np.asarray(self.dec.step(x, pos + 1), np.float32)

    def prefill(self, prompt_tokens: np.ndarray) -> PrefillRecord:
        ids = [int(t) for t in prompt_tokens]
        for pos, t in enumerate(ids):
            logits = self._step(t, pos)
        return PrefillRecord(
            layer_intermediates=[{} for _ in range(_w.N_LAYERS)],
            final_hidden_normed=np.empty((0,), np.float32),
            logits_at_pred=logits,
            top1_token=int(logits.argmax()),
        )

    def _prefill(self):
        """The fused prefill engine, built on first use."""
        if self._pf is None:
            import prefill as P

            fused = os.environ.get("FUSED_PREFILL_DIR")
            if not fused or not (Path(fused) / "manifest.json").is_file():
                raise SystemExit(
                    "prefill_logits needs the fused prefill build in"
                    f" FUSED_PREFILL_DIR (now {fused!r}): make compile-fused-prefill"
                )
            self._pf = P.HyPrefill(Path(fused), self._w)
        return self._pf

    def prefill_logits(self, prompt_tokens: np.ndarray, logits_from: int):
        """Logits of the prompt's rows from logits_from on, from one fused
        prefill: each row's hidden state through the decode's LM head, as
        `make run` takes the last row's. The decode's KV cache is untouched."""
        ids = [int(t) for t in prompt_tokens]
        pf = self._prefill()
        x = pf.prefill(ids)
        # its hardware contexts slow the decode's dispatches
        pf.suspend()
        xb = x[logits_from:].astype(bfloat16)
        return np.stack(
            [
                np.asarray(self.dec.head(r, logits_from + i + 1), np.float32)
                for i, r in enumerate(xb)
            ]
        )

    def decode_step(self, input_token: int, current_pos: int) -> DecodeStepRecord:
        logits = self._step(input_token, current_pos)
        return DecodeStepRecord(lm_head_logits=logits, top1_token=int(logits.argmax()))

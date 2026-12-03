# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Verify adapter for the Qwen3-Coder-30B-A3B example.

Drives the decode `make run` uses: the 48 layers in one dispatch and the LM
head in a second, per token. The prompt goes through the decode a token at a
time. prefill_logits() (accuracy.py --path prefill, lm_eval loglikelihood) runs
the prompt on the fused prefill device instead (FUSED_PREFILL_DIR) and every
requested row through the decode's LM head. The NPU runs this example's Q4_K
bundle (quantized from the checkpoint below); the gate compares it against
that checkpoint's bf16 forward, and build_dequant_hf_model gives accuracy.py
that checkpoint with the bundle's values in place of its own.

Pointed at via `--runner=qwen3_coder_30b_a3b_q4k.verify_adapter`.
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

import qwen3_coder_30b_a3b_q4k_weights as _w  # noqa: E402


@dataclass
class Qwen3CoderConfig:
    n_layers: int = _w.N_LAYERS
    emb_dim: int = _w.D
    n_heads: int = _w.NQ
    head_dim: int = _w.DH
    n_kv_heads: int = _w.NKV
    vocab_size: int = _w.VOCAB


# one instruction-tuned checkpoint
MODEL_CHOICES = {"base": _w.REPO, "instruct": _w.REPO}
DEFAULT_MODEL = "instruct"
# the quantized weights: a dequant reference is keyed on this file too
BUNDLE_MODEL_SOURCE = str(_w.bundle_path())
# the decode's KV cache: the gate's prompts and their new tokens
_MAXL = int(os.environ.get("QWEN3C_VERIFY_MAXL", "256"))


def build_config():
    return Qwen3CoderConfig()


def resolve_model(model_choice_or_id: str) -> str:
    """The checkpoint at the revision the bundle is quantized from, as a
    local snapshot, so the tokenizer and the bf16 reference load that one."""
    name = MODEL_CHOICES.get(model_choice_or_id, model_choice_or_id)
    if name != _w.REPO:
        return name
    from huggingface_hub import snapshot_download

    return snapshot_download(_w.REPO, revision=_w.REVISION)


def hf_reference(npu_model_name: str) -> str:
    return npu_model_name


_ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")
# HF's stacked expert parameters: the bundle tensors each one joins along its
# rows, per expert
_EXPERTS = {"gate_up_proj": ("gate", "up"), "down_proj": ("down",)}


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
    expert tensors, one expert at a time."""
    E, rows, K = shape
    n = rows // len(parts)
    out = np.empty(shape, np.float32)
    for e in range(E):
        for i, p in enumerate(parts):
            name = _w.name(layer, f"mlp.{p}_exps_proj.weight")
            sub = Wt.rows(name, e * n, (e + 1) * n)
            out[e, i * n : (i + 1) * n] = q4k_values(sub, name, n, K, path)
    return out


def dequant_weights(Wt, n_layers, path):
    """(HF parameter, fn(shape) -> values) for every tensor the NPU runs from
    the bundle `Wt` in a form other than the checkpoint's: the attention
    projections and experts (Q4_K, q4k_values) and the LM head (Q8, the same
    on both paths: prefill rows go through the decode's LM head). The
    embedding, norms and router are the checkpoint's bf16 values unchanged."""
    from dequant_reference import LM_HEAD

    weights = [(LM_HEAD, lambda shape: Wt.dequant("lm_head.weight", *shape))]
    for l in range(n_layers):
        for p in _ATTN:
            name = _w.name(l, f"self_attn.{p}.weight")
            weights.append(
                (
                    f"model.layers.{l}.self_attn.{p}.weight",
                    lambda shape, n=name: q4k_values(Wt, n, *shape, path),
                )
            )
        for hf, parts in _EXPERTS.items():
            weights.append(
                (
                    f"model.layers.{l}.mlp.experts.{hf}",
                    lambda shape, l=l, parts=parts: expert_values(
                        Wt, l, parts, shape, path
                    ),
                )
            )
    return weights


def build_dequant_hf_model(
    npu_model_name: str, hf_ref_model: str, config, path: str = "decode"
):
    """The `make accuracy ACC_REF=dequant` reference: the bf16 checkpoint with
    the values the NPU runs on `path` (dequant_weights)."""
    from dequant_reference import dequantized_reference

    weights = dequant_weights(_w.Qwen3CoderQ4k(), config.n_layers, path)
    return dequantized_reference(hf_ref_model, weights)


def build_runner(
    model_name: str,
    config,
    max_seq: int,
    tokenizer,
    *,
    npu_attn: bool = True,
    lite_mode: bool = False,
):
    return NpuRunner()


class NpuRunner:
    name = "npu_q4k"

    def __init__(self):
        import filelock

        import qwen3_coder_30b_a3b_q4k_decode as dec

        self._w = _w.Qwen3CoderQ4k()
        self._pf = None
        self._lock = filelock.FileLock(os.path.join(tempfile.gettempdir(), "npu.lock"))
        self._lock.acquire()
        build = Path(os.environ.get("QWEN3C_VERIFY_DIR", "build_verify")).resolve()
        build.mkdir(parents=True, exist_ok=True)
        here = os.getcwd()
        os.chdir(build)
        try:
            self.dec = dec.load(self._w, _MAXL)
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
        if pos >= _MAXL:
            raise SystemExit(
                f"position {pos} is past the decode's {_MAXL}-position cache"
                " (QWEN3C_VERIFY_MAXL)"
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
            self._pf = P.Q3CPrefill(Path(fused), self._w)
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

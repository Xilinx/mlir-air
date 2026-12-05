# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Verify adapter for the Hy-Memory-30B-A3B example.

Drives the decode `make run` uses: the 48 layers in one dispatch and the LM
head in a second, per token. The prompt goes through the decode a token at a
time. The NPU runs FastFlowLM's bundle (Q4_K projections and experts, Q8 LM
head, quantized from the checkpoint below); the gate compares it against that
checkpoint's bf16 forward.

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

    def decode_step(self, input_token: int, current_pos: int) -> DecodeStepRecord:
        logits = self._step(input_token, current_pos)
        return DecodeStepRecord(lm_head_logits=logits, top1_token=int(logits.argmax()))

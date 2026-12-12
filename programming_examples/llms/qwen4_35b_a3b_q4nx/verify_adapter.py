# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Verify adapter for Qwen4-35B-A3B Q4NX (fused prefill + 40-layer decode),
for `make accuracy` (verify/accuracy.py) and `make tasks`
(verify/lm_eval_npu.py).

Drives the path `make run` uses (qwen4_35b_a3b_q4nx_inference.py): the
prompt on the shared fused_prefill device (prefill.Qwen4Prefill), its state
handed to the decode (Q4Decoder.seed), the first token from the decode's LM
head on the head mixer's output of the last row, then one 40-layer dispatch
and one LM head dispatch per token.

REFERENCE. FastFlowLM's bundle (FastFlowLM/Qwen4-35B-A3B-NPU2) is a
quantization of Qwen/Qwen4-35B-A3B, pinned here. The bf16 reference is that
checkpoint's text model (hf_model.checkpoint_lm); the dequant reference is
transformers' model with the bundle's own values (hf_model.text_model). Both
run on the CPU and gather the n-gram rows from their files.

The decode is built in the working directory (`make accuracy` runs in
ACC_DIR) for the sequence length the tool asks for; the prefill build is
FUSED_PREFILL_DIR. Pointed at via `--runner=qwen4_35b_a3b_q4nx.verify_adapter`.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
_VERIFY = HERE.parent / "verify"
if str(_VERIFY) not in sys.path:
    sys.path.insert(0, str(_VERIFY))

import qwen4_35b_a3b_q4nx_weights as W  # noqa: E402
from runners._records import DecodeStepRecord, PrefillRecord  # noqa: E402

HF_REPO = "Qwen/Qwen4-35B-A3B"
HF_REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"


def _bundle_source():
    """The bundle the NPU loads: $Q4NX_MODEL_SOURCE / $QWEN4_FLM_DIR as
    W.bundle_path takes them, else its cached download when there is one (a
    file, so the accuracy cache keys on it), else the repo id."""
    src = os.environ.get("Q4NX_MODEL_SOURCE") or os.environ.get("QWEN4_FLM_DIR")
    if src:
        return src
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache(W.REPO, "model.q4nx", revision=W.REVISION)
    return path if isinstance(path, str) else W.REPO


Q4NX_MODEL_SOURCE = _bundle_source()


def _ngram_source():
    """The n-gram table the NPU and the dequant reference read, as
    W.Qwen4Q4nx.ngram finds it: $QWEN4_NGRAM_FILE, else the file the
    bundle's metadata names next to it, else its cached download; the repo id
    while neither is local. A weight source of its own, so the accuracy cache
    keys on it."""
    if os.environ.get("QWEN4_NGRAM_FILE"):
        return os.environ["QWEN4_NGRAM_FILE"]
    src = Path(Q4NX_MODEL_SOURCE)
    bundle = src / "model.q4nx" if src.is_dir() else src
    if not bundle.is_file():
        return W.REPO
    name = W.read_header(bundle)[1]["ple.table_file"]
    if (bundle.parent / name).is_file():
        return str(bundle.parent / name)
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache(W.REPO, name, revision=W.REVISION)
    return path if isinstance(path, str) else W.REPO


NGRAM_MODEL_SOURCE = _ngram_source()


@dataclass
class Qwen4Config:
    n_layers: int = W.N_LAYERS
    emb_dim: int = W.D
    n_heads: int = W.NQ
    head_dim: int = W.DH
    n_kv_heads: int = W.NKV
    n_experts: int = W.N_EXPERTS
    moe_dim: int = W.I_EXP
    vocab_size: int = W.VOCAB


# one checkpoint, thinking and non-thinking chat in one
MODEL_CHOICES = {"base": HF_REPO, "instruct": HF_REPO}
DEFAULT_MODEL = "instruct"


def build_config():
    return Qwen4Config()


def resolve_model(model_choice_or_id: str) -> str:
    """The pinned revision's local snapshot (downloaded on first use), its
    config and tokenizer files: the NPU and the dequant reference need no
    more, and load_bf16 fetches the weights."""
    repo = MODEL_CHOICES.get(model_choice_or_id, model_choice_or_id)
    if repo != HF_REPO:
        return repo
    from huggingface_hub import snapshot_download

    return snapshot_download(
        repo,
        revision=HF_REVISION,
        allow_patterns=["*.json", "*.txt", "*.jinja"],
    )


def tokenizer_name(model_name: str) -> str:
    """The bundle's tokenizer, the one the NPU driver encodes with (the
    checkpoint's own needs its remote code): next to the bundle, as
    W.Qwen4Q4nx.tokenizer takes it, else W.REPO's at its pinned revision."""
    src = Path(Q4NX_MODEL_SOURCE)
    local = src if src.is_dir() else src.parent
    if (local / "tokenizer.json").is_file():
        return str(local)
    from huggingface_hub import snapshot_download

    return snapshot_download(
        W.REPO,
        revision=W.REVISION,
        allow_patterns=["tokenizer*", "*.jinja"],
    )


def load_bf16(hf_ref_model: str):
    """The checkpoint's text model in bf16 (hf_model.checkpoint_lm), its
    weights fetched into resolve_model's snapshot first."""
    import hf_model as H

    path = Path(hf_ref_model)
    if not any(path.glob("*.safetensors")):
        from huggingface_hub import snapshot_download

        path = snapshot_download(
            HF_REPO, revision=HF_REVISION, allow_patterns=["*.json", "*.safetensors"]
        )
    return H.checkpoint_lm(path)


def build_dequant_hf_model(
    npu_model_name: str, hf_ref_model: str, config, path: str = "decode"
):
    """The `make accuracy ACC_REF=dequant` reference: transformers' model in
    bf16 with the values the NPU runs on `path` (hf_model.text_model)."""
    import torch

    import hf_model as H

    w = W.Qwen4Q4nx()
    return H.text_model(w, H.bundle_config(w), torch.bfloat16, lm=True, path=path)


def build_runner(
    model_name: str,
    config,
    max_seq: int,
    tokenizer,
    *,
    npu_attn: bool = True,
    lite_mode: bool = False,
):
    return NpuRunner(max_seq)


class NpuRunner:
    """prefill() runs the fused prefill, hands its state to the decode and
    returns the LM head's logits of the last row; decode_step() runs one
    token through the decode; prefill_logits() runs the LM head on each
    requested row of one prefill."""

    name = "npu_q4nx"

    def __init__(self, max_seq: int):
        import json
        import tempfile

        import filelock

        import hc_host as HC
        import qwen4_35b_a3b_q4nx_decode as Dec
        from prefill import Qwen4Prefill

        fused = os.environ.get("FUSED_PREFILL_DIR")
        if not fused or not (Path(fused) / "manifest.json").is_file():
            raise SystemExit(
                f"FUSED_PREFILL_DIR={fused!r}: no fused prefill build "
                "(make compile-fused-prefill)"
            )
        self.max_prompt = json.loads((Path(fused) / "manifest.json").read_text())[
            "max_len"
        ]
        # the decode holds the whole sequence: its context is compiled in
        self.maxl = -(-max_seq // 16) * 16
        waves = W.N_LAYERS // Dec.PER_WAVE
        layers = list(range(W.N_LAYERS))
        arts = Dec.compile_all(waves, self.maxl)
        self.w = w = W.Qwen4Q4nx()
        self.head_mix = lambda x: HC.head_mix(w, x.reshape(W.HC, W.D))
        # the device is held from the first context to the last dispatch, as
        # the inference driver holds it
        self.lock = filelock.FileLock(os.path.join(tempfile.gettempdir(), "npu.lock"))
        self.lock.acquire()
        self.dec = Dec.Q4Decoder(arts, w, layers, waves, self.maxl)
        self.pf = Qwen4Prefill(fused, w, layers)
        self.pos = 0

    def _prefill(self, prompt_tokens):
        import torch

        ids = [int(t) for t in prompt_tokens]
        if len(ids) > self.max_prompt:
            raise ValueError(
                f"{len(ids)} tokens exceed the prefill's {self.max_prompt}"
            )
        self.pf.reset()
        with torch.no_grad():
            res = self.pf.forward(ids, lm=False)
        return ids, res.numpy()

    def _head(self, row):
        return np.asarray(self.dec.lm(self.head_mix(row)), np.float32)

    def prefill(self, prompt_tokens: np.ndarray) -> PrefillRecord:
        ids, res = self._prefill(prompt_tokens)
        self.dec.reset()
        self.dec.seed(*self.pf.handoff())
        logits = self._head(res[-1])
        self.pos = len(ids)
        # The decode runs all 40 layers in one dispatch and the prefill keeps
        # no per-layer probes: one empty dict per layer for the diagnosis
        # lens, which skips layers without data.
        return PrefillRecord(
            layer_intermediates=[{} for _ in range(W.N_LAYERS)],
            final_hidden_normed=np.empty((0,), dtype=np.float32),
            logits_at_pred=logits,
            top1_token=int(logits.argmax()),
        )

    def prefill_logits(self, prompt_tokens: np.ndarray, logits_from: int):
        """Logits of the prompt's rows from logits_from on, from one prefill,
        each row through the head mixer and the decode's LM head
        (accuracy.py --path prefill, lm_eval_npu.py loglikelihood). The
        decode state is left as it was."""
        ids, res = self._prefill(prompt_tokens)
        return np.stack([self._head(res[r]) for r in range(logits_from, len(ids))])

    def decode_step(self, input_token: int, current_pos: int) -> DecodeStepRecord:
        assert current_pos == self.pos, (current_pos, self.pos)
        if current_pos + 1 > self.maxl:
            raise ValueError(f"position {current_pos} is past the decode's {self.maxl}")
        logits = np.asarray(
            self.dec.step(int(input_token), current_pos + 1), np.float32
        )
        self.pos += 1
        return DecodeStepRecord(lm_head_logits=logits, top1_token=int(logits.argmax()))

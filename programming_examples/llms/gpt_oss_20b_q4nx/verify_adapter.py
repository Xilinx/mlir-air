# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Verify adapter for GPT-OSS-20B on FastFlowLM's bundle (Q4_1 attention and
LM head, MXFP4 experts), for accuracy.py and lm_eval_npu.py.

Drives the path `make run` uses (gpt_oss_20b_q4nx_inference.py): a prompt of
prefill.MIN_PREFILL tokens or more goes through the fused prefill device up
to its last token, whose K and V are handed to the 24-layer decode; that last
token takes a decode step, whose LM head gives the first logits. A shorter
prompt goes through the decode a token at a time. The fused prefill shares
the decode's expert buffer, so the experts are resident once.

The fused prefill has no LM head of its own: in `make run` every logit comes
from the decode. prefill_logits() (accuracy.py --path prefill, lm_eval_npu.py
loglikelihood) therefore takes the prefill's final hidden states, rows from
logits_from on, and applies the final norm and the bundle's Q4_1 LM head,
dequantized, on the host in float32. Those rows measure the NPU prefill's 24
layers; the head they are scored through is exact, not the decode's.

REFERENCE. openai/gpt-oss-20b. Its checkpoint stores the experts as MXFP4;
without Triton and the `kernels` package (as on these hosts) transformers
dequantizes them to bf16 at load, which is exact: every MXFP4 value is a
bf16 value. The bundle's experts are the checkpoint's MXFP4 blocks
re-laid-out (check_vs_hf.py weights compares them element for element), so
the dequant reference only replaces the Q4_1 tensors (dequant_weights).

The build directory and the fused prefill build come from the Makefile
(GPT_OSS_BUILD_DIR, FUSED_PREFILL_DIR). Pointed at via
`--runner=gpt_oss_20b_q4nx.verify_adapter`.
"""

from __future__ import annotations

import os
import sys
import tempfile
import types
from dataclasses import dataclass
from pathlib import Path

import filelock
import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_VERIFY = _THIS_DIR.parent / "verify"
if str(_VERIFY) not in sys.path:
    sys.path.insert(0, str(_VERIFY))

from runners._records import DecodeStepRecord, PrefillRecord  # noqa: E402

# The model is imported as the air_examples package, not through sys.path.
sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(Path(__file__).resolve().parents[2])
]
from air_examples.llms.gpt_oss_20b_q4nx import (  # noqa: E402
    gpt_oss_20b_q4nx_weights as g,
)

HF_REPO = "openai/gpt-oss-20b"


@dataclass
class GptOssConfig:
    n_layers: int = g.N_LAYERS
    emb_dim: int = g.D
    n_heads: int = g.N_Q_HEADS
    head_dim: int = g.DH
    n_kv_heads: int = g.N_KV_HEADS
    hidden_dim: int = g.INTER
    vocab_size: int = g.VOCAB


# gpt-oss-20b ships one (instruction- and reasoning-tuned) checkpoint.
MODEL_CHOICES = {"instruct": HF_REPO}
DEFAULT_MODEL = "instruct"


def _bundle_source():
    """The bundle's local directory (GPT_OSS_FLM_DIR, or the pinned revision's
    snapshot if it is cached), which accuracy.py keys a dequant reference on.
    Looked up without the network, so importing the adapter never downloads."""
    local = os.environ.get("GPT_OSS_FLM_DIR")
    if local:
        return local
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache(g.FLM_REPO, "model.q4nx", revision=g.FLM_REVISION)
    return str(Path(path).parent) if isinstance(path, str) else g.FLM_REPO


Q4NX_MODEL_SOURCE = _bundle_source()


def build_config():
    return GptOssConfig()


def resolve_model(model_choice_or_id: str) -> str:
    return MODEL_CHOICES.get(model_choice_or_id, model_choice_or_id)


def hf_reference(npu_model_name: str) -> str:
    return npu_model_name


# HF projection -> key of GptOssQ4nx.attn()
_ATTN = {"q_proj": "wq", "k_proj": "wk", "v_proj": "wv", "o_proj": "wo"}


def dequant_weights(w, n_layers):
    """(HF parameter, fn(shape) -> values) for every tensor the NPU runs from
    the bundle `w` (GptOssQ4nx's interface) in a form other than the
    checkpoint's: the Q4_1 attention projections and LM head, scale * q + min.
    Both paths read the same blocks: the decode as they are, the fused prefill
    unpacked (prefill_fused.q4_1_raw) and repacked with the same bf16 scale
    and min. Everything else the NPU reads -- the MXFP4 experts and their
    biases, router, attention biases, sinks, norms and embedding -- is the
    checkpoint's own values."""
    held = {}

    def attn(layer, key, shape):
        if layer not in held:
            held.clear()  # one layer's projections at a time
            held[layer] = w.attn(layer)
        t = held[layer][key]
        if tuple(t.shape) != tuple(shape):
            raise ValueError(f"layer {layer} {key}: {tuple(t.shape)} vs HF {shape}")
        return t.numpy()

    weights = [
        (
            f"model.layers.{k}.self_attn.{proj}.weight",
            lambda shape, k=k, key=key: attn(k, key, shape),
        )
        for k in range(n_layers)
        for proj, key in _ATTN.items()
    ]
    weights.append(("lm_head.weight", lambda shape: w.lm_head().numpy()))
    return weights


def build_dequant_hf_model(npu_model_name: str, hf_ref_model: str, config):
    """The `make accuracy ACC_REF=dequant` reference: the bf16 checkpoint with
    the bundle's Q4_1 tensors dequantized (dequant_weights). The same for the
    decode and the prefill path."""
    from dequant_reference import dequantized_reference

    model = dequantized_reference(
        hf_ref_model, dequant_weights(g.GptOssQ4nx(), config.n_layers)
    )
    # The experts must be the dense bf16 tensors the MXFP4 blocks dequantize
    # to; with Triton and `kernels` installed transformers keeps them packed
    # and runs its own MXFP4 kernels instead.
    experts = model.model.layers[0].mlp.experts
    if experts.gate_up_proj.dtype != model.dtype:
        raise SystemExit(
            f"{hf_ref_model}: experts loaded as {experts.gate_up_proj.dtype}, "
            "not dequantized"
        )
    return model


def build_runner(
    model_name: str,
    config,
    max_seq: int,
    tokenizer,
    *,
    npu_attn: bool = True,
    lite_mode: bool = False,
):
    if not npu_attn:
        raise ValueError("gpt_oss_20b_q4nx runs attention on the NPU only")
    return NpuRunner(max_seq)


def host_logits(x, final_norm, head):
    """[rows, vocab] float32 logits of final hidden states x [rows, D]: the
    final norm and the LM head, in float32."""
    import torch

    x = torch.as_tensor(np.asarray(x, np.float32))
    return (g.rmsnorm(x, final_norm) @ head.T).numpy()


class NpuRunner:
    """prefill() runs the prompt the way the driver does and returns its last
    row's logits from the decode; decode_step() dispatches one token."""

    name = "npu_q4nx"

    def __init__(self, max_seq):
        # The example's modules import one another by their file names.
        if str(_THIS_DIR) not in sys.path:
            sys.path.insert(0, str(_THIS_DIR))
        import gpt_oss_20b_q4nx_decode as dec
        import gpt_oss_20b_q4nx_weights as gw
        import prefill
        import prefill_fused

        self.g = gw
        self.min_prefill = prefill.MIN_PREFILL
        # the decode is built for a whole number of 16-token KV blocks
        self.maxl = -(-max_seq // 16) * 16
        build = Path(os.environ.get("GPT_OSS_BUILD_DIR", "build_decode")).resolve()
        cwd = os.getcwd()
        try:
            elf, kernel = dec.compile_decode(self.maxl, gw.N_LAYERS, build)
        finally:
            os.chdir(cwd)  # compile_decode builds in its directory
        fused = os.environ.get("FUSED_PREFILL_DIR")
        if not fused:
            raise SystemExit("FUSED_PREFILL_DIR: no fused prefill build given")
        self.w = gw.GptOssQ4nx()
        # The device is held from the first hardware context to the last
        # dispatch, as the inference driver holds it.
        self.lock = filelock.FileLock(os.path.join(tempfile.gettempdir(), "npu.lock"))
        self.lock.acquire()
        self.npu = dec.NpuDecoder(elf, kernel, self.maxl, range(gw.N_LAYERS), self.w)
        self.pf = prefill_fused.GptOssFused(
            Path(fused), self.w, we=(self.npu.bo["WE"], 0)
        )
        self._final = self.w.final_norm()
        self._head = None  # the host LM head, built on first use
        self.pos = None

    def _step(self, token, pos):
        _, logits = self.npu.step(int(token), pos + 1)
        return logits.numpy()

    def prefill(self, prompt_tokens: np.ndarray) -> PrefillRecord:
        ids = [int(t) for t in prompt_tokens]
        n = len(ids)
        if n > self.maxl:
            raise ValueError(f"prompt of {n} tokens exceeds the decode's {self.maxl}")
        first = 0
        if n >= self.min_prefill and n - 1 <= self.pf.max_len:
            self.npu.seed_kv(self.pf.prefill(ids[:-1]))
            first = n - 1
        for t in range(first, n):
            logits = self._step(ids[t], t)
        self.pos = n
        logits = np.asarray(logits, np.float32)
        # No per-layer probes: the decode runs all 24 layers in one dispatch.
        return PrefillRecord(
            layer_intermediates=[{} for _ in range(self.g.N_LAYERS)],
            final_hidden_normed=np.empty((0,), dtype=np.float32),
            logits_at_pred=logits,
            top1_token=int(logits.argmax()),
        )

    def prefill_logits(self, prompt_tokens: np.ndarray, logits_from: int):
        """Logits of the prompt's rows from logits_from on, from one fused
        prefill of the whole prompt, through the host LM head (see the module
        docstring). No decode follows."""
        ids = [int(t) for t in prompt_tokens]
        self.pf.prefill(ids)
        self.pos = None
        if self._head is None:
            self._head = self.w.lm_head()
        return host_logits(self.pf.x[logits_from:], self._final, self._head)

    def decode_step(self, input_token: int, current_pos: int) -> DecodeStepRecord:
        assert current_pos == self.pos, (current_pos, self.pos)
        logits = np.asarray(self._step(input_token, current_pos), np.float32)
        self.pos += 1
        return DecodeStepRecord(
            lm_head_logits=logits,
            top1_token=int(logits.argmax()),
        )

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Verify adapter for the Q4NX Gemma4-E2B example, and (through
../gemma4_e4b_q4nx/verify_adapter.py, which selects GEMMA4_VARIANT=e4b) E4B.

The NPU runs FastFlowLM's 4-bit `model.q4nx` bundle; the reference is the bf16
HF checkpoint that bundle was built from. The shared verify gate compares
NPU-q4nx vs HF-bf16 (top-k token-set inclusion), the same NPU-vs-bf16 proxy the
Llama, Qwen and Gemma3 Q4NX adapters use.

REFERENCE CHECKPOINT. `unsloth/gemma-4-E2B-it` mirrors `google/gemma-4-E2B-it`,
which is what FastFlowLM's converter builds the bundle from. Both are ungated at
the time of writing; the unsloth mirror is used for the same reason the Gemma3
adapter uses one, so a future license gate on the google repo cannot redden CI.

Gemma4-E2B is multimodal (`Gemma4ForConditionalGeneration`) and only the text
half is compared -- the NPU example implements only that. `AutoModelForCausalLM`
loads the repo whole, as it does for Gemma3-4B, so the shared `HfRunner` needs no
special case.

Like the other fused Q4NX examples the decode is a superkernel rather than a
per-op pipeline: prefill runs through `Gemma4Q4nxPrefill` and each decode step
through the one-xclbin `FusedDecoder`, so this adapter drives those two
components directly to satisfy the shared `prefill()` / `decode_step()` contract.

Pointed at via `--runner=gemma4_e2b_q4nx.verify_adapter`.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_LLMS_DIR = _THIS_DIR.parent
_VERIFY = _LLMS_DIR / "verify"
for _p in (str(_VERIFY), str(_THIS_DIR)):
    while _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

from runners import fused_prefill  # noqa: E402
from runners._records import DecodeStepRecord, PrefillRecord  # noqa: E402

import gemma4_e2b_q4nx_weights as gw  # noqa: E402

_N_LAYERS = gw.NUM_LAYERS


@dataclass
class Gemma4Config:
    """The four fields the shared HfRunner reads, from gemma4_e2b_q4nx_weights.

    head_dim and hidden_dim are PER LAYER CLASS on this model (256/512 and
    6144/12288); the sliding-class values are carried here because HfRunner only
    uses n_layers materially -- it slices hidden_states by it. A single number
    would be wrong for any other purpose.
    """

    n_layers: int = _N_LAYERS
    emb_dim: int = gw.D
    n_heads: int = gw.N_Q_HEADS
    head_dim: int = gw.DH_SLIDING
    n_kv_heads: int = gw.N_KV_HEADS
    hidden_dim: int = gw.INTER
    vocab_size: int = gw.VOCAB


# Gemma4 ships instruction-tuned only in the shape this example targets.
MODEL_CHOICES = {
    "instruct": {"e2b": "unsloth/gemma-4-E2B-it", "e4b": "unsloth/gemma-4-E4B-it"}[
        gw.VARIANT
    ],
}
DEFAULT_MODEL = "instruct"

# The Gemma4 tokenizer does not add <bos>; the verify runner prepends it.
PROMPT_BOS = 2

# NPU weight source: the FastFlowLM Q4NX bundle (NOT the bf16 reference above).
# Same default as the inference driver / Makefile.
Q4NX_MODEL_SOURCE = gw.MODEL_DEFAULT

# Padded prefill length. Every prefill ELF is built for it, so it is a rebuild
# rather than a runtime knob (same constraint as the other Q4NX examples).
_SEQ_LEN = int(os.environ.get("Q4NX_SEQ_LEN", "2048"))

# Projections the bundle stores in Q4NX, by their name in both the bundle and
# the HF text model.
_PROJ = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.up_proj",
    "mlp.gate_proj",
    "mlp.down_proj",
)
_HF_TEXT = "model.language_model."


def dequant_weights(qm, n_layers):
    """(HF parameter, fn(shape) -> values) for every tensor the NPU runs from
    the bundle `qm` in a form other than the checkpoint's: the Q4NX projections
    and lm_head, and the two int8 embedding tables. Both tables are stored
    multiplied by the scale HF applies at lookup; dividing by HF's bf16 copy of
    that scale makes the lookup return the bundle's row. A KV-shared layer has
    no k/v projections in HF and reads none on the NPU."""
    from dequant_reference import LM_HEAD
    from ml_dtypes import bfloat16

    def table(name, scale):
        t = qm.embed_table(name)
        t /= np.float32(bfloat16(scale))
        return t

    # The head goes first: replacing it unties it from the embedding.
    weights = [(LM_HEAD, lambda shape: qm.dequant("lm_head.weight", *shape))]
    weights += [
        (
            f"{_HF_TEXT}layers.{k}.{p}.weight",
            lambda shape, n=f"model.layers.{k}.{p}.weight": qm.dequant(n, *shape),
        )
        for k in range(n_layers)
        for p in _PROJ
        if gw.owns_kv(k) or p not in ("self_attn.k_proj", "self_attn.v_proj")
    ]
    weights += [
        (
            f"{_HF_TEXT}embed_tokens.weight",
            lambda shape: table("model.embed_tokens.weight", gw.D**0.5),
        ),
        (
            f"{_HF_TEXT}embed_tokens_per_layer.weight",
            lambda shape: table("model.per_layer_token_embd.weight", gw.PLI_D**0.5),
        ),
    ]
    return weights


def build_dequant_hf_model(npu_model_name: str, hf_ref_model: str, config):
    """The `make accuracy ACC_REF=dequant` reference: the bf16 checkpoint with
    the values the NPU runs (dequant_weights), the same on both paths. The
    bundle's norms, PLE matrices and layer scalars are the checkpoint's own
    values, so they are left in place."""
    from dequant_reference import dequantized_reference

    qm = gw.Q4nxModel(Q4NX_MODEL_SOURCE)
    return dequantized_reference(hf_ref_model, dequant_weights(qm, config.n_layers))


def build_config():
    return Gemma4Config()


def resolve_model(model_choice_or_id: str) -> str:
    return MODEL_CHOICES.get(model_choice_or_id, model_choice_or_id)


def hf_reference(npu_model_name: str) -> str:
    """The bf16 reference. Unlike Qwen (which quantizes the reference itself),
    the NPU weights come from a separate Q4NX bundle, so the two differ."""
    return npu_model_name


def build_runner(
    model_name: str,
    config,
    max_seq: int,
    tokenizer,
    *,
    npu_attn: bool = True,
    lite_mode: bool = False,
):
    """Compile/load the Q4NX prefill + the fused Gemma4 decode, return an NpuRunner."""
    return NpuRunner(tokenizer=tokenizer, lite_mode=lite_mode)


class NpuRunner:
    """Adapter over the Q4NX batched prefill + one-xclbin fused Gemma4 decode.

    prefill() runs `Gemma4Q4nxPrefill` (full logits + the per-layer roped-K /
    normed-V seed) and seeds the decoder's KV cache; decode_step() dispatches one
    fused token (35 layers + the PLE branch + the LM head) through `FusedDecoder`.
    Mirrors the loop in `gemma4_e2b_q4nx_inference.generate`.
    """

    name = "npu_q4nx"

    def __init__(self, tokenizer, lite_mode: bool = False):
        self.lite_mode = lite_mode
        self._tokenizer = tokenizer

        from gemma4_e2b_q4nx_prefill import Gemma4Q4nxPrefill
        from gemma4_e2b_q4nx_inference import FusedDecoder

        self.prefiller = fused_prefill.load(gw.MODEL_DIR.name, Q4NX_MODEL_SOURCE)
        self.fused = self.prefiller is not None
        if not self.fused:
            self.prefiller = Gemma4Q4nxPrefill(
                seq_len=_SEQ_LEN, cache_dir=os.environ.get("Q4NX_CACHE_DIR") or None
            )
            self.prefiller.load_weights(model=Q4NX_MODEL_SOURCE)
        self.dec = FusedDecoder(model=Q4NX_MODEL_SOURCE)
        self.attn_maxl = self.dec.ATTN_MAXL
        self._P = 0

    def prefill(self, prompt_tokens: np.ndarray) -> PrefillRecord:
        ids = [int(t) for t in prompt_tokens]
        if len(ids) > self.attn_maxl:
            raise SystemExit(
                f"prompt is {len(ids)} tokens but the fused Gemma4 decode KV cache "
                f"caps at {self.attn_maxl}. Rebuild with a larger cap "
                f"(`make compile-decode-elf RUN_LBUILD=...`)."
            )
        self.prefiller.clear_context()
        logits = np.asarray(self.prefiller.prefill(ids), np.float32)
        first = int(logits.argmax())
        # Per-layer LISTS, not a stacked array: head_dim differs by layer class.
        ks, vs = self.prefiller.kv_stack()
        if hasattr(self.prefiller, "suspend"):
            self.prefiller.suspend()  # free its hw_context for the decoder
        self._P = ks[0].shape[0]
        self.dec.seed_kv(ks, vs, self._P)

        # The prefill produces the first token and the decode continues from it,
        # so no priming dispatch is needed: the runner's first decode_step is that
        # token at position P.

        # The Q4NX prefill does not expose per-layer ffn_out, and the decode runs
        # all 35 layers inside one dispatch, so the diagnosis lens has no per-layer
        # data. Return one empty dict per layer (len == n_layers) rather than an
        # empty list: the diagnosis path indexes layer_intermediates[li] per layer,
        # and `.get("ffn_out")` on an empty dict yields None, which the shared
        # runner skips gracefully (an empty list would IndexError).
        empty = np.empty((0,), dtype=np.float32)
        return PrefillRecord(
            layer_intermediates=[{} for _ in range(_N_LAYERS)],
            final_hidden_normed=empty,
            logits_at_pred=logits,
            top1_token=first,
        )

    def prefill_logits(self, prompt_tokens: np.ndarray, logits_from: int):
        """Logits of the prompt's rows from logits_from on, from one prefill
        (accuracy.py --path prefill, lm_eval_npu.py loglikelihood). Only the
        fused prefill produces them; the per-op prefill computes the last row
        alone."""
        if not self.fused:
            raise NotImplementedError(
                "the prefill path needs the fused prefill (make compile-fused-prefill)"
            )
        self.prefiller.clear_context()
        ids = [int(t) for t in prompt_tokens]
        logits = self.prefiller.prefill(ids, logits_from=logits_from)
        self.prefiller.suspend()  # free its hw_context for the decoder
        return np.asarray(logits, np.float32)

    def decode_step(self, input_token: int, current_pos: int) -> DecodeStepRecord:
        # `current_pos` is the absolute position of `input_token` (the runner
        # passes len(prompt) for the first generated token), which is what
        # dispatch() wants.
        logits = np.asarray(
            self.dec.dispatch(int(input_token), int(current_pos)), np.float32
        )
        return DecodeStepRecord(
            lm_head_logits=logits,
            top1_token=int(logits.argmax()),
        )

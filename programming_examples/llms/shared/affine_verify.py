# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""verify/ adapter for the affine-Q4 examples on the fused prefill.

A model's verify_adapter.py binds its name with adapter(). The runner is the
production session of the native configuration whose KV capacity covers the
runner's max_seq: the fused prefill for the prompt, its KV rows handed to the
fused decode, then one decode submission per token. The reference is the
pinned checkpoint; `make accuracy ACC_REF=dequant` replaces every matrix the
NPU runs in Q4 by its logical affine-Q4 values, dequantized.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
import importlib
import os
import sys
from pathlib import Path

import numpy as np

from .deployment import LLMS, build_root, configuration, read_task, runtime, spec


def _records():
    verify = str(LLMS / "verify")
    if verify not in sys.path:
        sys.path.insert(0, verify)
    from runners._records import DecodeStepRecord, PrefillRecord

    return PrefillRecord, DecodeStepRecord


def checkpoint_dir(model):
    """The pinned checkpoint (deployment_cli.checkpoint), as a local path."""
    from .deployment_cli import checkpoint

    return str(checkpoint(model, os.environ.get("AIR_MODEL_CHECKPOINT")))


@dataclass
class _Config:
    n_layers: int
    emb_dim: int
    n_heads: int
    head_dim: int
    n_kv_heads: int
    hidden_dim: int
    vocab_size: int


def build_config(model):
    c = importlib.import_module(f"air_examples.llms.{model}.common").Config()
    return _Config(
        c.n_layers,
        c.emb_dim,
        c.n_heads,
        c.head_dim,
        c.n_kv_heads,
        c.hidden_dim,
        c.vocab_size,
    )


def dequant_weights(q4):
    """(HF parameter name, fn(shape) -> values) of each Q4 matrix of the
    canonical tensors `q4` (CanonicalWeights), dequantized. Their names are
    the checkpoint's; the bf16 tensors stay the checkpoint's own."""
    return [
        (name, lambda shape, n=name: q4.dequant(n).reshape(shape))
        for name, e in q4.entries.items()
        if e["kind"] == "affine_q4_g32"
    ]


def build_dequant_hf_model(
    model, npu_model_name, hf_ref_model, config, trust_remote_code=False
):
    """The checkpoint with each Q4 matrix replaced by its logical affine-Q4
    values. The embedding stays the checkpoint's bf16. When the model ties its
    head to the embedding, the head gets its own Q4 copy, so the reference is
    untied to hold both. `trust_remote_code`: the checkpoint's own Python
    implementation is the model."""
    from .affine_q4 import CanonicalWeights

    verify = str(LLMS / "verify")
    if verify not in sys.path:
        sys.path.insert(0, verify)
    from dequant_reference import dequantized_reference

    q4 = CanonicalWeights(read_task(model)["assets"]["q4_root"])
    return dequantized_reference(hf_ref_model, dequant_weights(q4), trust_remote_code)


def _hold_device_lock(path="/tmp/mlir-air-npu.lock"):
    """Wait for the NPU lock and keep it until the process exits."""
    import fcntl

    handle = open(path, "a")
    fcntl.flock(handle, fcntl.LOCK_EX)
    return handle


def q4_manifest(model):
    """The manifest of the canonical Q4 tensors the NPU runs."""
    q4 = os.environ.get("AIR_MODEL_Q4_DIR", build_root(model) / "logical-q4")
    return str(Path(q4).resolve() / "manifest.json")


class Runner:
    """The production session of one native configuration."""

    name = "npu_affine_q4"

    def __init__(self, model, max_seq):
        # The device lock the CLI takes, held from the session's creation until
        # the process exits: the verify/ tools run all their NPU work on it.
        self._lock = _hold_device_lock()
        s = spec(model)
        configs = sorted(s["configurations"], key=lambda pc: pc[1])
        p = next((p for p, c in configs if c >= max_seq), configs[-1][0])
        selected = configuration(model, p)
        self.n_layers = build_config(model).n_layers
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        work = build_root(model) / "runs" / f"{stamp}-verify-adapter"
        factory = importlib.import_module(
            f"air_examples.llms.{model}.session"
        ).create_session
        print(
            f"[verify] {model}: fused prefill + decode of configuration "
            f"{selected['id']} (KV capacity {selected['capacity']})",
            flush=True,
        )
        self.session = factory(
            task=read_task(model, selected), runtime=runtime(model, selected, work)
        )

    def prefill(self, prompt_tokens):
        PrefillRecord, _ = _records()
        logits = self.session.prefill(np.asarray(prompt_tokens).reshape(-1))
        self.session.finish_prefill()
        # The decode runs every layer in one submission: no per-layer data.
        return PrefillRecord(
            layer_intermediates=[{} for _ in range(self.n_layers)],
            final_hidden_normed=np.empty(0, np.float32),
            logits_at_pred=logits,
            top1_token=int(np.argmax(logits)),
        )

    def prefill_logits(self, prompt_tokens, logits_from):
        """Logits of the prompt's rows from logits_from on, from one prefill."""
        return self.session.prefill_logits(
            np.asarray(prompt_tokens).reshape(-1), logits_from
        )

    def decode_step(self, input_token, current_pos):
        _, DecodeStepRecord = _records()
        logits = np.asarray(
            self.session.decode_step(int(input_token), int(current_pos)), np.float32
        )
        return DecodeStepRecord(lm_head_logits=logits, top1_token=int(logits.argmax()))


def pinned_snapshot(repo, revision, patterns):
    """The files of `repo` at `revision` matching `patterns`, as a local
    directory (from the HF cache when offline)."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.constants import HF_HUB_OFFLINE

    return snapshot_download(
        repo,
        revision=revision,
        allow_patterns=patterns,
        local_files_only=HF_HUB_OFFLINE,
    )


TOKENIZER_FILES = ["tokenizer*", "special_tokens_map.json"]


def reference_transformers(model):
    """The Transformers version `model`'s requirements-reference.txt pins."""
    for line in (LLMS / model / "requirements-reference.txt").read_text().splitlines():
        name, sep, version = line.split("#")[0].strip().partition("==")
        if sep and name.strip() == "transformers":
            return version.strip()
    raise ValueError(f"{model}/requirements-reference.txt pins no transformers")


def adapter(model, tokenizer=None, remote_code_env=None):
    """The module-level names verify_runner.py, accuracy.py and lm_eval_npu.py
    read from a verify adapter, for `model`.

    tokenizer        (repo, revision) of the tokenizer, for a checkpoint that
                     ships none
    remote_code_env  for a checkpoint whose model is its own Python
                     implementation: the environment variable naming the
                     interpreter of its pinned reference environment
                     (setup_reference_envs.py). The reference phases run
                     there, with that implementation trusted.
    """
    os.environ.setdefault("AIR_TARGET_DEVICE", "npu2")
    choices = {"instruct": spec(model)["checkpoint"]}

    def resolve_model(choice):
        # The pinned revision, not the hub's current one.
        name = choices.get(choice, choice)
        return checkpoint_dir(model) if name == spec(model)["checkpoint"] else name

    def build_runner(model_name, config, max_seq, tokenizer, **_):
        return Runner(model, max_seq)

    def dequant(npu_model_name, hf_ref_model, config):
        return build_dequant_hf_model(model, npu_model_name, hf_ref_model, config)

    names = {}
    if tokenizer is not None:
        names["tokenizer_name"] = lambda name: pinned_snapshot(
            *tokenizer, TOKENIZER_FILES
        )
    if remote_code_env is not None:

        def reference_python():
            python = os.environ.get(remote_code_env)
            if not python:
                raise SystemExit(
                    f"{model}'s reference runs in its pinned environment: set "
                    f"{remote_code_env} (shared/setup_reference_envs.py)"
                )
            return python

        def dequant_remote_code(npu_model_name, hf_ref_model, config):
            return build_dequant_hf_model(
                model, npu_model_name, hf_ref_model, config, trust_remote_code=True
            )

        names.update(
            TRUST_REMOTE_CODE=True,
            REFERENCE_TRANSFORMERS=reference_transformers(model),
            reference_python=reference_python,
            build_dequant_hf_model=dequant_remote_code,
        )

    return (
        dict(
            MODEL_CHOICES=choices,
            DEFAULT_MODEL="instruct",
            resolve_model=resolve_model,
            hf_reference=lambda name: name,
            build_config=lambda: build_config(model),
            build_runner=build_runner,
            build_dequant_hf_model=dequant,
            # keys accuracy.py's dequant reference on the Q4 tensors
            MODEL_SOURCE=q4_manifest(model),
        )
        | names
    )

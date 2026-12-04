# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Pinned checkpoints and cache defaults for the DFlash example."""

from __future__ import annotations

import os
from pathlib import Path

import model_spec

# FastFlowLM's Q4NX bundle, as llms/gpt_oss_20b_q4nx reads it (that example's
# loader pins the same revision); GPT_OSS_FLM_DIR names a local copy.
TARGET_MODEL = TARGET_REPO = "FastFlowLM/GPT-OSS-20B-NPU2"
TARGET_REVISION = "v0.9.20-merge-lm-head"
# The tokenizer and chat template; also the checkpoint the bundle comes from.
TOKENIZER_MODEL = "openai/gpt-oss-20b"
TOKENIZER_REVISION = "6cee5e81ee83917806bbde320786a8fb61efebee"
DRAFT_MODEL = model_spec.DRAFT_ID
DRAFT_REVISION = "d53f6551543204c859e8bbaaddbd15d11b447af9"
DRAFT_SNAPSHOT_ENV = "DFLASH_DRAFT_SNAPSHOT"


def cache_root() -> Path:
    """Packed weights: the target in the verify pass's layout, the LM head,
    the drafter (GPT_OSS_DFLASH_CACHE, as model_b8.CACHE)."""
    return Path(
        os.environ.get(
            "GPT_OSS_DFLASH_CACHE", Path.home() / ".cache/mlir-air/dflash/gpt_oss_20b"
        )
    ).expanduser()


def default_target_cache() -> Path:
    """The target's layers in the verify pass's layout."""
    return cache_root() / "layers24"


def default_head_cache() -> Path:
    return cache_root() / "lm_head"


def default_draft_cache() -> Path:
    """The NPU drafter's packed weights (prepare_draft.py's default)."""
    return cache_root() / "draft" / model_spec.DRAFT_ARCH


def default_draft_snapshot() -> Path:
    configured = os.environ.get(DRAFT_SNAPSHOT_ENV)
    if configured:
        return Path(configured).expanduser()
    from huggingface_hub.constants import HF_HUB_CACHE

    return (
        Path(HF_HUB_CACHE)
        / ("models--" + DRAFT_MODEL.replace("/", "--"))
        / "snapshots"
        / DRAFT_REVISION
    )


def draft_snapshot(path=None) -> Path:
    """path, else the pinned checkpoint, downloaded if it is not cached."""
    if path is not None:
        return Path(path)
    snapshot = default_draft_snapshot()
    if not snapshot.is_dir():
        from huggingface_hub import snapshot_download

        snapshot_download(DRAFT_MODEL, revision=DRAFT_REVISION)
    return snapshot


def resolve_target_model(model=TARGET_MODEL) -> Path:
    """The directory holding model.q4nx: `model` itself unless it names the
    pinned bundle."""
    if model != TARGET_REPO:
        return Path(model)
    import model_b8  # noqa: F401  (puts the B1 example on the path)
    import gpt_oss_20b_q4nx_weights as g

    if g.FLM_REVISION != TARGET_REVISION:
        raise ValueError(f"llms/gpt_oss_20b_q4nx pins {g.FLM_REVISION}")
    return g.flm_model_dir()


def pin_chat_date(tokenizer, date=model_spec.CHAT_DATE):
    """The chat template with its 'Current date' line fixed to date."""
    today = 'strftime_now("%Y-%m-%d")'
    template = tokenizer.chat_template
    if today not in template:
        raise ValueError("The chat template no longer dates its system message")
    tokenizer.chat_template = template.replace(today, f'"{date}"')
    return tokenizer


def load_tokenizer(model=TOKENIZER_MODEL):
    from transformers import AutoTokenizer

    options = {"revision": TOKENIZER_REVISION} if model == TOKENIZER_MODEL else {}
    return pin_chat_date(AutoTokenizer.from_pretrained(model, **options))

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Qwen3-8B target and prefill caches, shared with the DFlash example, and the
DFlare drafter's checkpoint and packed cache."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

from paths import BASE

_spec = importlib.util.spec_from_file_location(
    "qwen3_8b_model_paths", BASE / "model_paths.py"
)
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)

TARGET_MODEL = _base.TARGET_MODEL
TOKENIZER_MODEL = _base.TOKENIZER_MODEL
TARGET_REPO = _base.TARGET_REPO
TARGET_REVISION = _base.TARGET_REVISION
TOKENIZER_REVISION = _base.TOKENIZER_REVISION
cache_root = _base.cache_root
default_target_cache = _base.default_target_cache
default_prefill_cache = _base.default_prefill_cache
resolve_target_model = _base.resolve_target_model
load_tokenizer = _base.load_tokenizer

DRAFT_MODEL = "AngelSlim/Qwen3-8b-dflare"
DRAFT_REVISION = "55e2c8d86d76ce1e79fa3b8642c7f80091285a82"


def default_draft_cache() -> Path:
    return Path(
        os.environ.get("DFLARE_DRAFT_CACHE", cache_root() / "dflare_draft_q4nx")
    ).expanduser()


def default_draft_snapshot() -> Path:
    configured = os.environ.get("DFLARE_DRAFT_SNAPSHOT")
    if configured:
        return Path(configured).expanduser()
    from huggingface_hub.constants import HF_HUB_CACHE

    return (
        Path(HF_HUB_CACHE)
        / "models--AngelSlim--Qwen3-8b-dflare/snapshots"
        / DRAFT_REVISION
    )

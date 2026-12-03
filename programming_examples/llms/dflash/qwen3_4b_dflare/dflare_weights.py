# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Pinned DFlare drafter weights for Qwen3-4B."""

import os
from pathlib import Path

from draft_weights import DraftWeights
from model_paths import cache_root

DRAFT_ID = "AngelSlim/Qwen3-4b-dflare"
DRAFT_REVISION = "71dcbb0645c9357c938ab4e30a677c5a63bff900"


def default_snapshot() -> Path:
    configured = os.environ.get("DFLARE_DRAFT_SNAPSHOT")
    if configured:
        return Path(configured).expanduser()
    from huggingface_hub.constants import HF_HUB_CACHE

    return (
        Path(HF_HUB_CACHE)
        / "models--AngelSlim--Qwen3-4b-dflare/snapshots"
        / DRAFT_REVISION
    )


def default_draft_cache() -> Path:
    return Path(
        os.environ.get(
            "DFLARE_DRAFT_CACHE", cache_root() / "dflare_draft_requant_w2ch.npz"
        )
    ).expanduser()


class DFlareWeights(DraftWeights):
    EXPECTED = dict(DraftWeights.EXPECTED, num_hidden_layers=7)

    def __init__(self, target_model=None, snapshot=None, *, shared_embedding=None):
        super().__init__(
            target_model,
            snapshot or default_snapshot(),
            shared_embedding=shared_embedding,
        )
        if len(self.tap_slots) != 9:
            raise ValueError(("Expected nine target taps", self.tap_slots))

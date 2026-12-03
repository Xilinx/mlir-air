# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The Qwen3-4B selected configurations with the seven-layer DFlare drafter."""

from __future__ import annotations

from dataclasses import asdict, replace
import importlib.util

from paths import BASE

_spec = importlib.util.spec_from_file_location(
    "qwen3_4b_selected_config", BASE / "selected_config.py"
)
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)

CAPACITY, BATCH, TARGET_LAYERS = _base.CAPACITY, _base.BATCH, _base.TARGET_LAYERS
DRAFT_LAYERS = 7


def selected_config(role: str, block_size: int = BATCH):
    config = _base.selected_config(role, block_size)
    return config if role == "target" else replace(config, layers=DRAFT_LAYERS)


def require_selected(config, role: str) -> None:
    expected = asdict(selected_config(role, config.batch))
    observed = asdict(config)
    if observed != expected:
        differences = {
            key: {"expected": expected[key], "observed": observed[key]}
            for key in expected
            if expected[key] != observed[key]
        }
        raise ValueError(
            f"Artifact is not the selected {role} configuration: {differences}"
        )

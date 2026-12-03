# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Qwen3-8B checkpoint semantics with the seven-layer DFlare drafter.

The target, vocabulary and prefill fields are Qwen3-8B's own
(qwen3_8b/model_spec.py); only the drafter's fields differ.
"""

import importlib.util

from paths import BASE

_spec = importlib.util.spec_from_file_location(
    "qwen3_8b_model_spec", BASE / "model_spec.py"
)
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)
globals().update({k: v for k, v in vars(_base).items() if k.isupper()})

DRAFT_LAYERS = 7
DRAFT_ID = "AngelSlim/Qwen3-8b-dflare"
# target_layer_ids 1, 5, ..., 33: nine taps, every fourth target layer.
TAP_LAYERS = tuple(range(1, 34, 4))
DRAFT_SHA256 = "2ba2b364478434a19f4549c509bf0f7438e54341ffa132729d3df1c68cb6a4b9"

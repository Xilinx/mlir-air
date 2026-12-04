# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""GPT-OSS-20B checkpoint semantics with the AngelSlim DFlare drafter.

The target, vocabulary and block fields are the DFlash example's
(gpt_oss_20b/model_spec.py); only the drafter's fields differ.
"""

import importlib.util

from paths import BASE

_spec = importlib.util.spec_from_file_location(
    "gpt_oss_20b_model_spec", BASE / "model_spec.py"
)
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)
globals().update({k: v for k, v in vars(_base).items() if k.isupper()})

DRAFT_ID = "AngelSlim/Gpt-oss-20b-dflare"
DRAFT_ARCH = "dflare"
# target_layer_ids: seven taps, mixed per draft layer
TAP_LAYERS = (1, 4, 7, 12, 15, 18, 21)
MASK_TOKEN_ID = 200019

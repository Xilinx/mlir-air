# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The GPT-OSS-20B target, tokenizer and caches, shared with the DFlash
example, and the DFlare drafter's checkpoint."""

import importlib.util

from paths import BASE

_spec = importlib.util.spec_from_file_location(
    "gpt_oss_20b_model_paths", BASE / "model_paths.py"
)
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)
# The DFlash example's functions read these names from its own module.
_base.DRAFT_REVISION = "7c4c0a31ad7b387a4c2c67350c3d86776844c034"
_base.DRAFT_SNAPSHOT_ENV = "DFLARE_DRAFT_SNAPSHOT"
globals().update({k: v for k, v in vars(_base).items() if not k.startswith("_")})

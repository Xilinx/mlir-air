# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Compile the target or the seven-layer DFlare drafter and save its ABI."""

from paths import MODEL_DIRS
import target_config
from selected_config import selected_config
from common.build_target import main

if __name__ == "__main__":
    main(
        target_config,
        selected_config,
        identity_dirs=MODEL_DIRS,
    )

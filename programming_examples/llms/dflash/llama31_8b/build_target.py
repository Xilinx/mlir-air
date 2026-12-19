# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Compile the selected B8/B16 target or drafter and save its ABI."""

from paths import HERE
import target_config
from selected_config import selected_config
from common.build_target import main

if __name__ == "__main__":
    main(target_config, selected_config)

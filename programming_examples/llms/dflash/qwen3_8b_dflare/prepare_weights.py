# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Prepare the Qwen3-8B target and prefill caches (shared with the DFlash
example) and the DFlare drafter's packed cache."""

from paths import BASE, HERE
import model_paths
from common.prepare_weights_8b import main

if __name__ == "__main__":
    main(HERE, model_paths, BASE)

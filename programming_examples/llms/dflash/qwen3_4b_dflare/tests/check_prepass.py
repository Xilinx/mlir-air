# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""DFlare BF16/BFP prepass: stage gates, isolation, repeatability and timing."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths  # noqa: F401
from dflare_weights import DFlareWeights
from common.check_dflare_prepass import main

if __name__ == "__main__":
    main(DFlareWeights)

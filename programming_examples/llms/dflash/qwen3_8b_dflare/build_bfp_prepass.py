# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Compile this model's three-stage NPU DFlare context prepass."""

from paths import HERE
from common.build_prepass import main

if __name__ == "__main__":
    main(HERE, 4096, dflare_layers=7, dflare_taps=9)

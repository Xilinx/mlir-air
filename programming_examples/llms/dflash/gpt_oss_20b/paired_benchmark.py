# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Pair the native B1 baseline and DFlash on the same saved prompt states."""

from paths import HERE
from benchmark_data import verify_inputs
import model_spec
from common.paired_benchmark import main

if __name__ == "__main__":
    main(
        model=f"gpt_oss_20b_{model_spec.DRAFT_ARCH}_b8",
        model_dir=HERE,
        verify_inputs=verify_inputs,
    )

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Prepare and cache NPU-prefill states, with DFlare's seven target taps, for
the shared fixed prompt cohort.

The DFlash example's benchmark_data.py with this directory's drafter
(model_spec.py, model_paths.py); the paired study imports verify_inputs."""

import importlib.util

from paths import BASE

_spec = importlib.util.spec_from_file_location(
    "gpt_oss_20b_benchmark_data", BASE / "benchmark_data.py"
)
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)
globals().update({k: v for k, v in vars(_base).items() if not k.startswith("_")})

if __name__ == "__main__":
    _base.main()

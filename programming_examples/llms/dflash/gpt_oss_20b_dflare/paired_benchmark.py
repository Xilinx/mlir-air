# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Pair the native B1 baseline and DFlare on the same saved prompt states.

The DFlash example's paired_benchmark.py with this directory's drafter (model_spec.py,
model_paths.py)."""

import runpy

from paths import BASE

if __name__ == "__main__":
    runpy.run_path(str(BASE / "paired_benchmark.py"), run_name="__main__")

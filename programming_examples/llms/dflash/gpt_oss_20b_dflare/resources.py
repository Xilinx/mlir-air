# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Prepare pinned HF inputs before offline compilation/verification/profiling.

The DFlash example's resources.py with this directory's drafter (model_spec.py,
model_paths.py)."""

import runpy

from paths import BASE

if __name__ == "__main__":
    runpy.run_path(str(BASE / "resources.py"), run_name="__main__")

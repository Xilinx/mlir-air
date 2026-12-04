# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Fixed-prompt profile of NPU prefill and the DFlare decode loop.

The DFlash example's profile_dflash.py with this directory's drafter (model_spec.py,
model_paths.py)."""

import runpy

from paths import BASE

if __name__ == "__main__":
    runpy.run_path(str(BASE / "profile_dflash.py"), run_name="__main__")

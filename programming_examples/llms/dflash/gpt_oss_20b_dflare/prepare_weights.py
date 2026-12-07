# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Pack the target for the verify pass and the DFlare drafter.

The DFlash example's prepare_weights.py with this directory's drafter (model_spec.py,
model_paths.py)."""

import runpy

from paths import BASE

if __name__ == "__main__":
    runpy.run_path(str(BASE / "prepare_weights.py"), run_name="__main__")

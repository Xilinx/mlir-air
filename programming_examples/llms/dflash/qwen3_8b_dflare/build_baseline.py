# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Build Qwen3-8B's single-token (B1) megakernel for the paired study."""

import runpy

from paths import BASE

if __name__ == "__main__":
    runpy.run_path(str(BASE / "build_baseline.py"), run_name="__main__")

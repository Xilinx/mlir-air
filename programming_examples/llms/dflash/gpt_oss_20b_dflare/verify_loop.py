# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Repeated NPU prefill, then DFlare against its sequential oracle and committed KV.

The DFlash example's verify_loop.py with this directory's drafter (model_spec.py,
model_paths.py)."""

import runpy

from paths import BASE

if __name__ == "__main__":
    runpy.run_path(str(BASE / "verify_loop.py"), run_name="__main__")

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Shared bits of the Muse Glimmer kernel tests: the paths they import from and
# the element-wise gate (llms/shared/kernel_check.py's).
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXAMPLE = HERE.parent
LLMS = EXAMPLE.parent
sys.path.insert(0, str(EXAMPLE))
# llms/ is imported as the air_examples package, not through sys.path
sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(LLMS.parent)
]

from air_examples.llms.shared.kernel_check import check, compare  # noqa: E402,F401

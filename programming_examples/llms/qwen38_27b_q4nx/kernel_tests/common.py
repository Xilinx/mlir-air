# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Shared bits of the Qwen3.8 kernel tests: the element-wise gate every test
# passes or fails on (llms/shared/kernel_check.py's).
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXAMPLE = HERE.parent
sys.path.insert(0, str(EXAMPLE))
# llms/ is imported as the air_examples package, not through sys.path
sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(EXAMPLE.parents[1])
]

from air_examples.llms.shared.kernel_check import (  # noqa: E402,F401
    RTOL,
    check,
    compare,
)

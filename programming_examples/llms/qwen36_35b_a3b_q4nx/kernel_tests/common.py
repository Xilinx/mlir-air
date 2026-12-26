# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Shared bits of the Qwen3.6 kernel tests: the Peano compile of one kernel
# (llms/shared/kernel_check.py's, with this model's kernels and flags).
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXAMPLE = HERE.parent
KERNELS = EXAMPLE / "kernels"
sys.path.insert(0, str(EXAMPLE))
# llms/ is imported as the air_examples package, not through sys.path
sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(EXAMPLE.parents[1])
]

from air_examples.llms.shared import kernel_check as KC  # noqa: E402
from air_examples.llms.shared.kernel_check import compare  # noqa: E402,F401

# the flags compile_kernel's commands start with (Hunyuan-Memory's kernel
# tests build theirs from them)
PEANO_FLAGS = ["-O2", *KC.PEANO_FLAGS]


def compile_kernel(name, extra=()):
    """kernels/<name>.cc -> ./<name>.o with Peano."""
    KC.compile_kernel(KERNELS / f"{name}.cc", f"{name}.o", extra, [KERNELS], "-O2")

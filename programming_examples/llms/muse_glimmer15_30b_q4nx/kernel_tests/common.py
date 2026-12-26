# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Where the Muse Glimmer kernel tests take their kernels from, and the macros
# that size them; the compile and the gate are llms/shared/kernel_check.py's.
#
# A kernel comes from this example's kernels/ when it has one there, else from
# Qwen3.8-27B's, then Qwen3.6-35B-A3B's (the decode design this one adapts).
# The attention is air.api (llms/shared/decode/attention.py), not compiled here.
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

from air_examples.llms.shared.kernel_check import (  # noqa: E402,F401
    check,
    compare,
    compile_kernel as _compile,
    find_source,
)

KERNEL_DIRS = [
    EXAMPLE / "kernels",
    LLMS / "qwen38_27b_q4nx" / "kernels",
    LLMS / "qwen36_35b_a3b_q4nx" / "kernels",
]
# this model's sizes for the kernels shared with Qwen3.8 / Qwen3.6
MODEL_FLAGS = ["-DLM_DIM=6656", "-DRMS_NORM_EPS=1e-5f"]


def compile_kernel(name, extra=()):
    """<name>.cc (this example's kernels, else Qwen3.8's or Qwen3.6's) ->
    ./<name>.o with Peano."""
    src = find_source(name, KERNEL_DIRS)
    _compile(src, f"{name}.o", [*MODEL_FLAGS, *extra], KERNEL_DIRS, "-O2")

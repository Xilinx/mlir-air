# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Shared bits of the Qwen3.8 kernel tests: the Peano compile of one kernel,
# and the element-wise gate every test passes or fails on.
#
# A kernel comes from this example's kernels/ when it has one there, else from
# Qwen3.6-35B-A3B's (the same layer kinds), built for this model's sizes.
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXAMPLE = HERE.parent
KERNELS = EXAMPLE / "kernels"
Q36_KERNELS = EXAMPLE.parent / "qwen36_35b_a3b_q4nx" / "kernels"
# this model's sizes for the kernels shared with Qwen3.6
MODEL_FLAGS = ["-DGDN_NV=48", "-DLM_DIM=5120"]
sys.path.insert(0, str(EXAMPLE))
# llms/ is imported as the air_examples package, not through sys.path
sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(EXAMPLE.parents[1])
]

from air_examples.llms.shared.kernel_check import (  # noqa: E402,F401
    RTOL,
    check,
    compare,
    compile_kernel as _compile,
)


def compile_kernel(name, extra=()):
    """kernels/<name>.cc, else Qwen3.6's, -> ./<name>.o with Peano."""
    src = KERNELS / f"{name}.cc"
    if not src.exists():
        src = Q36_KERNELS / src.name
    _compile(src, f"{name}.o", [*MODEL_FLAGS, *extra], [KERNELS, Q36_KERNELS], "-O2")

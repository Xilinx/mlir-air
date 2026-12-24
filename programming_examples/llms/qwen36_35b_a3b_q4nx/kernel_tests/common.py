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

GDN_ENGINE = EXAMPLE.parents[1] / "fused_decode_gdn"


def compile_kernel(name, extra=(), engine=False):
    """kernels/<name>.cc -> ./<name>.o with Peano. engine=True compiles a
    kernel of fused_decode_gdn's (attention), or one of ours that
    includes it, with that engine's flags and headers: -O1 for attention,
    -O2 for the rest."""
    # an engine kernel, unless this model has its own file of that name
    local = KERNELS / f"{name}.cc"
    src = local if local.exists() or not engine else GDN_ENGINE / "kernels" / local.name
    opt = "-O2"
    if engine:
        opt = "-O1" if name.startswith("attn") else "-O2"
        extra = [
            "-Wno-empty-body",
            "-DMODEL_TYPE=QWEN3_6_35B_A3B",
            "-DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16",
            "-DDECODE_ROUND_NEAREST",
            f"-I{GDN_ENGINE / 'kernels'}",
            f"-I{GDN_ENGINE / 'models'}",
            *extra,
        ]
    KC.compile_kernel(src, f"{name}.o", extra, [KERNELS], opt)

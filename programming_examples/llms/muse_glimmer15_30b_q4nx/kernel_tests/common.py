# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Where the Muse Glimmer kernel tests take their kernels from, and the macros
# that size them; the compile and the gate are llms/shared/kernel_check.py's.
#
# A kernel comes from this example's kernels/ when it has one there, else from
# Qwen3.8-27B's, then Qwen3.6-35B-A3B's (the decode design this one adapts);
# attention and RoPE from fused_decode_gdn, built for this model.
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
GDN_ENGINE = LLMS.parent / "fused_decode_gdn"
# this model's sizes for the kernels shared with Qwen3.8 / Qwen3.6
MODEL_FLAGS = ["-DLM_DIM=6656", "-DRMS_NORM_EPS=1e-5f"]
ENGINE_FLAGS = [
    "-Wno-empty-body",
    "-DMODEL_TYPE=MUSE_GLIMMER_1_5_30B",
    "-DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16",
    "-DDECODE_ROUND_NEAREST",
]


def compile_kernel(name, extra=(), engine=False):
    """<name>.cc -> ./<name>.o with Peano. engine=True compiles a kernel of
    fused_decode_gdn's (attention), or one of ours that includes it, with
    that engine's flags and headers: -O1 for attention, -O2 for the rest."""
    dirs = KERNEL_DIRS + ([GDN_ENGINE / "kernels"] if engine else [])
    src = find_source(name, dirs)
    flags, includes = [*MODEL_FLAGS, *extra], [*KERNEL_DIRS]
    opt = "-O2"
    if engine:
        opt = "-O1" if name.startswith("attn") else "-O2"
        flags = [*ENGINE_FLAGS, *flags]
        includes = [GDN_ENGINE / "kernels", GDN_ENGINE / "models", *includes]
    _compile(src, f"{name}.o", flags, includes, opt)

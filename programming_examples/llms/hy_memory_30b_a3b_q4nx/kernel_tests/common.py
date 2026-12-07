# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Shared bits of the Hy-Memory kernel tests: the Peano compile of one kernel.
# The kernels are Qwen3.6's (and fused_decode_gdn's) at this model's sizes,
# plus this example's own in kernels/ (the sigmoid router).
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXAMPLE = HERE.parent
KERNELS = EXAMPLE / "kernels"
sys.path.insert(0, str(EXAMPLE))
Q36 = EXAMPLE.parent / "qwen36_35b_a3b_q4nx"

import hy_memory_30b_a3b_q4nx_weights as W  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "q36_common", Q36 / "kernel_tests" / "common.py"
)
q36_common = importlib.util.module_from_spec(_spec)
_path = list(sys.path)
_spec.loader.exec_module(q36_common)
sys.path[:] = _path  # it puts Qwen3.6's example first

compare = q36_common.compare
SIZES = [
    f"-DMOE_N_EXPERTS={W.N_EXPERTS}",
    f"-DMOE_I={W.I_EXP}",
    f"-DRMS_NORM_EPS={W.EPS:g}f",
    # accum -> bf16 conversions round to nearest even instead of flooring:
    # flooring biases the residual stream downward a little every layer
    "-DDECODE_ROUND_NEAREST",
]


def compile_kernel(name, extra=(), engine=False):
    """kernels/<name>.cc of this example, else Qwen3.6's, -> ./<name>.o at
    this model's sizes."""
    extra = [*SIZES, *extra]
    if engine:
        extra.append("-DMODEL_TYPE=HY_MEMORY_30B_A3B")
    own = KERNELS / f"{name}.cc"
    if not own.exists():
        return q36_common.compile_kernel(name, extra, engine)
    assert not engine, name
    peano = os.environ["PEANO_INSTALL_DIR"]
    aie_inc = Path(os.environ["MLIR_AIE_INSTALL_DIR"]) / "include"
    cmd = [
        f"{peano}/bin/clang++",
        *q36_common.PEANO_FLAGS,
        *extra,
        f"-I{aie_inc}",
        f"-I{KERNELS}",
        f"-I{q36_common.KERNELS}",
        "-c",
        str(own),
        "-o",
        f"{name}.o",
    ]
    subprocess.run(cmd, check=True)

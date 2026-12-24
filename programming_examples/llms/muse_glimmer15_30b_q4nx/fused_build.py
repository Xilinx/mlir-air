# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Build the prefill: python3 fused_build.py BUILD_DIR [-j N] ->
BUILD_DIR/attn, the attention device (fused_spec.py, shared/fused_prefill),
and BUILD_DIR/gemm/gemm_m<M>.xclbin (+ .insts.bin), the f32-accumulating GEMM
(f32_gemm.build_gemm) for each half size the prefill takes (prefill.GMS)."""

import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != HERE]
sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(HERE.parents[1])
]

from air_examples.llms.shared.fused_prefill.build import main  # noqa: E402

PKG = "air_examples.llms.muse_glimmer15_30b_q4nx"

if __name__ == "__main__":
    out, rest = Path(sys.argv[1]), sys.argv[2:]
    main(f"{PKG}.fused_spec", [str(out / "attn"), *rest])
    sys.path.insert(0, str(HERE))
    import f32_gemm as F
    import prefill as P

    for m in P.GMS:
        print("built", F.build_gemm(out / "gemm", m, P.GEMM_KINDS))

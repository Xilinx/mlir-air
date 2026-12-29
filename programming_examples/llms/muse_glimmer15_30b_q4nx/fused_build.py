# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Build the prefill: python3 fused_build.py BUILD_DIR [-j N] -> the run-time
shape GEMM prefill's builds for this model (shared/fused_prefill/rt_prefill.py
build: BUILD_DIR/gemm, BUILD_DIR/fa), N at a time; then
BUILD_DIR/fused_build.done."""

import argparse
import sys
import types
from pathlib import Path

sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(Path(__file__).resolve().parents[2])
]
from air_examples.llms.shared.fused_prefill import rt_prefill as RP  # noqa: E402
from air_examples.llms.shared.fused_prefill.rt_models import MODELS  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("build_dir", type=Path)
    ap.add_argument("-j", type=int, default=4)
    a = ap.parse_args()
    RP.build(a.build_dir, MODELS["muse_glimmer15_30b_q4nx"], a.j)

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Build the prefill: python3 fused_build.py BUILD_DIR [-j N] ->
BUILD_DIR/gemm/gemm_m<M>.xclbin (+ instructions), the f32-accumulating GEMMs
(f32_gemm.build_gemm) for each half size the prefill takes (prefill.GMS), and
BUILD_DIR/fa/fa_s<S>[_w<W>].xclbin (+ .insts.bin), the flash attention
(fa_attn.build) for each padded length and window a prompt of up to
prefill.MAX_LEN rows takes, N builds at a time; then BUILD_DIR/fused_build.done."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import fa_attn as FA  # noqa: E402
import f32_gemm as F  # noqa: E402
import prefill as P  # noqa: E402


def _build(job):
    kind, args = job
    return (FA.build if kind == "fa" else F.build_gemm)(*args)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("build_dir", type=Path)
    ap.add_argument("-j", type=int, default=4)
    a = ap.parse_args()
    jobs = [("gemm", (a.build_dir / "gemm", m, P.GEMM_KINDS)) for m in P.GMS]
    jobs += [("fa", (a.build_dir / "fa", *v)) for v in FA.variants(P.MAX_LEN, P.GMS)]
    with ProcessPoolExecutor(a.j) as ex:
        for path in ex.map(_build, jobs):
            print("built", path, flush=True)
    # the Makefile's stamp: every build is there
    (a.build_dir / "fused_build.done").write_text("\n".join(str(j[1]) for j in jobs))

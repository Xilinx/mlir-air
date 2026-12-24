# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The pieces every model's kernel tests share: the Peano compile of one
kernel, and the element-wise gate a test passes or fails on.

A model's kernel_tests/common.py names where its kernels come from and the
macros that size them, and calls these."""

import os
import subprocess
from pathlib import Path

import numpy as np

PEANO_FLAGS = [
    "-std=c++20",
    "--target=aie2p-none-unknown-elf",
    "-Wno-parentheses",
    "-Wno-attributes",
    "-Wno-macro-redefined",
    "-Wno-deprecated-declarations",
    "-DNDEBUG",
    "-D__AIE_API_AIE_ADF_HPP__",
]

# the canonical bf16 rtol (kernel_registry/README.md)
RTOL = 1.6e-2


def find_source(name, dirs):
    """The first dirs[i]/<name>.cc that exists."""
    for d in dirs:
        p = Path(d) / f"{name}.cc"
        if p.exists():
            return p
    raise FileNotFoundError(f"{name}.cc in none of {[str(d) for d in dirs]}")


def compile_kernel(src, out, flags=(), includes=(), opt="-O2"):
    """Peano: `src` -> object `out`, with the AIE API headers of
    $MLIR_AIE_INSTALL_DIR."""
    peano = os.environ["PEANO_INSTALL_DIR"]
    aie_inc = Path(os.environ["MLIR_AIE_INSTALL_DIR"]) / "include"
    cmd = [
        f"{peano}/bin/clang++",
        opt,
        *PEANO_FLAGS,
        *flags,
        f"-I{aie_inc}",
        *(f"-I{i}" for i in includes),
        "-c",
        str(src),
        "-o",
        str(out),
    ]
    subprocess.run(cmd, check=True)


def compare(got, want):
    """(cosine, relative L2 error, max error over max |want|) of got against
    want; the L2 error bounds the scale that the cosine does not see."""
    g = np.asarray(got, np.float64).ravel()
    w = np.asarray(want, np.float64).ravel()
    return (
        float(g @ w / np.linalg.norm(g) / np.linalg.norm(w)),
        float(np.linalg.norm(g - w) / np.linalg.norm(w)),
        float(np.abs(g - w).max() / np.abs(w).max()),
    )


def check(name, got, want, atol, rtol=RTOL):
    """The gate: every element of got within atol + rtol |want| of want, atol
    a fraction of max |want| (the inputs are random), and every element
    finite. The cosine and relative L2 error are printed, not gated on."""
    g = np.asarray(got, np.float64).ravel()
    w = np.asarray(want, np.float64).ravel()
    finite = bool(np.isfinite(g).all())
    scale = np.abs(w).max()
    # the atol, over max |want|, that the worst element needs at this rtol
    need = max(float((np.abs(g - w) - rtol * np.abs(w)).max()), 0.0) / scale
    good = finite and need <= atol
    c, l2, _ = compare(g, w) if finite else (float("nan"),) * 3
    print(
        f"{name}: needs atol {need:.2e} max|want| at rtol {rtol:g}"
        f" (limit {atol:.1e}); corr {c:.7f} rel L2 {l2:.2e}"
        f"{'' if finite else ' NON-FINITE'} {'ok' if good else 'BAD'}"
    )
    return good

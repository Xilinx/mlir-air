# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Shared bits of the Qwen3.8 kernel tests: the element-wise gate every test
# passes or fails on.
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXAMPLE = HERE.parent
sys.path.insert(0, str(EXAMPLE))


def compare(got, want):
    """(cosine, relative L2 error, max error over max |want|) of got against
    want; the L2 error bounds the scale that the cosine does not see."""
    import numpy as np

    g = np.asarray(got, np.float64).ravel()
    w = np.asarray(want, np.float64).ravel()
    return (
        float(g @ w / np.linalg.norm(g) / np.linalg.norm(w)),
        float(np.linalg.norm(g - w) / np.linalg.norm(w)),
        float(np.abs(g - w).max() / np.abs(w).max()),
    )


# the canonical bf16 rtol (kernel_registry/README.md)
RTOL = 1.6e-2


def check(name, got, want, atol, rtol=RTOL):
    """The gate: every element of got within atol + rtol |want| of want, atol
    a fraction of max |want| (the inputs are random), and every element
    finite. The cosine and relative L2 error are printed, not gated on."""
    import numpy as np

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

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Build the fused prefill devices: python3 fused_build.py BUILD_DIR [-j N] [--max-len N]: fused_spec.py's into
BUILD_DIR, the routed experts' (shared/fused_prefill/experts.py, at the model's width and expert width) into
BUILD_DIR/experts."""

import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != HERE]
sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(HERE.parents[1])
]

from air_examples.llms.hy_memory_30b_a3b_q4nx import fused_spec as S  # noqa: E402
from air_examples.llms.shared.fused_prefill.build import main  # noqa: E402

if __name__ == "__main__":
    argv = sys.argv[1:]
    main("air_examples.llms.hy_memory_30b_a3b_q4nx.fused_spec", argv)
    out = next(
        a
        for i, a in enumerate(argv)
        if not a.startswith("-") and (i == 0 or not argv[i - 1].startswith("-"))
    )
    main(
        f"experts:{S.D_MODEL}:{S.I}",
        [str(Path(out) / "experts") if a == out else a for a in argv],
    )

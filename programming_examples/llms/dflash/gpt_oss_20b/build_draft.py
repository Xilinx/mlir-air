# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Compile the NPU drafter, or with --prepass its context prepass, through
the drafter backend (draft_runtime.py).

  python3 build_draft.py --output DIR [--prepass]
"""

import argparse
from pathlib import Path

from paths import HERE  # noqa: F401
import draft_runtime


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--prepass", action="store_true")
    a = p.parse_args()
    try:
        draft_runtime.build(a.output, "prepass" if a.prepass else "drafter")
    except RuntimeError as error:
        raise SystemExit(f"error: {error}")


if __name__ == "__main__":
    main()

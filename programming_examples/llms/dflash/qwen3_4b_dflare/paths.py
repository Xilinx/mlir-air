# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Locate this example, the Qwen3-4B DFlash example it extends and the shared
package when invoked as a standalone script."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
DFLASH = HERE.parent
COMMON = DFLASH / "common"
BASE = DFLASH / "qwen3_4b"
EXAMPLES = HERE.parents[2]
REPO = EXAMPLES.parent
FUSED = EXAMPLES / "fused_decode"
# Model directories whose sources this example's builds use.
MODEL_DIRS = (HERE, BASE)
# Modules this example does not override come from the Qwen3-4B example, so
# its directory must follow this one on the search path.
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
for path in (DFLASH, BASE):
    if str(path) in sys.path:
        sys.path.remove(str(path))
    sys.path.insert(sys.path.index(str(HERE)) + 1, str(path))

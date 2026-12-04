# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Locate this example, the GPT-OSS-20B DFlash example it extends and the
shared package when invoked as a standalone script."""

import contextlib
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
DFLASH = HERE.parent
COMMON = DFLASH / "common"
BASE = DFLASH / "gpt_oss_20b"
EXAMPLES = HERE.parents[2]
REPO = EXAMPLES.parent
FUSED = EXAMPLES / "fused_decode"
TARGET = EXAMPLES / "llms" / "gpt_oss_20b_q4nx"
# Model directories whose sources this example's builds use.
MODEL_DIRS = (HERE, BASE)
# Modules this example does not override come from the DFlash example, so its
# directory must follow this one on the search path.
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
for path in (DFLASH, BASE):
    if str(path) in sys.path:
        sys.path.remove(str(path))
    sys.path.insert(sys.path.index(str(HERE)) + 1, str(path))


@contextlib.contextmanager
def target_imports():
    """Import the B1 example's decode: it binds a `common` module of its own
    (fused_decode's), which shares its name with the DFlash package."""
    held = sys.modules.pop("common", None)
    try:
        yield
    finally:
        sys.modules.pop("common", None)
        if held is not None:
            sys.modules["common"] = held

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Shared bits of the GPT-OSS kernel tests: the import paths.
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXAMPLE = HERE.parent
sys.path.insert(0, str(EXAMPLE))

FUSED_DECODE = EXAMPLE.parents[1] / "fused_decode"
# mvm_core builds on fused_decode's proj_core
sys.path.insert(0, str(FUSED_DECODE))

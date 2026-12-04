# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Fixed-prompt profile of NPU prefill and the DFlash decode loop."""

from dflash_model import MODEL
import model_spec
from common.profile import main

if __name__ == "__main__":
    main(MODEL, f"gpt_oss_20b_{model_spec.DRAFT_ARCH}")

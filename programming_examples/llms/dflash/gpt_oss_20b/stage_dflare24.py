# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""stage_dflare.py with the fused 24-wave verify body (layers24.Fused24, one
dispatch for the 24 layers plus verify_b8's LM head) in place of VerifyB8.
Same arguments as stage_dflare.py; --root is the fused build directory."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import layers24 as L  # noqa: E402
import stage_dflare as S  # noqa: E402


def _fused(w, root):
    if root == "/var/tmp/erweiw/verify_b8":  # stage_dflare's default
        root = "/var/tmp/erweiw/fused/build"
    return L.Fused24(w, root)


S.VerifyB8 = _fused

if __name__ == "__main__":
    S.main()

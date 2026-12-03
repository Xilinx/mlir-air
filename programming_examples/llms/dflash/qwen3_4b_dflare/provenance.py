# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Record the host sources and model revisions a run used."""

import hashlib
import importlib.util
from pathlib import Path

from paths import BASE, HERE
from dflare_weights import DRAFT_REVISION

_spec = importlib.util.spec_from_file_location(
    "qwen3_4b_provenance", BASE / "provenance.py"
)
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)


def runtime_identity(engine="dflash"):
    # Qwen3-4B's record covers the target, prefill and shared loop sources.
    identity = _base.runtime_identity(engine)
    identity["source_sha256"] = {
        f"qwen3_4b/{name}": digest for name, digest in identity["source_sha256"].items()
    }
    for name in (
        "dflash_model.py",
        "dflare_weights.py",
        "selected_config.py",
        "paths.py",
        "provenance.py",
    ):
        identity["source_sha256"][name] = hashlib.sha256(
            (HERE / name).read_bytes()
        ).hexdigest()
    identity["model_revisions"]["drafter"] = DRAFT_REVISION
    return identity

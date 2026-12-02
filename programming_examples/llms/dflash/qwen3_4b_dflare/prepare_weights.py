# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Prepare the Qwen3-4B target and DFlare drafter packed caches."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

from paths import BASE, HERE
from dflare_weights import (
    DRAFT_ID,
    DRAFT_REVISION,
    DFlareWeights,
    default_draft_cache,
    default_snapshot,
)
from model_paths import (
    TARGET_MODEL,
    TARGET_REVISION,
    default_target_cache,
    resolve_target_model,
)
from selected_config import selected_config

_spec = importlib.util.spec_from_file_location(
    "qwen3_4b_prepare_weights", BASE / "prepare_weights.py"
)
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-model", default=TARGET_MODEL)
    parser.add_argument("--target-cache", type=Path, default=default_target_cache())
    parser.add_argument("--draft-cache", type=Path, default=default_draft_cache())
    parser.add_argument("--draft-snapshot", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--manifest", type=Path, default=HERE / "build/weights.json")
    parser.add_argument("--force-draft", action="store_true")
    args = parser.parse_args()
    from qwen3_4b_q4nx_weights import Q4nxModel
    from qwen3_4b_q4nx_requant import build_requant_cache

    source_model = resolve_target_model(args.target_model, offline=args.offline)
    target_model = Q4nxModel(source_model)
    target_cache = args.target_cache.expanduser().resolve()
    if not target_cache.exists():
        target_cache.parent.mkdir(parents=True, exist_ok=True)
        build_requant_cache(
            source_model,
            _base.load_geometry(selected_config("target")),
            target_cache,
            requant=True,
        )
    snapshot = (args.draft_snapshot or default_snapshot()).expanduser().resolve()
    if not (snapshot / "model.safetensors").is_file():
        from huggingface_hub import snapshot_download

        snapshot = Path(
            snapshot_download(
                DRAFT_ID,
                revision=DRAFT_REVISION,
                allow_patterns=("config.json", "model.safetensors"),
                local_files_only=args.offline,
            )
        ).resolve()
    draft_cache = args.draft_cache.expanduser().resolve()
    if args.force_draft and draft_cache.exists():
        draft_cache.unlink()
    if not draft_cache.exists():
        _base.build_draft_cache(draft_cache, target_model, snapshot, DFlareWeights)
    result = {
        "target_model": args.target_model,
        "target_revision": (
            TARGET_REVISION if args.target_model == TARGET_MODEL else None
        ),
        "target_source_sha256": _base.sha(Path(source_model)),
        "draft_model": DRAFT_ID,
        "draft_revision": DRAFT_REVISION,
        "draft_snapshot": str(snapshot),
        "target_cache": _base.validate_cache(target_cache, selected_config("target")),
        "draft_cache": _base.validate_cache(draft_cache, selected_config("drafter")),
    }
    manifest = args.manifest.expanduser().resolve()
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

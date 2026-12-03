# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Adapt the single-token (B1) Qwen3-8B decoder to the saved-prefill benchmark."""

import os
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from paths import HERE, FUSED, MODEL_DIRS
from common.build_identity import build_identity, check_existing, digest
from model_paths import cache_root, resolve_target_model


def load_baseline(artifacts):
    artifacts = Path(artifacts).resolve()
    check_existing(artifacts, build_identity("baseline", MODEL_DIRS))
    # Use the native B1 model defaults, independently of a caller's B8 flags.
    for name in list(os.environ):
        if name.startswith(
            ("DECODE_", "PROJ_", "RMS_", "ATTN_", "Q4K_", "UNI_")
        ) or name in ("W_DUAL_CHAN", "VOCAB_CHUNK_I2"):
            del os.environ[name]
    os.environ["Q4NX_QWEN3_8B_DECODE_DIR"] = str(artifacts)
    # Use the native B1 paired-row layout; the B8 cache has another layout.
    model = Path(resolve_target_model())
    llms = HERE.parents[1]
    identity = dict(
        model_sha256=digest(model),
        packing_sources={
            str(p.relative_to(llms.parent)): digest(p)
            for p in (
                FUSED / "fused_decode.py",
                llms / "qwen3_8b_q4nx/qwen3_8b_q4nx_requant.py",
                llms / "qwen3_8b_q4nx/qwen3_8b_q4nx_weights.py",
                llms / "shared/infra/host_weights.py",
            )
        },
    )
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    cache = cache_root() / ("baseline_" + key + ".npz")
    receipt = cache.with_suffix(".json")
    if cache.exists():
        saved = json.loads(receipt.read_text())
        if saved["identity"] != identity or saved["sha256"] != digest(cache):
            raise ValueError("Native B1 weight-cache identity mismatch")
    os.environ["Q4NX_QWEN3_8B_DECODE_NPZ"] = str(cache)
    os.environ["DECODE_ELF"] = "0"
    os.environ["DECODE_PAIR_ROWS"] = "2"
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here.parents[1] / "qwen3_8b_q4nx"))
    from qwen3_8b_q4nx_inference import FusedDecoder

    try:
        decoder = FusedDecoder(model=str(model), max_L=4096)
    finally:
        # Atomic packing has finished if the file exists, even when device
        # initialization subsequently fails. Preserve its identity for a retry.
        if cache.exists() and not receipt.exists():
            weight_identity = dict(
                identity=identity, path=str(cache), sha256=digest(cache)
            )
            temporary = receipt.with_suffix(".json.partial")
            temporary.write_text(json.dumps(weight_identity, indent=2) + "\n")
            temporary.replace(receipt)
    weight_identity = json.loads(receipt.read_text())

    class Baseline:
        batch = 1
        capacity = decoder.ATTN_MAXL
        seed_kv = decoder.seed_kv

        def verify(self, tokens, position):
            return SimpleNamespace(
                logits=decoder.dispatch(int(tokens[0]), position)[None, :]
            )

    result = Baseline()
    result.weight_identity = weight_identity
    return result

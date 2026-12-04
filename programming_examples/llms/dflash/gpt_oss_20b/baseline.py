# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The single-token (B1) decode of llms/gpt_oss_20b_q4nx, adapted to the
saved-prefill benchmark: all 24 layers and the LM head in one dispatch."""

import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

from paths import TARGET, target_imports
from model_paths import resolve_target_model


def load_baseline(artifacts):
    artifacts = Path(artifacts).resolve()
    manifest = artifacts / "manifest.json"
    if not manifest.exists():
        raise ValueError(f"No baseline build at {artifacts}; run make compile-baseline")
    made = json.loads(manifest.read_text())
    # the build is restored from the cache compile-baseline filled
    os.environ["AIR_COMPILE_CACHE"] = str(artifacts / "compile_cache")
    with target_imports():
        sys.path.insert(0, str(TARGET))
        import gpt_oss_20b_q4nx_decode as DEC
    w = DEC.g.GptOssQ4nx(resolve_target_model())
    caller = os.getcwd()
    try:
        elf, kernel = DEC.compile_decode(
            made["capacity"], DEC.g.N_LAYERS, artifacts / "work"
        )
    finally:
        os.chdir(caller)
    decoder = DEC.NpuDecoder(elf, kernel, made["capacity"], range(DEC.g.N_LAYERS), w)
    heads, dh = DEC.g.N_KV_HEADS, DEC.g.DH

    def heads_first(t, n):
        x = torch.from_numpy(np.asarray(t[:n], np.float32))
        return x.reshape(n, heads, dh).permute(1, 0, 2).contiguous()

    class Baseline:
        batch = 1
        capacity = made["capacity"]

        def seed_kv(self, k, v, position):
            if position:
                decoder.seed_kv(
                    [
                        (heads_first(k[l], position), heads_first(v[l], position))
                        for l in range(len(k))
                    ]
                )

        def verify(self, tokens, position):
            _, logits = decoder.step(int(tokens[0]), position + 1)
            return SimpleNamespace(logits=logits.numpy()[None, :])

    return Baseline()

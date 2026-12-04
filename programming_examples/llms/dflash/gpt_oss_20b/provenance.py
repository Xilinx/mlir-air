# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Record the host sources, model revisions and drafter backend a run used."""

import hashlib

from paths import BASE, HERE
import draft_runtime
from model_paths import DRAFT_REVISION, TARGET_REVISION, TOKENIZER_REVISION

# the target's verify pass and the loop's host side (BASE: ../gpt_oss_20b)
BASE_NAMES = (
    "dflash_model.py",
    "target_runtime.py",
    "npu_prefill.py",
    "layers24.py",
    "verify_b8.py",
    "model_b8.py",
    "draft_weights.py",
    "draft_runtime.py",
    "drafter_torch.py",
    "model_paths.py",
    "model_spec.py",
    "paths.py",
    "provenance.py",
)
# the NPU drafter's, recorded when present
DRAFTER_NAMES = (
    "drafter_npu.py",
    "drafter_npu_fused.py",
    "drafter_npu_head.py",
    "prepare_draft.py",
    "prepass.py",
)
# this directory's own (the DFlare example's overrides)
NAMES = ("model_paths.py", "model_spec.py", "paths.py")
SHARED = (
    "dflash/common/model.py",
    "dflash/common/runtime.py",
    "dflash/common/run.py",
    "dflash/common/speculative.py",
    "dflash/common/benchmark_runner.py",
    "dflash/common/paired_benchmark.py",
    "dflash/common/streaming.py",
    "gpt_oss_20b_q4nx/gpt_oss_20b_q4nx_weights.py",
)
BASELINE = ("gpt_oss_20b_q4nx/gpt_oss_20b_q4nx_decode.py",)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def runtime_identity(engine="dflash"):
    llms = BASE.parents[1]
    names = BASE_NAMES + (("baseline.py",) if engine == "b1" else ())
    names += tuple(
        n for n in DRAFTER_NAMES if engine == "dflash" and (BASE / n).is_file()
    )
    shared = SHARED + (BASELINE if engine == "b1" else ())
    sources = {f"{BASE.name}/{n}": _sha(BASE / n) for n in names}
    if HERE != BASE:
        sources.update({f"{HERE.name}/{n}": _sha(HERE / n) for n in NAMES})
    identity = dict(
        source_sha256=sources,
        shared_source_sha256={n: _sha(llms / n) for n in shared},
        model_revisions=dict(
            target=TARGET_REVISION, tokenizer=TOKENIZER_REVISION, drafter=DRAFT_REVISION
        ),
    )
    if engine == "dflash":
        identity["drafter"] = draft_runtime.backend_identity()
    return identity

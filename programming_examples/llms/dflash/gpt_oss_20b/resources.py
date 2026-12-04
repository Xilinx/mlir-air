# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Prepare pinned HF inputs before offline compilation/verification/profiling.

The target is FastFlowLM's Q4NX bundle; the tokenizer and chat template come
from openai/gpt-oss-20b, whose weights the checks do not need (the CPU
reference reads the bundle; llms/gpt_oss_20b_q4nx checks it against HF)."""

from pathlib import Path

from paths import HERE  # noqa: F401
from model_paths import (
    DRAFT_MODEL,
    DRAFT_REVISION,
    TARGET_REPO,
    TARGET_REVISION,
    TOKENIZER_MODEL,
    TOKENIZER_REVISION,
)
from common import resources

TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "generation_config.json",
)


# what llms/gpt_oss_20b_q4nx's loader reads beside model.q4nx
BUNDLE_FILES = ["tokenizer.json", "config.json"]


def prepare(*, reference=False, offline=False):
    records = resources.prepare(
        (TARGET_REPO, TARGET_REVISION),
        (DRAFT_MODEL, DRAFT_REVISION),
        (TOKENIZER_MODEL, TOKENIZER_REVISION),
        TOKENIZER_FILES,
        reference=reference,
        offline=offline,
    )
    from huggingface_hub import snapshot_download

    root = Path(
        snapshot_download(
            TARGET_REPO,
            revision=TARGET_REVISION,
            allow_patterns=BUNDLE_FILES,
            local_files_only=offline,
        )
    )
    missing = [n for n in BUNDLE_FILES if not (root / n).is_file()]
    if missing:
        raise FileNotFoundError(f"Incomplete bundle {TARGET_REPO}: {missing}")
    records[0]["files"] += BUNDLE_FILES
    return records


if __name__ == "__main__":
    resources.main(prepare)

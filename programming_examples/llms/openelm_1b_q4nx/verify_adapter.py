# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""verify/ adapter: the production session on the fused prefill
(shared/affine_verify.py). Pointed at by --runner=openelm_1b_q4nx.verify_adapter.

The checkpoint ships no tokenizer: Apple's model card tokenizes with
meta-llama/Llama-2-7b-hf's, which is gated. NousResearch's ungated mirror
carries the same tokenizer.model (the same git blob), so it is pinned here.
The model is the checkpoint's own Python implementation, written for
Transformers 4.39.3: the reference phases run in the interpreter
AIR_OPENELM_REFERENCE_PYTHON names (shared/setup_reference_envs.py) and trust
that implementation; the NPU side keeps the general environment."""

from pathlib import Path
import sys
import types

sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(Path(__file__).resolve().parents[2])
]
from air_examples.llms.shared.affine_verify import adapter  # noqa: E402

TOKENIZER = ("NousResearch/Llama-2-7b-hf", "8efe6c9b93655b934e27bd9981e3ec13e55aee9d")

globals().update(
    adapter(
        "openelm_1b_q4nx",
        tokenizer=TOKENIZER,
        remote_code_env="AIR_OPENELM_REFERENCE_PYTHON",
    )
)

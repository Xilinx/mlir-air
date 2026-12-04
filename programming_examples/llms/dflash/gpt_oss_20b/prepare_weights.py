# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Pack the target's layers and LM head in the verify pass's layout, then the
drafter through its backend (draft_runtime.py). Each cache records what it
was made from and is repacked when that changes.

  python3 prepare_weights.py
"""

import argparse

from paths import HERE  # noqa: F401
import draft_runtime
from draft_weights import DraftWeights
import model_paths


def main():
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    import layers24

    w = layers24.g.GptOssQ4nx(model_paths.resolve_target_model())
    layers24.packed_layers(w, model_paths.default_target_cache())
    layers24.packed_head(w, model_paths.default_head_cache())
    print(f"target packed in {model_paths.cache_root()}")
    try:
        draft_runtime.prepare_weights(
            DraftWeights(target_model=w), model_paths.default_draft_cache()
        )
    except RuntimeError as error:
        raise SystemExit(f"error: {error}")


if __name__ == "__main__":
    main()

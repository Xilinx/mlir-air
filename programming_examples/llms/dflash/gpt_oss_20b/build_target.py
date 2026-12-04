# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Compile the target's verify pass (layers24's 24-wave body) and its LM head
(verify_b8's), and record the target's configuration.

  python3 build_target.py --output DIR

A program is kept while its kernels, module and key are unchanged.
"""

import argparse
import json
from pathlib import Path

from paths import HERE  # noqa: F401
from common.build_identity import digest
import model_spec


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    out = a.output.resolve()
    import layers24

    programs = dict(
        body=layers24.compile_fused(out, model_spec.TARGET_DEPTH),
        head=layers24.compile_head(out),
    )
    config = dict(
        role="target",
        batch=model_spec.BLOCK_SIZE,
        capacity=model_spec.CAPACITY,
        layers=model_spec.TARGET_DEPTH,
        causal=True,
    )
    manifest = dict(
        status="compiled",
        config=config,
        programs={k: digest(v["elf"]) for k, v in programs.items()},
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"compiled {out}")


if __name__ == "__main__":
    main()

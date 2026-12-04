# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Build the single-token (B1) decode of llms/gpt_oss_20b_q4nx for the
target's 4096-position cache, into a compile cache of its own.

  python3 build_baseline.py --output DIR

The decode's cache length is compiled in and it reads the whole cache every
step, so one build serves every prompt of the benchmark.
"""

import argparse
import json
import os
from pathlib import Path
import sys

from paths import TARGET, target_imports
import model_spec


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    out = a.output.resolve()
    (out / "work").mkdir(parents=True, exist_ok=True)
    os.environ["AIR_COMPILE_CACHE"] = str(out / "compile_cache")
    with target_imports():
        sys.path.insert(0, str(TARGET))
        import gpt_oss_20b_q4nx_decode as DEC
    DEC.compile_decode(model_spec.CAPACITY, DEC.g.N_LAYERS, out / "work")
    manifest = dict(status="compiled", capacity=model_spec.CAPACITY, batch=1)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"B1 baseline compiled in {out}")


if __name__ == "__main__":
    main()

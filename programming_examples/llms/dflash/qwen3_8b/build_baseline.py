# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Build the single-token (B1) Qwen3-8B megakernel in an isolated directory."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

from paths import HERE, COMMON, MODEL_DIRS
from common.build_identity import build_identity, check_existing, digest
from target_config import FUSED


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    out = a.output.resolve()
    identity = build_identity("baseline", MODEL_DIRS)
    if out.exists():
        check_existing(out, identity)
        return
    out.mkdir(parents=True)
    env = dict(os.environ)
    for name in list(env):
        if name.startswith(
            ("DECODE_", "PROJ_", "RMS_", "ATTN_", "Q4K_", "UNI_")
        ) or name in ("W_DUAL_CHAN", "VOCAB_CHUNK_I2"):
            del env[name]
    env.update(
        AIR_TARGET_DEVICE="npu2",
        DECODE_MODEL="qwen3-8b",
        UNIFIED="1",
        LM_HEAD="0",
        NLAYERS="1",
        DECODE_GOLDEN="1",
        DECODE_GOLDEN_L="4096",
        DECODE_OUTPUT_FORMAT="xclbin",
    )
    record = dict(
        status="building",
        build_identity=identity,
        capacity=4096,
        batch=1,
        output_format="xclbin",
        source="upstream fused_decode.py / qwen3-8b",
        commands=[],
        artifacts={},
    )

    def save():
        (out / "manifest.json").write_text(json.dumps(record, indent=2) + "\n")

    def run(cmd, runner=subprocess.run, **kwargs):
        record["commands"].append(cmd)
        save()
        runner(cmd, check=True, env=env, **kwargs)

    save()
    try:
        # Use upstream's retained xclbin path, as in the 4B DFlash comparator.
        # It works with XRT releases without the ELF scratchpad Python binding.
        for length in (4096, 4095):
            work = out / f"compile_L{length}"
            work.mkdir()
            env["DECODE_GOLDEN_L"] = str(length)
            run([os.sys.executable, str(FUSED / "fused_decode.py")], cwd=work)
            for suffix in ("xclbin", "insts.bin"):
                dest = out / f"decode_L{length}.{suffix}"
                shutil.copy2(work / f"decode.{suffix}", dest)
                record["artifacts"][dest.name] = digest(dest)
        record["status"] = "compiled"
    except BaseException as e:
        record.update(status="failed", error=repr(e))
        raise
    finally:
        save()


if __name__ == "__main__":
    main()

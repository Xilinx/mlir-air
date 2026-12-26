# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Compile the selected target or drafter and save its ABI.

Use the standard AIR environment. Each build keeps its own
compiler intermediates; sources and artifacts are hashed in manifest.json.
"""

from __future__ import annotations
import argparse
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from types import ModuleType

from common import pv_gen
from common.build_identity import build_identity, check_existing

COMMON = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def main(
    target_config: ModuleType,
    selected_config,
    identity_dirs=None,
):
    """Build with a model's `target_config` module and selected configurations.

    `identity_dirs` lists the model directories whose sources the build uses,
    if more than `target_config`'s.
    """
    HERE, EXAMPLES, FUSED, REPO = (
        target_config.HERE,
        target_config.EXAMPLES,
        target_config.FUSED,
        target_config.REPO,
    )
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check-existing", action="store_true")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--role", choices=("target", "drafter"), default="target")
    ap.add_argument("--capacity", type=int, default=4096)
    ap.add_argument("--block-size", type=int, choices=(8, 16, 24), default=8)
    ap.add_argument(
        "--layers", type=int, help="Reduced layer count for focused validation"
    )
    args = ap.parse_args()
    cfg = selected_config(args.role, args.block_size)
    cfg = replace(cfg, capacity=args.capacity, layers=args.layers or cfg.layers)
    dest = args.output.resolve()
    identity_dirs = [Path(d).resolve() for d in identity_dirs or [HERE]]
    identity = build_identity("decoder", identity_dirs)
    if dest.exists() and args.check_existing:
        check_existing(dest, identity)
        if json.loads((dest / "manifest.json").read_text())["config"] != asdict(cfg):
            raise ValueError("Build configuration differs; choose a fresh BUILD_DIR")
        return
    dest.mkdir(parents=True, exist_ok=False)
    fd = target_config.load_geometry(cfg)
    inputs = [
        p for d in dict.fromkeys(identity_dirs + [HERE]) for p in d.glob("*.py")
    ] + list(COMMON.glob("*.py"))
    inputs += (
        list(FUSED.glob("*.py"))
        + list((FUSED / "kernels").glob("*"))
        + list((FUSED / "models").glob("*"))
        + [EXAMPLES / "rope_halfsplit/rope_halfsplit.py"]
        + list((EXAMPLES / "llms/shared/kernels_bfp16/fa_gen").glob("*.py"))
    )
    manifest = {
        "build_identity": identity,
        "config": asdict(cfg),
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=HERE, text=True
        ).strip(),
        "source_hashes": {
            str(p.relative_to(EXAMPLES)): sha(p) for p in sorted(inputs) if p.is_file()
        },
        "toolchain": {
            k: os.environ[k]
            for k in (
                "MLIR_AIR_INSTALL_DIR",
                "MLIR_AIE_INSTALL_DIR",
                "PEANO_INSTALL_DIR",
                "LLVM_INSTALL_DIR",
            )
        },
        "status": "building",
        "artifacts": {},
    }
    air_opt = Path(shutil.which("air-opt")).resolve()
    manifest["air_build_manifest_sha256"] = sha(air_opt)
    compiler_source = REPO / "mlir/lib/Conversion/AIRToAIEPass.cpp"
    manifest["compiler"] = {
        "air_opt": str(air_opt),
        "air_opt_sha256": sha(air_opt),
        "air_to_aie_source_sha256": sha(compiler_source),
        "air_to_aie_schedule_source_sha256": sha(
            compiler_source.with_name("AIRToAIESchedulingUtils.cpp")
        ),
        "air_schedule_source_sha256": sha(
            compiler_source.parent.parent / "Transform/AIRDependencyScheduleOpt.cpp"
        ),
        "dependency_util_source_sha256": sha(
            compiler_source.parent.parent / "Util/Dependency.cpp"
        ),
        "air_rt_to_npu_source_sha256": sha(
            compiler_source.with_name("AIRRtToNpuPass.cpp")
        ),
    }
    import tarfile

    with tarfile.open(dest / "source_snapshot.tar.gz", "w:gz") as archive:
        for p in sorted(inputs):
            if p.is_file():
                archive.add(p, arcname=str(p.relative_to(EXAMPLES)))
    write_json(dest / "manifest.json", manifest)
    try:
        from air.backend.xrt import XRTBackend

        length = cfg.build_length
        work = dest / f"compile_L{length}"
        work.mkdir()
        module, interface = target_config.build_module(cfg, length)
        assert module.operation.verify()
        (work / "input.mlir").write_text(str(module))
        old = Path.cwd()
        try:
            os.chdir(work)
            # the attention shard's generated assembler function
            pv_gen.kernel_object(".")
            backend = XRTBackend(
                omit_while_true_loop=False,
                output_format="xclbin",
                kernel_name="MLIR_AIE",
                stack_size=cfg.stack_bytes,
                omit_pingpong="" if cfg.l2_pingpong else "L2",
                use_lock_race_condition_fix_v2=cfg.batch == 8,
                use_lock_race_condition_fix_auto=True if cfg.batch >= 16 else None,
                coalesce_shim_dma=bool(fd.COALESCE),
                emit_txn_cpp=cfg.dynamic_context,
                target_device="npu2",
            )
            print("compiling template", length, "capacity", cfg.capacity, flush=True)
            artifact = backend.compile(
                module, output_binary_name="decode", insts="decode.insts.bin"
            )
        finally:
            os.chdir(old)
        files = {
            "xclbin": work / "decode.xclbin",
            "txn.h": work / artifact.txn_header,
        }
        prefix = f"decode_dyn_L{cfg.capacity}"
        for suffix, source in files.items():
            out = dest / f"{prefix}.{suffix}"
            shutil.copy2(source, out)
            manifest["artifacts"][out.name] = sha(out)
        manifest["abi"] = interface
        if "physical_abi" in interface:
            manifest["physical_abi"] = interface["physical_abi"]
        write_json(dest / "manifest.json", manifest)
        manifest["status"] = "compiled"
        write_json(dest / "manifest.json", manifest)
        print("compiled", dest, flush=True)
    except BaseException as e:
        manifest["status"] = "failed"
        manifest["error"] = repr(e)
        write_json(dest / "manifest.json", manifest)
        raise

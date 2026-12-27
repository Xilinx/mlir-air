# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Reject stale build directories after compiler, dependency or source changes."""

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil

COMMON = Path(__file__).resolve().parent
EXAMPLES = COMMON.parents[2]


def package_version(name):
    # An MLIR wheel unpacked rather than pip-installed has no metadata. The
    # tool digests still pin the toolchain, so record the version as unknown.
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identity_sources(kind, model_dirs):
    """Source files a build of `kind` depends on. A model that builds with
    another model's sources lists every such directory in `model_dirs`."""
    dirs = [Path(d).resolve() for d in model_dirs]

    def per_model(*names):
        return [d / name for d in dirs for name in names]

    if kind == "prepass":
        sources = per_model("build_bfp_prepass.py") + [
            COMMON / "build_prepass.py",
            COMMON / "prepass_ops.py",
        ]
    else:
        sources = per_model(
            "build_target.py",
            "target_config.py",
            "batch_graph.py",
            "owner_graph.py",
            "b16_owners.py",
            "selected_config.py",
        )
        sources += [
            COMMON / "decls.py",
            COMMON / "owner_ops.py",
            COMMON / "proj_ops.py",
            COMMON / "attn_ops.py",
            # attn_ops' generated assembler function, and the generators it uses
            COMMON / "pv_gen.py",
        ]
        sources += sorted((EXAMPLES / "llms/shared/kernels_bfp16/fa_gen").glob("*.py"))
        fused = EXAMPLES / "fused_decode"
        sources += (
            list(fused.glob("*.py"))
            + list((fused / "kernels").glob("*"))
            + list((fused / "models").glob("*"))
        )
        if kind == "baseline":
            sources = per_model("build_baseline.py") + [
                p for p in sources if fused in p.parents
            ]
        # rope_core's rotation.
        sources.append(EXAMPLES / "rope_halfsplit/rope_halfsplit.py")
    sources += [COMMON / "build_identity.py"] + per_model("paths.py", "model_spec.py")
    if kind == "decoder":
        sources += [
            COMMON / name
            for name in (
                "build_target.py",
                "fused_attention_graph.py",
                "buffers.py",
                "b8_graph.py",
                "b8_owners.py",
                "b16_owners.py",
                "b8_config.py",
            )
        ]
    return sources


def build_identity(kind, model_dir):
    """`model_dir` is one model directory or a sequence of them."""
    from air.tools import resolve_tool

    dirs = [model_dir] if isinstance(model_dir, (str, Path)) else list(model_dir)
    sources = identity_sources(kind, dirs)
    tools = {
        "air-opt": Path(shutil.which("air-opt")),
        "aircc": resolve_tool("aircc"),
        "clang++": Path(os.environ["PEANO_INSTALL_DIR"]) / "bin/clang++",
        "llvm-link": Path(shutil.which("llvm-link")),
    }
    return dict(
        sources={
            str(p.relative_to(EXAMPLES)): digest(p)
            for p in sorted(sources)
            if p.is_file()
        },
        tools={name: digest(path) for name, path in tools.items()},
        dependencies={
            name: package_version(name) for name in ("mlir_aie", "llvm-aie", "mlir")
        },
    )


def check_existing(directory, identity):
    path = Path(directory) / "manifest.json"
    if not path.exists():
        raise ValueError(f"Incomplete build at {directory}; choose a fresh BUILD_DIR")
    manifest = json.loads(path.read_text())
    if (
        manifest.get("status") != "compiled"
        or manifest.get("build_identity") != identity
    ):
        raise ValueError(
            f"Stale or incomplete build at {directory}; choose a fresh BUILD_DIR"
        )
    if any(
        digest(Path(directory) / name) != want
        for name, want in manifest["artifacts"].items()
    ):
        raise ValueError(
            f"Changed build artifact at {directory}; choose a fresh BUILD_DIR"
        )
    print(f"Build is current: {directory}", flush=True)

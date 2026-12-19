#!/usr/bin/env python3
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Build the Gemma4-E4B eight-token decoder: the graph (b8_graph.py,
attention_graph.py) through aircc. With --check-existing an
existing build of the same sources and tools is kept.

  python3 build_target.py --output DIR [--layers N] [--check-existing]
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import paths  # noqa: F401
import b8_config
from common.build_identity import build_identity, check_existing, digest

HERE = Path(__file__).resolve().parent
EXAMPLES = HERE.parents[2]
ARTIFACTS = ("decode.xclbin", "decode.txn.h")


def identity():
    """The shared decoder identity (fused_decode, common kernels, tools) and
    this example's graph sources."""
    ident = build_identity("decoder", HERE)
    own = [
        "b8_config.py",
        "b8_graph.py",
        "attention_graph.py",
        "attention_ops.py",
        "build_target.py",
    ]
    ident["sources"].update(
        {str((HERE / n).relative_to(EXAMPLES)): digest(HERE / n) for n in own}
    )
    return ident


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--layers", type=int, default=b8_config.NUM_LAYERS)
    ap.add_argument("--capacity", type=int, default=4096)
    ap.add_argument(
        "--requests", type=int, default=1, help="independent requests per dispatch"
    )
    ap.add_argument(
        "--tokens-per-request",
        type=int,
        default=8,
        help="consecutive tokens of each request per dispatch",
    )
    ap.add_argument("--check-existing", action="store_true")
    a = ap.parse_args()
    cfg = b8_config.Config(
        capacity=a.capacity,
        layers=a.layers,
        requests=a.requests,
        tokens_per_request=a.tokens_per_request,
    )
    out = a.output.resolve()
    ident = identity()
    if out.exists() and a.check_existing:
        check_existing(out, ident)
        saved = json.loads((out / "manifest.json").read_text())["config"]
        if b8_config.Config.from_dict(saved) != cfg:
            raise ValueError("Build configuration differs; choose a fresh BUILD_DIR")
        print("up to date", out)
        return
    work = out / f"compile_L{cfg.build_length}"
    work.mkdir(parents=True, exist_ok=False)
    layout = b8_config.load_layout(cfg)

    import b8_graph
    from attention_graph import GemmaAttention

    module = b8_graph.build_module(layout, GemmaAttention)
    assert module.operation.verify()
    (work / "input.mlir").write_text(str(module))
    from air.backend.xrt import XRTBackend

    old = Path.cwd()
    try:
        os.chdir(work)
        art = XRTBackend(
            omit_while_true_loop=False,
            output_format="xclbin",
            kernel_name="MLIR_AIE",
            stack_size=cfg.stack_bytes,
            omit_pingpong="L2",
            use_lock_race_condition_fix_v2=True,
            coalesce_shim_dma=bool(layout.COALESCE),
            emit_txn_cpp=True,
            target_device="npu2",
        ).compile(module, output_binary_name="decode", insts="decode.insts.bin")
        txn = art.txn_header
    finally:
        os.chdir(old)
    shutil.copy2(work / "decode.xclbin", out / "decode.xclbin")
    shutil.copy2(work / txn, out / "decode.txn.h")
    (out / "manifest.json").write_text(
        json.dumps(
            dict(
                status="compiled",
                build_identity=ident,
                artifacts={n: digest(out / n) for n in ARTIFACTS},
                config=layout.ABI["config"],
                abi=layout.ABI,
            ),
            indent=2,
        )
        + "\n"
    )
    print("built", out)


if __name__ == "__main__":
    main()

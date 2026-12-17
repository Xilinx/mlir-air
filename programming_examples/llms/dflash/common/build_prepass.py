# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""B8 context prepass on air.api.

The projections are the BF16-in/FP32-out GEMM example's BFP16 8x8x8
contraction, specialized to one 8-row matrix tile. Each stage is a launch of
its own, run in order from one ELF, as in the llama32_1b multi-launch flow.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

COMMON = Path(__file__).resolve().parent
from .build_identity import build_identity, check_existing
from . import prepass_ops as po

from air import api as air
from air.api import ops
from air.api.types import bf16, f32

BACKEND = dict(
    omit_while_true_loop=False,
    output_format="elf",
    instance_name="context_prepass",
    omit_pingpong="all",
    use_lock_race_condition_fix_v2=True,
    stack_size=4096,
    target_device="npu2",
)

# The base program's K/V rows: five layers of eight K heads then eight V heads.
KV_ROW = 5 * 2048
# Each LUT row: the five layers' K-norm weights, then the row's RoPE cosines
# and sines.
LUT_ROW = 5 * 128 + 128


def projection(name, x, w, y, k, n, k_tile, n_tile, cores, waves_per_input=None):
    """y[8, n] = x @ w as a segment of its own. w is laid out [wave, core,
    k chunk, k, n]. With waves_per_input, x stacks one 8-row input per group
    of that many output waves. The DMA packs x into row blocks and lays the
    accumulator's blocks out as rows."""
    chunks = k // k_tile
    with air.segment(name=name) as seg:

        @seg.body
        def _():
            with air.herd(
                [range(8), range(cores // 8)],
                name=name + "_cores",
                shape=(8, cores // 8),
            ) as h:

                @h.body
                def _(tx, ty):
                    p = h.private()
                    a = air.alloc([k_tile // 8, 8, 8], bf16, scope=p, vector=32)
                    b = air.alloc([k_tile * n_tile], bf16, scope=p, vector=32)
                    c = air.alloc([n_tile // 8, 8, 8], f32, scope=p, vector=16)
                    core = tx + 8 * ty
                    for wave in air.sequential(0, n // (cores * n_tile)):
                        tile = wave * cores + core
                        row = (
                            0
                            if waves_per_input is None
                            else wave // waves_per_input * 8
                        )
                        ops.fill(c, 0.0)
                        for chunk in air.sequential(0, chunks):
                            ops.load(
                                a.transpose(1, 0, 2),
                                x[row : row + 8, chunk * k_tile : (chunk + 1) * k_tile],
                            )
                            at = (tile * chunks + chunk) * k_tile * n_tile
                            ops.load(b, w[at : at + k_tile * n_tile])
                            po.project(a, b, c, k_tile, n_tile)
                        ops.store(
                            c.transpose(1, 0, 2),
                            y[0:8, tile * n_tile : (tile + 1) * n_tile],
                        )


def build_module(k_tile=256, n_tile=64, cores_count=8, hidden_size=2560):
    h = hidden_size
    X = air.tensor([8, 5 * h], bf16)
    FC = air.tensor([5 * h * h], bf16)
    NORM = air.tensor([h + 640], f32)
    KV = air.tensor([h * KV_ROW], bf16)
    LUT = air.tensor([8, LUT_ROW], f32)
    RAW = air.tensor([8, h], f32)
    F = air.tensor([8, h], bf16)
    RAWKV = air.tensor([8, KV_ROW], f32)
    KOUT = air.tensor([8, KV_ROW // 2], f32)

    with air.launch(name="context_prepass") as lch:

        @lch.body
        def _():
            projection(
                "feature_projection", X, FC, RAW, 5 * h, h, k_tile, n_tile, cores_count
            )

        @lch.body
        def _():
            with air.segment(name="feature_norm") as seg:

                @seg.body
                def _():
                    with air.herd(
                        [range(8)],
                        name="feature_norm_cores",
                        shape=(8,),
                        rounding_mode="to_nearest_even",
                    ) as hd:

                        @hd.body
                        def _(tx):
                            p = hd.private()
                            a = air.alloc([h], f32, scope=p, vector=16)
                            w = air.alloc([h], f32, scope=p, vector=16)
                            o = air.alloc([h], bf16, scope=p, vector=16)
                            s = po.Scratch(p)
                            ops.load(a, RAW[tx : tx + 1, :])
                            ops.load(w, NORM[0:h])
                            po.norm(o, a, w, h, s)
                            ops.store(o, F[tx : tx + 1, :])

        @lch.body
        def _():
            projection(
                "context_projection",
                F,
                KV,
                RAWKV,
                h,
                KV_ROW,
                k_tile,
                n_tile,
                cores_count,
            )

        @lch.body
        def _():
            with air.segment(name="key_norm_rope") as seg:

                @seg.body
                def _():
                    # No rounding mode: the K heads' f32 products round their
                    # bf16 parts as the C++ kernel's did, with the core's reset
                    # mode.
                    with air.herd(
                        [range(8)], name="key_norm_rope_cores", shape=(8,)
                    ) as hd:

                        @hd.body
                        def _(tx):
                            p = hd.private()
                            # The whole row fits in L1, one transfer per input.
                            # The heads are compacted in place.
                            kv = air.alloc([KV_ROW], f32, scope=p, vector=32)
                            lut = air.alloc([LUT_ROW], f32, scope=p, vector=32)
                            s = po.Scratch(p, key=True)
                            ops.load(kv, RAWKV[tx : tx + 1, :])
                            ops.load(lut, LUT[tx : tx + 1, :])
                            for layer in air.sequential(0, 5):
                                for head in air.sequential(0, 8):
                                    po.key_head(
                                        kv,
                                        layer * 1024 + head * 128,
                                        kv,
                                        layer * 2048 + head * 128,
                                        lut,
                                        layer * 128,
                                        lut,
                                        640,
                                        s,
                                    )
                            ops.store(kv[0 : KV_ROW // 2], KOUT[tx : tx + 1, :])

    return lch.build(target="npu2")


def build_dflare_module(
    k_tile=256, n_tile=64, cores_count=8, hidden_size=2560, layers=7, taps=9
):
    """DFlare context prepass: per-layer weighted sum of target taps and
    hidden norm, per-layer K/V projection, then K norm and RoPE.

    PARAMS holds the (layer, tap) fusion coefficients padded to 64 floats,
    then the hidden-norm weights. Each LUT row holds every layer's K-norm
    weights, then that row's RoPE cosines and sines. Each core reads at most
    one buffer up front and one stream; a third input stream per core makes
    the routing deadlock-prone.
    """
    h = hidden_size
    kv = 2048
    coefficients = 64
    assert layers * taps <= coefficients
    lut_width = layers * 128 + 128
    X = air.tensor([8, taps * h], bf16)
    PARAMS = air.tensor([coefficients + h], f32)
    KV = air.tensor([h * layers * kv], bf16)
    LUT = air.tensor([8, lut_width], f32)
    F = air.tensor([layers * 8, h], bf16)
    RAWKV = air.tensor([8, layers * kv], f32)
    KOUT = air.tensor([8, layers * kv // 2], f32)

    with air.launch(name="context_prepass") as lch:

        @lch.body
        def _():
            with air.segment(name="layer_fusion") as seg:

                @seg.body
                def _():
                    with air.herd(
                        [range(8)],
                        name="layer_fusion_cores",
                        shape=(8,),
                        rounding_mode="to_nearest_even",
                    ) as hd:

                        @hd.body
                        def _(tx):
                            p = hd.private()
                            acc = air.alloc([h], f32, scope=p, vector=32)
                            tap = air.alloc([h], bf16, scope=p, vector=32)
                            params = air.alloc(
                                [coefficients + h], f32, scope=p, vector=16
                            )
                            out = air.alloc([h], bf16, scope=p, vector=16)
                            coef = air.alloc([1], bf16, scope=p)
                            s = po.Scratch(p)
                            ops.load(params, PARAMS)

                            def fuse(layer, t, last):
                                ops.load(tap, X[tx : tx + 1, t * h : (t + 1) * h])
                                po.fuse_tap(
                                    acc, tap, params, layer * taps + t, h, coef, last
                                )

                            for layer in air.sequential(0, layers):
                                ops.fill(acc, 0.0)
                                for t in air.sequential(0, taps - 1):
                                    fuse(layer, t, False)
                                fuse(layer, taps - 1, True)
                                po.norm(out, acc, params, h, s, w_off=coefficients)
                                ops.store(
                                    out, F[layer * 8 + tx : layer * 8 + tx + 1, :]
                                )

        @lch.body
        def _():
            projection(
                "context_projection",
                F,
                KV,
                RAWKV,
                h,
                layers * kv,
                k_tile,
                n_tile,
                cores_count,
                kv // (cores_count * n_tile),
            )

        @lch.body
        def _():
            with air.segment(name="key_norm_rope") as seg:

                @seg.body
                def _():
                    # No rounding mode, as in build_module's K stage.
                    with air.herd(
                        [range(8)], name="key_norm_rope_cores", shape=(8,)
                    ) as hd:

                        @hd.body
                        def _(tx):
                            p = hd.private()
                            k = air.alloc([kv // 2], f32, scope=p, vector=32)
                            lut = air.alloc([lut_width], f32, scope=p, vector=32)
                            out = air.alloc([kv // 2], f32, scope=p, vector=32)
                            s = po.Scratch(p, key=True)
                            ops.load(lut, LUT[tx : tx + 1, :])
                            for layer in air.sequential(0, layers):
                                ops.load(
                                    k,
                                    RAWKV[
                                        tx : tx + 1, layer * kv : layer * kv + kv // 2
                                    ],
                                )
                                for head in air.sequential(0, 8):
                                    po.key_head(
                                        out,
                                        head * 128,
                                        k,
                                        head * 128,
                                        lut,
                                        layer * 128,
                                        lut,
                                        layers * 128,
                                        s,
                                    )
                                ops.store(
                                    out,
                                    KOUT[
                                        tx : tx + 1,
                                        layer * (kv // 2) : (layer + 1) * (kv // 2),
                                    ],
                                )

    return lch.build(target="npu2")


def main(model_dir, hidden_size, *, dflare_layers=None, dflare_taps=None):
    """dflare_layers/dflare_taps select the DFlare layer-fusion program."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check-existing", action="store_true")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--projection-k", type=int, choices=(128, 256, 512), default=256)
    ap.add_argument("--projection-n", type=int, choices=(32, 64, 128), default=64)
    ap.add_argument("--cores", type=int, choices=(8, 16), default=8)
    args = ap.parse_args()
    assert hidden_size % (args.projection_n * args.cores) == 0
    out = args.output.resolve()
    identity = build_identity("prepass", model_dir)
    if out.exists() and args.check_existing:
        check_existing(out, identity)
        old = json.loads((out / "manifest.json").read_text())
        if (old["projection_k"], old["projection_n"], old["projection_cores"]) != (
            args.projection_k,
            args.projection_n,
            args.cores,
        ):
            raise ValueError("Prepass configuration differs; choose a fresh BUILD_DIR")
        return
    out.mkdir(parents=True, exist_ok=False)
    record = dict(
        build_identity=identity,
        status="building",
        backend=BACKEND,
        compiler_sha256=hashlib.sha256(
            Path(shutil.which("air-opt")).read_bytes()
        ).hexdigest(),
        source_sha256={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__), COMMON / "prepass_ops.py")
        },
        precision="BF16 weights/input, BFP16 8x8x8 matrix products, FP32 accumulators; BF16 normalized features",
        interface=(
            "bfp-prepass-v1" if dflare_layers is None else "bfp-prepass-dflare-v1"
        ),
        weight_source="official_checkpoint_bf16",
        rows=8,
        hidden_size=hidden_size,
        projection_k=args.projection_k,
        projection_n=args.projection_n,
        projection_cores=args.cores,
        host_dispatches_per_chunk=1,
        device_stages=4 if dflare_layers is None else 3,
        **(
            {}
            if dflare_layers is None
            else dict(draft_layers=dflare_layers, target_taps=dflare_taps)
        ),
    )

    def save():
        (out / "manifest.json").write_text(json.dumps(record, indent=2) + "\n")

    save()
    try:
        if dflare_layers is None:
            module = build_module(
                args.projection_k, args.projection_n, args.cores, hidden_size
            )
        else:
            module = build_dflare_module(
                args.projection_k,
                args.projection_n,
                args.cores,
                hidden_size,
                dflare_layers,
                dflare_taps,
            )
        assert module.operation.verify()
        (out / "input.mlir").write_text(str(module))
        from air.backend.xrt import XRTBackend

        os.chdir(out)
        XRTBackend(**BACKEND).compile(module, output_binary_name="prepass")
        record.update(
            status="compiled",
            artifacts={
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in out.glob("prepass.*")
            },
        )
    except BaseException as error:
        record.update(status="failed", error=repr(error))
        raise
    finally:
        save()

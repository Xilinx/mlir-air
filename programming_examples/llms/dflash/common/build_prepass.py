# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""B8 context prepass using the standard BF16/BFP matrix primitive.

Projection layout follows the BF16-in/FP32-out GEMM example, specialized to one
8-row matrix tile. The four-stage ELF follows the llama32_1b multi-launch flow.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

COMMON = Path(__file__).resolve().parent
from .build_identity import build_identity, check_existing

from air.backend.compile_cache import run_compiler
from air.ir import MemRefType, F32Type, BF16Type, IntegerAttr, StringAttr
from air.dialects.air import (
    module_builder,
    launch,
    segment,
    herd,
    dma_memcpy_nd,
    MemorySpace,
    T,
)
from air.dialects.func import FuncOp, CallOp
from air.dialects.memref import AllocOp, DeallocOp
from air.dialects.scf import for_ as range_, yield_
from air.dialects import arith
from air.dialects.affine import apply as affine_apply
from air.ir import AffineMapAttr

BACKEND = dict(
    omit_while_true_loop=False,
    output_format="elf",
    instance_name="context_prepass",
    omit_pingpong="all",
    use_lock_race_condition_fix_v2=True,
    stack_size=12288,
    target_device="npu2",
)


class _Parts:
    """Types, kernel declarations and the projection stage shared by both
    prepass programs. Construct inside a module builder."""

    def __init__(self, k_tile, n_tile, cores_count, hidden_size):
        self.k_tile, self.n_tile, self.cores_count = k_tile, n_tile, cores_count
        self.f32 = f32 = F32Type.get()
        self.bf16 = bf16 = BF16Type.get()
        self.l1 = IntegerAttr.get(T.i32(), MemorySpace.L1)
        self.zero = self.private("bfp_prepass_zero", [[8, n_tile]])
        self.project = self.private(
            "bfp_prepass_project",
            [[8, k_tile], [k_tile, n_tile], [8, n_tile]],
            [bf16, bf16, f32],
        )
        self.flush = self.private("bfp_prepass_flush", [[8, n_tile], [8, n_tile]])
        self.norm = self.private(
            "bfp_prepass_norm",
            [[hidden_size], [hidden_size], [hidden_size]],
            [f32, f32, bf16],
        )

    def mem(self, shape, space=None, dtype=None):
        return MemRefType.get(shape, dtype or self.f32, memory_space=space)

    @staticmethod
    def idx(expression, *values):
        names = ",".join(f"d{i}" for i in range(len(values)))
        return affine_apply(
            AffineMapAttr.parse(f"affine_map<({names})->({expression})>").value,
            list(values),
        )

    def private(self, name, shapes, dtypes=None, scalars=0):
        """Declare a kernel taking L1 memrefs, then `scalars` i32 values."""
        dtypes = dtypes or [self.f32] * len(shapes)
        args = [self.mem(s, self.l1, t) for s, t in zip(shapes, dtypes)]
        op = FuncOp(
            name,
            (args + [T.i32()] * scalars, []),
            visibility="private",
        )
        op.attributes["link_with"] = StringAttr.get("context_prepass_bfp.o")
        return op

    def alloc(self, shape, dtype=None):
        return AllocOp(self.mem(shape, self.l1, dtype), [], [])

    def projection(self, name, x, w, y, k, n, waves_per_input=None):
        """Y[8, n] = X @ W. With waves_per_input, X stacks one 8-row input
        per group of that many output waves."""
        k_tile, n_tile, cores_count = self.k_tile, self.n_tile, self.cores_count
        idx, alloc, bf16 = self.idx, self.alloc, self.bf16

        @launch(sizes=[1, 1], operands=[x, w, y])
        def launched(_a, _b, _c, _d, X, W, Y):
            @segment(name=name, operands=[X, W, Y])
            def segmented(X, W, Y):
                @herd(
                    name=name + "_cores",
                    sizes=[8, cores_count // 8],
                    operands=[X, W, Y],
                    link_with="context_prepass_bfp.o",
                )
                def cores(tx, ty, sx, sy, X, W, Y):
                    a, b, c, d = (
                        alloc([8, k_tile], bf16),
                        alloc([k_tile, n_tile], bf16),
                        alloc([8, n_tile]),
                        alloc([8, n_tile]),
                    )
                    core = idx("d0+8*d1", tx, ty)
                    for wave in range_(n // (cores_count * n_tile)):
                        column = idx(f"(d0*{cores_count}+d1)*{n_tile}", wave, core)
                        row = (
                            0
                            if waves_per_input is None
                            else idx(f"(d0 floordiv {waves_per_input})*8", wave)
                        )
                        CallOp(self.zero, [c])
                        for chunk in range_(k // k_tile):
                            off = idx(f"d0*{k_tile}", chunk)
                            # W layout is [wave, core, Kchunk, K, N].
                            woff = idx(
                                f"((d0*{cores_count}+d1)*{k//k_tile}+d2)*{k_tile*n_tile}",
                                wave,
                                core,
                                chunk,
                            )
                            dma_memcpy_nd(
                                a,
                                X,
                                src_offsets=[row, off],
                                src_sizes=[8, k_tile],
                                src_strides=[k, 1],
                            )
                            dma_memcpy_nd(
                                b,
                                W,
                                src_offsets=[woff],
                                src_sizes=[k_tile * n_tile],
                                src_strides=[1],
                            )
                            CallOp(self.project, [a, b, c])
                            yield_([])
                        CallOp(self.flush, [c, d])
                        dma_memcpy_nd(
                            Y,
                            d,
                            dst_offsets=[0, column],
                            dst_sizes=[8, n_tile],
                            dst_strides=[n, 1],
                        )
                        yield_([])
                    for buf in (a, b, c, d):
                        DeallocOp(buf)


@module_builder
def build_module(k_tile=256, n_tile=64, cores_count=8, hidden_size=2560):
    parts = _Parts(k_tile, n_tile, cores_count, hidden_size)
    bf16, mem, alloc = parts.bf16, parts.mem, parts.alloc
    norm, projection = parts.norm, parts.projection
    key = parts.private("prepass_key_row", [[10240], [768]])

    @FuncOp.from_py_func(
        mem([8, (5 * hidden_size)], dtype=bf16),
        mem([(5 * hidden_size) * hidden_size], dtype=bf16),
        mem([hidden_size + 640]),
        mem([hidden_size * 10240], dtype=bf16),
        mem([8, 768]),
        mem([8, hidden_size]),
        mem([8, hidden_size], dtype=bf16),
        mem([8, 10240]),
        mem([8, 5120]),
    )
    def context_prepass(X, FC, NORM, KV, LUT, RAW, F, RAWKV, KOUT):
        projection("feature_projection", X, FC, RAW, (5 * hidden_size), hidden_size)

        @launch(sizes=[1, 1], operands=[RAW, NORM, F])
        def norm_launch(_a, _b, _c, _d, X, W, Y):
            @segment(name="feature_norm", operands=[X, W, Y])
            def norm_segment(X, W, Y):
                @herd(
                    name="feature_norm_cores",
                    sizes=[8, 1],
                    operands=[X, W, Y],
                    link_with="context_prepass_bfp.o",
                )
                def norm_herd(tx, ty, sx, sy, X, W, Y):
                    a, b, c = (
                        alloc([hidden_size]),
                        alloc([hidden_size]),
                        alloc([hidden_size], bf16),
                    )
                    dma_memcpy_nd(
                        a,
                        X,
                        src_offsets=[tx, 0],
                        src_sizes=[1, hidden_size],
                        src_strides=[hidden_size, 1],
                    )
                    dma_memcpy_nd(
                        b, W, src_offsets=[0], src_sizes=[hidden_size], src_strides=[1]
                    )
                    CallOp(norm, [a, b, c])
                    dma_memcpy_nd(
                        Y,
                        c,
                        dst_offsets=[tx, 0],
                        dst_sizes=[1, hidden_size],
                        dst_strides=[hidden_size, 1],
                    )
                    for buf in (a, b, c):
                        DeallocOp(buf)

        projection("context_projection", F, KV, RAWKV, hidden_size, 10240)

        @launch(sizes=[1, 1], operands=[RAWKV, NORM, LUT, KOUT])
        def key_launch(_a, _b, _c, _d, X, W, L, Y):
            @segment(name="key_norm_rope", operands=[X, W, L, Y])
            def key_segment(X, W, L, Y):
                @herd(
                    name="key_norm_rope_cores",
                    sizes=[8, 1],
                    operands=[X, W, L, Y],
                    link_with="context_prepass_bfp.o",
                )
                def key_herd(tx, ty, sx, sy, X, W, L, Y):
                    # Complete row fits in L1; one transfer per input avoids
                    # interleaving five K blocks with five norm blocks on one
                    # physical packet stream. The microkernel compacts K in-place.
                    a, b = alloc([10240]), alloc([768])
                    dma_memcpy_nd(
                        a,
                        X,
                        src_offsets=[tx, 0],
                        src_sizes=[1, 10240],
                        src_strides=[10240, 1],
                    )
                    dma_memcpy_nd(
                        b,
                        L,
                        src_offsets=[tx, 0],
                        src_sizes=[1, 768],
                        src_strides=[768, 1],
                    )
                    CallOp(key, [a, b])
                    dma_memcpy_nd(
                        Y,
                        a,
                        dst_offsets=[tx, 0],
                        dst_sizes=[1, 5120],
                        dst_strides=[5120, 1],
                        src_offsets=[0],
                        src_sizes=[5120],
                        src_strides=[1],
                    )
                    DeallocOp(a)
                    DeallocOp(b)


@module_builder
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
    parts = _Parts(k_tile, n_tile, cores_count, hidden_size)
    f32, bf16, mem, alloc, idx = (
        parts.f32,
        parts.bf16,
        parts.mem,
        parts.alloc,
        parts.idx,
    )
    h = hidden_size
    kv = 2048
    coefficients = 64
    assert layers * taps <= coefficients
    lut_width = layers * 128 + 128
    fuse_zero = parts.private("dflare_fuse_zero", [[h]])
    fuse_acc = parts.private(
        "dflare_fuse_acc", [[h], [h], [coefficients + h]], [f32, bf16, f32], 2
    )
    fuse_norm = parts.private(
        "dflare_fuse_norm", [[h], [coefficients + h], [h]], [f32, f32, bf16]
    )
    key = parts.private(
        "dflare_key_layer", [[kv // 2], [lut_width], [kv // 2]], scalars=2
    )

    def i32(value):
        return (
            arith.ConstantOp(T.i32(), value)
            if isinstance(value, int)
            else (arith.index_cast(T.i32(), value))
        )

    @FuncOp.from_py_func(
        mem([8, taps * h], dtype=bf16),
        mem([coefficients + h]),
        mem([h * layers * kv], dtype=bf16),
        mem([8, lut_width]),
        mem([layers * 8, h], dtype=bf16),
        mem([8, layers * kv]),
        mem([8, layers * kv // 2]),
    )
    def context_prepass(X, PARAMS, KV, LUT, F, RAWKV, KOUT):
        @launch(sizes=[1, 1], operands=[X, PARAMS, F])
        def fuse_launch(_a, _b, _c, _d, X, P, Y):
            @segment(name="layer_fusion", operands=[X, P, Y])
            def fuse_segment(X, P, Y):
                @herd(
                    name="layer_fusion_cores",
                    sizes=[8, 1],
                    operands=[X, P, Y],
                    link_with="context_prepass_bfp.o",
                )
                def fuse_herd(tx, ty, sx, sy, X, P, Y):
                    acc, tap, params, out = (
                        alloc([h]),
                        alloc([h], bf16),
                        alloc([coefficients + h]),
                        alloc([h], bf16),
                    )
                    dma_memcpy_nd(
                        params,
                        P,
                        src_offsets=[0],
                        src_sizes=[coefficients + h],
                        src_strides=[1],
                    )
                    for layer in range_(layers):
                        CallOp(fuse_zero, [acc])
                        for t in range_(taps):
                            dma_memcpy_nd(
                                tap,
                                X,
                                src_offsets=[tx, idx(f"d0*{h}", t)],
                                src_sizes=[1, h],
                                src_strides=[taps * h, 1],
                            )
                            index = idx(f"d0*{taps}+d1", layer, t)
                            last = arith.cmpi(
                                arith.CmpIPredicate.eq,
                                t,
                                arith.ConstantOp.create_index(taps - 1),
                            )
                            CallOp(
                                fuse_acc,
                                [
                                    acc,
                                    tap,
                                    params,
                                    i32(index),
                                    arith.extui(T.i32(), last),
                                ],
                            )
                            yield_([])
                        CallOp(fuse_norm, [acc, params, out])
                        dma_memcpy_nd(
                            Y,
                            out,
                            dst_offsets=[idx("d0*8+d1", layer, tx), 0],
                            dst_sizes=[1, h],
                            dst_strides=[h, 1],
                        )
                        yield_([])
                    for buf in (acc, tap, params, out):
                        DeallocOp(buf)

        parts.projection(
            "context_projection",
            F,
            KV,
            RAWKV,
            h,
            layers * kv,
            kv // (cores_count * n_tile),
        )

        @launch(sizes=[1, 1], operands=[RAWKV, LUT, KOUT])
        def key_launch(_a, _b, _c, _d, X, L, Y):
            @segment(name="key_norm_rope", operands=[X, L, Y])
            def key_segment(X, L, Y):
                @herd(
                    name="key_norm_rope_cores",
                    sizes=[8, 1],
                    operands=[X, L, Y],
                    link_with="context_prepass_bfp.o",
                )
                def key_herd(tx, ty, sx, sy, X, L, Y):
                    k, lut, out = (
                        alloc([kv // 2]),
                        alloc([lut_width]),
                        alloc([kv // 2]),
                    )
                    dma_memcpy_nd(
                        lut,
                        L,
                        src_offsets=[tx, 0],
                        src_sizes=[1, lut_width],
                        src_strides=[lut_width, 1],
                    )
                    for layer in range_(layers):
                        dma_memcpy_nd(
                            k,
                            X,
                            src_offsets=[tx, idx(f"d0*{kv}", layer)],
                            src_sizes=[1, kv // 2],
                            src_strides=[layers * kv, 1],
                        )
                        CallOp(key, [k, lut, out, i32(layer), i32(layers)])
                        dma_memcpy_nd(
                            Y,
                            out,
                            dst_offsets=[tx, idx(f"d0*{kv // 2}", layer)],
                            dst_sizes=[1, kv // 2],
                            dst_strides=[layers * kv // 2, 1],
                        )
                        yield_([])
                    for buf in (k, lut, out):
                        DeallocOp(buf)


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
    source = COMMON / "kernels/context_prepass_bfp.cc"
    command = [
        os.environ["PEANO_INSTALL_DIR"] + "/bin/clang++",
        "-O2",
        "-std=c++20",
        "--target=aie2p-none-unknown-elf",
        "-Wno-attributes",
        "-Wno-parentheses",
        "-Wno-macro-redefined",
        "-D__AIE_API_AIE_ADF_HPP__",
        "-DNDEBUG",
        f"-DBFP_PREPASS_HIDDEN={hidden_size}",
        f"-DBFP_PREPASS_K={args.projection_k}",
        f"-DBFP_PREPASS_N={args.projection_n}",
        "-DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16",
        "-I" + os.environ["MLIR_AIE_INSTALL_DIR"] + "/include",
        "-c",
        str(source),
        "-o",
        str(out / "context_prepass_bfp.o"),
    ]
    record = dict(
        build_identity=identity,
        status="building",
        backend=BACKEND,
        command=command,
        compiler_sha256=hashlib.sha256(
            Path(shutil.which("air-opt")).read_bytes()
        ).hexdigest(),
        source_sha256={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__), source, COMMON / "kernels/context_prepass.cc")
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
        run_compiler(command, check=True)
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

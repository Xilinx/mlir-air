# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Build a model's fused prefill: kernels, the device with one runtime
sequence per op, and an optional LM-head device. A model's spec module provides

  CFG            device.Config
  gemm_shapes()  (k, n_pad, act, wq) of every GEMM
  expert_shapes() optional: (k, n_pad, act, wq) of the GEMMs that also run
                 as "x" ops on runs of expert blocks (CFG.experts)
  ATTN_POINTS    attention points, name -> (heads, nkv, q0, k0); only the
                 heads are used: attention takes (nkv, q0, k0) at run time
  lm_build()     optional: the LM-head device module (built as op "lm")
  max_len        optional: the longest prompt CFG takes
  config(n)      optional: CFG for prompts of up to n tokens (--max-len n)

Each op is one func whose segment @seg holds only its own herds, all in one
module, so aircc builds the device once with a runtime sequence per func. The
sequences come out as a C++ TXN builder (fused_prefill.txn.h), called with an
attention op's (nkv, q0, k0) at dispatch.
"""

import argparse
import hashlib
import importlib
import json
import os
import shutil
import subprocess
import types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from air.backend.compile_cache import run_compiler
from air.generators.assemble import assemble_g2

from . import device as D

HERE = Path(__file__).resolve().parent
EX = HERE.parents[2]  # programming_examples


def attn_points(heads):
    """Calibration points (heads, nkv, q0, k0): a base, one per parameter,
    and a check point that moves all three; nkv even, as the cores read K
    blocks in pairs."""
    return {
        "base": (heads, 2, 0, 0),
        "nkv": (heads, 4, 0, 0),
        "q0": (heads, 2, 1, 0),
        "k0": (heads, 2, 0, 1),
        "check": (heads, 6, 3, 2),
    }


def load_spec(ref):
    """A spec module by name, or "dense:<model>[:<max_len>]" for a model in
    models.py, with its max_len replaced when one is given, or
    "experts:<d_model>:<inter>[:<max_len>]" for a MoE model's routed experts
    device (moe/experts.py). "<module>:<max_len>" is the module with CFG from its
    config(max_len)."""
    if ref.startswith("experts:"):
        from ..moe.experts import spec

        return spec(*(int(v) for v in ref[8:].split(":")))
    if ref.startswith("dense:"):
        from .models import MODELS, spec

        name, _, max_len = ref[6:].partition(":")
        desc = MODELS[name]
        if max_len:
            desc = desc._replace(max_len=int(max_len))
        return spec(desc)
    name, _, max_len = ref.partition(":")
    mod = importlib.import_module(name)
    if not max_len:
        return mod
    out = types.SimpleNamespace(**vars(mod))
    out.max_len = int(max_len)
    out.CFG = mod.config(out.max_len)
    return out


def op_name(op, shape):
    return "_".join([op] + [str(v) for v in shape])


def ops(spec):
    """(op, shape) of every op of the spec's device."""
    if spec.CFG.rs:
        # the row-split GEMM: (k, n_pad, fmt, mg) of every shape it runs
        out = [("r", s) for s in spec.rs_shapes()]
    else:
        out = [("g", (*s, p)) for s in spec.gemm_shapes() for p in (0, 1)]
    out += [("x", s) for s in getattr(spec, "expert_shapes", list)()]
    out += [(a, p) for a in D.attn_ops(spec.CFG) for p in spec.ATTN_POINTS.values()]
    return out


def module(spec, op, shape):
    if op == "lm":
        return spec.lm_build()
    return D.build(spec.CFG, op, *shape)


def seq_name(op, shape):
    """Name of the runtime sequence for an op. GEMMs get one per shape. An
    attention op's lengths are run-time arguments, so its points share one
    sequence, keyed by the first shape entry only."""
    return op_name(op, shape if op in ("g", "x", "r") else shape[:1])


def _link(texts):
    """Merge modules into one, keeping each shared declaration once."""
    from air.ir import Context, Location, Module

    with Context(), Location.unknown():
        mods = [Module.parse(t) for t in texts]
        base, seen = mods[0], {}

        def key(op):
            if "sym_name" in op.attributes:
                return str(op.attributes["sym_name"])

        for op in base.body.operations:
            seen[key(op)] = op.get_asm(print_generic_op_form=True)
        for m in mods[1:]:
            for op in list(m.body.operations):
                k, text = key(op), op.get_asm(print_generic_op_form=True)
                if k in seen:
                    if seen[k] != text:
                        raise ValueError(f"ops declare {k} differently")
                    continue
                seen[k] = text
                base.body.append(op)
        return str(base)


def fused_module(spec):
    """Build one module holding a func for each op in the spec."""
    texts, done = [], set()
    for op, shape in ops(spec):
        name = seq_name(op, shape)
        if name in done:
            continue
        done.add(name)
        lch = D.build(spec.CFG, op, *shape, name=name, own=True)
        texts.append(str(lch.build(target="npu2")))
    return _link(texts)


def _peano():
    return os.path.join(os.environ["PEANO_INSTALL_DIR"], "bin", "clang++")


def _flags():
    inc = os.environ.get("MLIR_AIE_INSTALL_DIR") or str(
        Path(shutil.which("aie-opt")).parents[1]
    )
    return [
        "-O2",
        "-std=c++20",
        "--target=aie2p-none-unknown-elf",
        "-DNDEBUG",
        "-Wno-parentheses",
        "-Wno-attributes",
        "-Wno-macro-redefined",
        "-Wno-empty-body",
        "-Wno-deprecated-declarations",
        f"-I{inc}/include",
        "-D__AIE_API_AIE_ADF_HPP__",
    ]


def build_kernels(out, cfg):
    cc, f = _peano(), _flags()
    kern = HERE / "kernels"
    mm = EX / "matrix_multiplication/bf16_in_fp32_out/mm_aie2p.cc"
    m, n, k = D.TM, D.TN, D.TK
    jobs = [
        [
            cc,
            *f,
            "-DBIT_WIDTH=8",
            "-c",
            mm,
            "-o",
            out / D.MM_OBJ,
            f"-DDIM_M={m}",
            f"-DDIM_N={n}",
            f"-DDIM_K={k}",
            f"-DDIM_M_DIV_4={m // 4}",
            f"-DDIM_N_DIV_4={n // 4}",
            f"-DDIM_M_DIV_8={m // 8}",
            f"-DDIM_N_DIV_8={n // 8}",
            "-DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16",
            f"-DSYM_SUFFIX={D.MM_SUF}",
        ],
        [
            cc,
            *f,
            "-c",
            kern / "gemm_bfp16.cc",
            "-o",
            out / D.GEMM_OBJ,
            f"-DDIM_M={m}",
            f"-DDIM_N={n}",
            f"-DDIM_K={k}",
            *(["-DGEMM_MXFP4"] if cfg.mxfp4 else []),
            *(["-DGEMM_Q4K"] if cfg.q4k else []),
        ],
    ]
    if cfg.rs:
        jobs.append(
            [
                cc,
                *f,
                "-c",
                kern / "gemm_rs.cc",
                "-o",
                out / "gemm_rs_c.o",
                f"-DDIM_M={D.RS_TG}",
                f"-DDIM_N={n}",
                f"-DDIM_K={k}",
                "-DGEMM_Q4K",
            ]
        )
    # one attention object per head_dim (and mode, D.attn_suffix); groups
    # sharing one must agree on how it is built
    built = {}
    for g in cfg.attn.values():
        key = (g.lkp, g.split_scores)
        if built.setdefault((g.dh, D.attn_suffix(g)), key) != key:
            raise ValueError(
                f"attention groups with head_dim {g.dh} differ in lkp or split_scores"
            )
    for (dh, suf), (lkp, sp) in built.items():
        jobs.append(
            [
                cc,
                *f,
                "-c",
                kern / "attn_bfp16.cc",
                "-o",
                out / f"attn_bfp16{suf}.o",
                f"-DDH={dh}",
                f"-DLK={lkp}",
                f"-DSUM_LANES={D.sum_lanes(dh)}",
                *(["-DATTN_SPLIT_SCORES"] if sp else []),
                *(["-DATTN_NONCAUSAL"] if "n" in suf[1:] else []),
                *(["-DATTN_SINKS"] if suf.endswith("k") else []),
                *[f"-D{fn}={fn}{suf}" for fn in ("attn_init", "attn_blk", "attn_fin")],
            ]
        )
    jobs.append(
        [
            "gcc",
            "-O3",
            "-march=native",
            "-ffp-contract=off",
            # IEEE results unchanged; lets comparisons in loops become selects
            "-fno-trapping-math",
            "-fopenmp",
            "-shared",
            "-fPIC",
            kern / "hostops.c",
            "-o",
            out / "libhostops.so",
            "-lm",
        ]
    )
    for j in jobs:
        run_compiler([str(x) for x in j], check=True)
    if cfg.rs:
        _rs_object(out, k)


def _rs_object(out, k):
    """gemm_rs.o: gemm_rs.cc's kernels and rs_mm64 / rs_mm64_cast, the
    generated K step its rs_mm calls (a 16 x 64 C tile whose B halves are two
    buffers, in the [column block][row block] order of the C put, by
    air.generators.g2 --bsplit --cstride) and the C tile's cast,
    in one relocatable object."""
    assemble_g2(
        out / "rs_mm64.o", "--m", D.RS_TG, "--k", k, "--n", D.TN, "--half", 64,
        "--cstride", 128, "--bsplit", "--max-bundles", 3000, "--name", "rs_mm64",
    )  # fmt: skip
    bin_ = Path(os.environ["PEANO_INSTALL_DIR"]) / "bin"
    subprocess.run(
        [str(bin_ / "ld.lld"), "-r", str(out / "gemm_rs_c.o"),
         str(out / "rs_mm64.o"), "-o", str(out / D.RS_OBJ)],
        check=True,
    )  # fmt: skip


def _compile(args):
    """The fused device ("fused_prefill") or the LM head ("lm"), in its own
    work dir (aircc writes air_project/ to the cwd)."""
    spec_name, out, name = args
    from air.backend.xrt import XRTBackend
    from air.ir import Context, Module

    spec = load_spec(spec_name)
    work = Path(out) / "work" / name
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    for o in Path(out).glob("*.o"):
        os.symlink(o, work / o.name)
    os.chdir(work)
    fused = name == "fused_prefill"
    be = XRTBackend(
        verbose=False,
        omit_while_true_loop=False,
        output_format="xclbin",
        kernel_name="MLIR_AIE",
        instance_name=name,
        emit_txn_cpp=fused,
    )
    if fused:
        with Context():
            mod = Module.parse(fused_module(spec))
            art = be.compile(mod, output_binary_name=name)
        shutil.move(work / art.txn_header, Path(out) / f"{name}.txn.h")
    else:
        mod = module(spec, "lm", ()).build(target="npu2")
        be.compile(mod, output_binary_name=name, insts=f"{name}.insts.bin")
        shutil.move(work / f"{name}.insts.bin", Path(out) / f"{name}.insts.bin")
    be.unload()
    shutil.move(work / f"{name}.xclbin", Path(out) / f"{name}.xclbin")
    cdo = b"".join(
        p.read_bytes() for p in sorted((work / "air_project/cdo_seg").glob("*.bin"))
    )
    shutil.rmtree(work)
    return name, hashlib.sha256(cdo).hexdigest()


def _elf_sequences(npu_mlir):
    """The main device's sequences of a lowered module: (device of each func's
    sequence, buffer arguments of each sequence)."""
    from aie.ir import Context, Module

    from aie.dialects import aie, aiex  # noqa: F401  (registers the dialects)

    device, buffers = {}, {}
    with Context():
        mod = Module.parse(Path(npu_mlir).read_text())
        for dev in mod.body.operations:
            if str(dev.attributes["sym_name"]).strip('"') != "main":
                continue
            for seq in dev.regions[0].blocks[0].operations:
                if seq.operation.name != "aie.runtime_sequence":
                    continue
                name = str(seq.attributes["sym_name"]).strip('"')
                block = seq.regions[0].blocks[0]
                buffers[name] = sum("memref" in str(a.type) for a in block.arguments)
                ops = list(block.operations)
                if len(ops) == 1 and ops[0].operation.name == "aiex.configure":
                    sym = str(ops[0].attributes["symbol"]).lstrip("@")
                    device[name.removeprefix("run_")] = sym
    return device, buffers


def build_elf(out, texts, objs, options=None):
    """One full ELF of every func of the modules `texts` (linked as _link
    does), its devices configured by control packets, into out: the ELF, its
    scratchpad parameters, aircc's host rules, and elf.json, which names the
    device each func drives and the buffer arguments of each main sequence
    (elf_ctx.ElfCtx runs it). objs: directories of the objects the cores link.
    options: aircc options of the module beyond those (XRTBackend keyword
    arguments)."""
    from air.backend.xrt import XRTBackend
    from air.ir import Context, Module

    out = Path(out)
    work = out / "work"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    for d in objs:
        for o in Path(d).glob("*.o"):
            dst = work / o.name
            if not dst.exists():
                os.symlink(o.resolve(), dst)
            elif dst.read_bytes() != o.read_bytes():
                raise ValueError(f"two objects named {o.name}: {dst.resolve()}, {o}")
    text = _link(texts)
    cwd = os.getcwd()
    os.chdir(work)
    # elf.json is read from the lowered module, which the AIR compile cache
    # does not keep; the caller keys the ELF itself (prefill_elf).
    from air.backend import compile_cache

    cache = os.environ.pop(compile_cache.ENV, None)
    try:
        be = XRTBackend(
            verbose=False,
            omit_while_true_loop=False,
            output_format="elf",
            ctrl_pkt_configure=True,
            **(options or {}),
        )
        with Context():
            art = be.compile(Module.parse(text), output_binary_name="prefill")
        be.unload()
    finally:
        os.chdir(cwd)
        if cache is not None:
            os.environ[compile_cache.ENV] = cache
    device, buffers = _elf_sequences(work / "air_project" / "npu.air.mlir")
    shutil.copy(work / art.output_binary, out / "prefill.elf")
    shutil.copy(work / "params.txt", out / "params.txt")
    shutil.rmtree(out / "host", ignore_errors=True)
    shutil.copytree(work / "air_project" / "host", out / "host")
    (out / "elf.json").write_text(
        json.dumps(dict(elf="prefill.elf", device=device, buffers=buffers), indent=1)
    )
    shutil.rmtree(work)


def main(spec_name, argv=None):
    """python3 build.py BUILD_DIR [-j N] [--max-len N], for the spec spec_name
    (load_spec). Returns the parsed arguments."""
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("-j", type=int, default=4)
    ap.add_argument(
        "--max-len", type=int, help="the longest prompt (the spec's config)"
    )
    a = ap.parse_args(argv)
    if a.max_len:
        spec_name = f"{spec_name}:{a.max_len}"
    spec = load_spec(spec_name)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    build_kernels(out, spec.CFG)
    todo = [(spec_name, str(out), "fused_prefill")]
    if hasattr(spec, "lm_build"):
        todo.append((spec_name, str(out), "lm"))
    with ProcessPoolExecutor(a.j) as ex:
        digests = dict(ex.map(_compile, todo))
    heads = spec.ATTN_POINTS["base"][0]
    manifest = dict(
        gemm=[op_name("g", s) for op, s in ops(spec) if op == "g"],
        experts=[op_name("x", s) for op, s in ops(spec) if op == "x"],
        rs=[op_name("r", s) for op, s in ops(spec) if op == "r"],
        attn={a: seq_name(a, (heads,)) for a in D.attn_ops(spec.CFG)},
        heads=heads,
        lm="lm" if hasattr(spec, "lm_build") else None,
        device=digests["fused_prefill"],
        max_len=getattr(spec, "max_len", None),
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    nops = len(manifest["gemm"]) + len(manifest["experts"]) + len(manifest["rs"])
    nops += len(manifest["attn"]) + bool(manifest["lm"])
    print(f"built {nops} ops into {out}")
    return a

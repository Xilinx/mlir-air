# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The generated AIE2P microkernels as objects, assembled by Peano (PEANO_INSTALL_DIR):

assemble_g2(out, *args)  the bfp16 GEMM microkernel (`g2`'s gemm_stripe and its C tile cast; `args` its options)
assemble_fa(out_dir)      flash attention's kernels and the gate|up GEMM's epilogues (`fa`)
"""

import os
import subprocess
import sys
from pathlib import Path


def _bin(tool):
    return os.path.join(os.environ["PEANO_INSTALL_DIR"], "bin", tool)


def _assemble(s, o):
    subprocess.check_call(
        [_bin("clang"), "--target=aie2p-none-unknown-elf", "-c", str(s), "-o", str(o)]
    )


def _gen(module, *args, cwd=None):
    subprocess.check_call(
        [sys.executable, "-m", f"air.generators.{module}", *map(str, args)],
        cwd=cwd,
        stdout=subprocess.DEVNULL,
    )


def assemble_g2(out, *args):
    """Object `out` of the GEMM microkernel `g2` generates with options `args` (--m, --k, --n, --half, ...; its
    assembly next to it, out with the suffix .s)."""
    out = Path(out).resolve()
    s = out.with_suffix(".s")
    _gen("g2", *args, "--obj-asm", s)
    _assemble(s, out)
    return out


def _sym(obj, name):
    nm = subprocess.run(
        [_bin("llvm-nm"), str(obj)], capture_output=True, text=True, check=True
    ).stdout
    return next(
        int(f.split()[0], 16) for f in nm.splitlines() if f.endswith(" " + name)
    )


def assemble_fa(out_dir="."):
    """In out_dir: fa_bfp16.o, flash attention's generated assembly functions -- the 64 x 64 x 64 bfp16 GEMMs (C = A
    B^T and C += A B^T, fa.gemm_gen) and the softmax / rescale / merge / zero / cascade sweeps (fa.sm_gen); fa_qk128.o
    (S = Q K^T over head dim 128), fa_maskw.o (the sliding window's edge block), and the gate|up GEMM's epilogues
    swiglu.o and geglu.o. The generators place each kernel's loop on a 16-byte boundary in two passes (a size probe,
    then the padded kernel). Objects already there are kept."""
    d = Path(out_dir).resolve()
    if all(
        (d / o).exists()
        for o in ("fa_bfp16.o", "fa_qk128.o", "fa_maskw.o", "swiglu.o", "geglu.o")
    ):
        return
    d.mkdir(parents=True, exist_ok=True)
    # (name, k1, C = A B^T): the 64 x 64 x 64 GEMMs, and S = Q K^T over head dim 128 (its own object, so that
    # head-dim-64 kernels do not carry it)
    for name, k1, extra in (
        ("fa2_gemm_impl_z", 8, ["--cz"]),
        ("fa2_gemm_impl", 8, []),
        ("fa2_qk128_z", 16, ["--cz"]),
    ):
        ga = ["--mode", "pipe", "--m2", "4", "--n2", "4", "--k1", str(k1), *extra]
        _gen("fa.gemm_gen", *ga, "--pad", "0", "--asm", "pro.s", "--pro-only", cwd=d)
        _assemble(d / "pro.s", d / "pro.o")
        pad = -_sym(d / "pro.o", "proend") % 16
        _gen("fa.gemm_gen", *ga, "--pad", pad, "--asm", "p2.s", cwd=d)
        _assemble(d / "p2.s", d / "p2.o")
        endpad = -_sym(d / "p2.o", "asmend") % 16
        _gen(
            "fa.gemm_gen",
            *ga,
            "--sim",
            "--pad",
            pad,
            "--endpad",
            endpad,
            "--obj-asm",
            f"{name}.s",
            "--name",
            name,
            cwd=d,
        )
        _assemble(d / f"{name}.s", d / f"{name}.o")
    _gen("fa.sm_mk", d / "smgen", cwd=d)
    _assemble(d / "smgen/sm.s", d / "fa_sm.o")
    _assemble(d / "smgen/swiglu.s", d / "swiglu.o")
    _assemble(d / "smgen/maskw.s", d / "fa_maskw.o")
    _assemble(d / "smgen/geglu.s", d / "geglu.o")
    subprocess.check_call(
        [
            _bin("ld.lld"),
            "-r",
            *(str(d / o) for o in ("fa2_gemm_impl_z.o", "fa2_gemm_impl.o", "fa_sm.o")),
            "-o",
            str(d / "fa_bfp16.o"),
        ]
    )
    os.replace(d / "fa2_qk128_z.o", d / "fa_qk128.o")

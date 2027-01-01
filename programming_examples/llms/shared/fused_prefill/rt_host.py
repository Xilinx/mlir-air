# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The host library of a run-time shape GEMM prefill (kernels/rt_hostops.c),
built and loaded; apart from rt_gemm.py so that it loads without XRT."""

import ctypes
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOST_DEPS = (HERE / "kernels" / "rt_hostops.c", HERE / "kernels" / "hostops.c")
_p, _i, _l = ctypes.c_void_p, ctypes.c_int, ctypes.c_long


def host_lib(out_dir, src=None):
    """kernels/rt_hostops.c, or a model's host file `src` that includes it,
    built into out_dir under a name that hashes its sources and flags (a
    build of other sources is never loaded for these), the shared functions'
    argument types set."""
    import hashlib

    src = Path(src or HOST_DEPS[0])
    flags = ["-O3", "-march=native", "-ffp-contract=off", "-fno-trapping-math",
             "-fopenmp", "-shared", "-fPIC"]  # fmt: skip
    h = hashlib.sha256(" ".join(flags).encode())
    for p in (src, *HOST_DEPS):
        h.update(p.read_bytes())
    so = Path(out_dir) / f"lib{src.stem}_{h.hexdigest()[:16]}.so"
    if not so.exists():
        tmp = so.with_suffix(f".{os.getpid()}.tmp")
        subprocess.run(["gcc", *flags, str(src), "-o", str(tmp), "-lm"], check=True)
        os.replace(tmp, so)
    lib = ctypes.CDLL(str(so))
    _f = ctypes.c_float
    lib.q4k_pack_b.argtypes = [_p] + [_i] * 7 + [_p]
    lib.rms_pack_a.argtypes = [_p, _l, _i, _i, _i, _p, _p, _f, _i, _i, _p]
    lib.post_add.argtypes = [_p, _p, _i, _l, _i, _i, _p, _f, _p, _l, _p, _f]
    lib.post_add.argtypes += [_i, _i, _i, _p, _p, _p]
    lib.psum_fold.argtypes = [_p, _p, _i, _l, _i, _i, _i]
    lib.glu_pack.argtypes = [_p, _i, _l, _i, _i, _i, _i, _i, _i, _p, _p]
    lib.q4nx_pack_b.argtypes = [_p, _p, _p] + [_i] * 4 + [_p]
    lib.qkv_post_fa.argtypes = [_p, _p, _i, _l] + [_i] * 8 + [_p, _p, _p, _i, _f]
    lib.qkv_post_fa.argtypes += [_p, _p, _i, _f, _p, _p, _i, _i, _p, _p, _p, _l]
    lib.qkv_post_fa.argtypes += [_p, _p]
    lib.fa_o_pack.argtypes = [_p] + [_i] * 6 + [_p] + [_i] * 4 + [_p]
    lib.fa_pack_kv.argtypes = [_p, _p] + [_i] * 4 + [_p, _i, _p]
    return lib

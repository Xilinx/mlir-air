# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The prefill's GEMMs on matrix_multiplication/bfp16_runtime_shape's GEMM:
K and N are run-time arguments, so one array configuration (an xclbin, its
PDI loaded once with the hw context) runs every projection, and each
dispatch's instructions are made by the build's TXN builder.

A weight of K x N is one B buffer. K runs in pieces the memtiles can hold
(rt_gemm.k_pieces, up to RT_KP), each a dispatch whose C is the f32 sum over
its K steps rounded to bf16; the host adds the pieces in f32. N runs whole or
in equal chunks of column groups (8 TN columns), zero-padded past N.

The weights are the bundle's Q4_K blocks, dequantized on the host into the
GEMM's bfp16 B layout (kernels/muse_host.c q4k_pack_b)."""

import ctypes
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
import pyxrt as xrt

sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(Path(__file__).resolve().parents[2])
]
from air_examples.llms.shared.fused_prefill.engine import Ctx  # noqa: E402

HERE = Path(__file__).resolve().parent
RT_DIR = HERE.parents[1] / "matrix_multiplication" / "bfp16_runtime_shape"
GEMM_DIR = RT_DIR.parent / "bfp16_generated_asm"
# the largest K piece: the K steps of B a memtile holds beside a bf16 C
RT_KP = 3584
SRC = HERE / "kernels" / "muse_host.c"
DEPS = (SRC, HERE.parents[0] / "shared" / "fused_prefill" / "kernels" / "hostops.c")
TM, TN, TK = 64, 112, 64
TO = xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE
FROM = xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE
_p, _i, _l = ctypes.c_void_p, ctypes.c_int, ctypes.c_long


def host_lib(out_dir):
    """kernels/muse_host.c built into out_dir (rebuilt when a source is newer)."""
    so = Path(out_dir) / "libmusehost.so"
    if not so.exists() or so.stat().st_mtime < max(p.stat().st_mtime for p in DEPS):
        subprocess.run(
            ["gcc", "-O3", "-march=native", "-ffp-contract=off", "-fno-trapping-math",
             "-fopenmp", "-shared", "-fPIC", str(SRC), "-o", str(so), "-lm"],
            check=True,
        )  # fmt: skip
    lib = ctypes.CDLL(str(so))
    _f = ctypes.c_float
    lib.q4k_pack_b.argtypes = [_p] + [_i] * 7 + [_p]
    lib.rms_pack_a.argtypes = [_p, _l, _i, _i, _i, _p, _f, _i, _i, _p]
    lib.post_add.argtypes = [_p, _p, _i, _l, _i, _i, _p, _f, _p, _l, _p, _f]
    lib.post_add.argtypes += [_i, _i, _i, _p]
    lib.psum_fold.argtypes = [_p, _p, _i, _l, _i, _i, _i]
    lib.glu_pack.argtypes = [_p, _i, _l, _i, _i, _i, _i, _i, _p]
    lib.qkv_post_fa.argtypes = [_p, _p, _i, _l] + [_i] * 7 + [_p, _p, _f]
    lib.qkv_post_fa.argtypes += [_p, _p, _i, _f, _i, _p, _p, _p, _l, _p, _p]
    lib.fa_o_gate_pack.argtypes = [_p] + [_i] * 5 + [_p] + [_i] * 4 + [_p]
    return lib


def rt_example():
    """matrix_multiplication/bfp16_runtime_shape/rt_gemm.py, as a module."""
    spec = importlib.util.spec_from_file_location(
        "bfp16_rt_gemm", RT_DIR / "rt_gemm.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _microkernel(work, tm, tn):
    """gen/g2.py's microkernel (and its cast) for a tm x tn C tile, work/kernel.o."""
    subprocess.run(
        [sys.executable, str(GEMM_DIR / "gen" / "g2.py"), "--m", str(tm), "--k",
         str(TK), "--n", str(tn), "--half", str(tm * tn // 2), "--max-bundles",
         "3000", "--sim", "--obj-asm", "gemm_stripe.s"],
        cwd=work, check=True,
    )  # fmt: skip
    peano = Path(os.environ["PEANO_INSTALL_DIR"]) / "bin" / "clang"
    subprocess.run(
        [str(peano), "--target=aie2p-none-unknown-elf", "-c", "gemm_stripe.s", "-o",
         "kernel.o"],
        cwd=work, check=True,
    )  # fmt: skip
    return work / "kernel.o"


def build_gemm(out_dir, M, kinds):
    """The GEMMs kinds ((kind, K piece, N, K) each) for chunks of M rows, in
    one xclbin out_dir / gemm_m<M>.xclbin, each with its TXN builder
    gemm_m<M>_<kind>.txn.h. A kind whose array configuration (PDI) is an
    earlier kind's runs on that kind's kernel; gemm_m<M>.kernels.json maps
    each kind to its kernel, the first MLIR_AIE (the one Ctx opens)."""
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    R = rt_example()
    from air.backend.xrt import XRTBackend

    xclbin = out / f"gemm_m{M}.xclbin"
    prev, pdis, kmap = "", {}, {}
    for kind, KP, N, K in kinds:
        c = R.G.Config(M, KP, N)
        assert (c.tm, c.tn, c.tk) == (TM, TN, TK), (c.tm, c.tn, c.tk)
        work = out / f"work_{kind}_m{M}"
        work.mkdir(exist_ok=True)
        kernel_o = _microkernel(work, c.tm, c.tn)
        kname = f"gemm_{kind}" if prev else "MLIR_AIE"
        cwd = Path.cwd()
        try:
            os.chdir(work)
            # C: each K piece's f32 sum rounded to bf16 by the cores
            module = R.build(c, str(kernel_o), M, N, K, partial=False)
            be = XRTBackend(
                output_format="xclbin",
                kernel_name=kname,
                instance_name=f"gemm_{kind}",
                kernel_id=hex(0x901 + len(pdis)),
                xclbin_input=prev,
                omit_while_true_loop=False,
                omit_pingpong="L2",
                emit_txn_cpp=True,
            )
            be.compile(module.build(target="npu2"), output_binary_name="gemm")
            be.unload()
        finally:
            os.chdir(cwd)
        shutil.copy(
            work / "air_project" / "npu.air.txn.h", out / f"gemm_m{M}_{kind}.txn.h"
        )
        pdi = (work / "air_project" / "seg.pdi").read_bytes()
        if pdi in pdis:
            kmap[kind] = pdis[pdi]
        else:
            pdis[pdi] = kmap[kind] = kname
            prev = str(work / "gemm.xclbin")
    shutil.copy(prev, xclbin)
    xclbin.with_suffix(".kernels.json").write_text(json.dumps(kmap))
    return xclbin


def _poll(r):
    """A run's end, polled: pyxrt's run.wait holds the GIL for the whole wait,
    which would stop a worker thread's Python between its C calls."""
    while True:
        st = str(r.state())
        if not ("RUNNING" in st or "QUEUED" in st or "NEW" in st):
            return st
        time.sleep(2e-5)


def gemm_ctx(xclbin):
    """build_gemm's xclbin on its hw context, shared by its kernels."""
    ctx = Ctx(xrt.device(0), xclbin)
    ctx.path = xclbin
    return ctx


class RtGemm:
    """The kind `kind` of build_gemm's xclbin (on ctx, gemm_ctx's) for one
    weight of K x N: its K in pieces of up to RT_KP (rt_gemm.k_pieces), N
    (zero-padded to column groups of 8 TN) in n_split equal chunks, one
    dispatch per chunk and piece.

    A is [M / 64][K / 64][strip] (muse_host.c pack_row's with one piece of
    K), B one buffer [N / (8 TN)][8][K / 64][tile] (q4k_pack_b's over all of
    K), C one buffer per piece, bf16 [N / TN][M][TN]."""

    def __init__(self, ctx, kind, M, K, N, lib, n_split=1):
        from air.backend.txn_builder import TxnBuilder

        self.M, self.K, self.N, self.lib, self.ctx = M, K, N, lib, ctx
        kmap = json.loads(Path(ctx.path).with_suffix(".kernels.json").read_text())
        self.kern = xrt.kernel(ctx.ctx, kmap[kind])
        self.dev_t, self.n_runs = 0.0, 0
        self.gn = -(-N // (8 * TN))
        self.NP = self.gn * 8 * TN
        self.pieces = rt_example().k_pieces(K // TK, RT_KP // TK)
        assert self.gn % n_split == 0, (self.gn, n_split)
        self.cg = self.gn // n_split  # column groups a chunk
        txn = TxnBuilder(
            str(Path(ctx.path).with_name(f"{Path(ctx.path).stem}_{kind}.txn.h"))
        )
        fn = txn.function_names[0]
        # each (chunk, piece)'s instructions: K steps, column groups, first
        # row group, first column group, first K step
        self.insts = {}
        for ch in range(n_split):
            for i, (kb, ks) in enumerate(self.pieces):
                words = np.asarray(txn(fn, ks, self.cg, 0, ch * self.cg, kb), np.uint32)
                self.insts[ch, i] = (ctx.insts(words)[0], words.size)

    def bo(self, nbytes, arg):
        """A buffer of nbytes for argument arg (0 A, 1 B, 2 C) and its bytes."""
        b = self.ctx.bo(nbytes, arg)
        return b, np.frombuffer(b.map(), np.uint8, count=nbytes)

    def weight(self, blocks, K, N):
        """Q4_K blocks [N / 32, K / 256, 4736] -> the B buffer."""
        assert (K, N) == (self.K, self.N), (K, N)
        blocks = np.ascontiguousarray(blocks, np.uint8)
        nrb, ncb = blocks.shape[:2]
        b, m = self.bo(self.NP * K * 9 // 8, 1)
        self.lib.q4k_pack_b(
            blocks.ctypes.data, nrb, ncb, 0, K, 0, self.NP, TN, m.ctypes.data
        )
        b.sync(TO)
        return b

    def a_bufs(self, n):
        """n A buffers of M x K bfp16."""
        return [self.bo(self.M * self.K * 9 // 8, 0) for _ in range(n)]

    def c_bufs(self, n):
        """n C buffers (one per K piece), bf16 [N / TN][M][TN] flat."""
        out = []
        for _ in range(n):
            b, m = self.bo(self.M * self.NP * 2, 2)
            out.append((b, m.view(np.uint16)))
        return out

    def start(self, a, b, c, piece=0, chunk=0):
        r = xrt.run(self.kern)
        for i, v in enumerate((3, *self.insts[chunk, piece], a[0], b, c[0])):
            r.set_arg(i, v)
        r.start()
        return (r, c, time.perf_counter(), chunk)

    def wait(self, run):
        """The run's C buffer, its chunk's columns synced."""
        r, c, t0, chunk = run
        st = _poll(r)
        if "COMPLETED" not in st:
            raise RuntimeError(f"GEMM run ended in {st}")
        self.dev_t += time.perf_counter() - t0
        self.n_runs += 1
        n = self.cg * 8 * TN * self.M * 2  # bytes of a chunk's columns
        c[0].sync(FROM, n, chunk * n)
        return c[1]


def ptrs(cs):
    """C buffers' arrays as a C array of their addresses."""
    return (ctypes.c_void_p * len(cs))(*[c.ctypes.data for c in cs])

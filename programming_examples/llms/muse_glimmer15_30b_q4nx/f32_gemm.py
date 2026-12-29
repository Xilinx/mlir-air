# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The prefill's GEMMs on the f32-accumulating bfp16 GEMM of
matrix_multiplication/bfp16_generated_asm (an xclbin and its instructions,
of one shape M x KP x NP: f32 C in L1, bf16 C out row-major). An
xclbin, not an ELF: its configuration is loaded once, with the hw context,
where an aircc ELF writes it again on every run (about 0.7 ms of a 1.2 ms
GEMM). A weight of any K x N runs
as pieces, K in KP-deep pieces whose bf16 outputs are summed in float32 on
the host, N in NP-wide ones (zero-padded past N).

The weights are the bundle's Q4_K blocks, dequantized on the host as the
cores' dq4k_bfp16 does it (kernels/muse_host.c q4k_pack_b, bit for bit by
value) into the GEMM's bfp16 B layout, a buffer per piece."""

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
import torch

sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(Path(__file__).resolve().parents[2])
]
from air_examples.llms.shared.fused_prefill.engine import Ctx  # noqa: E402

HERE = Path(__file__).resolve().parent
GEMM_DIR = HERE.parents[1] / "matrix_multiplication" / "bfp16_generated_asm"
RT_DIR = GEMM_DIR.parent / "bfp16_runtime_shape"
# a run-time shape GEMM's largest K piece (K steps of B the memtiles hold
# beside a bf16 C): a K above it is pieces, each the f32 sum of its K steps
# rounded to bf16, summed on the host in f32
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
    lib.q4k_pack_b.argtypes = [_p] + [_i] * 7 + [_p]
    lib.pack_a_f32.argtypes = [_p, _l, _i, _i, _i, _i, _i, _p]
    lib.pack_a_bf16.argtypes = [_p, _l, _l, _i, _i, _i, _i, _i, _p]
    for f in (lib.sum_c_f32, lib.sum_c_bf16):
        f.argtypes = [_p, _i, _l, _i, _i, _p, _l]
    lib.glu_c.argtypes = [_p, _i, _p, _i, _l, _i, _i, _p, _l]
    _f = ctypes.c_float
    lib.rms_pack_a.argtypes = [_p, _l, _i, _i, _i, _p, _f, _i, _i, _p]
    lib.post_add.argtypes = [_p, _p, _i, _l, _i, _i, _p, _f, _p, _l, _p, _f]
    lib.psum_fold.argtypes = [_p, _p, _i, _l, _i, _i, _i]
    lib.post_add.argtypes += [_i, _i, _i, _p]
    lib.glu_pack.argtypes = [_p, _i, _l, _i, _i, _i, _i, _i, _p]
    lib.qkv_post_fa.argtypes = [_p, _p, _i, _l] + [_i] * 7 + [_p, _p, _f]
    lib.qkv_post_fa.argtypes += [_p, _p, _i, _f, _i, _p, _p, _p, _l, _p, _p]
    lib.fa_o_gate_pack.argtypes = [_p] + [_i] * 5 + [_p] + [_i] * 4 + [_p]
    return lib


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def gemm_example():
    """matrix_multiplication/bfp16_generated_asm/gemm.py, as a module."""
    return _load("bfp16_gemm", GEMM_DIR / "gemm.py")


def rt_example():
    """matrix_multiplication/bfp16_runtime_shape/rt_gemm.py (the GEMM of run-time
    K and N), as a module."""
    return _load("bfp16_rt_gemm", RT_DIR / "rt_gemm.py")


SM_GEN = HERE.parents[0] / "shared" / "kernels_bfp16" / "fa_gen" / "sm_gen.py"
PS_HALF = 288  # bf16 elements of a half A tile's row group: 4 k1 x 2 m1 x 72 B / 2


def _peano():
    return str(Path(os.environ["PEANO_INSTALL_DIR"]) / "bin" / "clang")


def _microkernel(work, tm, tn):
    """gen/g2.py's microkernel (and its cast) for a tm x tn C tile, work/kernel.o."""
    subprocess.run(
        [sys.executable, str(GEMM_DIR / "gen" / "g2.py"), "--m", str(tm), "--k",
         str(TK), "--n", str(tn), "--half", str(tm * tn // 2), "--max-bundles",
         "3000", "--sim", "--obj-asm", "gemm_stripe.s"],
        cwd=work, check=True,
    )  # fmt: skip
    subprocess.run(
        [_peano(), "--target=aie2p-none-unknown-elf", "-c", "gemm_stripe.s", "-o",
         "kernel.o"],
        cwd=work, check=True,
    )  # fmt: skip
    return work / "kernel.o"


def _swiglu64(work):
    """sm_gen.py's swiglu64_asm (the 64 x 64 tile's SiLU(gate) * up epilogue),
    work/swiglu64.o."""
    subprocess.run(
        [sys.executable, str(SM_GEN), "--sim", "--obj-asm", "sm.s", "--funcs",
         "swiglu64_asm"],
        cwd=work, check=True,
    )  # fmt: skip
    subprocess.run(
        [_peano(), "--target=aie2p-none-unknown-elf", "-c", "sm.s", "-o",
         "swiglu64.o"],
        cwd=work, check=True,
    )  # fmt: skip
    return work / "swiglu64.o"


def _module(G, kind, c, kernel_o, sw_o, glu_kt):
    """The GEMM's module: "plain" C = A B, row-major C; "glu" (64 x 64 tiles
    of [32 gate | 32 up] columns) SiLU(gate) * up as packed bfp16 into the
    GLU buffer G_ [M / 64][glu_kt][4 m2][2 halves][PS_HALF] (its N tile t:
    K tile t / 2, half t % 2, of the next GEMM's A); "dn" C = A B with A the
    GLU buffer (rows glu_kt K tiles apart, the first kt read)."""
    from air import api as air
    from air.api.types import bf16, i8, i32

    k = G.kernels(str(kernel_o))
    MT = c.M // c.tm
    if kind == "dn":
        A = air.tensor([MT, glu_kt, c.a_strip // 2], bf16, name="A")
    else:
        A = air.tensor([MT, c.kt, c.a_strip], i8, name="A")
    B = air.tensor([c.gn, c.hn, c.kt * c.b_tile], i8, name="B")
    kw = {}
    if kind == "glu":
        C = air.tensor([MT, glu_kt, 4, 2, PS_HALF], bf16, name="C")
        sw = air.extern(
            "swiglu64_asm", link_with=str(sw_o), scalars=[i32], no_lock_acquires=True
        )

        def c_pass(g, x, r):
            t = g * c.hn + x
            return C[
                r * c.hm : (r + 1) * c.hm, t // 2 : t // 2 + 1, :, t % 2 : t % 2 + 1, :
            ]

        def epi(acc):
            for m2 in air.sequential(4):
                sw(acc, m2)

        kw = dict(c_pass=c_pass, epi=epi, c_out=4 * PS_HALF)
    else:
        C = air.tensor([c.M, c.N], bf16, name="C")
        kw = dict(crow=True)
        if kind == "dn":
            kw["a_row"] = lambda r: A[r : r + 1, 0 : c.kt, :]
    with air.launch([range(1)], name="gemm") as launch:

        @launch.body
        def _(gl):
            G.emit(c, A, B, C, k, **kw)

    return launch


def _rt_module(c, kernel_o, n_max, k_max):
    """rt_gemm's GEMM for one chunk of c.M rows, B of K k_max and N n_max:
    every dispatch a K piece of up to c.K, its C ([n_max / 112][c.M][112])
    the f32 sum over the piece's K steps cast to bf16 by the cores."""
    return rt_example().build(c, str(kernel_o), c.M, n_max, k_max, partial=False)


def build_gemm(out_dir, M, kinds):
    """The GEMMs kinds ((kind, KP, NP, glu_kt) each: _module's kind of shape
    (M, KP, NP)) in one xclbin, out_dir / gemm_m<M>.xclbin (one hw context),
    and their instructions gemm_m<M>_<kind>.insts.bin, each microkernel
    generated (gen/g2.py) for its tile: TM x TN, or 64 x 64 for "glu". A kind
    whose array configuration (PDI) is an earlier kind's runs on that kind's
    kernel, with its own instructions: switching kernels reloads the array
    (2-4 ms). gemm_m<M>.kernels.json maps each kind to its kernel; the first
    is MLIR_AIE (the one Ctx opens)."""
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    G = gemm_example()
    from air.backend.xrt import XRTBackend

    xclbin = out / f"gemm_m{M}.xclbin"
    prev, pdis, kmap = "", {}, {}
    for kind, KP, NP, glu_kt in kinds:
        rt = kind.startswith("rt_")
        if kind == "glu":
            c = G.Config(M, KP, NP, tm=64, tn=64)
        else:
            c = G.Config(M, KP, NP)
            assert (c.tm, c.tn, c.tk) == (TM, TN, TK), (c.tm, c.tn, c.tk)
        work = out / f"work_{kind}_m{M}"
        work.mkdir(exist_ok=True)
        kernel_o = _microkernel(work, c.tm, c.tn)
        sw_o = _swiglu64(work) if kind == "glu" else None
        kname = f"gemm_{kind}" if prev else "MLIR_AIE"
        cwd = Path.cwd()
        try:
            os.chdir(work)
            if rt:
                module = _rt_module(c, kernel_o, NP, glu_kt).build(target="npu2")
            else:
                module = _module(G, kind, c, kernel_o, sw_o, glu_kt)
                module = module.build(target="npu2")
            be = XRTBackend(
                output_format="xclbin",
                kernel_name=kname,
                instance_name=f"gemm_{kind}",
                kernel_id=hex(0x901 + len(pdis)),
                xclbin_input=prev,
                omit_while_true_loop=False,
                omit_pingpong="L2",
                emit_txn_cpp=rt,
            )
            be.compile(module, output_binary_name="gemm", insts="gemm.insts.bin")
            be.unload()
        finally:
            os.chdir(cwd)
        if rt:  # its instructions are made per dispatch, at run time
            shutil.copy(
                work / "air_project" / "npu.air.txn.h", out / f"gemm_m{M}_{kind}.txn.h"
            )
        else:
            shutil.copy(work / "gemm.insts.bin", out / f"gemm_m{M}_{kind}.insts.bin")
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


class F32Gemm:
    """The GEMM kernel gemm_<kind> of shape (M, KP, NP) on build_gemm's
    xclbin's hw context ctx (gemm_ctx), its buffers and runs."""

    def __init__(self, ctx, kind, M, KP, NP, lib, tn=TN):
        self.M, self.KP, self.NP, self.lib, self.tn = M, KP, NP, lib, tn
        self.ctx = ctx
        kmap = json.loads(Path(ctx.path).with_suffix(".kernels.json").read_text())
        self.kern = xrt.kernel(ctx.ctx, kmap[kind])
        words = np.fromfile(
            Path(ctx.path).with_name(f"{Path(ctx.path).stem}_{kind}.insts.bin"),
            np.uint32,
        )
        self.insts = ctx.insts(words)[0], words.size
        self.dev_t, self.n_runs = 0.0, 0

    def bo(self, nbytes, arg):
        """A buffer of nbytes for argument arg (0 A, 1 B, 2 C) and its bytes."""
        b = self.ctx.bo(nbytes, arg)
        return b, np.frombuffer(b.map(), np.uint8, count=nbytes)

    # ---- weights ----

    def weight(self, blocks, K, N):
        """Q4_K blocks [N / 32, K / 256, 4736] -> the pieces' B buffers
        [ceil(K / KP)][ceil(N / NP)], zero past K and N."""
        blocks = np.ascontiguousarray(blocks, np.uint8)
        nrb, ncb = blocks.shape[:2]
        kps = -(-K // self.KP)
        nps = -(-N // self.NP)
        nbytes = self.NP * self.KP * 9 // 8
        out = []
        for kp in range(kps):
            row = []
            for npc in range(nps):
                b, m = self.bo(nbytes, 1)
                self.lib.q4k_pack_b(
                    blocks.ctypes.data, nrb, ncb, kp * self.KP, self.KP,
                    npc * self.NP, self.NP, self.tn, m.ctypes.data,
                )  # fmt: skip
                b.sync(TO)
                row.append(b)
            out.append(row)
        return out

    # ---- activations ----

    def a_bufs(self, n):
        """n A buffers (one per K piece) of M x KP bfp16."""
        return [self.bo(self.M * self.KP * 9 // 8, 0) for _ in range(n)]

    def c_bufs(self, n):
        """n C buffers of M x NP bf16."""
        out = []
        for _ in range(n):
            b, m = self.bo(self.M * self.NP * 2, 2)
            out.append((b, m.view(np.int16).reshape(self.M, self.NP)))
        return out

    @staticmethod
    def rows(c, t, w):
        """C buffer c's first t rows and w columns, float32 [t, w]."""
        return bf16_t(c)[:t, :w].float()

    def pack_a(self, x, t, a, k0=0):
        """Rows [0, t) of x (float32 [>= t, K], rows contiguous) columns
        [k0, k0 + KP) into A buffer a, zero past t and K; synced."""
        assert x.dtype == np.float32 and x.strides[1] == 4, (x.dtype, x.strides)
        self.lib.pack_a_f32(
            x.ctypes.data, x.strides[0] // 4, x.shape[1], t, self.M, k0, self.KP,
            a[1].ctypes.data,
        )  # fmt: skip
        a[0].sync(TO)

    # ---- runs ----

    def start(self, a, b, c):
        r = xrt.run(self.kern)
        for i, v in enumerate((3, *self.insts, a[0], b, c[0])):
            r.set_arg(i, v)
        r.start()
        return (r, c, time.perf_counter())

    def wait(self, run):
        r, c, t0 = run
        st = _poll(r)
        if "COMPLETED" not in st:
            raise RuntimeError(f"f32 GEMM run ended in {st}")
        self.dev_t += time.perf_counter() - t0
        self.n_runs += 1
        # an output the host does not read (c[1] None, the next GEMM's A)
        # stays on the device side
        if c[1] is not None:
            c[0].sync(FROM)
        return c[1]


class RtGemm(F32Gemm):
    """A run-time shape kind (rt_gemm's f32 piece build) of build_gemm's xclbin:
    one weight of K x N, its K in pieces of up to RT_KP (rt_gemm.k_pieces), N
    (zero-padded to column groups of 8 TN) in n_split equal chunks, one
    dispatch per chunk and piece.
    A is [M / 64][K / 64][strip] (pack_row's with one piece of K), B one
    buffer [N / (8 TN)][8][K / 64][tile] (q4k_pack_b's over all of K), C a
    buffer per piece, bf16 [N / TN][M][TN]."""

    def __init__(self, ctx, kind, M, K, N, lib, n_split=1):
        from air.backend.txn_builder import TxnBuilder

        self.M, self.KP, self.lib, self.tn, self.ctx = M, RT_KP, lib, TN, ctx
        kmap = json.loads(Path(ctx.path).with_suffix(".kernels.json").read_text())
        self.kern = xrt.kernel(ctx.ctx, kmap[kind])
        self.dev_t, self.n_runs = 0.0, 0

        R = rt_example()
        self.K, self.N = K, N
        self.gn = -(-N // (8 * TN))
        self.NP = self.gn * 8 * TN
        self.pieces = R.k_pieces(K // TK, RT_KP // TK)
        assert self.gn % n_split == 0, (self.gn, n_split)
        self.cg = self.gn // n_split  # column groups a chunk
        self.n_split = n_split
        txn = TxnBuilder(
            str(Path(ctx.path).with_name(f"{Path(ctx.path).stem}_{kind}.txn.h"))
        )
        fn = txn.function_names[0]
        # each (chunk, piece)'s instructions: K steps, column groups, first
        # row group, first column group, first K step
        self.piece_insts = {}
        for ch in range(n_split):
            for i, (kb, ks) in enumerate(self.pieces):
                words = txn(fn, ks, self.cg, 0, ch * self.cg, kb)
                words = np.asarray(words, np.uint32)
                self.piece_insts[ch, i] = (ctx.insts(words)[0], words.size)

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
        for i, v in enumerate((3, *self.piece_insts[chunk, piece], a[0], b, c[0])):
            r.set_arg(i, v)
        r.start()
        return (r, c, time.perf_counter(), chunk)

    def wait(self, run):
        """The run's C buffer, its chunk's columns synced."""
        r, c, t0, chunk = run
        st = _poll(r)
        if "COMPLETED" not in st:
            raise RuntimeError(f"run-time shape GEMM run ended in {st}")
        self.dev_t += time.perf_counter() - t0
        self.n_runs += 1
        n = self.cg * 8 * TN * self.M * 2  # bytes of a chunk's panels
        c[0].sync(FROM, n, chunk * n)
        return c[1]


def ptrs(cs):
    """C buffers' arrays as a C array of their addresses (sum_c_*, glu_c)."""
    return (ctypes.c_void_p * len(cs))(*[c.ctypes.data for c in cs])


def bf16_t(c):
    """A C buffer's int16 view as a torch bfloat16 tensor (no copy)."""
    return torch.from_numpy(c).view(torch.bfloat16)


def matmul(g, A, x, t, W, K, N, out):
    """out[:t, :N] (float32) = x[:t, :K] @ W with every piece run in turn and
    the K pieces summed in float32: a reference driver of one projection.
    A: g.a_bufs(len(W)); one C buffer per N piece is made here."""
    cs = g.c_bufs(len(W[0]) * len(W))
    for kp in range(len(W)):
        g.pack_a(x, t, A[kp], kp * g.KP)
    runs = [
        [
            g.start(A[kp], W[kp][npc], cs[kp * len(W[0]) + npc])
            for npc in range(len(W[0]))
        ]
        for kp in range(len(W))
    ]
    o = torch.from_numpy(out)
    for npc in range(len(W[0])):
        n0, n1 = npc * g.NP, min(N, (npc + 1) * g.NP)
        acc = None
        for kp in range(len(W)):
            y = g.rows(g.wait(runs[kp][npc]), t, n1 - n0)
            acc = y if acc is None else acc + y
        o[:t, n0:n1] = acc
    return out

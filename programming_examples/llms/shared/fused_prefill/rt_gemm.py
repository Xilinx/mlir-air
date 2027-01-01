# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""A prefill's GEMMs on matrix_multiplication/bfp16_runtime_shape's GEMM: K
and N are run-time arguments, so one array configuration (an xclbin, its PDI
loaded once with the hw context) runs every projection, and each dispatch's
instructions are made by the build's TXN builder.

A weight of K x N is one B buffer. K runs in pieces the memtiles can hold
(rt_gemm.k_pieces, up to RT_KP), each a dispatch whose C is the f32 sum over
its K steps rounded to bf16; the host adds the pieces in f32. N runs whole or
in equal chunks of column groups (GROUP columns), zero-padded past N.

The weights are Q4_K blocks or Q4NX matrices, dequantized on the host into
the GEMM's bfp16 B layout (kernels/rt_hostops.c q4k_pack_b, q4nx_pack_b)."""

import ctypes
import importlib.util
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pyxrt as xrt

from air.generators.assemble import assemble_g2

from .engine import Ctx

HERE = Path(__file__).resolve().parent
RT_DIR = HERE.parents[2] / "matrix_multiplication" / "bfp16_runtime_shape"
# the largest K piece: the K steps of B a memtile holds beside a bf16 C
RT_KP = 3584
TM, TN, TK = 64, 112, 64
GROUP = 8 * TN  # a column group: one N tile per herd column
# an up | gate column unit: whole Q4_K block rows (32) and whole N tiles
GU_UNIT = 224
Q4K_BYTES = 4736  # one Q4_K block: 32 rows x 256 columns
TO = xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE
FROM = xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE


def padded_n(n):
    """N padded to whole column groups."""
    return -(-n // GROUP) * GROUP


def rt_example():
    """matrix_multiplication/bfp16_runtime_shape/rt_gemm.py, as a module."""
    spec = importlib.util.spec_from_file_location(
        "bfp16_rt_gemm", RT_DIR / "rt_gemm.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _microkernel(work, tm, tn):
    """air.generators.g2's microkernel (and its cast) for a tm x tn C tile, work/kernel.o."""
    return assemble_g2(
        work / "kernel.o", "--m", tm, "--k", TK, "--n", tn, "--half", tm * tn // 2,
        "--max-bundles", 3000, "--sim",
    )  # fmt: skip


def build(out_dir, M, kinds):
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


# the ert_cmd_state names of a run not yet ended
_PENDING = ("NEW", "QUEUED", "SUBMITTED", "RUNNING")


def done(r):
    """Whether run r has ended."""
    st = str(r.state())
    return not any(p in st for p in _PENDING)


def poll(r):
    """A run's end, polled: pyxrt's run.wait holds the GIL for the whole wait,
    which would stop a worker thread's Python between its C calls. Its final
    state."""
    while not done(r):
        time.sleep(2e-5)
    return str(r.state())


# the device of a prefill ELF's GEMMs (elf_texts)
ELF_SEGMENT = "gemm"


def elf_func(kind, chunk, piece):
    """The func of GEMM kind's dispatch of column chunk `chunk` and K piece
    `piece` in a prefill ELF (elf_texts)."""
    return f"{kind}_c{chunk}_k{piece}"


def elf_texts(out_dir, M, kinds, ops):
    """The GEMMs of chunks of M rows for a prefill ELF (build.build_elf): a
    func per dispatch (elf_func) of each kind (kinds: build's; ops: kind ->
    (K, N, column chunks), as RtGemm takes them), all on one device, each with
    its DDR side fixed (the example's ddr), and the directory of the objects
    their cores link."""
    R = rt_example()
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    kernel_o = _microkernel(out, TM, TN)
    # one array configuration for every kind: the largest K piece and N
    c = R.G.Config(M, max(k[1] for k in kinds), max(k[2] for k in kinds))
    texts = []
    for kind, _, NB, KK in kinds:
        K, N, n_split = ops[kind]
        cg = padded_n(N) // GROUP // n_split
        for ch in range(n_split):
            for i, (kb, ks) in enumerate(R.k_pieces(K // TK, RT_KP // TK)):
                launch = R.build(
                    c,
                    str(kernel_o),
                    M,
                    NB,
                    KK,
                    partial=False,
                    ddr=(ks, cg, 0, ch * cg, kb),
                    name=elf_func(kind, ch, i),
                    segment=ELF_SEGMENT,
                )
                texts.append(str(launch.build(target="npu2")))
    return texts, out


def gemm_ctx(xclbin):
    """build's xclbin on its hw context, shared by its kernels."""
    ctx = Ctx(xrt.device(0), xclbin)
    ctx.path = xclbin
    return ctx


def gu_blocks(gate, up, units):
    """The up | gate GEMM's weight: gate's and up's rows in units of GU_UNIT
    gate rows, then the same up rows, zero rows past theirs. Q4_K block rows
    ([rows / 32, ncb, Q4K_BYTES] each) give [units * 2 * GU_UNIT / 32, ncb,
    Q4K_BYTES]; Q4NX (q, scale, min) triples a triple of units * 2 * GU_UNIT
    rows. gate None (an ungated MLP): up's rows, zero rows past them, as
    many."""
    if gate is None:
        return tuple(_pad_rows(u, units * 2 * GU_UNIT) for u in up)
    if isinstance(gate, tuple):
        return tuple(_gu_rows(g, u, units, GU_UNIT) for g, u in zip(gate, up))
    ub = GU_UNIT // 32
    ncb = gate.shape[1]
    out = np.zeros((units, 2, ub, ncb, Q4K_BYTES), np.uint8)
    for i, rows in enumerate((gate, up)):
        pad = np.zeros((units * ub, ncb, Q4K_BYTES), np.uint8)
        pad[: len(rows)] = rows
        out[:, i] = pad.reshape(units, ub, ncb, Q4K_BYTES)
    return out.reshape(-1, ncb, Q4K_BYTES)


def _pad_rows(a, rows):
    out = np.zeros((rows,) + a.shape[1:], a.dtype)
    out[: len(a)] = a
    return out


def _gu_rows(gate, up, units, unit):
    out = np.zeros((units, 2, unit) + gate.shape[1:], gate.dtype)
    for i, rows in enumerate((gate, up)):
        pad = np.zeros((units * unit,) + rows.shape[1:], rows.dtype)
        pad[: len(rows)] = rows
        out[:, i] = pad.reshape((units, unit) + rows.shape[1:])
    return out.reshape((-1,) + gate.shape[1:])


class RtGemm:
    """The kind `kind` of build's xclbin (on ctx, gemm_ctx's) for one weight
    of K x N: its K in pieces of up to RT_KP (rt_gemm.k_pieces), N (padded to
    column groups) in n_split equal chunks, one dispatch per chunk and piece.

    A is [M / 64][K / 64][strip] (rt_hostops.c pack_row's with one piece of
    K), B one buffer [N / GROUP][8][K / 64][tile] (q4k_pack_b's over all of
    K), C one buffer per piece, bf16 [N / TN][M][TN]."""

    def __init__(self, ctx, kind, M, K, N, lib, n_split=1):
        from air.backend.txn_builder import TxnBuilder

        from .elf_ctx import ElfCtx

        self.M, self.K, self.N, self.lib, self.ctx = M, K, N, lib, ctx
        self.dev_t, self.n_runs = 0.0, 0
        self.NP = padded_n(N)
        self.gn = self.NP // GROUP
        self.pieces = rt_example().k_pieces(K // TK, RT_KP // TK)
        assert self.gn % n_split == 0, (self.gn, n_split)
        self.cg = self.gn // n_split  # column groups a chunk
        # On a prefill ELF (elf_ctx.ElfCtx, elf_texts' funcs) a dispatch is its
        # func's run, its scalars in the scratchpad.
        self.elf = isinstance(ctx, ElfCtx)
        if self.elf:
            self.kern = None
            self.funcs = {
                (ch, i): (elf_func(kind, ch, i), [ks, self.cg, 0, ch * self.cg, kb])
                for ch in range(n_split)
                for i, (kb, ks) in enumerate(self.pieces)
            }
            return
        kmap = json.loads(Path(ctx.path).with_suffix(".kernels.json").read_text())
        self.kname = kmap[kind]
        self.kern = xrt.kernel(ctx.ctx, self.kname)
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

    def rebind(self):
        """The kernel again, on its context reopened (Ctx.open)."""
        if not self.elf:
            self.kern = xrt.kernel(self.ctx.ctx, self.kname)

    def bo(self, nbytes, arg):
        """A buffer of nbytes for argument arg (0 A, 1 B, 2 C) and its bytes."""
        b = self.ctx.bo(nbytes, arg)
        return b, np.frombuffer(b.map(), np.uint8, count=nbytes)

    def weight(self, blocks):
        """Q4_K blocks [N / 32, K / 256, Q4K_BYTES], or a Q4NX (q [N, K],
        scale, min [N, K / 32]) triple -> the B buffer."""
        if isinstance(blocks, tuple):
            q, sc, mn = (np.ascontiguousarray(a, t) for a, t in
                         zip(blocks, (np.uint8, np.float32, np.float32)))  # fmt: skip
            assert q.shape[1] == self.K and q.shape[0] <= self.NP, q.shape
            b, m = self.bo(self.NP * self.K * 9 // 8, 1)
            self.lib.q4nx_pack_b(
                q.ctypes.data, sc.ctypes.data, mn.ctypes.data, q.shape[0], self.K,
                self.NP, TN, m.ctypes.data,
            )  # fmt: skip
            b.sync(TO)
            return b
        blocks = np.ascontiguousarray(blocks, np.uint8)
        nrb, ncb = blocks.shape[:2]
        b, m = self.bo(self.NP * self.K * 9 // 8, 1)
        self.lib.q4k_pack_b(
            blocks.ctypes.data, nrb, ncb, 0, self.K, 0, self.NP, TN, m.ctypes.data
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
        if self.elf:
            func, scalars = self.funcs[chunk, piece]
            ec, bos = self.ctx, [a[0], b, c[0]]
            ec.use(ec.device[func], bos)
            r = ec.run_now(f"run_{func}", bos, scalars)
            return (r, c, time.perf_counter(), chunk)
        r = xrt.run(self.kern)
        for i, v in enumerate((3, *self.insts[chunk, piece], a[0], b, c[0])):
            r.set_arg(i, v)
        r.start()
        return (r, c, time.perf_counter(), chunk)

    def wait(self, run):
        """The run's C buffer, its chunk's columns synced."""
        r, c, t0, chunk = run
        st = poll(r)
        if "COMPLETED" not in st:
            raise RuntimeError(f"GEMM run ended in {st}")
        self.dev_t += time.perf_counter() - t0
        self.n_runs += 1
        n = self.cg * GROUP * self.M * 2  # bytes of a chunk's columns
        c[0].sync(FROM, n, chunk * n)
        return c[1]


def ptrs(cs):
    """Arrays as a C array of their addresses."""
    return (ctypes.c_void_p * len(cs))(*[c.ctypes.data for c in cs])

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""A run-time shape GEMM prefill's attention (rt_prefill.py) on
shared/builders/flash_attn_bfp16 (32 cores), head dim 64 or 128: one dispatch
per half of a block of the prompt. A prompt runs in blocks of BLOCK rows, each
in one or two halves (half_rows); a half's queries attend every key up to its
last row, so the keys of earlier blocks are read where an earlier block's
pass of the same layer left them (one K | V buffer per layer). A block's rows
are padded to a multiple of STEP rows (the kernel's step); the padded rows
come after every real row, so causality keeps them out of the real rows'
attention.

A kernel per half: the queries of its rows over the keys up to its end, on
tensors laid out for the build's longest prompt, causal or (a model with a
sliding window, past the window) windowed. A prompt from its first row runs
fixed kernels of its halves' rows while their keys are held in a memtile; past
those, and for a continuation's halves, which may start at any q pass, it runs
run-time builds (flash_attn_bfp16's nlx): one per number of q passes, window
and key cap (caps: the most keys two memtile buffers hold, and one; past
those, a causal build whose keys stream), its first q pass a run-time argument
(a full ELF whose scratchpad parameters the host writes per first q pass). A
windowed build loads only its window's keys, which every cap holds. So the
kernels are as many at any longest prompt. Each kernel is on a hw context of
its own, opened when a block needs it. `desc` is an rt_models.RtDesc.

"""

import os
import shutil
import time
from pathlib import Path

import numpy as np
import pyxrt as xrt

from .rt_gemm import poll

STEP = 512  # the kernel's sequence step
TO = xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE
FROM = xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE
PA_QMAP = 0  # pa's rows are mapped as the O GEMM's A (m2 * 16 + m1 * 8), not as Q's


def q_slots(desc):
    """The slot in qp (and pa) of each q head, flash_attn_bfp16.q_order's
    inverse; None when the heads are in order."""
    from air_examples.llms.shared.builders.flash_attn_bfp16 import q_order

    order = q_order(desc.heads, desc.kv_heads, desc.dh)
    if order is None or list(order) == list(range(desc.heads)):
        return None
    return np.argsort(order)


# prompts up to this many rows run as one half: below it two halves' fixed
# costs outweigh their overlap
ONE_HALF = 1024


def half_rows(desc, n):
    """A prompt of n rows' half size: the smallest of desc.gms that holds it,
    up to ONE_HALF rows; past that, the smallest that holds it in two."""
    if n <= ONE_HALF:
        return next(m for m in desc.gms if m >= n)
    return next(m for m in desc.gms if 2 * m >= n)


def padded(n):
    return -(-n // STEP) * STEP


def blocks(desc, n, past=0):
    """The blocks [(r0, r1)] of a prompt's rows [past, n) (past: the rows
    already in the K | V buffers, a continuation's): BLOCK rows each, two
    halves of the largest half size, from the q pass (256 rows) past is in;
    the first starts at past."""
    blk = 2 * desc.gms[-1]
    a0 = past // 256 * 256
    return [(max(past, b), min(b + blk, n)) for b in range(a0, n, blk)]


# the bytes of a stage's memtile K | V buffers flash_attn_bfp16 uses
MT_BYTES = 7 * 64 * 1024


def caps(desc):
    """(two-buffer cap, held cap): the most keys (whole STEPs, up to the
    longest prompt's) whose K | V blocks a stage's memtile holds in two
    buffers, and in one (flash_attn_bfp16: NBUF 2 / 1; past the second it
    streams them)."""
    rows, qw = padded(desc.max_len), 64 * desc.dh * 9 // 8

    def fit(nbuf):  # nbuf buffers of a stage's blocks (keys / 256), K and V^T each
        return min(rows, MT_BYTES // (nbuf * 2 * qw) * 256 // STEP * STEP)

    return fit(2), fit(1)


def kernel(desc, s, e, windowed, rt=False):
    """The kernel of a half [s, e) (rows, whole STEPs): the fixed one (seq e,
    window, q0 s, q1 e, rows); with rt (a continuation's half, which may start
    at any q pass), a run-time build ("rt", q passes, window, key cap, rows):
    the smallest cap whose memtile buffers hold the keys a stage loads (the
    same as the fixed kernel's of seq e), or past the held cap `rows`, a build
    whose keys stream as a fixed kernel's do past it. A sliding layer's half
    whose keys reach past the window takes the windowed kernel, the causal one
    otherwise; a windowed run-time build loads only the keys from its first
    pass's window on (flash_attn_bfp16.runtime_args' SPAN), which every cap
    holds. A prompt from its first row keeps the fixed kernels while its keys
    are held (they run a little faster than a run-time build of the same
    rows); past them its halves take the run-time builds too (as fast where
    the keys stream, faster where a window holds them)."""
    from air_examples.llms.shared.builders.flash_attn_bfp16 import runtime_args

    rows = padded(desc.max_len)
    w = desc.window if windowed and desc.window and e > desc.window else None
    two, held = caps(desc)
    if not rt and e <= held:
        return (e, w, s, e, rows)
    nlx = (e - s) // 256
    # the key blocks (256 rows each) a stage loads: KC, or with a window SPAN
    args = runtime_args(s // 256, nlx, w)
    keys = (args[3] if w else args[1]) * 256
    if w and keys > held:
        raise NotImplementedError(
            f"window {w}: a half's keys in view ({keys}) past the keys a "
            f"memtile holds ({held})"
        )
    cap = two if keys <= two else held if keys <= held else rows
    return ("rt", nlx, w, cap, rows)


def halves(r0, r1, gm):
    """The halves [(s, e)] of block [r0, r1) in halves of gm rows: from the q
    pass r0 is in (a continuation's first block may start mid-pass), its end
    padded to a STEP."""
    a0 = r0 // 256 * 256
    # (no half longer than gm: a continuation's a0 need not be on a STEP)
    if r1 - a0 > gm:
        ends = [a0 + gm, min(padded(r1), a0 + 2 * gm)]
    else:
        ends = [min(padded(r1), a0 + gm)]
    return list(zip([a0] + ends[:-1], ends))


def runs(desc, r0, r1, gm, rt=False):
    """The kernels (kernel's) of block [r0, r1) in halves of gm rows
    (halves): [half][windowed]. A half's queries are its rows, its keys every
    row up to its end; the tensors are laid out for the longest prompt."""
    starts, ends = zip(*halves(r0, r1, gm))
    return [
        [kernel(desc, s, e, False, rt), kernel(desc, s, e, True, rt)]
        for s, e in zip(starts, ends)
    ]


def variants(desc):
    """Every kernel a prompt of up to desc.max_len rows takes (its blocks'
    halves, half_rows: fixed ones while the keys are held); and every
    run-time build, whose halves start at any q pass (every number of passes a
    half holds)."""
    out = []
    for n in range(STEP, padded(desc.max_len) + 1, STEP):
        for r0, r1 in blocks(desc, n):
            gm = half_rows(desc, r1 - r0)
            for v in (v for half in runs(desc, r0, r1, gm) for v in half):
                if v not in out:
                    out.append(v)
    rows = padded(desc.max_len)
    two, held = caps(desc)
    if desc.window:  # every half's keys in view held (kernel), whatever its place
        nlx = desc.gms[-1] // 256
        for lx0 in range(0, min(desc.window // 128 + 4, rows // 256 - nlx + 1)):
            kernel(desc, lx0 * 256, (lx0 + nlx) * 256, True, rt=True)
    # the causal builds' caps (and past the held keys, a streamed build's),
    # the windowed ones' (which hold their keys, SPAN, whatever the pass)
    causal = sorted({two, held} | ({rows} if rows > held else set()))
    builds = [(cap, None) for cap in causal]
    if desc.window:
        builds += [(cap, desc.window) for cap in sorted({two, held})]
    for cap, w in builds:
        for nlx in range(1, desc.gms[-1] // 256 + 1):
            v = ("rt", nlx, w, cap, rows)
            if v not in out:
                out.append(v)
    return out


def name(seq, window, q0, q1, rows):
    if seq == "rt":  # ("rt", q passes, window, key cap, rows)
        nlx, window, cap, rows = window, q0, q1, rows
        return f"fa_rt_p{nlx}" + (f"_w{window}" if window else "") + f"_c{cap}_a{rows}"
    return (
        f"fa_s{seq}"
        + (f"_w{window}" if window else "")
        + (f"_r{q0}-{q1}" if (q0, q1) != (0, seq) else "")
        + (f"_a{rows}" if rows != seq else "")
    )


def elf_name(v):
    """The func of kernel v (kernel's) in a prefill ELF, and the name of its
    device's segment with "_seg" (elf_texts)."""
    return name(*v).replace("-", "_")


def elf_texts(out_dir, desc, vs):
    """The kernels vs (kernel's tuples) for a prefill ELF (build.build_elf):
    each its own func and device (elf_name), and the directories of the
    objects their cores link."""
    from air.generators.assemble import assemble_fa
    from air_examples.llms.shared.builders import flash_attn_bfp16 as FA

    texts, objs = [], []
    for v in vs:
        work = Path(out_dir).resolve() / f"work_{elf_name(v)}"
        work.mkdir(parents=True, exist_ok=True)
        cwd = Path.cwd()
        try:
            os.chdir(work)
            assemble_fa()
            if v[0] == "rt":
                _, nlx, window, cap, rows = v
                mod = FA.build_flash_attn_bfp16(
                    cap,
                    desc.heads,
                    desc.kv_heads,
                    desc.dh,
                    window,
                    rows=rows,
                    nlx=nlx,
                    name=elf_name(v),
                    segment=elf_name(v) + "_seg",
                )
            else:
                seq, window, q0, q1, rows = v
                mod = FA.build_flash_attn_bfp16(
                    seq,
                    desc.heads,
                    desc.kv_heads,
                    desc.dh,
                    window,
                    q0,
                    q1,
                    rows,
                    name=elf_name(v),
                    segment=elf_name(v) + "_seg",
                )
        finally:
            os.chdir(cwd)
        if v[0] != "rt":
            _tile_launches(mod, [2, 2])
        texts.append(str(mod))
        objs.append(work)
    return texts, objs


def _tile_launches(mod, sizes):
    """The host-loop tiling of a fixed kernel's own build (build's
    runtime_loop_tiling_sizes) on its launches, as air.shim_dma_tile_sizes:
    the prefill ELF sets no tiling of its own, so each kernel keeps its own
    build's (a run-time build and the GEMMs none)."""
    from air.ir import DenseI64ArrayAttr

    def walk(op):
        for region in op.regions:
            for block in region.blocks:
                for o in block.operations:
                    if o.operation.name == "air.launch":
                        o.attributes["air.shim_dma_tile_sizes"] = DenseI64ArrayAttr.get(
                            sizes
                        )
                    walk(o.operation)

    with mod.context:
        walk(mod.operation)


def build(out_dir, desc, seq, window, q0, q1, rows):
    """flash_attn_bfp16 at (seq, window), the queries of rows [q0, q1), on
    tensors of `rows` rows, into out_dir / name.elf (its kernel objects
    generated in its work directory); a run-time build (seq "rt": kernel's
    tuple) into out_dir / name.elf (see _build_rt)."""
    if seq == "rt":
        return _build_rt(out_dir, desc, window, q0, q1, rows)
    from air.backend.xrt import XRTBackend
    from air.generators.assemble import assemble_fa
    from air_examples.llms.shared.builders import flash_attn_bfp16 as FA

    out = Path(out_dir).resolve()
    nm = name(seq, window, q0, q1, rows)
    work = out / f"work_{nm}"
    work.mkdir(parents=True, exist_ok=True)
    cwd = Path.cwd()
    try:
        os.chdir(work)
        assemble_fa()
        mod = FA.build_flash_attn_bfp16(
            seq, desc.heads, desc.kv_heads, desc.dh, window, q0, q1, rows
        )
        # the bfp16 layer kernels' options: the kernel double-buffers its
        # memtile buffers itself
        be = XRTBackend(
            output_format="elf",
            instance_name="flash_attn",
            omit_while_true_loop=False,
            omit_pingpong="L2",
            runtime_loop_tiling_sizes=[2, 2],
            ctrl_pkt_configure=True,
        )
        art = be.compile(mod, output_binary_name="fa")
        be.unload()
        shutil.copy(art.output_binary, out / f"{nm}.elf")
        (out / f"{nm}.kernel").write_text(art.kernel)
    finally:
        os.chdir(cwd)
    return out / f"{nm}.elf"


def _build_rt(out_dir, desc, nlx, window, cap, rows):
    """flash_attn_bfp16's run-time build of nlx q passes (keys up to cap, on
    tensors of rows rows), a full ELF as the fixed kernels: out_dir / name.elf,
    its kernel name (.kernel), the scratchpad layout (.params.txt) and the
    rules the host computes its parameters by (.host/; scalars:
    flash_attn_bfp16.runtime_args)."""
    from air.backend.xrt import XRTBackend
    from air.generators.assemble import assemble_fa
    from air_examples.llms.shared.builders import flash_attn_bfp16 as FA

    out = Path(out_dir).resolve()
    nm = name("rt", nlx, window, cap, rows)
    work = out / f"work_{nm}"
    work.mkdir(parents=True, exist_ok=True)
    cwd = Path.cwd()
    try:
        os.chdir(work)
        assemble_fa()
        mod = FA.build_flash_attn_bfp16(
            cap, desc.heads, desc.kv_heads, desc.dh, window, rows=rows, nlx=nlx
        )
        be = XRTBackend(
            output_format="elf",
            instance_name="flash_attn",
            omit_while_true_loop=False,
            omit_pingpong="L2",
            ctrl_pkt_configure=True,
        )
        art = be.compile(mod, output_binary_name="fa")
        be.unload()
        shutil.copy(art.output_binary, out / f"{nm}.elf")
        (out / f"{nm}.kernel").write_text(art.kernel)
        shutil.copy(work / "params.txt", out / f"{nm}.params.txt")
        shutil.rmtree(out / f"{nm}.host", ignore_errors=True)
        shutil.copytree(work / "air_project" / "host", out / f"{nm}.host")
    finally:
        os.chdir(cwd)
    return out / f"{nm}.elf"


class _RtKernel:
    """A run-time build on its own hw context: per first q pass, a run whose
    scratchpad holds that pass's parameters (cached)."""

    def __init__(self, dev, path, desc, key):
        from air.backend.xrt import _HostSide

        self.dev = dev
        self.hc = xrt.hw_context(dev, xrt.elf(str(path)))
        self.kern = xrt.ext.kernel(self.hc, path.with_suffix(".kernel").read_text())
        self.params = str(path.with_suffix(".params.txt"))
        self.host = _HostSide(str(path.with_suffix(".host")))
        from air_examples.llms.shared.builders.flash_attn_bfp16 import rt_window

        self.nlx, self.window = key[1], key[2]
        self.kw = rt_window(key[3], desc.dh)
        self.runs = {}

    def run(self, lx0, bos):
        from aie.utils.hostruntime.xrtruntime.parameter_scratchpad import (
            ParameterScratchpad,
        )
        from air_examples.llms.shared.builders.flash_attn_bfp16 import runtime_args

        if lx0 not in self.runs:
            r = xrt.run(self.kern)
            sp = ParameterScratchpad(r, self.params, device=self.dev)
            args = runtime_args(lx0, self.nlx, self.window, self.kw)
            scalars = {3 + i: v for i, v in enumerate(args)}
            for nm, v in self.host.parameters(self.params, scalars):
                sp.write(nm, np.int32(v))
            sp.sync()
            self.runs[lx0] = (r, sp)
        r = self.runs[lx0][0]
        for i, b in enumerate(bos):
            r.set_arg(i, b)
        return r

    def close(self):
        self.runs = {}
        self.kern = None
        self.hc = None


class FaAttn:
    """The builds in fa_dir, a block at a time (prepare), and the host
    buffers they share, laid out for the longest prompt (nb 64-row blocks):
    qp [heads][nb][op B] (op the bytes of one packed 64 x dh operand), each
    layer's kvp [kv_heads][nb][K | V^T][op B] (a model's attention hook writes
    both, layer j's into kvp[j]) and pa, the output ([nb][heads][dh /
    64][4608 B], the O GEMM's packed A)."""

    # hw contexts kept open (the last blocks' kernels)
    CONTEXTS = 8

    def __init__(self, fa_dir, desc, layers, elf=None):
        """elf: the prefill's ELFs (elf_ctx.ElfCtx by half rows), which hold
        the kernels instead of their builds in fa_dir."""
        assert desc.dh in (64, 128), desc.dh
        self.op = 64 * desc.dh * 9 // 8
        self.dir = Path(fa_dir)
        self.elf, self.ec = elf, None
        self.desc = desc
        self.dev = xrt.device(0)
        self.ctx = {}
        self.dev_t, self.n_runs = 0.0, 0
        nq, nkv, rows = desc.heads, desc.kv_heads, padded(desc.max_len)
        self.nb = rows // 64
        sizes = (nq * self.nb * self.op, rows * nq * desc.dh * 9 // 8)
        self.bos = [xrt.ext.bo(self.dev, s) for s in sizes]
        self.qp, self.pa = (
            np.frombuffer(b.map(), np.uint8, count=s) for b, s in zip(self.bos, sizes)
        )
        kv = nkv * self.nb * 2 * self.op
        self.kv_bos = [xrt.ext.bo(self.dev, kv) for _ in range(layers)]
        self.kvp = [np.frombuffer(b.map(), np.uint8, count=kv) for b in self.kv_bos]

    def _drop(self, v):
        k = self.ctx.pop(v)
        if isinstance(k, _RtKernel):
            k.close()

    def clear(self):
        """Close every kernel's hw context (reopened as blocks need them)."""
        for v in list(self.ctx):
            self._drop(v)

    def prepare(self, r0, r1, gm, rt=False):
        """The kernels of block [r0, r1) in halves of gm, their contexts
        opened; the block's padding rows (its last 64-row blocks past r1) of
        qp and every layer's kvp zeroed."""
        nq, nkv, OP = self.desc.heads, self.desc.kv_heads, self.op
        self.runs = runs(self.desc, r0, r1, gm, rt)
        want = [] if self.elf else [v for half in self.runs for v in half]
        self.ec = self.elf[gm] if self.elf else None
        for v in want:
            if v not in self.ctx:
                if v[0] == "rt":
                    path = self.dir / f"{name(*v)}.elf"
                    self.ctx[v] = _RtKernel(self.dev, path, self.desc, v)
                else:
                    path = self.dir / f"{name(*v)}.elf"
                    hc = xrt.hw_context(self.dev, xrt.elf(str(path)))
                    kn = path.with_suffix(".kernel").read_text()
                    self.ctx[v] = (hc, xrt.ext.kernel(hc, kn))
            self.ctx[v] = self.ctx.pop(v)  # most recently used last
        while len(self.ctx) > max(self.CONTEXTS, len(want)):
            self._drop(next(iter(self.ctx)))
        # the padding rows' whole 64-row blocks (a partial block's rows are
        # the hook's)
        b0, b1 = -(-r1 // 64), padded(r1) // 64
        for h in range(nq):
            self.qp[(h * self.nb + b0) * OP : (h * self.nb + b1) * OP] = 0
        for kvp in self.kvp:
            for h in range(nkv):
                kvp[(h * self.nb + b0) * 2 * OP : (h * self.nb + b1) * 2 * OP] = 0

    def _sync_rows(self, j, r0, r1):
        """qp's and layer j's kvp's 64-row blocks of rows [r0, r1) to the
        device."""
        b0, b1, OP = r0 // 64, -(-r1 // 64), self.op
        for h in range(self.desc.heads):
            self.bos[0].sync(TO, (b1 - b0) * OP, (h * self.nb + b0) * OP)
        self.sync_kv(j, r0, r1)

    def sync_kv(self, j, r0, r1):
        """Layer j's kvp's 64-row blocks of rows [r0, r1) to the device."""
        b0, b1, OP = r0 // 64, -(-r1 // 64), self.op
        for h in range(self.desc.kv_heads):
            self.kv_bos[j].sync(TO, (b1 - b0) * 2 * OP, (h * self.nb + b0) * 2 * OP)

    def start(self, j, half, r0, r1, windowed):
        """Layer j's attention of the block's half `half` (rows [r0, r1), the
        qp / kvp rows of which are synced here) into its rows of pa;
        windowed: a sliding layer."""
        self._sync_rows(j, r0, r1)
        v = self.runs[half][1 if windowed else 0]
        bos = (self.bos[0], self.kv_bos[j], self.bos[1])
        if self.ec is not None:
            from air_examples.llms.shared.builders.flash_attn_bfp16 import (
                rt_window,
                runtime_args,
            )

            f, ec = elf_name(v), self.ec
            scalars = (
                runtime_args(r0 // 256, v[1], v[2], rt_window(v[3], self.desc.dh))
                if v[0] == "rt"
                else []
            )
            # a run-time build's runs write its memtile chains' buffer
            # descriptors: run again, its device is configured afresh
            ec.use(ec.device[f], bos, again=v[0] == "rt")
            return ec.run_now(f"run_{f}", bos, scalars), time.perf_counter(), r0, r1
        if v[0] == "rt":
            r = self.ctx[v].run(r0 // 256, bos)
        else:
            hc, kern = self.ctx[v]
            r = xrt.run(kern)
            for i, b in enumerate(bos):
                r.set_arg(i, b)
        r.start()
        return r, time.perf_counter(), r0, r1

    def wait(self, run):
        """A start's end; its rows of pa synced back."""
        r, t0, r0, r1 = run
        st = poll(r)
        if "COMPLETED" not in st:
            raise RuntimeError(f"flash attention run ended in {st}")
        self.dev_t += time.perf_counter() - t0
        self.n_runs += 1
        # pa is [64-row block][...]: a half's rows are one range
        blk = self.desc.heads * self.desc.dh * 64 * 9 // 8
        b0, b1 = r0 // 64, -(-r1 // 64)
        self.bos[1].sync(FROM, (b1 - b0) * blk, b0 * blk)
        return self.pa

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
sliding window, past the window) windowed. Each is an ELF (configured by
control packets) on a hw context of its own, opened when a block needs it.
`desc` is an rt_models.RtDesc.

"""

import os
import shutil
import time
from pathlib import Path

import numpy as np
import pyxrt as xrt

from .rt_gemm import poll

STEP = 512  # the kernel's sequence step
# the most keys flash_attn_bfp16 takes: a stage of K | V (a quarter of the keys)
# sits whole in a memtile
MAX_KEYS = 6144
# a shim buffer descriptor's largest stride, in bytes (2^20 words)
BD_STRIDE = 4 << 20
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


def max_len(desc, want):
    """The longest prompt, at most want, whose attention tensors
    flash_attn_bfp16 can address: MAX_KEYS keys, and at head dim 128 with
    more than one group of kv heads per segment instance (q_order's G), a
    group of q heads (gqa of them) and a pair of kv heads at most a buffer
    descriptor's stride apart; both strides grow with the tensors' rows."""
    n = min(padded(want), MAX_KEYS)
    gqa, op = desc.heads // desc.kv_heads, 64 * desc.dh * 9 // 8
    if desc.dh == 128 and desc.kv_heads // 2 > 1:
        while n > STEP and max(gqa * op, 2 * 2 * op) * (n // 64) > BD_STRIDE:
            n -= STEP
    return n


def padded(n):
    return -(-n // STEP) * STEP


def blocks(desc, n):
    """The blocks [(r0, r1)] of a prompt of n rows: BLOCK rows each, two
    halves of the largest half size."""
    blk = 2 * desc.gms[-1]
    return [(r0, min(r0 + blk, n)) for r0 in range(0, n, blk)]


def runs(desc, r0, r1, gm):
    """The kernels (seq, window, q0, q1, rows) of block [r0, r1) in halves of
    gm rows: [half][windowed]. A half's queries are its rows, its keys every
    row up to its end; the tensors are laid out for the longest prompt. A
    sliding layer takes the windowed kernel of a half whose keys can reach
    past the window, the causal one otherwise."""

    def win(keys):
        return desc.window if desc.window and keys > desc.window else None

    rows = padded(desc.max_len)
    ends = [r0 + gm, padded(r1)] if r1 - r0 > gm else [padded(r1)]
    starts = [r0] + ends[:-1]
    return [
        [(e, None, s, e, rows), (e, win(e), s, e, rows)] for s, e in zip(starts, ends)
    ]


def variants(desc):
    """Every kernel a prompt of up to desc.max_len rows takes (its blocks'
    halves, half_rows)."""
    out = []
    for n in range(STEP, padded(desc.max_len) + 1, STEP):
        for r0, r1 in blocks(desc, n):
            gm = half_rows(desc, r1 - r0)
            for v in (v for half in runs(desc, r0, r1, gm) for v in half):
                if v not in out:
                    out.append(v)
    return out


def name(seq, window, q0, q1, rows):
    return (
        f"fa_s{seq}"
        + (f"_w{window}" if window else "")
        + (f"_r{q0}-{q1}" if (q0, q1) != (0, seq) else "")
        + (f"_a{rows}" if rows != seq else "")
    )


def build(out_dir, desc, seq, window, q0, q1, rows):
    """flash_attn_bfp16 at (seq, window), the queries of rows [q0, q1), on
    tensors of `rows` rows, into out_dir / name.elf (its kernel objects
    generated in its work directory)."""
    from air.backend.xrt import XRTBackend
    from air_examples.llms.shared.builders import bfp16_parts as BP
    from air_examples.llms.shared.builders import flash_attn_bfp16 as FA

    out = Path(out_dir).resolve()
    nm = name(seq, window, q0, q1, rows)
    work = out / f"work_{nm}"
    work.mkdir(parents=True, exist_ok=True)
    cwd = Path.cwd()
    try:
        os.chdir(work)
        BP.fa_kernel_object()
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


class FaAttn:
    """The builds in fa_dir, a block at a time (prepare), and the host
    buffers they share, laid out for the longest prompt (nb 64-row blocks):
    qp [heads][nb][op B] (op the bytes of one packed 64 x dh operand), each
    layer's kvp [kv_heads][nb][K | V^T][op B] (a model's attention hook writes
    both, layer j's into kvp[j]) and pa, the output ([nb][heads][dh /
    64][4608 B], the O GEMM's packed A)."""

    # hw contexts kept open (the last blocks' kernels)
    CONTEXTS = 8

    def __init__(self, fa_dir, desc, layers):
        assert desc.dh in (64, 128), desc.dh
        self.op = 64 * desc.dh * 9 // 8
        self.dir = Path(fa_dir)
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

    def prepare(self, r0, r1, gm):
        """The kernels of block [r0, r1) in halves of gm, their contexts
        opened; the block's padding rows (its last 64-row blocks past r1) of
        qp and every layer's kvp zeroed."""
        nq, nkv, OP = self.desc.heads, self.desc.kv_heads, self.op
        self.runs = runs(self.desc, r0, r1, gm)
        want = [v for half in self.runs for v in half]
        for v in want:
            if v not in self.ctx:
                path = self.dir / f"{name(*v)}.elf"
                hc = xrt.hw_context(self.dev, xrt.elf(str(path)))
                kn = path.with_suffix(".kernel").read_text()
                self.ctx[v] = (hc, xrt.ext.kernel(hc, kn))
            self.ctx[v] = self.ctx.pop(v)  # most recently used last
        while len(self.ctx) > max(self.CONTEXTS, len(want)):
            del self.ctx[next(iter(self.ctx))]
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
        for h in range(self.desc.kv_heads):
            self.kv_bos[j].sync(TO, (b1 - b0) * 2 * OP, (h * self.nb + b0) * 2 * OP)

    def start(self, j, half, r0, r1, windowed):
        """Layer j's attention of the block's half `half` (rows [r0, r1), the
        qp / kvp rows of which are synced here) into its rows of pa;
        windowed: a sliding layer."""
        self._sync_rows(j, r0, r1)
        v = self.runs[half][1 if windowed else 0]
        hc, kern = self.ctx[v]
        r = xrt.run(kern)
        for i, b in enumerate((self.bos[0], self.kv_bos[j], self.bos[1])):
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

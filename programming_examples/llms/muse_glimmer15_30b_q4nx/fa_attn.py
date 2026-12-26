# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The prefill's attention on shared/builders/flash_attn_bfp16 (the bfp16
flash attention of generated assembly, 32 cores): Muse Glimmer's 32 query
heads on its 2 KV heads, head dim 128, the whole prompt in one dispatch per
layer. The prompt is padded to a multiple of 512 rows (the kernel's step);
the padded rows are zero and come after every real row, so causality keeps
them out of the real rows' attention.

One build per padded length: the causal kernel, and for lengths past the
sliding window the windowed one (W.WINDOW keys) that the sliding layers take
(at or under the window a sliding layer is causal). Each is an ELF (the
bfp16 layer kernels' build: configured by control packets), on a hw context
of its own, opened for the length a prompt needs."""

import os
import shutil
import sys
import time
import types
from pathlib import Path

import numpy as np
import pyxrt as xrt

sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(Path(__file__).resolve().parents[2])
]
from air_examples.llms.muse_glimmer15_30b_q4nx import (  # noqa: E402
    muse_glimmer15_30b_q4nx_weights as W,
)

STEP = 512  # the kernel's sequence step
TO = xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE
FROM = xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE
OP = 9216  # bytes of one packed 64 x 128 operand
PA_QMAP = 0  # pa's rows are mapped as the O GEMM's A (m2 * 16 + m1 * 8), not as Q's


def padded(n):
    return -(-n // STEP) * STEP


def runs(n, gm):
    """The kernels (seq, window, q0, q1, rows) a prompt of n rows takes in
    halves of gm rows: per half its rows' queries, each half's own dispatch
    on tensors of the padded prompt's rows. The first half's keys are its
    own: a kernel of gm rows. The sliding layers take the windowed one where
    the window can cut (rows past it); [half][windowed]."""
    seq = padded(n)
    if n <= gm:
        return [[(seq, None, 0, seq, seq)] * 2]
    w = W.WINDOW if seq > W.WINDOW else None
    return [
        [(gm, None, 0, gm, seq)] * 2,
        [(seq, None, gm, seq, seq), (seq, w, gm, seq, seq)],
    ]


def variants(max_len, gms):
    """Every kernel a prompt of up to max_len rows takes (halves of the
    smallest gm in gms holding it in two)."""
    out = []
    for n in range(STEP, padded(max_len) + 1, STEP):
        gm = next(m for m in gms if 2 * m >= n)
        for v in (v for half in runs(n, gm) for v in half):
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


def build(out_dir, seq, window, q0, q1, rows):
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
        mod = FA.build_flash_attn_bfp16(seq, W.NQ, W.NKV, W.DH, window, q0, q1, rows)
        # the bfp16 layer kernels' options (llama32_1b_prefill._bfp16_backend):
        # the kernel double-buffers its memtile buffers itself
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


def _poll(r):
    while True:
        st = str(r.state())
        if not ("RUNNING" in st or "QUEUED" in st or "NEW" in st):
            return st
        time.sleep(2e-5)


class FaAttn:
    """The builds in fa_dir, a padded length at a time (prepare), and the
    host buffers they share: qp [NQ][blocks][9216 B], kvp [NKV][blocks][K |
    V^T][9216 B] (qkv_post_fa writes both) and pa, the output
    ([blocks][NQ][2][4608 B], fa_o_gate_pack reads it)."""

    def __init__(self, fa_dir):
        self.dir = Path(fa_dir)
        self.dev = xrt.device(0)
        self.seq, self.ctx = None, {}
        self.dev_t, self.n_runs = 0.0, 0

    def prepare(self, n, gm):
        """The contexts and buffers of a prompt of n rows (padded) in halves of
        gm; the padding rows of qp and kvp zeroed."""
        seq = padded(n)
        self.runs = runs(n, gm)
        if (seq, gm) != self.seq:
            self.ctx = {}
            for v in {v for half in self.runs for v in half}:
                path = self.dir / f"{name(*v)}.elf"
                hc = xrt.hw_context(self.dev, xrt.elf(str(path)))
                kn = path.with_suffix(".kernel").read_text()
                self.ctx[v] = (hc, xrt.ext.kernel(hc, kn))
            if self.seq is None or self.seq[0] != seq:
                nb = seq // 64
                sizes = (
                    W.NQ * nb * OP,
                    W.NKV * nb * 2 * OP,
                    seq * W.NQ * W.DH * 9 // 8,
                )
                self.bos = [xrt.ext.bo(self.dev, s) for s in sizes]
                self.qp, self.kvp, self.pa = (
                    np.frombuffer(b.map(), np.uint8, count=s)
                    for b, s in zip(self.bos, sizes)
                )
                self.nb = nb
            self.seq = (seq, gm)
        # the padding rows' whole 64-row blocks (a partial block's rows are
        # qkv_post_fa's)
        b0 = -(-n // 64)
        for h in range(W.NQ):
            self.qp[(h * self.nb + b0) * OP : (h + 1) * self.nb * OP] = 0
        for h in range(W.NKV):
            self.kvp[(h * self.nb + b0) * 2 * OP : (h + 1) * self.nb * 2 * OP] = 0
        return seq

    def _sync_rows(self, r0, r1):
        """qp's and kvp's 64-row blocks of rows [r0, r1) to the device."""
        b0, b1 = r0 // 64, -(-r1 // 64)
        for h in range(W.NQ):
            self.bos[0].sync(TO, (b1 - b0) * OP, (h * self.nb + b0) * OP)
        for h in range(W.NKV):
            self.bos[1].sync(TO, (b1 - b0) * 2 * OP, (h * self.nb + b0) * 2 * OP)

    def start(self, half, r0, r1, windowed):
        """Half `half`'s attention (rows [r0, r1), the qp / kvp rows of which
        are synced here) into its rows of pa; windowed: a sliding layer."""
        self._sync_rows(r0, r1)
        v = self.runs[half][1 if windowed else 0]
        hc, kern = self.ctx[v]
        r = xrt.run(kern)
        for i, b in enumerate(self.bos):
            r.set_arg(i, b)
        r.start()
        return r, time.perf_counter(), r0, r1

    def wait(self, run):
        """A start's end; its rows of pa synced back."""
        r, t0, r0, r1 = run
        st = _poll(r)
        if "COMPLETED" not in st:
            raise RuntimeError(f"flash attention run ended in {st}")
        self.dev_t += time.perf_counter() - t0
        self.n_runs += 1
        # pa is [64-row block][...]: a half's rows are one range
        blk = W.NQ * W.DH * 64 * 9 // 8
        b0, b1 = r0 // 64, -(-r1 // 64)
        self.bos[2].sync(FROM, (b1 - b0) * blk, b0 * blk)
        return self.pa

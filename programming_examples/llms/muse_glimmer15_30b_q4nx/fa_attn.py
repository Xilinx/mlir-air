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


def variants(max_len):
    """(length, window) of every build a prompt of up to max_len rows needs."""
    out = []
    for s in range(STEP, padded(max_len) + 1, STEP):
        out.append((s, None))
        if s > W.WINDOW:
            out.append((s, W.WINDOW))
    return out


def name(seq, window):
    return f"fa_s{seq}" + (f"_w{window}" if window else "")


def build(out_dir, seq, window):
    """flash_attn_bfp16 at (seq, window) into out_dir / name.elf (its kernel
    objects generated in its work directory)."""
    from air.backend.xrt import XRTBackend
    from air_examples.llms.shared.builders import bfp16_parts as BP
    from air_examples.llms.shared.builders import flash_attn_bfp16 as FA

    out = Path(out_dir).resolve()
    nm = name(seq, window)
    work = out / f"work_{nm}"
    work.mkdir(parents=True, exist_ok=True)
    cwd = Path.cwd()
    try:
        os.chdir(work)
        BP.fa_kernel_object()
        mod = FA.build_flash_attn_bfp16(seq, W.NQ, W.NKV, W.DH, window)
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

    def prepare(self, n):
        """The contexts and buffers of a prompt of n rows (padded); the
        padding rows of qp and kvp zeroed."""
        seq = padded(n)
        if seq != self.seq:
            self.ctx = {}
            for win in (None, W.WINDOW if seq > W.WINDOW else None):
                if win in self.ctx:
                    continue
                path = self.dir / f"{name(seq, win)}.elf"
                elf = xrt.elf(str(path))
                hc = xrt.hw_context(self.dev, elf)
                kn = path.with_suffix(".kernel").read_text()
                self.ctx[win] = (hc, xrt.ext.kernel(hc, kn))
            nb = seq // 64
            sizes = (W.NQ * nb * OP, W.NKV * nb * 2 * OP, seq * W.NQ * W.DH * 9 // 8)
            self.bos = [xrt.ext.bo(self.dev, s) for s in sizes]
            self.qp, self.kvp, self.pa = (
                np.frombuffer(b.map(), np.uint8, count=s)
                for b, s in zip(self.bos, sizes)
            )
            self.seq, self.nb = seq, nb
        # the padding rows' whole 64-row blocks (a partial block's rows are
        # qkv_post_fa's)
        b0 = -(-n // 64)
        for h in range(W.NQ):
            self.qp[(h * self.nb + b0) * OP : (h + 1) * self.nb * OP] = 0
        for h in range(W.NKV):
            self.kvp[(h * self.nb + b0) * 2 * OP : (h + 1) * self.nb * 2 * OP] = 0
        return seq

    def start(self, window):
        """One layer's attention on qp, kvp (synced here) into pa; window the
        layer's sliding window (None: causal)."""
        self.bos[0].sync(TO)
        self.bos[1].sync(TO)
        hc, kern = self.ctx[window if window in self.ctx else None]
        r = xrt.run(kern)
        for i, b in enumerate(self.bos):
            r.set_arg(i, b)
        r.start()
        return r, time.perf_counter()

    def wait(self, run):
        r, t0 = run
        st = _poll(r)
        if "COMPLETED" not in st:
            raise RuntimeError(f"flash attention run ended in {st}")
        self.dev_t += time.perf_counter() - t0
        self.n_runs += 1
        self.bos[2].sync(FROM)
        return self.pa

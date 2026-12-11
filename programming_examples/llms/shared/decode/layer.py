# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# The parts of a decode on FastFlowLM's Qwen3.5 tile map that do not depend
# on its mixer or FFN: one-core herds, memtile buffers, the wave's x traffic,
# and the host side's LM head run and timing loop.
import time

import numpy as np
from ml_dtypes import bfloat16

from air import api as air
from air.api import bf16


def wave_loop(n):
    return air.sequential(0, n)


def herd(name, at, params=(), rounding_mode=None, stack_size=None):
    """A one-core herd at `at`; rounding_mode and stack_size as air.herd's."""
    return air.herd(
        [range(1)],
        name=name,
        shape=(1,),
        at=at,
        params=list(params),
        rounding_mode=rounding_mode,
        stack_size=stack_size,
    )


LANES = 16


def copy_round(dst, rnd, j):
    """dst[n j ..] = rnd, n = len(rnd): a round set into the buffer it assembles."""
    n = rnd.shape[0]
    for i in air.sequential(0, n, LANES):
        dst[n * j + i : n * j + i + LANES] = rnd[i : i + LANES]


def add_round(x, rnd, j):
    """x[n j ..] += rnd, n = len(rnd): a projection's round added in place."""
    n = rnd.shape[0]
    for i in air.sequential(0, n, LANES):
        x[n * j + i : n * j + i + LANES] = (
            x[n * j + i : n * j + i + LANES] + rnd[i : i + LANES]
        )


def q_pack(qp, q, kv_heads, qh, dh):
    """q [kv_heads * qh][dh] into the attention units' layout,
    [unit][dh / 8][qh][8]. qp is allocated with vector=8."""
    for u in air.sequential(0, kv_heads):
        for h in air.sequential(0, qh):
            for dc in air.sequential(0, dh // 8):
                o = u * qh * dh + dc * qh * 8 + h * 8
                s = (u * qh + h) * dh + dc * 8
                qp[o : o + 8] = q[s : s + 8]


def l2(seg, shape, col, dt=bf16):
    return air.alloc(shape, dt, scope=seg.private(), column=col)


def wave_x(m_in, out_ch, x, w, pw):
    """x in, then the wave's layers' outputs, each one run of DDR."""
    # x in before the outputs: with the wave a loop index the two regions of X
    # are not known apart, and a read after the write would wait for the whole
    # wave
    m_in.put(x[w, pw - 1, :])
    out_ch.get(x[w + 1, :, :])


class Decoder:
    """The LM head's ELF on the last layer's output, and the timing loop.
    Subclasses build self.bos (bos[X] the layers' x and outputs) and
    self.run, then call attach_lm."""

    X = 1

    def __init__(self, waves, pw, d, unpack_logits):
        import pyxrt as xrt

        self.xrt, self.waves, self.pw, self.d = xrt, waves, pw, d
        self.dev = xrt.device(0)
        self.unpack_logits = unpack_logits

    def bo(self, t, extra=0):
        xrt = self.xrt
        b = np.ascontiguousarray(t).view(np.uint8).ravel()
        o = xrt.ext.bo(self.dev, b.nbytes + extra)
        m = np.frombuffer(o.map(), np.uint8)
        m[: b.nbytes] = b
        m[b.nbytes :] = 0
        o.sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
        return o

    def kernel(self, art):
        xrt = self.xrt
        ctx = xrt.hw_context(self.dev, xrt.elf(art.output_binary))
        try:
            return ctx, xrt.ext.kernel(ctx, art.kernel)
        except RuntimeError:  # a repeated launch's kernel sits in the segment
            return ctx, xrt.ext.kernel(ctx, art.kernel.replace("main:", "seg:"))

    def attach_lm(self, lart, lm_args):
        waves, pw, d = self.waves, self.pw, self.d
        xb = self.bos[self.X]
        self.xmap = np.frombuffer(xb.map(), bfloat16).reshape(waves + 1, pw, d)
        xsub = self.xrt.bo(xb, d * 2, (waves * pw + pw - 1) * d * 2)
        self.lbos = [xsub] + [self.bo(t) for t in lm_args]
        self.lctx, lkern = self.kernel(lart)
        self.lrun = self.xrt.run(lkern)
        for i, b in enumerate(self.lbos):
            self.lrun.set_arg(i, b)

    def _go(self, runs, L):
        xrt = self.xrt
        for r in runs:
            r.start()
            st = r.wait(120000)
            if st != xrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
                raise RuntimeError(f"dispatch at L={L} ended in {st}")
        yb = self.lbos[-1]
        yb.sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
        return self.unpack_logits(np.frombuffer(yb.map(), bfloat16)).astype(np.float32)

    def head(self, x, L):
        """The LM head alone on the last layer's output x, at position L - 1."""
        self.xmap[self.waves, self.pw - 1] = x
        self.bos[self.X].sync(self.xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
        return self._go((self.lrun,), L)

    def bench(self, x, L, n):
        """n tokens at context length L, the layers' run then the LM head's;
        the state is not carried (the same inputs every time)."""
        self._set(x, L)
        t = []
        done = self.xrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED
        for _ in range(n + 1):
            t0 = time.perf_counter()
            self.run.start()
            st = self.run.wait(120000)
            t1 = time.perf_counter()
            if st != done:
                raise RuntimeError(f"layers' dispatch at L={L} ended in {st}")
            self.lrun.start()
            st = self.lrun.wait(120000)
            t.append((t1 - t0, time.perf_counter() - t1))
            if st != done:
                raise RuntimeError(f"LM head's dispatch at L={L} ended in {st}")
        t = np.array(t[1:]) * 1e3
        tot = t.sum(1)
        med = float(np.median(tot))
        print(
            f"L={L}, {n} tokens: layers {np.median(t[:, 0]):.3f} ms + LM head"
            f" {np.median(t[:, 1]):.3f} ms = {med:.3f} ms median"
        )
        print(
            f"[bench] decode ctx={L} median {med:.2f} ms min {tot.min():.2f} ms "
            f"({1e3 / med:.2f} tok/s)"
        )

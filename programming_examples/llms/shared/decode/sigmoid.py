# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""FastFlowLM's native sigmoid of bf16 vectors (f32_math.h sigmoid_native)
as air.api ops."""

from air import api as air
from air.api import ops
from air.api.types import bf16, f32, i16

from .q4k import _bf, _f


def _bf16(v):
    """v rounded to bf16 to nearest even, as a C++ bfloat16 literal is."""
    import numpy as np
    from ml_dtypes import bfloat16

    return float(np.float32(v).astype(bfloat16))


LOG2E_HI = _bf16(-1.4453125)
LOG2E_LO = _bf16(1.4453125 - 1.44269504088896341)
POLY = [_bf16(0.0096181), 0.0555041, 0.2402265, 0.6931472]


class Scratch:
    """sigmoid's intermediates, 32 lanes, each its own buffer, so no two of
    its steps fuse into one."""

    def __init__(self, scope):
        def buf(dtype):
            return air.alloc([32], dtype, scope=scope, vector=32)

        self.x, self.mb, self.fh, self.fl = (buf(bf16) for _ in range(4))
        self.th, self.tl, self.ph, self.pl = (buf(bf16) for _ in range(4))
        self.sc, self.dh, self.dl, self.r0 = (buf(bf16) for _ in range(4))
        self.rh, self.rl = buf(bf16), buf(bf16)
        self.w, self.m, self.f, self.u = (buf(f32) for _ in range(4))
        self.t, self.p, self.d, self.q, self.r = (buf(f32) for _ in range(5))
        self.v, self.out = buf(f32), buf(f32)

    NAMES = ("x mb fh fl th tl ph pl sc dh dl r0 rh rl w m f u t p d q r v out").split()

    def buffers(self):
        return [getattr(self, n) for n in self.NAMES]

    @classmethod
    def of(cls, bufs):
        """The scratch whose buffers() are bufs: a function's arguments."""
        ss = cls.__new__(cls)
        for n, b in zip(cls.NAMES, bufs):
            setattr(ss, n, b)
        return ss


def native(ss):
    """ss.out = sigmoid(bf16(ss.v)) from bf16 products into f32 and
    integer adds on the bits only, as FastFlowLM's native sigmoid: w =
    -x log2(e); n = round(w) by bf16(w + 192); 2^f by a quartic; 2^n from
    its exponent bits; 1 / (1 + 2^w) by a bit-pattern guess and two Newton
    steps. Each step is the kernel's own operation, so the same bits."""
    ss.x[:] = ops.maximum(ops.minimum(_bf(ss.v[:]), 40.0), -40.0)
    x = _f(ss.x[:])
    ss.w[:] = ops.fma(x, LOG2E_LO, ops.fma(x, LOG2E_HI, 0.0))
    ss.m[:] = ss.w[:] + 192.0
    ss.mb[:] = _bf(ss.m[:])
    ss.f[:] = ss.m[:] - _f(ss.mb[:])
    ss.fh[:] = _bf(ss.f[:])
    ss.fl[:] = _bf(ss.f[:] - _f(ss.fh[:]))
    fh = _f(ss.fh[:])
    ss.u[:] = ops.fma(fh, POLY[0], 0.0)
    ss.t[:] = ss.u[:] + POLY[1]
    for c in POLY[2:]:
        ss.u[:] = ops.fma(fh, _f(_bf(ss.t[:])), 0.0)
        ss.t[:] = ss.u[:] + c
    ss.th[:] = _bf(ss.t[:])
    ss.tl[:] = _bf(ss.t[:] - _f(ss.th[:]))
    th = _f(ss.th[:])
    ss.p[:] = ops.fma(_f(ss.fl[:]), th, ops.fma(fh, _f(ss.tl[:]), ops.fma(fh, th, 1.0)))
    ss.ph[:] = _bf(ss.p[:])
    ss.pl[:] = _bf(ss.p[:] - _f(ss.ph[:]))
    # 2^n: n + 127 in the exponent bits
    ss.sc[:] = ops.bitcast((ops.bitcast(ss.mb[:], i16) - (0x4340 - 127)) << 7, bf16)
    sc = _f(ss.sc[:])
    ss.d[:] = ops.fma(_f(ss.pl[:]), sc, ops.fma(_f(ss.ph[:]), sc, 1.0))
    ss.dh[:] = _bf(ss.d[:])
    ss.dl[:] = _bf(ss.d[:] - _f(ss.dh[:]))
    dh, dl = _f(ss.dh[:]), _f(ss.dl[:])
    ss.r0[:] = ops.bitcast(0x7EF3 - ops.bitcast(ss.dh[:], i16), bf16)
    r0 = _f(ss.r0[:])
    ss.q[:] = ops.fma(-dl, r0, ops.fma(-dh, r0, 1.0))
    ss.r[:] = ops.fma(r0, _f(_bf(ss.q[:])), r0)
    ss.rh[:] = _bf(ss.r[:])
    ss.rl[:] = _bf(ss.r[:] - _f(ss.rh[:]))
    rh, rl = _f(ss.rh[:]), _f(ss.rl[:])
    ss.q[:] = ops.fma(-dl, rh, ops.fma(-dh, rl, ops.fma(-dh, rh, 1.0)))
    ss.out[:] = ops.fma(rh, _f(_bf(ss.q[:])), ss.r[:])

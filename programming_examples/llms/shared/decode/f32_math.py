# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""FastFlowLM's float32 exp and sigmoid of 16-lane f32 vectors (f32_math.h
exp_f32, recip_f32, sigmoid_f32) as air.api ops, in the core's rounding mode
as the kernels run them: float32 products are the vector unit's emulated
ones, which round as the core does."""

from air import api as air
from air.api import ops
from air.api.types import bf16, f32, i32

V = 16
EXP_C = [
    1.0,
    0.69314718055994531,
    0.24022650695910071,
    0.05550410866482158,
    0.00961812910762848,
    0.00133335581464284,
    0.00015403530393381,
    0.00001525273380405,
    0.00000132154867901,
    0.00000010178086009,
]


class Scratch:
    """sigmoid's working buffers, 16 lanes each."""

    NAMES = ("sf", "a", "e", "ec", "ni")

    def __init__(self, scope):
        for n in self.NAMES:
            t = i32 if n == "ni" else f32
            setattr(self, n, air.alloc([V], t, scope=scope, vector=V))

    def buffers(self):
        return [getattr(self, n) for n in self.NAMES]

    @classmethod
    def of(cls, bufs):
        """The scratch whose buffers() are bufs: a function's arguments."""
        s = cls.__new__(cls)
        for n, b in zip(cls.NAMES, bufs):
            setattr(s, n, b)
        return s


def _bf(x):
    return ops.cast(x, bf16)


def _exp(sf, a, e, ec, ni):
    """sf = exp_f32(sf)."""
    # min / max as aie::min / max: the sign of the difference in bf16
    a[:] = ops.select(_bf(sf[:] - 87.0) >= 0.0, 87.0, sf[:])
    a[:] = ops.select(_bf(a[:] + 87.0) < 0.0, -87.0, a[:])
    a[:] = a[:] * 1.44269504088896341
    # n = t as aie::to_fixed rounds it, in the core's mode: by adding and
    # taking away 1.5 2^23 (|t| < 2^22), n the low bits of the sum
    e[:] = a[:] + 12582912.0
    ni[:] = ops.bitcast(e[:], i32) - 0x4B400000
    a[:] = a[:] - (e[:] - 12582912.0)
    p = e[:] * 0.0 + EXP_C[9]
    for c in reversed(EXP_C[:9]):
        p = p * a[:] + c
    sf[:] = ops.bitcast(ops.bitcast(p, i32) + (ni[:] << 23), f32)


@air.function(name="exp_f32", minsize=True)
def exp_f32(sf, a, e, ec, ni):
    """sf = e^sf, |sf| clamped to 87: sf log2(e) = n + f, 2^f by its Taylor
    series to degree 9, 2^n added to the exponent bits."""
    _exp(sf, a, e, ec, ni)


@air.function(name="sigmoid_f32", minsize=True)
def sigmoid_f32(sf, a, e, ec, ni):
    """sf = 1 / (1 + e^-sf): exp_f32, then recip_f32's bit-pattern guess
    and three Newton steps."""
    # -z: the product by -1 is the sign bit flipped
    sf[:] = ops.bitcast(ops.bitcast(sf[:], i32) ^ -0x80000000, f32)
    _exp(sf, a, e, ec, ni)
    sf[:] = sf[:] + 1.0
    r = ops.bitcast(0x7EF311C3 - ops.bitcast(sf[:], i32), f32)
    for _ in range(3):
        e[:] = r
        r = e[:] * (2.0 - sf[:] * e[:])
    sf[:] = r

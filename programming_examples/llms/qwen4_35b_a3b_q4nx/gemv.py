# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""FastFlowLM's Qwen4 GEMV units for the decode array, as air.api ops.

A Q8 unit is half a 32 x 256 block: bf16 scales [8 groups][16 rows], then
for each 8-row half, int8 tiles [32][8 rows][8 columns]. Per half and
group, p = the tiles' products with x in f32, 64 lanes (row, column); acc
+= s p with p as two bf16 limbs, the high one first; at the end each row's
8 lanes are summed and added to its accumulator. A bf16 unit is 8 rows of
bf16 tiles [32][8 rows][8 columns], summed the same way without groups. The
mixers' up projection takes the sigmoid of its rows, and the routed experts
are Q4_K blocks (q4k.step).

One core runs every kind from dozens of places, so each is an air.function:
one body per core, its unit an argument. Units arrive as i16 words."""

import functools
import sys
import types
from pathlib import Path

# llms/ is imported as the air_examples package, not through sys.path
sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(Path(__file__).resolve().parents[2])
]

from air import api as air  # noqa: E402
from air.api import ops  # noqa: E402
from air.api._index import coerce_index  # noqa: E402
from air.api._trace import current_herd  # noqa: E402
from air.api.types import bf16, f32, i8, i16  # noqa: E402
from air_examples.llms.shared.decode import q4k  # noqa: E402
from air_examples.llms.shared.decode.q4k import _bf, _f, _value  # noqa: E402

COLS, GROUPS = 256, 8
D_AT, Q_AT = 0, 128  # in i16 words
BLOCK_DTYPE = i16


# The working buffers of the units: (name, count, element type, lanes).
_FIELDS = (
    ("xs", COLS, bf16, 32),  # x's column block
    ("xg", 32, bf16, 32),  # a group's columns of it
    ("dg", 16, bf16, 16),  # a group's scales
    ("qs", 64, bf16, 32),  # a tile's weights
    ("p", 64, f32, 64),  # a group's products, [row][column]
    ("c", 64, f32, 64),  # a half's sum over the groups
    # the half's sum by column, [column][row], and its rows' sums as an
    # 8-lane reduce_add adds them: columns 4, 2, then 1 apart
    ("ct", 64, f32, 64),
    ("t32", 32, f32, 32),
    ("t16", 16, f32, 16),
    ("rs", 8, f32, 8),
    ("a", 16, f32, 8),  # a q8h unit's rows of acc
    ("a8", 8, f32, 8),  # a bf16 unit's
    # bf16_step16's rows as limbs, high ones then low ones
    ("hl16", 16, bf16, 16),
    ("st", 32, f32, 16),
)
_NAMES = tuple(f[0] for f in _FIELDS)


class Scratch:
    """A core's working buffers, allocated once; each its own buffer, so
    the backend sees they do not overlap."""

    def __init__(self, scope):
        for name, n, dtype, lanes in _FIELDS:
            setattr(self, name, air.alloc([n], dtype, scope=scope, vector=lanes))
        self.q4k = q4k.Scratch(scope)
        self.sig = SigScratch(scope)

    def buffers(self):
        """The working buffers in the order a function takes them."""
        return [getattr(self, n) for n in _NAMES]


def _named(bufs):
    return types.SimpleNamespace(**dict(zip(_NAMES, bufs)))


def _half(w, sc, hp):
    """sc.a[8 hp :] += half hp's rows."""
    sc.c[:] = 0.0
    p, c = sc.p.reshape(8, 8), sc.c.reshape(8, 8)
    for g in air.sequential(0, GROUPS):
        sc.xg[:] = sc.xs[32 * g : 32 * g + 32]
        sc.dg[:] = ops.bitcast(w[D_AT + 16 * g : D_AT + 16 * g + 16], bf16)
        sc.p[:] = 0.0
        for j in range(4):
            at = Q_AT + 1024 * hp + 32 * (4 * g + j)
            # 32 lanes a cast: the int8 widens straight into the accumulator
            for k in range(2):
                sc.qs[32 * k : 32 * k + 32] = ops.cast(
                    ops.bitcast(w[at + 16 * k : at + 16 * k + 16], i8), bf16
                )
            x = sc.xg[8 * j : 8 * j + 8].reshape(1, 8).broadcast_to(8, 8)
            p[...] = ops.fma(_f(sc.qs.reshape(8, 8)[:, :]), _f(x), p)
        s = _f(
            sc.dg[8 * hp : 8 * hp + 8].reshape(1, 8).broadcast_to(8, 8).transpose(1, 0)
        )
        hi = _bf(p)
        c[...] = ops.fma(_f(hi), s, c)
        c[...] = ops.fma(_f(_bf(p - _f(hi))), s, c)
    _rows(sc, c)
    sc.a[8 * hp : 8 * hp + 8] = sc.a[8 * hp : 8 * hp + 8] + sc.rs[:]


@air.function
def _copy_block(x, xs, at):
    """xs = x[at : at + 256], apart from the steps: x is one of the array's
    inputs, of several sizes, and each size makes a function of its own."""
    for k in air.sequential(0, COLS // 32):
        xs[32 * k : 32 * k + 32] = x[at + 32 * k : at + 32 * k + 32]


@air.function
def _q8h_unit(w, acc, *rest):
    *bufs, i = rest
    sc = _named(bufs)
    cb, h = _value(i // 2), _value(i % 2)
    with ops.branch(cb == 0) as first:
        sc.a[:] = 0.0
        with ops.branch(h == 0):
            acc[32:64] = 0.0
    with first.otherwise():
        sc.a[:] = acc[16 * h : 16 * h + 16]
    _half(w, sc, 0)
    _half(w, sc, 1)
    acc[16 * h : 16 * h + 16] = sc.a[:]


def q8h_step(x, w, acc, i, x_at=0, scratch=None):
    """Unit i of a row block: column block i >> 1, rows 16 (i & 1) of acc,
    against x[256 (cb + x_at) :]. The first column block clears its rows,
    and with them acc[32:64], which q8h units leave at zero for the flush.
    A function: one body however many places call it."""
    sc = scratch or Scratch(current_herd().private())
    _copy_block(x, sc.xs, COLS * (coerce_index(i) // 2 + x_at))
    _q8h_unit(w, acc, *sc.buffers(), i)


def _rows(sc, c):
    """sc.rs = the sums of c's 8 rows (64 lanes [row][column]), as an 8-lane
    reduce_add adds each: columns 4, 2, then 1 apart."""
    sc.ct.reshape(8, 8)[...] = c.transpose(1, 0)
    sc.t32[:] = sc.ct[0:32] + sc.ct[32:64]
    sc.t16[:] = sc.t32[0:16] + sc.t32[16:32]
    sc.rs[:] = sc.t16[0:8] + sc.t16[8:16]


def _bf16_rows(w, sc):
    """sc.a8 += a bf16 unit's 8 rows: tiles [32][8 rows][8 columns], each
    against its 8 columns of x on every row, then each row's lanes summed."""
    c = sc.c.reshape(8, 8)
    c[...] = 0.0
    for g in air.sequential(0, GROUPS):
        sc.xg[:] = sc.xs[32 * g : 32 * g + 32]
        for j in range(4):
            at = 64 * (4 * g + j)
            t = ops.bitcast(w[at : at + 64].reshape(8, 8), bf16)
            x = sc.xg[8 * j : 8 * j + 8].reshape(1, 8).broadcast_to(8, 8)
            c[...] = ops.fma(_f(t), _f(x), c)
    _rows(sc, c)
    sc.a8[:] = sc.a8[:] + sc.rs[:]


def _bf16_body(w, acc, sc, cb, q):
    """Rows 8 q of acc += the unit of column block cb, its x in sc.xs; the
    first column block clears them, and with q == 0 acc[32:64] too."""
    with ops.branch(cb == 0) as first:
        sc.a8[:] = 0.0
        with ops.branch(q == 0):
            acc[32:64] = 0.0
    with first.otherwise():
        sc.a8[:] = acc[8 * q : 8 * q + 8]
    _bf16_rows(w, sc)
    acc[8 * q : 8 * q + 8] = sc.a8[:]


@air.function
def _bf16_unit(w, acc, *rest):
    *bufs, cb, q = rest
    _bf16_body(w, acc, _named(bufs), cb, q)


def bf16_step(x, w, acc, i, x_at=0, scratch=None):
    """Unit i of a row block: column block i >> 2, rows 8 (i & 3)."""
    sc = scratch or Scratch(current_herd().private())
    i = coerce_index(i)
    _copy_block(x, sc.xs, COLS * (i // 4 + x_at))
    _bf16_unit(w, acc, *sc.buffers(), i // 4, i % 4)


def bf16_step16(x, w, acc, i, scratch=None):
    """Sixteen rows over the 8 column blocks of x: unit i is bf16_step's
    unit 4 (i >> 1) + (i & 1). After the last, acc[0:32] holds each row as
    two bf16 limbs, high then low."""
    sc = scratch or Scratch(current_herd().private())
    i = coerce_index(i)
    _copy_block(x, sc.xs, COLS * (i // 2))
    _bf16_unit(w, acc, *sc.buffers(), i // 2, i % 2)
    with ops.branch(i == 2 * GROUPS - 1):
        sc.hl16[:] = _bf(acc[0:16])
        sc.st[0:16] = _f(sc.hl16[:])
        sc.st[16:32] = acc[0:16] - sc.st[0:16]
        acc[0:32].reshape(16, 2)[...] = sc.st.reshape(2, 16).transpose(1, 0)


def _bf16(v):
    """v rounded to bf16 to nearest even, as a C++ bfloat16 literal is."""
    import numpy as np
    from ml_dtypes import bfloat16

    return float(np.float32(v).astype(bfloat16))


LOG2E_HI = _bf16(-1.4453125)
LOG2E_LO = _bf16(1.4453125 - 1.44269504088896341)
POLY = [_bf16(0.0096181), 0.0555041, 0.2402265, 0.6931472]


class SigScratch:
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


def _sigmoid(ss):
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


@air.function
def _q8h_sig(acc, *rest):
    *bufs, i = rest
    ss = types.SimpleNamespace(**dict(zip(SigScratch.NAMES, bufs)))
    with ops.branch(i == 1):
        # lane by lane, so the 32 rows at once give the kernel's 16 at a time
        ss.v[:] = acc[0:32]
        _sigmoid(ss)
        acc[0:32] = ss.out[:]


def q8h_step_sig(x, w, acc, i, scratch=None):
    """q8h_step; after unit 1, acc[0:32] <- sigmoid(bf16(acc[0:32]))."""
    sc = scratch or Scratch(current_herd().private())
    q8h_step(x, w, acc, i, scratch=sc)
    _q8h_sig(acc, *(getattr(sc.sig, n) for n in SigScratch.NAMES), i)


def flush(acc, y):
    """y[16:48] = the row block, acc[0:32] + acc[32:64], as bf16, inline
    where the caller writes it."""
    for h in range(0, 32, 16):
        y[16 + h : 32 + h] = _bf(acc[h : h + 16] + acc[32 + h : 48 + h])


def q8h_step_p(x, w, acc, i, col, scratch=None):
    """q8h_step on one of two inputs side by side, 2048 apart: column col's
    is the (col & 1)th."""
    q8h_step(x, w, acc, i, 8 * (_value(col) % 2), scratch)


@functools.lru_cache(maxsize=None)
def _q4k_unit(names):
    """q4k.step as a function over the scratch buffers `names` names."""

    @air.function(name="_q4k_unit")
    def unit(x, w, acc, *rest):
        *bufs, cb, x_at = rest
        sc = types.SimpleNamespace(tokens=1, **dict(zip(names, bufs)))
        q4k.step(x, w, acc, cb, x_at, sc)

    return unit


def q4k_step(x, w, acc, cb, x_at=0, scratch=None):
    """The routed experts' Q4_K blocks: q4k.step on this core's scratch, as a
    function."""
    whole = scratch or Scratch(current_herd().private())
    sc = whole.q4k
    # the block copied here, so the function takes one type of x; read back
    # from its start, x_at = -cb
    _copy_block(x, whole.xs, COLS * (coerce_index(cb) + x_at))
    names = tuple(n for n, v in vars(sc).items() if isinstance(v, air.Buffer))
    _q4k_unit(names)(whole.xs, w, acc, *(getattr(sc, n) for n in names), cb, -cb)


# what MvmArray takes to run these steps: the units as i16 words, the
# working buffers once per core, rounding to nearest even as the kernels set
ARRAY = dict(
    block_dtype=BLOCK_DTYPE,
    block_scratch=Scratch,
    rounding_mode="to_nearest_even",
)

STEPS = {
    "q8": q8h_step,
    "q8sig": q8h_step_sig,
    "bf16": bf16_step,
    "rt": bf16_step16,
    "q4k": q4k_step,
}

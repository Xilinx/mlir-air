# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The rope core's q/k bias and norm, RoPE, and V copy, as air.api ops."""

from pathlib import Path
import sys
import types

from air import api as air
from air.api import ops
from air.api.types import bf16, f32, i32

# programming_examples/ is imported as the air_examples package.
sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(Path(__file__).resolve().parents[1])
]
from air_examples.rope_halfsplit.rope_halfsplit import rope_rotate  # noqa: E402

from rms_core import LANES, rms_norm, scale_limbs, split_limbs  # noqa: E402

QK_NORM_EPS = 1e-6


def rope_compute(
    q,
    k,
    v,
    qkv,
    rope_w,
    scope,
    *,
    dh,
    rope_dim,
    kv_heads,
    q_per_group,
    q_pad,
    qk_norm=None,
    qkv_bias=False,
    weight_last=False,
    v_norm=None,
    eps=QK_NORM_EPS,
    x_off=0,
    w_off=0,
    kv_off=0,
    parts="qkv",
):
    """q, k, v = RoPE(q), RoPE(k), v of one token's qkv = [q | k | v].

    rope_w holds the [cos | sin] table of rope_dim, followed by the q and k
    norm weights (qk_norm "head" or "head_batched": one dh row each; "full": dq
    then dk) or the [q | k | v] bias. q gets q_pad zero heads after each group
    of q_per_group. v_norm, if given, is 1/d for d the width a V head really
    has (a float, or a 1-element f32 buffer): each V head is RMS-normalized
    without a weight.
    eps is the q/k norms'. The norms and the bias are applied to qkv in place.
    qkv, rope_w and k, v are read and written from x_off, w_off and kv_off.
    parts "q" or "kv" computes only q, or only k and v, so two cores can
    share one token: every head's norm is its own, so each part's results
    equal the whole computation's.
    """
    assert parts in ("qkv", "q", "kv")
    do_q, do_kv = parts != "kv", parts != "q"
    dq = kv_heads * q_per_group * dh
    dk = kv_heads * dh
    if qkv_bias:
        for i in air.sequential(0, dq + 2 * dk, LANES):
            xi, wi = _at(x_off, i), _at(w_off + dh, i)
            qkv[xi : xi + LANES] = rope_w[wi : wi + LANES] + qkv[xi : xi + LANES]
    norm = dict(eps=eps, scope=scope, weight_last=weight_last)
    if qk_norm == "head":
        rms_norm(
            qkv, qkv, rope_w, dh, w_off=w_off + dh, off=x_off, heads=dq // dh, **norm
        )
        rms_norm(
            qkv,
            qkv,
            rope_w,
            dh,
            w_off=w_off + 2 * dh,
            off=x_off + dq,
            heads=kv_heads,
            **norm,
        )
    elif qk_norm == "head_batched":
        assert not weight_last
        if parts == "qkv":
            _qk_norm_batched(qkv, rope_w, dq + dk, dq, dh, eps, scope, x_off, w_off)
        elif parts == "q":
            _qk_norm_batched(qkv, rope_w, dq, dq, dh, eps, scope, x_off, w_off)
        else:
            _qk_norm_batched(qkv, rope_w, dk, 0, dh, eps, scope, x_off + dq, w_off)
    elif qk_norm == "full":
        rms_norm(qkv, qkv, rope_w, dq, w_off=w_off + dh, off=x_off, **norm)
        rms_norm(qkv, qkv, rope_w, dk, w_off=w_off + dh + dq, off=x_off + dq, **norm)

    if parts != "qkv":
        assert qk_norm == "head_batched" and not qkv_bias
    group = (q_per_group + q_pad) * dh
    for h in air.sequential(0, kv_heads if do_q else 0):
        for g in air.sequential(0, q_per_group):
            rope_rotate(
                qkv,
                rope_w,
                q,
                dh,
                rope_dim,
                x_off=_at(x_off, (h * q_per_group + g) * dh),
                out_off=h * group + g * dh,
                lut_off=w_off,
            )
        for i in air.sequential(q_per_group * dh, group, LANES):
            q[h * group + i : h * group + i + LANES] = 0.0
    if not do_kv:
        return
    for h in air.sequential(0, kv_heads):
        rope_rotate(
            qkv,
            rope_w,
            k,
            dh,
            rope_dim,
            x_off=x_off + dq + h * dh,
            out_off=_at(kv_off, h * dh),
            lut_off=w_off,
        )
    if v_norm is not None:
        _v_norm(qkv, x_off + dq + dk, dh, kv_heads, v_norm, scope)
    for i in air.sequential(0, dk, LANES):
        vi, xi = _at(kv_off, i), x_off + dq + dk + i
        v[vi : vi + LANES] = qkv[xi : xi + LANES]


def _at(off, i):
    """off + i, as i when off is the constant 0 (the IR then is unchanged)."""
    return i if isinstance(off, int) and off == 0 else off + i


_UNROLL = 128


def _qk_norm_batched(qkv, rope_w, n, dq, dh, eps, scope, x_off, w_off):
    """The "head" q/k norm with each head's factor computed 16 heads at a time.

    The factor is the bit-level inverse square root estimate refined by two
    Newton steps, in vector f32, then kept as two bf16 limbs; x * w, exact in
    two bf16 limbs, is scaled by both with bf16 products accumulated in f32.
    """
    heads = n // dh
    padded = (heads + LANES - 1) // LANES * LANES
    lo_acc = air.alloc([LANES], f32, scope=scope, vector=LANES)
    hi_acc = air.alloc([LANES], f32, scope=scope, vector=LANES)
    ss = air.alloc([padded], f32, scope=scope, vector=LANES)
    y = air.alloc([LANES], f32, scope=scope, vector=LANES)
    x2 = air.alloc([LANES], f32, scope=scope, vector=LANES)
    r_hi = air.alloc([padded], bf16, scope=scope, vector=LANES)
    r_lo = air.alloc([padded], bf16, scope=scope, vector=LANES)
    # A head is unrolled up to _UNROLL elements; a wider one loops over blocks
    # of that, so its live vectors don't spill.
    blk = min(dh, _UNROLL)

    def blocks():
        return [0] if blk == dh else air.sequential(0, dh, blk)

    # x * w as two limbs, staged so that the scaling reads and writes different
    # buffers.
    t_hi = air.alloc([blk], bf16, scope=scope, vector=LANES)
    t_lo = air.alloc([blk], bf16, scope=scope, vector=LANES)
    # Two 16-lane halves keep a 32-lane accumulation's summation order.
    for h in air.sequential(0, heads):
        base = _at(x_off, h * dh)
        ops.fill(lo_acc, 0.0)
        ops.fill(hi_acc, 0.0)
        for i0 in blocks():
            for i in range(0, blk, 2 * LANES):
                at = base + i0 + i
                a = ops.cast(qkv[at : at + LANES], f32)
                b = ops.cast(qkv[at + LANES : at + 2 * LANES], f32)
                lo_acc[:] = ops.fma(a, a, lo_acc[:])
                hi_acc[:] = ops.fma(b, b, hi_acc[:])
        ss[h : h + 1] = ops.reduce_add(lo_acc[:] + hi_acc[:])
    if padded > heads:
        ss[heads:padded] = 1.0
    for b in air.sequential(0, padded, LANES):
        y[:] = ss[b : b + LANES] * (1.0 / dh) + eps
        x2[:] = y[:] * 0.5
        y[:] = ops.bitcast(0x5F3759DF - (ops.bitcast(y[:], i32) >> 1), f32)
        for _ in range(2):
            y[:] = y[:] * (1.5 - x2[:] * (y[:] * y[:]))
        split_limbs(y[:], r_hi, r_lo, b)
    # q heads take the q norm weight, k heads the k norm weight.
    for first, last, w in (
        (0, dq // dh, w_off + dh),
        (dq // dh, heads, w_off + 2 * dh),
    ):
        for h in air.sequential(first, last):
            base = _at(x_off, h * dh)
            rh = ops.cast(r_hi[h : h + 1], f32)
            rl = ops.cast(r_lo[h : h + 1], f32)
            for i0 in blocks():
                for i in range(0, blk, LANES):
                    at, w_at = base + i0 + i, w + i0 + i
                    xw = ops.cast(qkv[at : at + LANES], f32) * ops.cast(
                        rope_w[w_at : w_at + LANES], f32
                    )
                    split_limbs(xw, t_hi, t_lo, i)
                scale_limbs(qkv, base + i0, t_hi, t_lo, rh, rl, blk)
    for buf in (lo_acc, hi_acc, ss, y, x2, r_hi, r_lo, t_hi, t_lo):
        air.dealloc(buf)


def _v_norm(x, off, dh, heads, inv_d, scope):
    """x[h] = x[h] * bf16(rsqrt(sum(x[h]^2) * inv_d + eps)) for each dh head."""
    acc = air.alloc([LANES], f32, scope=scope, vector=LANES)
    ss = air.alloc([1], f32, scope=scope)
    r = air.alloc([1], bf16, scope=scope)
    scale = inv_d if isinstance(inv_d, float) else inv_d[0:1]
    for h in air.sequential(0, heads):
        base = off + h * dh
        ops.fill(acc, 0.0)
        for i in air.sequential(0, dh, LANES):
            xi = ops.cast(x[base + i : base + i + LANES], f32)
            acc[:] = ops.fma(xi, xi, acc[:])
        ss[:] = ops.reduce_add(acc[:])
        r[:] = ops.cast(ops.rsqrt(ss[:] * scale + QK_NORM_EPS), bf16)
        for i in air.sequential(0, dh, LANES):
            x[base + i : base + i + LANES] = x[base + i : base + i + LANES] * r[0:1]
    for buf in (acc, ss, r):
        air.dealloc(buf)


def spread_swa_heads(qkv, *, dh, swa_dh, kv_heads, q_per_group):
    """Spread compact swa_dh-wide heads in place into their dh slots.

    q and k become [lo | 0 | hi | 0], so the (i, i + dh/2) rotation pairs the
    head's own (i, i + swa_dh/2); v becomes [v | 0]. The last head moves first,
    so no slot is written before the compact head under it has moved.
    """
    half = swa_dh // 2
    nqk = kv_heads * (q_per_group + 1)

    def copy(dst, src, n):
        for i in air.sequential(0, n, LANES):
            qkv[dst + i : dst + i + LANES] = qkv[src + i : src + i + LANES]

    def zero(dst, n):
        for i in air.sequential(0, n, LANES):
            qkv[dst + i : dst + i + LANES] = 0.0

    for j in air.sequential(0, kv_heads):
        h = nqk + kv_heads - 1 - j
        copy(h * dh, h * swa_dh, swa_dh)
        zero(h * dh + swa_dh, dh - swa_dh)
    for j in air.sequential(0, nqk):
        dst, src = (nqk - 1 - j) * dh, (nqk - 1 - j) * swa_dh
        copy(dst + dh // 2, src + half, half)
        copy(dst, src, half)
        zero(dst + half, dh // 2 - half)
        zero(dst + dh // 2 + half, dh // 2 - half)


def zero_qkv(q, k, v, dq, dk):
    """The defined q, k, v of a wave that has no attention."""
    for buf, n in ((q, dq), (k, dk), (v, dk)):
        for i in air.sequential(0, n, LANES):
            buf[i : i + LANES] = 0.0


def phi_rope(y, x, lut, heads, dh, x_off=0):
    """y = x, with Phi-2's rotary pairs rotated in each dh-wide head.

    Head h rotates x[(h % 2) * LANES + i] with x[(h % 2) * LANES + LANES + i]
    for i < LANES, by lut = [cos | sin] (LANES each). Each product is rounded
    to bf16 before the add.
    """
    for i in air.sequential(0, heads * dh, LANES):
        y[i : i + LANES] = x[x_off + i : x_off + i + LANES]

    def f(v):
        return ops.cast(v, f32)

    c, s = lut[0:LANES], lut[LANES : 2 * LANES]
    for p in air.sequential(0, heads // 2):
        for odd in range(2):
            o = p * 2 * dh + odd * (dh + LANES)
            a = x[x_off + o : x_off + o + LANES]
            b = x[x_off + o + LANES : x_off + o + 2 * LANES]
            ac, bs = ops.cast(f(a) * f(c), bf16), ops.cast(f(b) * f(s), bf16)
            bc, as_ = ops.cast(f(b) * f(c), bf16), ops.cast(f(a) * f(s), bf16)
            y[o : o + LANES] = ac - bs
            y[o + LANES : o + 2 * LANES] = bc + as_

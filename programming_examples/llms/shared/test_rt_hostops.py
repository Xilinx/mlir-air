# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""fused_prefill/kernels/rt_hostops.c on the host: the keys qkv_post_fa
centers (center_keys's columns, the softmax unchanged, k_out unshifted), the
Q4NX weights q4nx_pack_b lays out, and the LayerNorm, output bias and GELU of
rms_pack_a / post_add / glu_pack (Phi-2's), read back from their packed
bfp16."""

import ctypes
import tempfile
import unittest

import numpy as np
from ml_dtypes import bfloat16

from shared.fused_prefill.rt_host import host_lib
from shared.infra.fa_headfirst import center_keys

NQ, NKV, DH, T = 4, 2, 128, 128  # heads, kv heads, head dim, rows
DQ, DK = NQ * DH, NKV * DH
W = DQ + 2 * DK  # q | k | v columns
OP = 64 * DH * 9 // 8  # one packed 64 x dh operand
NB = -(-T // 64)  # 64-row blocks
PAN = 112  # a C panel's columns


def bfp_value(b):
    """A 9-byte bfp16 group: its 8 values."""
    e = int(b[0])
    m = np.frombuffer(bytes(b[1:9]), np.int8).astype(np.float64)
    return m * 2.0 ** (e - 133) if e > 6 else np.zeros(8)


def fa_off(r, k1, kn, q):
    """rt_hostops.c fa_off: a row's group of 8 columns in a packed operand."""
    rb = r // 8
    i, j = (rb % 4, rb // 4) if q else (rb // 2, rb % 2)
    return ((i * kn + k1) * 2 + j) * 72 + (r % 8) * 9


def unpack_k(kvp, h):
    """kv head h's K [T, DH] from kvp [NKV][NB][K | V^T][OP]."""
    k = np.zeros((T, DH))
    for r in range(T):
        base = (h * NB + r // 64) * 2 * OP
        for k1 in range(DH // 8):
            o = base + fa_off(r % 64, k1, DH // 8, 0)
            k[r, 8 * k1 : 8 * k1 + 8] = bfp_value(kvp[o : o + 9])
    return k


GA_TILE = 4608  # one 64 x 64 bfp16 tile of a GEMM's A


def unpack_a(a, rows, kx, kp):
    """A [rows, kx] from a GEMM's A of one K piece kp wide (pack_row's)."""
    kt = kp // 64
    out = np.zeros((rows, kx))
    for r in range(rows):
        base = (r // 64) * kt * GA_TILE
        base += ((((r % 64) // 16) * 8) * 2 + (r % 16) // 8) * 72 + (r % 8) * 9
        for s in range(kx // 64):
            for kb in range(8):
                o = base + s * GA_TILE + 144 * kb
                out[r, s * 64 + 8 * kb : s * 64 + 8 * kb + 8] = bfp_value(a[o : o + 9])
    return out


def layernorm(x, w, b, eps):
    m = x.mean(-1, keepdims=True)
    return (x - m) / np.sqrt(np.square(x - m).mean(-1, keepdims=True) + eps) * w + b


def bfp_tol(want):
    """A bfp16 group's rounding: 2^-6 of its largest magnitude (per row)."""
    return np.abs(want).max() * 2.0**-6


class RtHostopsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.lib = host_lib(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def qkv(self, y, set_shift=True):
        """qkv_post_fa of the rows y [T, W] (as one K piece's C buffer), no
        norms or RoPE: (kshift, k_out, kvp), or kshift None without
        centering."""
        c = np.zeros((-(-W // PAN), T, PAN), bfloat16)
        for p in range(c.shape[0]):
            cols = y[:, p * PAN : (p + 1) * PAN]
            c[p, :, : cols.shape[1]] = cols
        c = c.reshape(-1)
        srcs = (ctypes.c_void_p * 1)(c.ctypes.data)
        qp = np.zeros(NQ * NB * OP, np.uint8)
        kvp = np.zeros(NKV * NB * 2 * OP, np.uint8)
        qg = np.zeros((T, W), bfloat16)
        k_out = np.zeros((T, DK), bfloat16)
        v_out = np.zeros((T, DK), bfloat16)
        kshift = np.zeros(DK, np.float32) if set_shift else None
        self.lib.qkv_post_fa(
            None, srcs, 1, T, 0, 0, T, W, NQ, NKV, DH, DQ, None, None, None, 0,
            1e-6, None, None, 0, 1.0, None,
            None if kshift is None else kshift.ctypes.data, int(set_shift), NB,
            qp.ctypes.data, kvp.ctypes.data, qg.ctypes.data, W,
            k_out.ctypes.data, v_out.ctypes.data,
        )  # fmt: skip
        return kshift, k_out, kvp

    def rows(self, shared):
        rng = np.random.default_rng(0)
        y = rng.normal(0, 1, (T, W))
        # the sampled keys (every 16th) of each column in +- pairs: no column
        # is shared by chance
        s = y[::16, DQ : DQ + DK]
        s[len(s) // 2 :] = -s[: len(s) // 2]
        y[::16, DQ : DQ + DK] = s
        if shared:
            # what a k projection bias leaves: columns every key shares
            y[:, DQ : DQ + 4] += 300.0
            y[:, DQ + DH + 7] -= 200.0
        return y.astype(bfloat16)

    def test_shift_is_center_keys_columns(self):
        y = self.rows(shared=True)
        kshift, k_out, _ = self.qkv(y)
        k = y[:, DQ : DQ + DK].reshape(T, NKV, DH)
        want = (k.astype(np.float32) - center_keys(k).astype(np.float32))[0]
        np.testing.assert_allclose(kshift, want.reshape(-1), rtol=0, atol=1.0)
        planted = [0, 1, 2, 3, DH + 7]
        self.assertEqual(list(np.flatnonzero(kshift)), planted)
        # the decode's keys are not shifted
        np.testing.assert_array_equal(k_out, y[:, DQ : DQ + DK])

    def test_softmax_unchanged_and_keys_small(self):
        y = self.rows(shared=True)
        kshift, _, kvp = self.qkv(y)
        q = np.random.default_rng(1).normal(0, 1, (T, DH))
        for h in range(NKV):
            kp = unpack_k(kvp, h)
            self.assertLess(np.abs(kp).max(), 10)
            kref = y[:, DQ + h * DH : DQ + (h + 1) * DH].astype(np.float64)

            def softmax(k):
                s = q @ k.T / np.sqrt(DH)
                e = np.exp(s - s.max(1, keepdims=True))
                return e / e.sum(1, keepdims=True)

            np.testing.assert_allclose(softmax(kp), softmax(kref), atol=2e-2)

    def test_keys_without_a_shared_part_pack_as_they_are(self):
        y = self.rows(shared=False)
        kshift, _, centered = self.qkv(y)
        self.assertEqual(np.count_nonzero(kshift), 0)
        _, _, plain = self.qkv(y, set_shift=False)
        np.testing.assert_array_equal(centered, plain)

    def test_q4nx_pack_b(self):
        n, k, tn = 300, 256, 112
        npd = -(-n // (8 * tn)) * 8 * tn
        rng = np.random.default_rng(2)
        q = rng.integers(0, 16, (n, k), dtype=np.uint8)
        bf = lambda a: a.astype(bfloat16).astype(np.float32)  # noqa: E731
        sc = bf(rng.uniform(0.001, 0.02, (n, k // 32)))
        mn = bf(rng.uniform(-0.1, 0.0, (n, k // 32)))
        dst = np.zeros(npd // tn * (k // 64) * tn * 64 * 9 // 8, np.uint8)
        self.lib.q4nx_pack_b(
            q.ctypes.data, sc.ctypes.data, mn.ctypes.data, n, k, npd, tn,
            dst.ctypes.data,
        )  # fmt: skip
        w = q * np.repeat(sc, 32, 1) + np.repeat(mn, 32, 1)
        gb, kt = tn * 64 * 9 // 8, k // 64
        for c in range(0, npd, 37):
            for k8 in range(0, k, 8):
                o = ((c // tn) * kt + k8 // 64) * gb + (
                    (((c % tn) // 16 * 8 + (k8 % 64) // 8) * 2 + (c % 16) // 8) * 8
                    + c % 8
                ) * 9
                got = bfp_value(dst[o : o + 9])
                want = w[c, k8 : k8 + 8] if c < n else np.zeros(8)
                tol = np.abs(want).max() * 2.0**-7
                np.testing.assert_allclose(got, want, rtol=0, atol=tol + 1e-12)

    def test_layernorm_pack(self):
        t, kx, mp = 70, 256, 128
        rng = np.random.default_rng(3)
        x = (rng.normal(0, 1, (t, kx)) + 3.0).astype(np.float32)
        w = rng.uniform(0.5, 1.5, kx).astype(np.float32)
        b = rng.normal(0, 0.1, kx).astype(np.float32)
        a = np.zeros(mp // 64 * kx // 64 * GA_TILE, np.uint8)
        dsts = (ctypes.c_void_p * 1)(a.ctypes.data)
        self.lib.rms_pack_a(
            x.ctypes.data, kx, kx, t, mp, w.ctypes.data, b.ctypes.data, 1e-5,
            kx, 1, dsts,
        )  # fmt: skip
        got, want = unpack_a(a, mp, kx, kx), layernorm(x, w, b, 1e-5)
        np.testing.assert_allclose(got[:t], want, rtol=0, atol=bfp_tol(want))
        self.assertEqual(np.abs(got[t:]).max(), 0)

    def test_post_add_bias_then_layernorm(self):
        t, d, mp = 40, 448, 64  # d: four 112-column panels, seven 64-column tiles
        rng = np.random.default_rng(4)
        y = rng.normal(0, 1, (t, d)).astype(bfloat16)
        c = np.zeros((d // PAN, mp, PAN), bfloat16)
        for p in range(d // PAN):
            c[p, :t] = y[:, p * PAN : (p + 1) * PAN]
        srcs = (ctypes.c_void_p * 1)(c.ctypes.data)
        x = rng.normal(0, 1, (t, d)).astype(np.float32)
        x0 = x.copy()
        ob = rng.normal(0, 1, d).astype(np.float32)
        wn = rng.uniform(0.5, 1.5, d).astype(np.float32)
        bn = rng.normal(0, 0.1, d).astype(np.float32)
        kp = 512  # the A's K: one zero tile past d
        a = np.zeros(mp // 64 * kp // 64 * GA_TILE, np.uint8)
        dsts = (ctypes.c_void_p * 1)(a.ctypes.data)
        self.lib.post_add(
            None, srcs, 1, mp, t, d, None, 1e-5, x.ctypes.data, d,
            wn.ctypes.data, 1e-5, mp, kp, 1, dsts, ob.ctypes.data, bn.ctypes.data,
        )  # fmt: skip
        want_x = x0 + y.astype(np.float32) + ob
        np.testing.assert_allclose(x, want_x, rtol=1e-6, atol=1e-5)
        want = layernorm(want_x, wn, bn, 1e-5)
        got = unpack_a(a, mp, kp, kp)
        np.testing.assert_allclose(got[:t, :d], want, rtol=0, atol=bfp_tol(want))
        self.assertEqual(np.abs(got[:, d:]).max(), 0)

    def test_gelu_pack(self):
        t, unit, ic, mp = 64, 448, 448, 64  # one unit of up columns
        rng = np.random.default_rng(5)
        u = rng.normal(0, 2, (t, unit)).astype(bfloat16)
        c = np.zeros((unit // PAN, mp, PAN), bfloat16)
        for p in range(unit // PAN):
            c[p, :t] = u[:, p * PAN : (p + 1) * PAN]
        srcs = (ctypes.c_void_p * 1)(c.ctypes.data)
        fb = rng.normal(0, 0.5, unit).astype(np.float32)
        kt = ic // 64
        dst = np.zeros(mp // 64 * kt * GA_TILE, np.uint8)
        self.lib.glu_pack(
            srcs, 1, mp, t, unit, 0, 1, ic, kt, dst.ctypes.data, fb.ctypes.data
        )
        z = u.astype(np.float64) + fb
        want = 0.5 * z * (1 + np.tanh(np.sqrt(2 / np.pi) * (z + 0.044715 * z**3)))
        got = unpack_a(dst, mp, ic, ic)
        np.testing.assert_allclose(got[:t], want, rtol=0, atol=bfp_tol(want) + 1e-3)


if __name__ == "__main__":
    unittest.main()

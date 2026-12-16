# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The host side of the HC core (kernels/hcore.cc): its records, the
hyper-connection weights in the GEMV array's order, the n-gram (PLE) block's
per-token inputs, and the head mixer.

Records are float32 [REC]: a stream of norm weights; a round of the mix,
[norm [HC][128] | inject [HC k][HC s][128]] of its columns; the wave's input
streams; a PLE gate record [a_s | mean(value^2)]; a PLE chunk [9][256].

As FastFlowLM (qwen4_moe_forward.cpp ple_products), the n-gram block's key
and value products are the host's; the NPU takes the gate, which needs the
residual at the layer's input, and the conv and update. The conv history
(the normed rows of earlier positions) is the host's too, from the gates the
layer outputs imply.
"""

import ctypes
import os
import sys
import types
from pathlib import Path

import numpy as np

import qwen4_35b_a3b_q4nx_weights as W

HERE = Path(__file__).resolve().parent
# llms/ is imported as the air_examples package, not through sys.path
sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(HERE.parents[1])
]

D, HC, HCD, RANK = W.D, W.HC, W.HCD, W.HC_RANK
COLS = 128  # a mix round's columns of each stream
ROUNDS = D // COLS  # 16: the up projection's rounds of 512 rows
PC = 256  # a PLE chunk's columns
PCH = D // PC
REC = 2560  # one record, float32
N_PLE = HC + HC * PCH  # PLE records: the gates, then the chunks
HIST = (W.PLE_CONV - 1) * W.PLE_NGRAM  # 9 positions of conv history
HOST_THREADS = 16


def host_lib():
    """kernels/q4_host.c (the prefill's too) built into ./libq4host.so."""
    from air_examples.llms.shared.fused_prefill import hostops as HO

    so = Path.cwd() / "libq4host.so"
    HO.build_lib(
        HERE / "kernels" / "q4_host.c",
        so,
        HOST_THREADS,
        [
            HERE.parent / "qwen35_0_8b_q4nx" / "kernels" / "q35_host.c",
            HERE / "kernels" / "attn_host.c",
        ],
    )
    lib = ctypes.CDLL(str(so))
    p, i = ctypes.c_void_p, ctypes.c_int
    lib.bf16_gemv.argtypes = [p, p, p, i, i, i]
    lib.f32_gemv.argtypes = [p, p, p, i, i, i]
    lib.pread_rows.argtypes = [i, p, i, i, p, i]
    lib.fadvise_random.argtypes = [i]
    return lib


def f32_mv(lib, m, x):
    """m [rows, cols] float32 (C order) times x, in host C (q4_host.c)."""
    x = np.ascontiguousarray(x, np.float32)
    y = np.empty(m.shape[0], np.float32)
    lib.f32_gemv(
        m.ctypes.data,
        x.ctypes.data,
        y.ctypes.data,
        m.shape[0],
        m.shape[1],
        HOST_THREADS,
    )
    return y


def up_order():
    """The up projection's 32-row blocks in the array's order: round r's
    four 128-row groups are columns 128 r .. of streams 0 .. 3."""
    nb = COLS // 32
    return np.array(
        [
            (s * D + COLS * r) // 32 + t
            for r in range(ROUNDS)
            for s in range(HC)
            for t in range(nb)
        ]
    )


def mixer_units(w, layer, which):
    """(down, up) of a mixer as decode units. down as two projections, one
    for each pair of streams 2 s, 2 s + 1 (the array's input [xn_2s |
    xn_2s+1]), each one round of four 128-row groups: group g is rows 128 (g
    // 2) .. of the columns of stream 2 s + g % 2, so column g reads that
    stream's D inputs (mvm.cc q8h_step_p) and the HC core sums each row's two
    partials (hc_down_acc). [2][512 / 32, D / 256, 2, UNIT], 1 / HC in the
    scales. up [HCD / 32, 1, 2, UNIT] in up_order()."""
    p = "model.hc_head." if layer is None else w.name(layer, which + ".")
    dn = w.q8_units(
        p + "down.weight", 1.0 / HC
    )  # [8 row blocks, 32 col blocks, 2, UNIT]
    cb = D // 256
    halves = []
    for s in range(HC // 2):
        groups = [
            dn[
                4 * (g // 2) : 4 * (g // 2) + 4,
                (2 * s + g % 2) * cb : (2 * s + g % 2 + 1) * cb,
            ]
            for g in range(4)
        ]
        halves.append(np.ascontiguousarray(np.concatenate(groups)))
    up = w.q8_units(p + "up.weight")[up_order()]
    return halves, up


N_INJ = HC * HC  # a mixer's inject records: stream s, target k
MIX_PER_REC = 4  # mix rounds' norm columns a record (hcore.cc)
N_MXR = ROUNDS // MIX_PER_REC
N_MIX = HC + N_MXR + 1 + N_INJ  # a mixer's records


def mixer_records(norm, inject, wsg=None):
    """A mixer's records: its norm weights, a stream each; the 16 mix
    rounds' norm columns, MIX_PER_REC rounds a record; the shared expert's
    gate weight wsg [D] (the MoE's mixer; zeros for the other); then its
    inject weights, inject[k, stream s] * norm_s / HC at record s * HC + k of
    them (the HC core takes their dots after it sends x, while the array runs
    the sublayer). norm [HCD], inject [HC, HCD]."""
    rec = np.zeros((N_MIX, REC), np.float32)
    rec[:HC, :D] = norm.reshape(HC, D)
    inj = (inject.astype(np.float64) * norm.astype(np.float64)[None] / HC).reshape(
        HC, HC, D
    )  # [k][s][col]
    n = norm.reshape(HC, ROUNDS, COLS)
    for r in range(ROUNDS):
        q, m = divmod(r, MIX_PER_REC)
        rec[HC + q, m * HC * COLS : (m + 1) * HC * COLS] = n[:, r].ravel()
    if wsg is not None:
        rec[HC + N_MXR, :D] = wsg
    i0 = HC + N_MXR + 1
    for s in range(HC):
        for k in range(HC):
            rec[i0 + s * HC + k, :D] = inj[k, s]
    return rec


def stream_records(res):
    """The four streams res [HC, D] as records."""
    rec = np.zeros((HC, REC), np.float32)
    rec[:, :D] = res
    return rec


def rms(a):
    return a / np.sqrt((a * a).mean(-1, keepdims=True) + W.EPS)


def rope_cs(pos):
    """Qwen4's RoPE at position pos: float32 [cos | sin], ROPE_DIM / 2 each,
    on the first ROPE_DIM dims (rotate-half) of an attention head and of the
    indexer's (reference.py rope)."""
    f = pos * (1.0 / (W.THETA ** (np.arange(0, W.ROPE_DIM, 2) / W.ROPE_DIM)))
    return np.concatenate([np.cos(f), np.sin(f)]).astype(np.float32)


def rope(m, pos):
    """RoPE at position pos on m [..., head dim] (float64)."""
    h = W.ROPE_DIM // 2
    cs = rope_cs(pos).astype(np.float64)
    c, s_ = cs[:h], cs[h:]
    y = m.copy()
    y[..., :h] = m[..., :h] * c - m[..., h : 2 * h] * s_
    y[..., h : 2 * h] = m[..., h : 2 * h] * c + m[..., :h] * s_
    return y


def head_norm_rope(x, norm, heads, pos):
    """x [heads * head dim] -> rope(rms(head) * norm) at pos, float32 [heads,
    head dim]: an attention layer's q and k, as reference.py attention takes
    them, in float32 from the array's projections."""
    h = np.asarray(x, np.float64).reshape(heads, -1)
    return rope(rms(h) * np.asarray(norm, np.float64), pos).astype(np.float32)


def idx_pool(raw, k_norm, start):
    """A pool of the indexer's keys: raw [IDX_POOL, IDX_DH] -> rope(rms(mean)
    * k_norm) at the pool's first position (reference.py selection), float32."""
    m = rms(np.asarray(raw, np.float64).mean(0)) * np.asarray(k_norm, np.float64)
    return rope(m, start).astype(np.float32)


def idx_query(qr, q_norm, pos):
    """The indexer's query heads: qr [IDX_NH * IDX_DH] (the projection) ->
    rope(rms(head) * q_norm) at the token's position, float32 [IDX_NH, IDX_DH]
    (reference.py selection)."""
    return head_norm_rope(qr, q_norm, W.IDX_NH, pos)


class Ple:
    """The n-gram block's host side for one sequence: the products of each
    token's table rows, the conv history, and the NPU's records."""

    def __init__(self, w):
        self.w = w

        # key [HCD, PLE_DIM] and value [D, PLE_DIM] as the bundle's bf16, their
        # products in host C
        def raw(n):
            name = w.name(W.PLE_LAYER, f"ple.{n}_proj.weight")
            return np.ascontiguousarray(
                np.asarray(w.raw(name)).view(np.uint16)
            ).reshape(w.shape(name))

        self.key, self.value = raw("key"), raw("value")
        self.lib = host_lib()
        # the n-gram rows by parallel preads (q4_host.c pread_rows)
        t = w.ngram
        self.fd = os.open(t.path, os.O_RDONLY)
        self.lib.fadvise_random(self.fd)

        def read(rows):
            off = np.asarray(rows, np.int64) * t.row_bytes + t.table_offset
            out = np.empty((len(rows), t.row_bytes), np.uint8)
            if self.lib.pread_rows(
                self.fd,
                off.ctypes.data,
                len(rows),
                t.row_bytes,
                out.ctypes.data,
                len(rows),
            ):
                raise OSError(f"{t.path}: short n-gram row read")
            return out

        t.read = read
        p = "ple."
        conv, nk, nq, nc = (
            w.vec(W.PLE_LAYER, p + n)
            for n in (
                "conv1d.weight",
                "norm_key.weight",
                "norm_query.weight",
                "norm_conv.weight",
            )
        )
        conv = conv.T
        self.conv = conv.astype(np.float32)  # [HCD, 4]
        self.nk, self.nq, self.nc = (t.astype(np.float32) for t in (nk, nq, nc))
        self.reset()

    def reset(self):
        self.tokens = []
        self.hist = np.zeros((HIST, HCD), np.float32)  # n at P - 9 .. P - 1

    def records(self, tok):
        """The records of token tok at position len(tokens): the gates' and
        the chunks'. Keeps what gate() needs."""
        toks = self.tokens + [tok]
        emb = self.w.ngram.embed(toks, len(toks) - 1, 1)[0]
        key, value = self._mv(self.key, emb), self._mv(self.value, emb)
        a = (
            rms(key.reshape(HC, D))
            * self.nk.reshape(HC, D)
            * self.nq.reshape(HC, D)
            / np.sqrt(D)
        )
        mv = float((value.astype(np.float64) ** 2).mean())
        rec = np.zeros((N_PLE, REC), np.float32)
        rec[:HC, :D] = a
        rec[:HC, D] = mv
        cw = self.conv.T.reshape(4, HC, PCH, PC)
        nc = self.nc.reshape(HC, PCH, PC)
        h = self.hist.reshape(HIST, HC, PCH, PC)
        for c in range(HC * PCH):
            s, j = divmod(c, PCH)
            parts = [
                value.reshape(PCH, PC)[j],
                nc[s, j],
                *(cw[t, s, j] for t in range(4)),
                h[0, s, j],
                h[3, s, j],
                h[6, s, j],
            ]
            rec[HC + c, : 9 * PC] = np.concatenate(parts)
        rec[:, REC - 1] = 1.0  # on (ple_step skips the other layers' zeros)
        self._pending = (tok, a, value, mv)
        return rec

    def _mv(self, m, x):
        x = np.ascontiguousarray(x, np.float32)
        y = np.empty(m.shape[0], np.float32)
        self.lib.bf16_gemv(
            m.ctypes.data,
            x.ctypes.data,
            y.ctypes.data,
            m.shape[0],
            m.shape[1],
            HOST_THREADS,
        )
        return y

    def advance(self, res_in):
        """After the token's run: res_in [HC, D], the residual at the n-gram
        layer's input (the layer before it's output). The token's normed row
        joins the history."""
        tok, a, value, mv = self._pending
        r = res_in.astype(np.float64)
        sc = (a * r).sum(-1) / np.sqrt((r * r).mean(-1) + W.EPS)
        g = 1 / (1 + np.exp(-np.sign(sc) * np.sqrt(np.maximum(np.abs(sc), 1e-6))))
        ns = g / np.sqrt(g * g * mv + W.EPS)
        n = (value[None] * ns[:, None]).astype(np.float32).reshape(
            HC, D
        ) * self.nc.reshape(HC, D)
        self.hist = np.concatenate([self.hist[1:], n.reshape(1, HCD)])
        self.tokens.append(tok)


def head_mix(w, res, cache={}):
    """The head mixer on the last layer's streams res [HC, D]: its output, the
    LM head's input (float32 [D]). Float32, its two products in host C (as
    FastFlowLM's host takes it)."""
    if "m" not in cache:
        norm, down, up, _ = w.mixer(None, None)
        cache["m"] = (
            np.asarray(norm, np.float32),
            np.ascontiguousarray(down, np.float32),
            np.ascontiguousarray(up, np.float32),
        )
        cache["lib"] = host_lib()
    norm, down, up = cache["m"]
    r = res.astype(np.float32)
    xn = (rms(r) * norm.reshape(HC, D)).ravel().astype(np.float32)
    lo = f32_mv(cache["lib"], down, xn) / HC
    gate = f32_mv(cache["lib"], up, lo / (1 + np.exp(-lo)))
    return (xn.reshape(HC, D) / (1 + np.exp(-gate.reshape(HC, D)))).mean(0)

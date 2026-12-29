# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Muse Glimmer 1.5 30B prefill: the projections on the f32-accumulating
bfp16 GEMM (f32_gemm.py), the attention on the bfp16 flash attention
(fa_attn.py), each on its own hw context, the rest on the host.

A layer, the prompt in one or two halves: the q | gate | k | v GEMM; the
K pieces' sum, q / k norms and RoPE (none on a full layer) into the
attention's packed operands (qkv_post_fa), a 128-row chunk at a time; the
half's attention; the output gate into the o GEMM's A; the o GEMM; the
post-attention norm, the residual and the pre-MLP norm in one pass
(post_add); the up | gate GEMM, whose epilogue writes SiLU(gate) * up into
the down GEMM's A; the down GEMM; the post-MLP norm, the residual and the
next layer's input norm. The host works on one half while the device runs
the other's.

prefill(ids) keeps what the decode takes: each layer's K and V.
"""

import ctypes
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(HERE.parents[1])
]

import f32_gemm as F  # noqa: E402
import fa_attn as FA  # noqa: E402
import muse_glimmer15_30b_q4nx_weights as W  # noqa: E402
from air_examples.llms.qwen38_27b_q4nx import prefill as Q38  # noqa: E402
from air_examples.llms.shared.fused_prefill import device as D  # noqa: E402
from air_examples.llms.shared.fused_prefill import hostops as H  # noqa: E402

# Qwen3.8's prefill puts its own directory first on sys.path (its reference.py
# and kernels share this one's module names): this model's goes back in front
sys.path.insert(0, str(HERE))

HOST_THREADS = Q38.HOST_THREADS
_p, _i, _l = ctypes.c_void_p, ctypes.c_int, ctypes.c_long
_poll = F._poll


def _done(r):
    st = str(r.state())
    return not ("RUNNING" in st or "QUEUED" in st or "NEW" in st)

DQ = W.NQ * W.DH  # q's width
# the longest prompt; a GEMM's rows (gemm/gemm_m<GM>.xclbin) are a half's,
# GM. A prompt runs in two halves of the smallest GM that holds it.
MAX_LEN = 4096  # FastFlowLM's max_prefill_len
CHUNK = 128  # rows the host prepares at a time
GMS = (1024, 2048)
# a layer's stages (stage, half, layer offset), by the number of halves; the
# first layer's stage 0 goes before (MusePrefill._run)
ORDER = {
    1: [(1, 0, 0), (2, 0, 0), (3, 0, 0), (4, 0, 0), (5, 0, 0), (0, 0, 1)],
    2: [
        (1, 0, 0), (1, 1, 0), (2, 0, 0), (2, 1, 0), (3, 0, 0), (3, 1, 0),
        (4, 0, 0), (4, 1, 0), (5, 0, 0), (0, 0, 1), (5, 1, 0), (0, 1, 1),
    ],
}  # fmt: skip
# the up | gate GEMM's columns: units of GU_UNIT gate columns, then the same
# up columns (GU_UNIT: a whole number of Q4_K block rows and of TN), zero past
# the intermediate size; its N in GU_SPLIT chunks, each a whole number of the
# down GEMM's K tiles. The host sums a chunk's K pieces into SiLU(gate) * up
# straight into the down GEMM's A, the GLU buffer [GM / 64][GLU_KT][4608 B]
# (muse_host.c glu_pack), and starts each down K piece once its K tiles are.
GU_UNIT, GU_SPLIT = 224, 5
GU_UNITS = -(-W.I // GU_UNIT)
GLU_KT = W.I // 64
NQKV = 2 * DQ + 2 * W.NKV * W.DH  # q | gate | k | v
# the kernels of gemm/gemm_m<GM>.xclbin (f32_gemm.build_gemm): every GEMM on
# the run-time shape GEMM (one array configuration, a K piece per dispatch,
# its bf16 C summed on the host in f32). (kind, K, N) of each op: N padded to 8 TN
# column groups.
_PAD = 8 * F.TN
RT = {
    "qgkv": ("rt_qkv", W.D, NQKV),
    "o": ("rt_o", DQ, W.D),
    "gu": ("rt_gu", W.D, 2 * GU_UNIT * GU_UNITS),
    "dn": ("rt_dn", W.I, W.D),
}
GEMM_KINDS = [(k, F.RT_KP, -(-n // _PAD) * _PAD, kk) for k, kk, n in RT.values()]


class MusePrefill:
    """The GEMMs (BUILD_DIR/gemm/gemm_m<GM>.xclbin, f32_gemm.F32Gemm) and the
    flash attention (BUILD_DIR/fa, fa_attn.FaAttn), each on its hw context."""

    def __init__(self, build_dir, w, layers=None, threads=HOST_THREADS):
        torch.set_num_threads(threads)
        build_dir = Path(build_dir)
        self.max_len = MAX_LEN
        # the host ops on this prefill's threads (the device build's are fewer)
        (build_dir / "host").mkdir(exist_ok=True)
        H.build(str(build_dir / "host"), threads)
        H.load(str(build_dir / "host"))
        self.fa = FA.FaAttn(build_dir / "fa")
        self.lib = F.host_lib(build_dir)
        gd = build_dir / "gemm"
        ctx = {m: F.gemm_ctx(gd / f"gemm_m{m}.xclbin") for m in GMS}
        # op -> {GM: its GEMM}
        split = {"gu": GU_SPLIT}
        self.gx = {
            op: {
                m: F.RtGemm(ctx[m], k, m, kk, n, self.lib, split.get(op, 1))
                for m in GMS
            }
            for op, (k, kk, n) in RT.items()
        }
        self.g = self.gx["qgkv"][GMS[-1]]
        self.w = w
        self.layers = list(range(W.N_LAYERS)) if layers is None else list(layers)
        self.nt = threads
        inv = 1.0 / W.THETA ** (np.arange(0, W.DH, 2) / W.DH)
        ang = np.arange(MAX_LEN)[:, None] * inv[None]
        self.cs = np.ascontiguousarray(np.cos(ang), np.float32)
        self.sn = np.ascontiguousarray(np.sin(ang), np.float32)
        self.times, self.by_op, self.dev_t = {}, {}, 0.0
        self._load()
        self._buffers()

    # ---- weights and buffers ----

    def _raw(self, L, part, ncb):
        return np.asarray(self.w.raw(self.w.name(L, part))).reshape(
            -1, ncb, D.Q4K_BYTES
        )

    def _load(self):
        g, w = {op: v[GMS[-1]] for op, v in self.gx.items()}, self.w
        ncb_x, ncb_q, ncb_i = W.D // 256, DQ // 256, W.I // 256
        self.p, self.wt = [], []
        for L in self.layers:
            raw = lambda part, n: self._raw(L, part, n)  # noqa: E731
            vec = lambda part: np.ascontiguousarray(  # noqa: E731
                w.vec(L, part), np.float32
            )
            n_in, n_pa, n_pf, n_po = (
                np.ascontiguousarray(v, np.float32) for v in w.norms(L)
            )
            sa, m_ = "self_attn.", "mlp."
            self.p.append(
                dict(
                    n_in=n_in, n_pa=n_pa, n_pf=n_pf, n_po=n_po,
                    qn=vec(sa + "q_norm.weight"), kn=vec(sa + "k_norm.weight"),
                )
            )  # fmt: skip
            qgkv = np.concatenate(
                [raw(sa + f"{n}_proj.weight", ncb_x) for n in ("q", "gate", "k", "v")]
            )
            # the up | gate GEMM's units: GU_UNIT gate rows, then the same up
            # rows (Q4_K block rows of 32; zero blocks past the intermediate)
            ub = GU_UNIT // 32
            gu = np.zeros((GU_UNITS, 2, ub, ncb_x, D.Q4K_BYTES), np.uint8)
            for i, part in enumerate(("gate_proj", "up_proj")):
                rows = raw(m_ + part + ".weight", ncb_x)
                pad = np.zeros((GU_UNITS * ub, ncb_x, D.Q4K_BYTES), np.uint8)
                pad[: len(rows)] = rows
                gu[:, i] = pad.reshape(GU_UNITS, ub, ncb_x, D.Q4K_BYTES)
            gu = gu.reshape(-1, ncb_x, D.Q4K_BYTES)
            self.wt.append(
                dict(
                    qgkv=g["qgkv"].weight(qgkv, W.D, NQKV),
                    o=g["o"].weight(raw(sa + "o_proj.weight", ncb_q), DQ, W.D),
                    gu=g["gu"].weight(gu, W.D, RT["gu"][2]),
                    dn=g["dn"].weight(raw(m_ + "down_proj.weight", ncb_i), W.I, W.D),
                )
            )

    def _buffers(self):
        """The host's rows, the whole prompt's; the GEMMs' (_gemm_bufs)."""
        nq = 2 * DQ + 2 * W.NKV * W.DH
        self.qg = np.zeros((MAX_LEN, nq), bfloat16)
        self.bufs = {}

    def _gemm_bufs(self, m):
        """GEMM m's buffers, made on its first prompt: per half, the A
        buffers (x: the q | gate | k | v GEMM's, o, u: the up | gate GEMM's)
        and C buffers per K piece of each op."""
        if m in self.bufs:
            return self.bufs[m]
        gx = {op: v[m] for op, v in self.gx.items()}
        A = [
            dict(x=gx["qgkv"].a_bufs(1), o=gx["o"].a_bufs(1), u=gx["gu"].a_bufs(1))
            for _ in range(2)
        ]
        # per half the GLU buffer: the down GEMM's A, written by glu_pack
        U = [gx["dn"].bo(m // 64 * GLU_KT * 4608, 0) for _ in range(2)]
        C = [{op: g.c_bufs(len(g.pieces)) for op, g in gx.items()} for _ in range(2)]
        # per half and op, the K pieces' sum so far (_cs)
        acc = [
            {op: np.empty(g.M * g.NP, np.float32) for op, g in gx.items() if op != "gu"}
            for _ in range(2)
        ]
        self.bufs[m] = (A, C, U, acc)
        return self.bufs[m]

    # ---- the GEMM's pieces ----

    def _start(self, op, j, h, A, pieces=None):
        """Runs of op (layer j, half h) on the A buffer A, its K pieces
        (all by default): {piece: run}."""
        g, Wt, C = self.G[op], self.wt[j][op], self.C[h][op]
        pieces = range(len(g.pieces)) if pieces is None else pieces
        return {kp: g.start(A, Wt, C[kp], kp) for kp in pieces}

    def _cs(self, op, runs, t, h):
        """op's K pieces' C buffers (rows [0, t) read), their runs waited:
        while the device still runs a piece, the ones done are summed into
        the half's accumulator (f32, host memory, in piece order), so that
        what is left to sum is short."""
        g, acc = self.G[op], self.acc[h][op]
        kps = sorted(runs)
        folded, pend = False, []
        for i, kp in enumerate(kps):
            t0 = time.perf_counter()
            pend.append(g.wait(runs.pop(kp)))
            self._t("gemm_wait", t0)
            if i + 1 < len(kps) and len(pend) > 1 - folded:
                if not _done(runs[kps[i + 1]][0]):
                    t0 = time.perf_counter()
                    self.lib.psum_fold(
                        acc.ctypes.data, F.ptrs(pend), len(pend), g.M, t,
                        g.gn * 8, int(not folded),
                    )  # fmt: skip
                    self._t("fold", t0)
                    folded, pend = True, []
        return (acc if folded else None), pend

    @staticmethod
    def _srcs(cs):
        """_cs's (accumulator, pieces) as the host functions take them: the
        accumulator (or null), the pieces' addresses, their number."""
        acc, pend = cs
        return (None if acc is None else acc.ctypes.data), F.ptrs(pend), len(pend)

    def _t(self, k, t0):
        self.times[k] = self.times.get(k, 0.0) + time.perf_counter() - t0

    # ---- a prompt ----

    def prefill(self, ids):
        """The prompt's hidden states after the last layer, float32 [n, D]."""
        ids = [int(t) for t in np.asarray(ids).reshape(-1)]
        n = len(ids)
        if n > self.max_len:
            raise ValueError(f"prompt of {n} tokens exceeds max_len {self.max_len}")
        # the embedding's weightless norm
        x = H.rms(np.ascontiguousarray(self.w.embed(ids), np.float32), None, W.EPS)
        x = np.ascontiguousarray(x, np.float32)
        chunks = [(r0, min(CHUNK, n - r0)) for r0 in range(0, n, CHUNK)]
        self.kv = {}
        self._run(x, n, chunks)
        self.n = n
        return x

    # ---- the layers, two halves of the prompt interleaved ----

    def _run(self, x, n, chunks):
        """Every layer, x in place. The prompt's rows go in halves of the
        smallest GM that holds them in two (one half when it fits), each
        through six stages a layer: 0 the input
        norm and the q | gate | k | v GEMM, 1 the q / k norms, RoPE and the
        attention, 2 the output gate and the o GEMM, 3 the post-attention and
        pre-MLP norms and the up | gate GEMM, 4 the GLU and the down GEMM, 5
        the post-MLP norm. The device runs its runs in the order they are
        queued, so the halves' stages go in an order (ORDER) in which every
        wait on the device has the other half's runs queued behind it, the
        two halves' runs of a kernel go back to back (a change of kernel or
        hw context reloads the array, 2-4 ms), and the next layer's first
        half starts before this one's second half ends."""
        gm = next(m for m in GMS if 2 * m >= n)
        self.fa.prepare(n, gm)
        self.G = {op: v[gm] for op, v in self.gx.items()}
        self.g = self.G["qgkv"]
        self.A, self.C, self.U, self.acc = self._gemm_bufs(gm)
        self.packed = {}
        self.rows = [(h * gm, min(gm, n - h * gm)) for h in range(-(-n // gm))]
        self.hchunks = [
            [c for c, (r0, _) in enumerate(chunks) if h0 <= r0 < h0 + gm]
            for h0, _ in self.rows
        ]
        self.chunks, self.pend = chunks, {}
        stages = (
            self._s_qkv,
            self._s_attn,
            self._s_o,
            self._s_gu,
            self._s_dn,
            self._s_post,
        )
        nl = len(self.layers)
        order = ORDER[len(self.rows)]
        for h in range(len(self.rows)):
            self._s_qkv(x, 0, h)
        for j in range(nl):
            for st, h, dj in order:
                if j + dj < nl:
                    stages[st](x, j + dj, h)

    def _rms_pack(self, A, x, t, w, kp=W.D):
        """rms(x[:t]) * w into the A buffers A (one per K piece of kp),
        synced."""
        t0 = time.perf_counter()
        x = np.ascontiguousarray(x)
        dsts = (ctypes.c_void_p * len(A))(*[a[1].ctypes.data for a in A])
        self.lib.rms_pack_a(
            x.ctypes.data, x.shape[1], x.shape[1], t, self.g.M, w.ctypes.data,
            W.EPS, kp, len(A), dsts,
        )  # fmt: skip
        for a in A:
            a[0].sync(F.TO)
        self._t("pack", t0)

    def _s_qkv(self, x, j, h):
        r0, t = self.rows[h]
        A = self.A[h]["x"]
        # packed by the previous layer's _s_post but in the first layer
        if not self.packed.pop(h, False):
            self._rms_pack(A, x[r0 : r0 + t], t, self.p[j]["n_in"])
        self.pend[("qgkv", h)] = self._start("qgkv", j, h, A[0])

    def _s_attn(self, x, j, h):
        """Per chunk of the half, the q | gate | k | v GEMM's output into qg
        and its q, k and v into the attention's operands (qkv_post_fa); then
        the half's attention (its rows' queries: the first half's keys are its
        own, so it runs while the host takes the second)."""
        L = self.layers[j]
        cs = self._cs("qgkv", self.pend.pop(("qgkv", h)), self.rows[h][1], h)
        if h == 0:
            self.kv[j] = ([], [])
        t0 = time.perf_counter()
        R0 = self.rows[h][0]
        for c in self.hchunks[h]:
            r0, tc = self.chunks[c]
            self._qkv_post(j, L, cs, r0 - R0, r0, tc)
        self._t("attn_pre", t0)
        t = self.rows[h][1]
        self.pend[("att", h)] = self.fa.start(h, R0, R0 + t, not W.is_full(L))

    def _s_o(self, x, j, h):
        """The output gate on the attention's output, straight into the o
        GEMM's A."""
        t0 = time.perf_counter()
        self.fa.wait(self.pend.pop(("att", h)))
        self._t("attn_wait", t0)
        Ao, (R0, t) = self.A[h]["o"], self.rows[h]
        dsts = (ctypes.c_void_p * len(Ao))(*[a[1].ctypes.data for a in Ao])
        t0 = time.perf_counter()
        qg = self.qg[R0 : R0 + t]
        self.lib.fa_o_gate_pack(
            self.fa.pa.ctypes.data, self.fa.nb, W.NQ, FA.PA_QMAP, R0, t,
            qg[:, DQ:].ctypes.data, qg.shape[1], 0, DQ, len(Ao), dsts,
        )  # fmt: skip
        for a in Ao:
            a[0].sync(F.TO)
        self._t("attn_post", t0)
        self.pend[("o", h)] = self._start("o", j, h, Ao[0])

    def _s_gu(self, x, j, h):
        """x += rms(o) * w_post (eps 1e-8); then the MLP's A = rms(x) * w_pre
        and the up | gate GEMM's runs, chunk by chunk of N."""
        r0, t = self.rows[h]
        p = self.p[j]
        cs = self._cs("o", self.pend.pop(("o", h)), t, h)
        Au = self.A[h]["u"]
        self._post_add(cs, x[r0 : r0 + t], t, p["n_pa"], Au, p["n_pf"], W.D)
        g, Wt, C = self.G["gu"], self.wt[j]["gu"], self.C[h]["gu"]
        self.pend[("gu", h)] = [
            [g.start(Au[0], Wt, C[kp], kp, ch) for kp in range(len(g.pieces))]
            for ch in range(GU_SPLIT)
        ]

    def _s_dn(self, x, j, h):
        """Per chunk of the up | gate GEMM's N: its K pieces summed into
        SiLU(gate) * up, packed into the GLU buffer (glu_pack); then each
        down K piece queued as soon as its K tiles are there."""
        g, t = self.G["gu"], self.rows[h][1]
        pieces = self.G["dn"].pieces  # (first K tile, K tiles) of each piece
        per = GU_UNITS // GU_SPLIT  # units a chunk
        U = self.U[h]
        dn, ready = {}, 0
        for ch, runs in enumerate(self.pend.pop(("gu", h))):
            t0 = time.perf_counter()
            cs = [g.wait(r) for r in runs]
            self._t("gemm_wait", t0)
            t0 = time.perf_counter()
            self.lib.glu_pack(
                F.ptrs(cs), len(cs), g.M, t, ch * per, (ch + 1) * per, W.I,
                GLU_KT, U[1].ctypes.data,
            )  # fmt: skip
            U[0].sync(F.TO)
            self._t("glu", t0)
            done = min((ch + 1) * per * GU_UNIT, W.I) // 64  # K tiles ready
            while ready < len(pieces) and sum(pieces[ready]) <= done:
                dn.update(self._start("dn", j, h, U, [ready]))
                ready += 1
        assert ready == len(pieces)
        self.pend[("dn", h)] = dn

    def _s_post(self, x, j, h):
        """x += rms(down) * w_post (eps 1e-8), and the next layer's input
        norm packed into its q | gate | k | v GEMM's A (_s_qkv's)."""
        r0, t = self.rows[h]
        cs = self._cs("dn", self.pend.pop(("dn", h)), t, h)
        nxt = j + 1 < len(self.layers)
        self._post_add(
            cs, x[r0 : r0 + t], t, self.p[j]["n_po"],
            *((self.A[h]["x"], self.p[j + 1]["n_in"], W.D) if nxt else ()),
        )  # fmt: skip
        self.packed[h] = nxt

    def _post_add(self, cs, xh, t, w, A=None, wn=None, kp=W.D):
        """xh[:t] += rms(the sum of the K pieces' C buffers cs) * w (eps
        1e-8); with A,
        also rms(xh) * wn packed into A (K pieces of kp; _rms_pack's), synced:
        FastFlowLM's add + norm + pack in one pass over the rows."""
        t0 = time.perf_counter()
        dsts = (ctypes.c_void_p * len(A or ()))(*[a[1].ctypes.data for a in A or ()])
        self.lib.post_add(
            *self._srcs(cs), self.g.M, t, W.D, w.ctypes.data, W.POST_EPS,
            xh.ctypes.data, W.D, None if A is None else wn.ctypes.data, W.EPS,
            self.g.M, kp, len(A or ()), dsts,
        )  # fmt: skip
        for a in A or ():
            a[0].sync(F.TO)
        self._t("host", t0)

    def _qkv_post(self, j, L, cs, rc, r0, t):
        """Rows [r0, r0 + t) (rows rc on of the half's C buffers cs) of the q |
        gate | k | v GEMM summed into qg; their q (normed, roped but on a full
        layer, scaled to log2 units by log2e / sqrt(dh)) and K (likewise) and
        V into the attention's operands, K and V also into the layer's kept
        rows (the decode's history)."""
        DH, p = W.DH, self.p[j]
        nkv = W.NKV * DH
        kb = np.empty((t, nkv), bfloat16)
        vb = np.empty((t, nkv), bfloat16)
        full = W.is_full(L)
        fa = self.fa
        self.lib.qkv_post_fa(
            *self._srcs(cs), self.g.M, rc, r0, t, self.qg.shape[1], W.NQ, W.NKV, 2 * DQ,
            p["qn"].ctypes.data, p["kn"].ctypes.data, W.EPS,
            None if full else self.cs[r0:].ctypes.data,
            None if full else self.sn[r0:].ctypes.data, DH // 2,
            float(np.log2(np.e) / np.sqrt(DH)), fa.nb, fa.qp.ctypes.data,
            fa.kvp.ctypes.data, self.qg[r0:].ctypes.data, self.qg.shape[1],
            kb.ctypes.data, vb.ctypes.data,
        )  # fmt: skip
        self.kv[j][0].append(kb)
        self.kv[j][1].append(vb)


def main():
    """The prefill of a prompt against the CPU reference: the last position's
    logits, by cosine and next token."""
    import argparse
    import os
    import tempfile

    import filelock
    import reference as R

    ap = argparse.ArgumentParser()
    ap.add_argument("build_dir", help="the fused prefill build (fused_build.py)")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--prompt-len", type=int, default=0, help="repeat to N tokens")
    ap.add_argument("--layers", type=int, default=W.N_LAYERS)
    ap.add_argument("--no-ref", action="store_true")
    ap.add_argument("--runs", type=int, default=1)
    args = ap.parse_args()

    w = W.MuseQ4nx()
    ids = w.tokenizer().encode(args.prompt).ids
    if args.prompt_len:
        ids = (ids * (args.prompt_len // len(ids) + 1))[: args.prompt_len]
    layers = list(range(args.layers))
    t0 = time.perf_counter()
    # the device is held from the first context to the last dispatch
    with filelock.FileLock(os.path.join(tempfile.gettempdir(), "npu.lock")):
        pf = MusePrefill(args.build_dir, w, layers)
        print(f"load {time.perf_counter() - t0:.1f} s")
        for _ in range(args.runs):
            pf.times, pf.by_op, pf.dev_t = {}, {}, 0.0
            pf.fa.dev_t = 0.0
            t0 = time.perf_counter()
            x = pf.prefill(ids)
            dt = time.perf_counter() - t0
            ops = {k: round(v, 3) for k, v in sorted(pf.by_op.items())}
            ops["attn"] = round(pf.fa.dev_t, 3)
            tms = {k: round(v, 3) for k, v in sorted(pf.times.items())}
            print(
                f"{len(ids)} tokens: {dt:.3f} s ({len(ids) / dt:.1f} tok/s); "
                f"device {ops}; host {tms}"
            )
        del pf
    if args.no_ref:
        return 0
    ref = R.Reference(w, layers, cache_layers=0)
    fn = torch.from_numpy(np.asarray(w.final_norm(), np.float32))
    got = ref.lm_head(R.rmsnorm(torch.from_numpy(x[-1]), fn))
    want = ref.lm_head(R.rmsnorm(ref.forward(ids, lm=False)[-1], fn))
    cos = torch.nn.functional.cosine_similarity(got, want, dim=0)
    a, b = int(got.argmax()), int(want.argmax())
    print(f"{len(ids)} tokens: logits cos {cos:.5f}; next token {a} vs ref {b}")
    ok = a == b and cos > 0.98
    print("PASS!" if ok else "failed.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

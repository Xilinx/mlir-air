# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Muse Glimmer 1.5 30B prefill: the projections on the f32-accumulating
bfp16 GEMM (f32_gemm.py, the whole prompt as one M), the attention on the
shared fused prefill's attention device (fused_spec.py, its own hw
context), the rest on the host.

A layer: the q | gate | k | v GEMM; q / k norm and RoPE (none on a full
layer) and the attention, a 128-token chunk at a time; the output gate; the
o GEMM; the sandwich norms (post norms eps 1e-8); the up | gate GEMM; the
GLU; the down GEMM. Every GEMM runs as K pieces whose outputs the host sums
in float32, and N pieces; the host works on each piece's output while the
device runs the rest.

prefill(ids) keeps what the decode takes: each layer's K and V.
"""

import ctypes
import sys
import time
import types
from pathlib import Path

import numpy as np
import pyxrt as xrt
import torch
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(HERE.parents[1])
]

import f32_gemm as F  # noqa: E402
import muse_glimmer15_30b_q4nx_weights as W  # noqa: E402
from air_examples.llms.muse_glimmer15_30b_q4nx import fused_spec as S  # noqa: E402
from air_examples.llms.qwen38_27b_q4nx import prefill as Q38  # noqa: E402
from air_examples.llms.shared.fused_prefill import device as D  # noqa: E402
from air_examples.llms.shared.fused_prefill import hostops as H  # noqa: E402
from air_examples.llms.shared.fused_prefill.engine import (  # noqa: E402
    FROM,
    Engine,
)

# Qwen3.8's prefill puts its own directory first on sys.path (its reference.py
# and kernels share this one's module names): this model's goes back in front
sys.path.insert(0, str(HERE))

HOST_THREADS = Q38.HOST_THREADS
_p, _i, _l = ctypes.c_void_p, ctypes.c_int, ctypes.c_long
_poll = F._poll

DQ = W.NQ * W.DH  # q's width
# the longest prompt; a GEMM's shape (gemm/gemm_m<GM>.xclbin) is a half's
# rows GM, a K piece, an N piece. A prompt runs in two halves of the
# smallest GM that holds it.
MAX_LEN, GK, GN = S.max_len, 3328, 3584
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
# the up | gate GEMM: all of K in one run (64 x 64 tiles), NG columns a run of
# [32 gate | 32 up] per 64; its SiLU(gate) * up goes straight into the down
# GEMM's A, the GLU buffer [GM / 64][GLU_KT][4608 B] (f32_gemm "glu")
GKF, NG = W.D, 3072
GLU_KT = W.I // 64
# the kernels of gemm/gemm_m<GM>.xclbin (f32_gemm.build_gemm): q | gate | k |
# v and o, up | gate with the GLU, down on the GLU buffer
GEMM_KINDS = [("plain", GK, GN, 0), ("glu", GKF, NG, GLU_KT), ("dn", GK, GN, GLU_KT)]


class AttnEngine(Engine):
    """The attention device (fused_spec.py), its waits polled."""

    def attn_wait(self, pend):
        run, ch, tag = pend
        t0 = time.perf_counter()
        st = _poll(run.r)
        dt = time.perf_counter() - t0
        self.dev_t += dt
        self.by_op[tag] = self.by_op.get(tag, 0.0) + dt
        if "COMPLETED" not in st:
            raise RuntimeError(f"fused prefill {tag}: {st}")
        if ch.get("shared") is not None:
            # every group's o in one buffer: one sync
            ch["shared"][1].sync(FROM)
        else:
            for p in ch["parts"]:
                p["o"].sync(FROM)
        return ch["parts"]


class MusePrefill:
    """The GEMMs (BUILD_DIR/gemm/gemm_m<GM>.xclbin, f32_gemm.F32Gemm) and the
    attention device (BUILD_DIR/attn, self.at), each on its hw context."""

    def __init__(self, build_dir, w, layers=None, threads=HOST_THREADS):
        torch.set_num_threads(threads)
        build_dir = Path(build_dir)
        self.max_len = MAX_LEN
        # the host ops on this prefill's threads (the device build's are fewer)
        H.build(str(build_dir / "attn"), threads)
        self.at = AttnEngine(build_dir / "attn", S.config(MAX_LEN), MAX_LEN)
        self.lib = F.host_lib(build_dir)
        gd = build_dir / "gemm"
        ctx = {m: F.gemm_ctx(gd / f"gemm_m{m}.xclbin") for m in GMS}
        self.gs = {m: F.F32Gemm(ctx[m], "plain", m, GK, GN, self.lib) for m in GMS}
        self.gglu = {
            m: F.F32Gemm(ctx[m], "glu", m, GKF, NG, self.lib, tn=64) for m in GMS
        }
        self.gdn = {m: F.F32Gemm(ctx[m], "dn", m, GK, GN, self.lib) for m in GMS}
        self.g = self.gs[GMS[-1]]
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
        g, w = self.g, self.w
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
            # a 64-column tile of the up | gate GEMM: 32 gate rows, then the
            # same 32 up rows (a Q4_K block row each)
            gu = np.stack(
                [
                    raw(m_ + "gate_proj.weight", ncb_x),
                    raw(m_ + "up_proj.weight", ncb_x),
                ],
                axis=1,
            ).reshape(-1, ncb_x, D.Q4K_BYTES)
            self.wt.append(
                dict(
                    qgkv=g.weight(qgkv, W.D, 2 * DQ + 2 * W.NKV * W.DH),
                    o=g.weight(raw(sa + "o_proj.weight", ncb_q), DQ, W.D),
                    gu=self.gglu[GMS[-1]].weight(gu, W.D, 2 * W.I),
                    dn=g.weight(raw(m_ + "down_proj.weight", ncb_i), W.I, W.D),
                )
            )
        self.at.attn_setup()
        self.kvb = {
            j: self.at.kv_bo("f" if W.is_full(L) else "s", W.NKV)
            for j, L in enumerate(self.layers)
        }

    def _buffers(self):
        """The host's rows, the whole prompt's; the GEMMs' (_gemm_bufs)."""
        nq = 2 * DQ + 2 * W.NKV * W.DH
        self.qg = np.zeros((MAX_LEN, nq), bfloat16)
        self.bufs = {}

    def _gemm_bufs(self, m):
        """GEMM m's buffers, made on its first prompt: per half, A buffers
        per K piece of each depth (x: the q | gate | k | v and the up | gate
        GEMMs', which a half never needs at once) and C buffers per run of
        each op."""
        if m in self.bufs:
            return self.bufs[m]
        g, gl, w0 = self.gs[m], self.gglu[m], self.wt[0]
        A = [
            dict(x=g.a_bufs(len(w0["qgkv"])), o=g.a_bufs(len(w0["o"])), u=gl.a_bufs(1))
            for _ in range(2)
        ]
        # per half the GLU buffer, as the up | gate runs' C (from their first
        # K tile) and the down K pieces' A (likewise)
        tile = 4608  # a 64 x 64 bfp16 A tile
        U = []
        for _ in range(2):
            n = m // 64 * GLU_KT * tile
            ps, _ = gl.bo(n, 2)
            sub = lambda o: xrt.bo(ps, n - o, o)  # noqa: E731
            U.append(
                dict(
                    ps=ps,
                    glu=[sub(i * NG // 128 * tile) for i in range(len(w0["gu"][0]))],
                    dn=[sub(k * GK // 64 * tile) for k in range(len(w0["dn"]))],
                )
            )
        # the o GEMM's A past the attention's DQ columns stays zero: the
        # output gate writes only its own (o_gate_pack)
        for half in A:
            for a in half["o"]:
                a[1][:] = 0
                a[0].sync(F.TO)
        C = [
            {op: g.c_bufs(len(v) * len(v[0])) for op, v in w0.items() if op != "gu"}
            for _ in range(2)
        ]
        self.bufs[m] = (A, C, U)
        return self.bufs[m]

    # ---- the GEMM's pieces ----

    def _start(self, op, j, h, A, order):
        """Runs of op (layer j, half h) on the A buffers A, in order (an
        iterable of (K piece, N piece)): {(kp, np): run}."""
        Wt, C = self.wt[j][op], self.C[h][op]
        nn = len(Wt[0])
        return {
            (kp, npc): self.g.start(A[kp], Wt[kp][npc], C[kp * nn + npc])
            for kp, npc in order
        }

    def _cs(self, runs, npc, kps):
        """N piece npc's C buffers, its K pieces kps (their runs waited)."""
        t0 = time.perf_counter()
        cs = [self.g.wait(runs.pop((kp, npc))) for kp in kps]
        self._t("gemm_wait", t0)
        return cs

    def _piece(self, runs, npc, kps, t, w, dst, ld):
        """N piece npc's output, the K pieces kps summed in f32, into dst's
        first t rows and w columns (row stride ld): float32, or bf16
        (rounded) for a uint16 / bfloat16 dst."""
        cs = self._cs(runs, npc, kps)
        t0 = time.perf_counter()
        f = self.lib.sum_c_f32 if dst.dtype == np.float32 else self.lib.sum_c_bf16
        f(F.ptrs(cs), len(cs), self.g.NP, t, w, dst.ctypes.data, ld)
        self._t("csum", t0)

    def _t(self, k, t0):
        self.times[k] = self.times.get(k, 0.0) + time.perf_counter() - t0

    # ---- a prompt ----

    def prefill(self, ids):
        """The prompt's hidden states after the last layer, float32 [n, D]."""
        self.at.resume()
        ids = [int(t) for t in np.asarray(ids).reshape(-1)]
        n = len(ids)
        if n > self.max_len:
            raise ValueError(f"prompt of {n} tokens exceeds max_len {self.max_len}")
        # the embedding's weightless norm
        x = H.rms(np.ascontiguousarray(self.w.embed(ids), np.float32), None, W.EPS)
        x = np.ascontiguousarray(x, np.float32)
        chunks = self.at.chunk_rows(n)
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
        self.g, self.gl, self.gd = self.gs[gm], self.gglu[gm], self.gdn[gm]
        self.A, self.C, self.U = self._gemm_bufs(gm)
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

    def _rms_pack(self, A, x, t, w, kp=GK):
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

    def _pack(self, A, x, t):
        t0 = time.perf_counter()
        for kp, a in enumerate(A):
            self.g.pack_a(x, t, a, kp * GK)
        self._t("pack", t0)

    def _rows_out(self, op, j, h, runs, dst, width):
        """op's output for half h into dst's rows (bf16), N piece by piece."""
        r0, t = self.rows[h]
        nk, nn = len(self.wt[j][op]), len(self.wt[j][op][0])
        for npc in range(nn):
            n0 = npc * GN
            w_ = min(GN, width - n0)
            self._piece(runs, npc, range(nk), t, w_, dst[r0:, n0:], dst.shape[1])

    def _all(self, op, j):
        nk, nn = len(self.wt[j][op]), len(self.wt[j][op][0])
        return ((k, n) for n in range(nn) for k in range(nk))

    def _s_qkv(self, x, j, h):
        r0, t = self.rows[h]
        A = self.A[h]["x"]
        # packed by the previous layer's _s_post but in the first layer
        if not self.packed.pop(h, False):
            self._rms_pack(A, x[r0 : r0 + t], t, self.p[j]["n_in"])
        self.pend[("qgkv", h)] = self._start("qgkv", j, h, A, self._all("qgkv", j))

    def _s_attn(self, x, j, h):
        L, kvb = self.layers[j], self.kvb[j]
        self._rows_out(
            "qgkv", j, h, self.pend.pop(("qgkv", h)), self.qg, self.qg.shape[1]
        )
        if h == 0:
            self.kv[j] = ([], [])
        t0 = time.perf_counter()
        # the half's K and V at once, then each chunk's q and attention
        R0, th = self.rows[h]
        self._kv_post(j, L, kvb, R0, th, self.qg[R0 : R0 + th])
        att = []
        for c in self.hchunks[h]:
            r0, tc = self.chunks[c]
            self._qk_post(j, L, kvb, c, r0, tc, self.qg[r0 : r0 + tc])
            att.append(self.at.attn_start(kvb, c, r0, tc))
        self._t("attn_pre", t0)
        self.pend[("att", h)] = att

    def _s_o(self, x, j, h):
        """The output gate, a chunk at a time, straight into the o GEMM's A."""
        Ao, R0 = self.A[h]["o"], self.rows[h][0]
        dsts = (ctypes.c_void_p * len(Ao))(*[a[1].ctypes.data for a in Ao])
        for c, att in zip(self.hchunks[h], self.pend.pop(("att", h))):
            r0, tc = self.chunks[c]
            parts = self.at.attn_wait(att)
            t0 = time.perf_counter()
            ch = att[1]
            if "o_all" in ch:
                # every group's o in one buffer: all heads at once
                parts = [dict(om=ch["o_all"], g=parts[0]["g"])]
            qg = self.qg[r0 : r0 + tc]
            h0 = 0
            for part in parts:
                om = part["om"]
                nh, m, dh = om.shape
                self.lib.o_gate_pack(
                    om.ctypes.data, tc, nh, dh, m, part["g"].lkp, h0,
                    qg[:, DQ:].ctypes.data, qg.shape[1], r0 - R0, GK, dsts,
                )  # fmt: skip
                h0 += nh
            self._t("attn_post", t0)
        for a in Ao:
            a[0].sync(F.TO)
        self.pend[("o", h)] = self._start("o", j, h, Ao, self._all("o", j))

    def _s_gu(self, x, j, h):
        """x += rms(o) * w_post (eps 1e-8); then the MLP's A = rms(x) * w_pre
        and the up | gate GEMM's runs, each writing its SiLU(gate) * up into
        the GLU buffer."""
        r0, t = self.rows[h]
        p = self.p[j]
        runs = self.pend.pop(("o", h))
        nko, nno = len(self.wt[j]["o"]), len(self.wt[j]["o"][0])
        cs = [c for npc in range(nno) for c in self._cs(runs, npc, range(nko))]
        Au = self.A[h]["u"]
        self._post_add(cs, nko, nno, x[r0 : r0 + t], t, p["n_pa"], Au, p["n_pf"], GKF)
        self.pend[("gu", h)] = [
            self.gl.start(Au[0], b, (c, None))
            for b, c in zip(self.wt[j]["gu"][0], self.U[h]["glu"])
        ]

    def _s_dn(self, x, j, h):
        """Each down K piece queued as soon as the up | gate runs that write
        its K tiles of the GLU buffer are done."""
        runs = self.pend.pop(("gu", h))
        nkd, nnd = len(self.wt[j]["dn"]), len(self.wt[j]["dn"][0])
        per, kpt = NG // 128, GK // 64  # GLU K tiles a run writes, a piece reads
        dn, ready = {}, 0
        for i, run in enumerate(runs):
            t0 = time.perf_counter()
            self.gl.wait(run)
            self._t("gemm_wait", t0)
            done = (i + 1) * per
            while ready < nkd and ((ready + 1) * kpt <= done or i == len(runs) - 1):
                for n in range(nnd):
                    dn[(ready, n)] = self.gd.start(
                        (self.U[h]["dn"][ready], None),
                        self.wt[j]["dn"][ready][n],
                        self.C[h]["dn"][ready * nnd + n],
                    )
                ready += 1
        self.pend[("dn", h)] = dn

    def _s_post(self, x, j, h):
        """x += rms(down) * w_post (eps 1e-8), and the next layer's input
        norm packed into its q | gate | k | v GEMM's A (_s_qkv's)."""
        r0, t = self.rows[h]
        runs = self.pend.pop(("dn", h))
        nkd, nnd = len(self.wt[j]["dn"]), len(self.wt[j]["dn"][0])
        cs = [c for npc in range(nnd) for c in self._cs(runs, npc, range(nkd))]
        nxt = j + 1 < len(self.layers)
        self._post_add(
            cs, nkd, nnd, x[r0 : r0 + t], t, self.p[j]["n_po"],
            *((self.A[h]["x"], self.p[j + 1]["n_in"], GK) if nxt else ()),
        )  # fmt: skip
        self.packed[h] = nxt

    def _post_add(self, cs, nk, nn, xh, t, w, A=None, wn=None, kp=GK):
        """xh[:t] += rms(the sum of the C buffers cs) * w (eps 1e-8); with A,
        also rms(xh) * wn packed into A (K pieces of kp; _rms_pack's), synced:
        FastFlowLM's add + norm + pack in one pass over the rows."""
        t0 = time.perf_counter()
        dsts = (ctypes.c_void_p * len(A or ()))(*[a[1].ctypes.data for a in A or ()])
        self.lib.post_add(
            F.ptrs(cs), nk, nn, GN, self.g.NP, t, W.D, w.ctypes.data, W.POST_EPS,
            xh.ctypes.data, W.D, None if A is None else wn.ctypes.data, W.EPS,
            self.g.M, kp, len(A or ()), dsts,
        )  # fmt: skip
        for a in A or ():
            a[0].sync(F.TO)
        self._t("host", t0)

    def _qk_post(self, j, L, kvb, c, r0, t, qg):
        """q (normed, roped but on a full layer) into chunk c's attention q
        buffers."""
        DH, p = W.DH, self.p[j]
        rope = None
        if not W.is_full(L):
            rope = (self.cs[r0 : r0 + t], self.sn[r0 : r0 + t], DH)
        at = self.at
        ch = at.attn_chunk(kvb["op"], c)
        if "q_all" in ch:
            # the groups' q in one buffer, heads in order: all heads at once
            if getattr(self, "q16", None) is None:
                self.q16 = np.zeros((W.NQ, D.M, DH), bfloat16)
            H.head_post(
                qg, t, 0, W.NQ, DH, None, p["qn"], W.EPS, rope, 1.0, self.q16,
                D.M * DH, DH,
            )  # fmt: skip
            if t < D.M:
                self.q16[:, t:] = 0
            H.q_bfp(self.q16, ch["parts"][0]["g"].lkp, ch["q_all"])
        h0 = 0
        for part in ch["parts"] if "q_all" not in ch else ():
            hg = part["hg"]
            qm = at.q_stage(part)
            H.head_post(
                qg, t, h0 * DH, hg, DH, None, p["qn"], W.EPS, rope, 1.0, qm,
                D.M * DH, DH,
            )  # fmt: skip
            if t < D.M:
                qm[:, t:] = 0
            at.q_write(part, qm)
            h0 += hg

    def _kv_post(self, j, L, kvb, r0, t, qg):
        """K (normed, roped but on a full layer) and V of rows [r0, r0 + t)
        into the layer's records and the kept rows."""
        DH, p = W.DH, self.p[j]
        rope = None
        if not W.is_full(L):
            rope = (self.cs[r0 : r0 + t], self.sn[r0 : r0 + t], DH)
        # k and v follow q | gate in the GEMM's output
        nkv, k0 = W.NKV * DH, 2 * DQ
        kb = np.empty((t, nkv), bfloat16)
        vb = np.empty((t, nkv), bfloat16)
        H.head_post(qg, t, k0, W.NKV, DH, None, p["kn"], W.EPS, rope, 1.0, kb, DH, nkv)
        H.head_post(
            qg, t, k0 + nkv, W.NKV, DH, None, None, W.EPS, None, 1.0, vb, DH, nkv
        )
        self.kv[j][0].append(kb)
        self.kv[j][1].append(vb)
        # each group reads its q heads' KV head (kv_bo(op, KV_HEADS))
        self.at.kv_append(kvb, r0, kb.reshape(t, W.NKV, DH), vb.reshape(t, W.NKV, DH))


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
            pf.at.by_op = {}
            t0 = time.perf_counter()
            x = pf.prefill(ids)
            dt = time.perf_counter() - t0
            ops = {
                k: round(v, 3) for k, v in sorted({**pf.by_op, **pf.at.by_op}.items())
            }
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

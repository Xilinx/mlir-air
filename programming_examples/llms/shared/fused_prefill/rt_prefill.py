# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""A dense decoder's prefill on the run-time shape GEMM (rt_gemm.py) and the
bfp16 flash attention (rt_attn.py), each on its own hw context, the rest on
the host (kernels/rt_hostops.c and the model's own host file).

The prompt runs in blocks (rt_attn.blocks), each through every layer before
the next, its attention reading the earlier blocks' keys of the same layer. A
layer of a block, in one or two halves: the q | k | v GEMM (with the output
gate's columns when the model has one); the model's attention_pre hook (the K
pieces' sum, norms, RoPE, into the attention's packed operands); the half's
attention; the model's attention_post hook (into the o GEMM's A); the o
GEMM; the residual add with its norms and the pre-MLP norm in one pass
(post_add); the up | gate GEMM, a chunk of its columns at a time, each
chunk's SiLU(gate) * up (an ungated MLP's gelu(up + bias)) packed into the
down GEMM's A (glu_pack); the down GEMM, a K piece as soon as its columns
are packed; the residual add and the next layer's input norm. The host works on one half while the device runs
the other's. A model with a parallel MLP (RtDesc.parallel, Phi-2's) feeds the
up GEMM the layer's input norm and adds both outputs to the residual.

A model subclasses RtPrefill with its RtDesc (rt_models.py), its host file
if it has steps of its own (one that includes kernels/rt_hostops.c), and:
  layer_weights(L)   Q4_K blocks [rows / 32, K / 256, 4736], or Q4NX (q,
                     scale, min) triples, of "qkv" (q | [gate |] k | v rows),
                     "o", "gate", "up", "down"
  layer_norms(L)     float32 weights "attn" (input), "ffn" (pre-MLP), and
                     "attn_post" / "ffn_post" (on a sublayer's output before
                     the residual add); None where the model has no such norm;
                     optional: "attn_b" (the input norm's bias: a LayerNorm),
                     "o_bias" / "dn_bias" (added to o's / down's output),
                     "up_bias" (an ungated MLP's, before its gelu)
  embed(ids)         float32 [n, d] rows the first layer's norm takes
  windowed(L)        whether layer L takes the sliding window
  attention_pre(j, h, cs, rc, r0, t)  rows [r0, r0 + t) of the q | k | v GEMM
                     (rows rc on of its K pieces cs, _srcs's form) into the
                     attention's operands (self.fa)
  attention_post(j, h, A)  the half's attention output (self.fa.pa) into the
                     o GEMM's A buffer A
and the eps attributes `eps` (the norms') and `post_eps` (the post norms')."""

import ctypes
import time
from pathlib import Path

import numpy as np

from . import hostops as H
from . import rt_attn as FA
from . import rt_gemm as G
from .rt_host import host_lib
from .rt_models import spec, unit_cols

CHUNK = 128  # rows the host prepares at a time (attention_pre)
# a layer's stages (stage, half, layer offset), by the number of halves; the
# first layer's stage 0 goes before (RtPrefill._run)
ORDER = {
    1: [(1, 0, 0), (2, 0, 0), (3, 0, 0), (4, 0, 0), (5, 0, 0), (0, 0, 1)],
    2: [
        (1, 0, 0), (1, 1, 0), (2, 0, 0), (2, 1, 0), (3, 0, 0), (3, 1, 0),
        (4, 0, 0), (4, 1, 0), (5, 0, 0), (0, 0, 1), (5, 1, 0), (0, 1, 1),
    ],
}  # fmt: skip


def build(build_dir, desc, j=4):
    """The prefill's builds: build_dir/gemm (rt_gemm.build, one per half size)
    and build_dir/fa (rt_attn.build, every kernel a prompt takes), j at a
    time; then build_dir/fused_build.done."""
    from concurrent.futures import ProcessPoolExecutor

    sp = spec(desc)
    build_dir = Path(build_dir)
    jobs = [("gemm", (build_dir / "gemm", m, sp.kinds)) for m in desc.gms]
    jobs += [("fa", (build_dir / "fa", desc, *v)) for v in sp.attn]
    jobs += [("elf", (build_dir / f"elf_m{m}", desc, m)) for m in desc.gms]
    with ProcessPoolExecutor(j) as ex:
        for path in ex.map(_build, jobs):
            print("built", path, flush=True)
    (build_dir / "fused_build.done").write_text("\n".join(str(j[1]) for j in jobs))


def bench(pf, prompt, lengths, repeat):
    """Warm prefills of prompt(n) (n token ids) at each of lengths on pf, an
    RtPrefill: one untimed, then `repeat` timed; one line per length in the
    form bench/sweep_prefill.py --fused reads."""
    for n in lengths:
        ids = prompt(n)
        pf.prefill(ids)
        ts = []
        for _ in range(repeat):
            t0 = time.perf_counter()
            pf.prefill(ids)
            ts.append((time.perf_counter() - t0) * 1e3)
        ts.sort()
        print(
            f"[bench] prefill L={n} median {ts[len(ts) // 2]:.1f} ms min {ts[0]:.1f} ms",
            flush=True,
        )


def _build(job):
    kind, args = job
    return {"fa": FA.build, "gemm": G.build, "elf": build_elf}[kind](*args)


def elf_kernels(desc):
    """The attention kernels of each half size gm: {gm: [kernel's tuples]},
    those of every prompt's halves of gm rows (rt_attn.variants' fixed ones)
    and the run-time builds of the continuations' halves that fit gm."""
    out = {m: [] for m in desc.gms}
    for n in range(FA.STEP, FA.padded(desc.max_len) + 1, FA.STEP):
        for r0, r1 in FA.blocks(desc, n):
            gm = FA.half_rows(desc, r1 - r0)
            for v in (v for half in FA.runs(desc, r0, r1, gm) for v in half):
                if v not in out[gm]:
                    out[gm].append(v)
    for v in FA.variants(desc):
        if v[0] == "rt":
            for m in desc.gms:
                if v[1] * 256 <= m and v not in out[m]:
                    out[m].append(v)
    return out


def build_elf(out_dir, desc, m):
    """The prefill's kernels for halves of m rows in one full ELF, out_dir:
    the GEMMs (rt_gemm.elf_texts) and the attention kernels (elf_kernels'),
    each kernel's device kept configured between its dispatches
    (elf_ctx.ElfCtx runs it)."""
    from .build import build_elf as link

    sp = spec(desc)
    out = Path(out_dir)
    split = {"gu": sp.gu_split}
    ops = {kind: (K, N, split.get(op, 1)) for op, (kind, K, N) in sp.rt.items()}
    gemm, gobj = G.elf_texts(out / "gemm", m, sp.kinds, ops)
    attn, aobj = FA.elf_texts(out / "fa", desc, elf_kernels(desc)[m])
    link(
        out,
        gemm + attn,
        [gobj, *aobj],
        {"omit_pingpong": "L2"},
    )
    return out / "prefill.elf"


class RtPrefill:
    """The GEMMs (BUILD_DIR/gemm/gemm_m<GM>.xclbin, rt_gemm.RtGemm) and the
    attention (BUILD_DIR/fa, rt_attn.FaAttn) of a model's RtDesc."""

    def __init__(
        self, build_dir, desc, host_src=None, layers=None, threads=16, idle=False
    ):
        build_dir = Path(build_dir)
        self.desc, self.sp = desc, spec(desc)
        self.max_len = desc.max_len
        # the shared host ops on this prefill's threads, unless a prefill beside
        # this one (a fused prefill's engine) has loaded its own: they are one
        # per process
        if H._lib is None:
            (build_dir / "host").mkdir(exist_ok=True)
            H.build(str(build_dir / "host"), threads)
            H.load(str(build_dir / "host"))
        self.layers = list(range(desc.layers)) if layers is None else list(layers)
        # One full ELF per half size (build_elf), when built: a layer's GEMMs
        # and attention on one hw context, switching devices between them.
        # idle: the hw contexts close after every prefill (a prefill wrapped
        # around this one runs the prompts on kernels of its own). Reopened
        # for every call, an ELF's many kernels cost more than it saves, so
        # such a prefill keeps the GEMM and attention contexts apart.
        elf = {m: build_dir / f"elf_m{m}" for m in desc.gms}
        if not idle and all((d / "elf.json").exists() for d in elf.values()):
            from .elf_ctx import ElfCtx

            dev = G.xrt.device(0)
            self.elf = {m: ElfCtx(dev, d) for m, d in elf.items()}
        else:
            self.elf = None
        self.fa = FA.FaAttn(build_dir / "fa", desc, len(self.layers), self.elf)
        self.lib = host_lib(build_dir, host_src)
        self.ctxs = ctx = self.elf or {
            m: G.gemm_ctx(build_dir / "gemm" / f"gemm_m{m}.xclbin") for m in desc.gms
        }
        self.suspended = False
        split = {"gu": self.sp.gu_split}
        # op -> {GM: its GEMM}
        self.gx = {
            op: {
                m: G.RtGemm(ctx[m], k, m, kk, n, self.lib, split.get(op, 1))
                for m in desc.gms
            }
            for op, (k, kk, n) in self.sp.rt.items()
        }
        self.g = self.gx["qgkv"][desc.gms[-1]]
        self.times, self.dev_t = {}, 0.0
        self.bufs = {}
        # the ids of the last prefill, and the rows of them whose keys and
        # values the K | V buffers hold (prefill's continuation)
        self.ids, self.valid = [], 0

    def suspend(self):
        """Close the hw contexts (the buffers stay): kernels of another
        prefill in this process run slower while they are open."""
        if self.suspended:
            return
        for g in (g for ops in self.gx.values() for g in ops.values()):
            g.kern = None
        for c in self.ctxs.values():
            c.close()
        self.fa.clear()
        self.suspended = True

    def resume(self):
        """Reopen what suspend closed."""
        if not self.suspended:
            return
        for c in self.ctxs.values():
            c.open()
        for g in (g for ops in self.gx.values() for g in ops.values()):
            g.rebind()
        self.suspended = False

    def load(self):
        """Every layer's weights into the GEMMs' B buffers, and its norms."""
        g = {op: v[self.desc.gms[-1]] for op, v in self.gx.items()}
        self.wt, self.norms = [], []
        for L in self.layers:
            q = self.layer_weights(L)
            gu = G.gu_blocks(q.get("gate"), q["up"], self.sp.gu_units)
            self.wt.append(
                dict(
                    qgkv=g["qgkv"].weight(q["qkv"]),
                    o=g["o"].weight(q["o"]),
                    gu=g["gu"].weight(gu),
                    dn=g["dn"].weight(q["down"]),
                )
            )
            self.norms.append(self.layer_norms(L))

    def _gemm_bufs(self, m):
        """GEMM m's buffers, made on its first prompt: per half, the A
        buffers (x: the q | k | v GEMM's, o, u: the up | gate GEMM's), the
        GLU buffer (down's A), C buffers per K piece of each op and the K
        pieces' f32 sums (_cs)."""
        if m in self.bufs:
            return self.bufs[m]
        gx = {op: v[m] for op, v in self.gx.items()}
        A = [
            dict(x=gx["qgkv"].a_bufs(1), o=gx["o"].a_bufs(1), u=gx["gu"].a_bufs(1))
            for _ in range(2)
        ]
        U = [gx["dn"].bo(m // 64 * self.sp.glu_kt * 4608, 0) for _ in range(2)]
        C = [{op: g.c_bufs(len(g.pieces)) for op, g in gx.items()} for _ in range(2)]
        acc = [
            {op: np.empty(g.M * g.NP, np.float32) for op, g in gx.items() if op != "gu"}
            for _ in range(2)
        ]
        self.bufs[m] = (A, C, U, acc)
        return self.bufs[m]

    # ---- the GEMMs' pieces ----

    def _start(self, op, j, h, A, pieces=None):
        """Runs of op (layer j, half h) on the A buffer A, its K pieces
        (all by default): {piece: run}."""
        g, Wt, C = self.G[op], self.wt[j][op], self.C[h][op]
        pieces = range(len(g.pieces)) if pieces is None else pieces
        return {kp: g.start(A, Wt, C[kp], kp) for kp in pieces}

    def _cs(self, op, runs, t, h):
        """op's K pieces' C buffers (rows [0, t) read), their runs waited:
        while the device still runs a piece, the ones done are summed into
        the half's accumulator (f32, in piece order), so that what is left
        to sum is short. (accumulator or None, the pieces not in it)."""
        g, acc = self.G[op], self.acc[h][op]
        kps = sorted(runs)
        folded, pend = False, []
        for i, kp in enumerate(kps):
            t0 = time.perf_counter()
            pend.append(g.wait(runs.pop(kp)))
            self._t("gemm_wait", t0)
            if i + 1 < len(kps) and len(pend) > 1 - folded:
                if not G.done(runs[kps[i + 1]][0]):
                    t0 = time.perf_counter()
                    self.lib.psum_fold(
                        acc.ctypes.data, G.ptrs(pend), len(pend), g.M, t,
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
        return (None if acc is None else acc.ctypes.data), G.ptrs(pend), len(pend)

    def _t(self, k, t0):
        self.times[k] = self.times.get(k, 0.0) + time.perf_counter() - t0

    # ---- a prompt ----

    def prefill(self, ids, past=0):
        """The prompt's hidden states after the last layer, float32 [len(ids)
        - past, d]: those of its rows past on. past: the rows whose keys and
        values every layer's K | V buffer holds already (an earlier prefill's
        of the same first rows, which this one continues). It takes the rows
        the last prefill left that ids still begins with (valid, and their
        ids the same; rows a decode added after it run here), and runs from
        the 64-row block those end in, its earlier rows again (the
        attention's packed operands group a block's rows), as they ran
        before."""
        ids = [int(t) for t in np.asarray(ids).reshape(-1)]
        n = len(ids)
        self.check(n, past)
        start = self.resume_row(ids, past)
        self.valid = start  # until this prefill's rows are in
        x = np.ascontiguousarray(self.embed(ids[start:]), np.float32)
        self.x0 = start  # the position of x's first row
        try:
            for r0, r1 in FA.blocks(self.desc, n, start):
                self._run(x, r0, r1)
        finally:
            # nothing resident while the context idles (elf_ctx)
            for ec in (self.elf or {}).values():
                ec.park()
        self.n = n
        self.ids, self.valid = ids, n
        return x[past - start :]

    def check(self, n, past):
        """Raises if prefill cannot take an n-token prompt that continues past
        rows (before a subclass changes its kept rows)."""
        if n > self.max_len:
            raise ValueError(f"prompt of {n} tokens exceeds max_len {self.max_len}")
        if not 0 <= past < n:
            raise ValueError(f"past {past} of a {n}-token prompt")
        if past and FA.padded(n) > FA.caps(self.desc)[1]:
            raise NotImplementedError(
                f"a continuation to {n} tokens: past the keys the attention's "
                "run-time builds hold"
            )

    def resume_row(self, ids, past):
        """The row a prefill of ids continuing past rows runs from: the first
        of the 64-row block the rows end in that the last prefill left (valid)
        and ids still begins with."""
        held, lim = 0, min(past, self.valid, len(self.ids))
        while held < lim and self.ids[held] == ids[held]:
            held += 1
        return held // 64 * 64

    def _run(self, x, b0, b1):
        """Every layer for block [b0, b1) of the prompt, x in place. Its rows go
        in one or two halves (rt_attn.half_rows), each through six stages a layer: 0 the input norm and the q | k | v GEMM,
        1 attention_pre and the attention, 2 attention_post and the o GEMM, 3
        the post-attention and pre-MLP norms and the up | gate GEMM, 4 the GLU
        and the down GEMM, 5 the post-MLP norm. The device runs its runs in
        the order they are queued, so the halves' stages go in an order
        (ORDER) in which every wait on the device has the other half's runs
        queued behind it, the two halves' runs of a hw context go back to
        back (a change of hw context reloads the array), and the next layer's
        first half starts before this one's second half ends."""
        # the halves run from the q pass b0 is in (rt_attn.halves); their rows
        # are the block's
        gm = FA.half_rows(self.desc, b1 - b0 // 256 * 256)
        hv = FA.halves(b0, b1, gm)
        # one ELF's context open at a time
        for m, ec in (self.elf or {}).items():
            if m != gm:
                ec.close()
        # a continuation's blocks (from a row past 0) on the attention's
        # run-time builds; a prompt's from its first row on its fixed kernels
        self.fa.prepare(b0, b1, gm, rt=self.x0 > 0)
        self.G = {op: v[gm] for op, v in self.gx.items()}
        self.g = self.G["qgkv"]
        self.A, self.C, self.U, self.acc = self._gemm_bufs(gm)
        self.packed = {}
        self.rows = [(max(b0, s), min(b1, e) - max(b0, s)) for s, e in hv]
        # each half's rows in chunks of CHUNK rows from its first
        self.chunks, self.hchunks = [], []
        for h0, t in self.rows:
            c0 = len(self.chunks)
            self.chunks += [
                (r, min(CHUNK, h0 + t - r)) for r in range(h0, h0 + t, CHUNK)
            ]
            self.hchunks.append(list(range(c0, len(self.chunks))))
        self.pend = {}
        stages = (
            self._s_qkv,
            self._s_attn,
            self._s_o,
            self._s_gu,
            self._s_dn,
            self._s_post,
        )
        nl = len(self.layers)
        for h in range(len(self.rows)):
            self._s_qkv(x, 0, h)
        for j in range(nl):
            for st, h, dj in ORDER[len(self.rows)]:
                if j + dj < nl:
                    stages[st](x, j + dj, h)

    def _x(self, x, r0, t):
        """x's rows of positions [r0, r0 + t) (x starts at position x0)."""
        return x[r0 - self.x0 : r0 - self.x0 + t]

    def _rms_pack(self, A, x, t, w, b=None):
        """rms(x[:t]) * w (w None: x itself; with a bias b, LayerNorm) into
        the A buffers A, synced."""
        t0 = time.perf_counter()
        x = np.ascontiguousarray(x)
        dsts = (ctypes.c_void_p * len(A))(*[a[1].ctypes.data for a in A])
        self.lib.rms_pack_a(
            x.ctypes.data, x.shape[1], x.shape[1], t, self.g.M,
            None if w is None else w.ctypes.data,
            None if b is None else b.ctypes.data,
            self.eps, self.desc.d, len(A), dsts,
        )  # fmt: skip
        for a in A:
            a[0].sync(G.TO)
        self._t("pack", t0)

    def _share_input(self, h):
        """With a parallel MLP, the input norm packed for the q | k | v GEMM
        into the up GEMM's A too (both are A of the d columns)."""
        if not self.desc.parallel:
            return
        for a, u in zip(self.A[h]["x"], self.A[h]["u"]):
            np.copyto(u[1], a[1])
            u[0].sync(G.TO)

    def _s_qkv(self, x, j, h):
        r0, t = self.rows[h]
        A = self.A[h]["x"]
        # packed by the previous layer's _s_post but in the first layer
        if not self.packed.pop(h, False):
            nm = self.norms[j]
            self._rms_pack(A, self._x(x, r0, t), t, nm["attn"], nm.get("attn_b"))
            self._share_input(h)
        self.pend[("qgkv", h)] = self._start("qgkv", j, h, A[0])

    def _s_attn(self, x, j, h):
        """attention_pre per chunk of the half, then the half's attention (its
        rows' queries: the first half's keys are its own, so it runs while
        the host takes the second)."""
        cs = self._cs("qgkv", self.pend.pop(("qgkv", h)), self.rows[h][1], h)
        t0 = time.perf_counter()
        R0, t = self.rows[h]
        for c in self.hchunks[h]:
            r0, tc = self.chunks[c]
            self.attention_pre(j, h, cs, r0 - R0, r0, tc)
        self._t("attn_pre", t0)
        windowed = self.windowed(self.layers[j])
        self.pend[("att", h)] = self.fa.start(j, h, R0, R0 + t, windowed)

    def _s_o(self, x, j, h):
        t0 = time.perf_counter()
        self.fa.wait(self.pend.pop(("att", h)))
        self._t("attn_wait", t0)
        Ao = self.A[h]["o"]
        t0 = time.perf_counter()
        self.attention_post(j, h, Ao)
        for a in Ao:
            a[0].sync(G.TO)
        self._t("attn_post", t0)
        self.pend[("o", h)] = self._start("o", j, h, Ao[0])

    def _s_gu(self, x, j, h):
        """x += the o GEMM's output (through the post-attention norm); then
        the MLP's A = rms(x) * w_ffn and the up | gate GEMM's runs, chunk by
        chunk of N."""
        r0, t = self.rows[h]
        nm = self.norms[j]
        cs = self._cs("o", self.pend.pop(("o", h)), t, h)
        Au = self.A[h]["u"]
        if self.desc.parallel:  # Au holds the layer's input norm already
            self._post_add(cs, self._x(x, r0, t), t, None, ob=nm.get("o_bias"))
        else:
            self._post_add(cs, self._x(x, r0, t), t, nm["attn_post"], Au, nm["ffn"])
        g, Wt, C = self.G["gu"], self.wt[j]["gu"], self.C[h]["gu"]
        self.pend[("gu", h)] = [
            [g.start(Au[0], Wt, C[kp], kp, ch) for kp in range(len(g.pieces))]
            for ch in range(self.sp.gu_split)
        ]

    def _s_dn(self, x, j, h):
        """Per chunk of the up | gate GEMM's columns: its K pieces summed into
        SiLU(gate) * up, packed into the GLU buffer (glu_pack); then each
        down K piece queued as soon as its K tiles are there."""
        g, t = self.G["gu"], self.rows[h][1]
        pieces = self.G["dn"].pieces  # (first K tile, K tiles) of each piece
        per = self.sp.gu_units // self.sp.gu_split  # units a chunk
        U = self.U[h]
        icu = unit_cols(self.desc)
        fb = self.norms[j].get("up_bias")
        dn, ready = {}, 0
        for ch, runs in enumerate(self.pend.pop(("gu", h))):
            t0 = time.perf_counter()
            cs = [g.wait(r) for r in runs]
            self._t("gemm_wait", t0)
            t0 = time.perf_counter()
            self.lib.glu_pack(
                G.ptrs(cs), len(cs), g.M, t, icu, ch * per, (ch + 1) * per,
                self.desc.inter, self.sp.glu_kt, U[1].ctypes.data,
                None if fb is None else fb.ctypes.data,
            )  # fmt: skip
            U[0].sync(G.TO)
            self._t("glu", t0)
            done = min((ch + 1) * per * icu, self.desc.inter) // 64
            while ready < len(pieces) and sum(pieces[ready]) <= done:
                dn.update(self._start("dn", j, h, U, [ready]))
                ready += 1
        assert ready == len(pieces)
        self.pend[("dn", h)] = dn

    def _s_post(self, x, j, h):
        """x += the down GEMM's output (through the post-MLP norm), and the
        next layer's input norm packed into its q | k | v GEMM's A
        (_s_qkv's)."""
        r0, t = self.rows[h]
        cs = self._cs("dn", self.pend.pop(("dn", h)), t, h)
        nxt = j + 1 < len(self.layers)
        nn = self.norms[j + 1] if nxt else {}
        self._post_add(
            cs, self._x(x, r0, t), t, self.norms[j]["ffn_post"],
            *((self.A[h]["x"], nn["attn"]) if nxt else ()),
            ob=self.norms[j].get("dn_bias"), bn=nn.get("attn_b"),
        )  # fmt: skip
        if nxt:
            self._share_input(h)
        self.packed[h] = nxt

    def _post_add(self, cs, xh, t, w, A=None, wn=None, ob=None, bn=None):
        """xh[:t] += rms(the sum of the K pieces' C buffers cs, plus the bias
        ob) * w (w None: the sum itself); with A, also rms(xh) * wn (wn None:
        xh; with a bias bn, LayerNorm) packed into A, synced: the add, the
        norms and the pack in one pass over the rows."""
        t0 = time.perf_counter()
        dsts = (ctypes.c_void_p * len(A or ()))(*[a[1].ctypes.data for a in A or ()])
        self.lib.post_add(
            *self._srcs(cs), self.g.M, t, self.desc.d,
            None if w is None else w.ctypes.data, self.post_eps, xh.ctypes.data,
            self.desc.d, None if wn is None else wn.ctypes.data, self.eps,
            self.g.M, self.desc.d, len(A or ()), dsts,
            None if ob is None else ob.ctypes.data,
            None if bn is None else bn.ctypes.data,
        )  # fmt: skip
        for a in A or ():
            a[0].sync(G.TO)
        self._t("host", t0)

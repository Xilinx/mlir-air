# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The prefill of a MoE model with Qwen3-MoE attention on the shared fused
prefill device: MoEPrefill holds everything but the model's router and its
expert slots, which a model's prefill.py gives (Q3CPrefill, HyPrefill).

A layer is its attention over the prompt's 128-token chunks, then the MoE over
every row: the q | k | v GEMM, q / k norm and RoPE on the host, attention, the
o GEMM; the router on the host, then the routed experts on the shared experts
device (experts.py). A prompt of 1025 to 2048 tokens runs each layer's
attention half over the whole prompt in one dispatch of the bfp16 kernel
instead (shared/fused_prefill/attn_o.py).
"""

import time
from pathlib import Path

import numpy as np
import torch
from ml_dtypes import bfloat16

from ..fused_prefill import device as D
from ..fused_prefill import hostops as H
from ..fused_prefill.engine import TO, Engine, built_max_len
from ..fused_prefill.prompt_rows import check_prompt, import_rows, resume_from
from ..fused_prefill.packing import row_groups
from .experts import Experts, prefill_elf

HOST_THREADS = 16
BB = D.Q4K_BYTES


def _first_rows(blocks, rows):
    """The first `rows` rows of a list of row blocks, as a list of blocks."""
    out, r = [], 0
    for b in blocks:
        if r >= rows:
            break
        out.append(b[: rows - r])
        r += len(b)
    return out


class MoEPrefill(Engine):
    """The engine holds the experts in the device's layout of their blocks
    (hostops.q4k_prefill), apart from the decode's WE: every layer's, or with
    `we` "stream" one layer's, laid out before the layer's MoE.

    A model's subclass sets W (its weights module), S (its fused_spec), MB
    (its moe_block), SPEC (the fused_spec's module name) and SLOTS (the
    expert slots a layer holds), and gives layer_experts(L) (a layer's expert
    slots as the decode's WE holds them), router(L) (the router's entries of
    the layer's parameters) and route(p, h) (the rows' expert slots and
    weights, numpy [n, slots a row]; row_gemm gives its router products)."""

    def __init__(self, build_dir, w, layers=None, we=None):
        W, S = self.W, self.S
        H.build(build_dir, HOST_THREADS)
        max_len = built_max_len(build_dir, S.max_len)
        from ..fused_prefill.attn_o import AttnO

        self.w = w
        self.layers = list(range(W.N_LAYERS)) if layers is None else list(layers)
        self.attn_o = AttnO(
            Path(build_dir) / "attn_o_bfp16",
            S.D_MODEL,
            W.NQ,
            W.NKV,
            W.DH,
            W.EPS,
            W.THETA,
            lambda j: (w.norms(self.layers[j])[0], *w.attn(self.layers[j])),
        )
        # the fused prefill device, the routed experts' (built into build_dir/experts by fused_build.py) and the
        # attention kernel in one ELF on one hw_context
        spec = self.SPEC if max_len == S.max_len else f"{self.SPEC}:{max_len}"
        held = 1 if we == "stream" else len(self.layers)
        self.elf = prefill_elf(
            build_dir,
            spec,
            S.D_MODEL,
            S.I,
            held,
            self.SLOTS,
            [self.attn_o.module()],
        )
        self.attn_o.elf = self.elf
        super().__init__(build_dir, S.config(max_len), max_len, elf=self.elf)
        self.xeng = Experts(
            Path(build_dir) / "experts", S.D_MODEL, S.I, HOST_THREADS, elf=self.elf
        )
        inv = 1.0 / W.THETA ** (np.arange(0, W.DH, 2) / W.DH)
        ang = np.arange(self.max_len)[:, None] * inv[None]
        self.cs = np.ascontiguousarray(np.cos(ang), np.float32)
        self.sn = np.ascontiguousarray(np.sin(ang), np.float32)
        self.times = {}
        # the last prompt, and its rows whose K and V the layers' records hold
        self.ids, self.valid = [], 0
        self._load(we)
        # nothing resident while the context idles (elf_ctx)
        self.elf.park()

    def suspend(self):
        """The engines' contexts and the attention kernel's released (weights stay on the device)."""
        super().suspend()
        self.xeng.suspend()
        self.attn_o.suspend()

    def resume(self):
        super().resume()
        self.xeng.resume()

    # ---- weights ----

    def _site(self, name, blocks, k, n):
        self.gemm_site(name, k, n, row_groups(blocks), 3)

    def _raw(self, L, part, ncb):
        return np.asarray(self.w.raw(self.W.name(L, part))).reshape(-1, ncb, BB)

    def _load(self, we):
        w, S = self.w, self.S
        self.p = []
        lb = self.SLOTS * self.xeng.expert_bytes
        self.stream = we == "stream"
        if we not in (None, "stream"):
            raise ValueError(f"we is None or 'stream', not {we!r}")
        held = 1 if self.stream else len(self.layers)
        m = self.we_map = self.xeng.hold(held, self.SLOTS)
        sa = "self_attn."
        ncb_o = S.DQ // D.Q4K_COLS  # column blocks of the o projection
        for j, L in enumerate(self.layers):
            raw = lambda part, n: self._raw(L, part, n)  # noqa: E731
            vec = lambda part: np.ascontiguousarray(  # noqa: E731
                w.vec(L, part), np.float32
            )
            n1, n2 = w.norms(L)
            qkv = np.concatenate(
                [raw(sa + f"{n}_proj.weight", self.MB.NCB_X) for n in "qkv"]
            )
            self._site(f"{j}.qkv", qkv, *S.SHAPES["qkv"])
            self._site(f"{j}.o", raw(sa + "o_proj.weight", ncb_o), *S.SHAPES["o"])
            self.p.append(
                dict(
                    n1=np.asarray(n1, np.float32),
                    n2=np.asarray(n2, np.float32),
                    qn=vec(sa + "q_norm.weight"),
                    kn=vec(sa + "k_norm.weight"),
                    **self.router(L),
                )
            )
            if not self.stream:
                self.xeng.pack(self.layer_experts(L), m[j * lb : (j + 1) * lb])
        if not self.stream:
            self.xeng.we_bo.sync(TO)
        self.attn_setup()
        self.kvb = {j: self.kv_bo("a") for j in range(len(self.layers))}
        self.warm("0.qkv")

    # ---- a prompt ----

    def _t(self, k, t0):
        self.times[k] = self.times.get(k, 0.0) + time.perf_counter() - t0

    def prefill(self, ids, past=0):
        """The prompt's hidden states after the last layer, float32 [len(ids)
        - past, D]: those of its rows past on. past: the rows an earlier
        prefill of the same first rows left in the layers' K | V records,
        which this one continues. It takes the rows the last prefill left
        that ids still begins with, and runs from the 128-row chunk those end
        in, its earlier rows again, so every chunk runs as in a prefill of
        the whole prompt. A continuation runs every layer's attention on the
        chunks."""
        try:
            return self._prefill(ids, past)
        finally:
            self.elf.park()  # nothing resident while the context idles (elf_ctx)

    def _prefill(self, ids, past):
        self.resume()
        ids = [int(t) for t in np.asarray(ids).reshape(-1)]
        n = len(ids)
        check_prompt(n, past, self.max_len)
        start = resume_from(self.ids, self.valid, ids, past, D.M)
        if start:
            self._keep(start)
        else:
            self.kv = {j: ([], []) for j in range(len(self.layers))}
        self.valid = start  # until this prefill's rows are in
        x = np.ascontiguousarray(self.w.embed(ids[start:]), np.float32)
        self.x0 = start  # the row of x's first row
        chunks = self.chunk_rows(n, start)
        whole = not past and self.attn_o.bucket(n) is not None
        for j in range(len(self.layers)):
            if whole:  # the attention half over the whole prompt in one dispatch
                t0 = time.perf_counter()
                x += self.attn_o.run(j, x)
                self.kv[j] = None  # attn_o.kv(j)
                self._t("attn_o", t0)
                self._moe(j, x, None, chunks)
            else:
                self._moe(j, x, self._attn_all(j, x, chunks), chunks)
        self.n = n
        # after attn_o, _keep puts the rows a continuation takes into the records
        self.ids, self.valid = ids, n
        return x[past - start :]

    def _keep(self, rows):
        """The layers' K | V records and kept K and V rows: the first `rows`
        rows of the last prompt's (an attn_o prompt's go into the records
        here, the first time a prompt continues it)."""
        nkv, dh = self.S.KV_HEADS, self.S.DH
        for j in range(len(self.layers)):
            if not rows:
                self.kv[j] = ([], [])
            elif self.kv[j] is None:
                k, v = (a[:rows] for a in self.attn_o.kv(j))
                shape = (rows, nkv, dh)
                self.kv_append(self.kvb[j], 0, k.reshape(shape), v.reshape(shape))
                self.kv[j] = ([k], [v])
            else:
                self.kv[j] = tuple(_first_rows(b, rows) for b in self.kv[j])

    def continues_from(self, ids, past):
        """past, when the prompt ids, whose first past tokens continue the
        context, runs as a continuation: this prefill still has some of those
        rows. Otherwise 0, a whole prompt."""
        ids = [int(t) for t in np.asarray(ids).reshape(-1)]
        return past if past and resume_from(self.ids, self.valid, ids, past, D.M) else 0

    def forget(self):
        """The context moves on without this prefill's rows (another prefill
        ran the prompt)."""
        self.valid = 0

    def import_kv(self, ids, read):
        """Takes the keys and values of ids's rows (the tokens of the decode's
        KV rows) that this prefill did not leave, from the decode: rows from
        the 128-row chunk the kept ones end in, read(r0, r1) giving every
        layer's K and V [r1 - r0, NKV * DH] bf16 as the decode holds them
        (KVRows.kv_rows). Raises, before the kept rows change, when ids is
        longer than max_len."""
        ids = [int(t) for t in ids]
        rows = import_rows(self.ids, self.valid, ids, self.max_len, D.M)
        if rows is None:
            return
        r0, n = rows
        self._keep(r0)
        self.valid = r0  # until the decode's rows are in
        keys, values = read(r0, n)
        shape = (n - r0, self.S.KV_HEADS, self.S.DH)
        for j in range(len(self.layers)):
            k = np.asarray(keys[j], bfloat16)
            v = np.asarray(values[j], bfloat16)
            self.kv_append(self.kvb[j], r0, k.reshape(shape), v.reshape(shape))
            self.kv[j][0].append(k)
            self.kv[j][1].append(v)
        self.ids, self.valid = ids, n

    def kv_rows(self):
        """Per layer (K, V) [n, NKV * DH]: K normed and roped, V raw; one
        layer's rows joined at a time."""
        for j in range(len(self.layers)):
            if self.kv[j] is None:
                yield self.attn_o.kv(j)
            else:
                yield np.concatenate(self.kv[j][0]), np.concatenate(self.kv[j][1])

    def _attn_all(self, j, x, chunks):
        """Chunk r0 // M of the prompt is the one chunk_rows gave rows [r0, r0
        + t) in a prefill of the whole prompt: the same buffers and pairs."""
        S, x0 = self.S, self.x0
        kvb = self.kvb[j]
        t0 = time.perf_counter()
        for r0, t in chunks:
            a = self.a_chunk(S.D_MODEL, r0 // D.M)
            xc = x[r0 - x0 : r0 - x0 + t]
            H.rms_tile(xc, self.p[j]["n1"], self.W.EPS, a[1], D.TM, D.TK)
            a[0].sync(TO)
        self._t("host", t0)
        pq = [self.gemm_start(f"{j}.qkv", r0 // D.M) for r0, _ in chunks]
        att = []
        for i, (r0, t) in enumerate(chunks):
            qkv = self.gemm_wait(pq[i], t)
            t0 = time.perf_counter()
            self._qk_post(j, kvb, r0 // D.M, r0, t, qkv)
            self._t("attn_pre", t0)
            att.append(self.attn_start(kvb, r0 // D.M, r0, t))
        pend = []
        for i, (r0, t) in enumerate(chunks):
            parts = self.attn_wait(att[i])
            t0 = time.perf_counter()
            a = self.a_chunk(S.DQ, r0 // D.M)
            h0 = 0
            for p in parts:
                self.o_read(p, t, h0, S.DQ, a[1])
                h0 += p["hg"]
            a[0].sync(TO)
            pend.append(self.gemm_start(f"{j}.o", r0 // D.M))
            self._t("attn_post", t0)
        return pend

    def _qk_post(self, j, kvb, c, r0, t, qkv):
        """q (normed, roped) into chunk c's attention q buffers; K (normed,
        roped) and V into the layer's records and the kept rows."""
        S, eps = self.S, self.W.EPS
        DQ, DH, p = S.DQ, S.DH, self.p[j]
        rope = (self.cs[r0 : r0 + t], self.sn[r0 : r0 + t], DH)
        ch = self.attn_chunk(kvb["op"], c)
        h0 = 0
        for part in ch["parts"]:
            hg = part["hg"]
            qm = self.q_stage(part)
            H.head_post(
                qkv, t, h0 * DH, hg, DH, None, p["qn"], eps, rope, 1.0, qm,
                D.M * DH, DH,
            )  # fmt: skip
            if t < D.M:
                qm[:, t:] = 0
            self.q_write(part, qm)
            h0 += hg
        nkv = S.KV_HEADS * DH
        kb = np.empty((t, nkv), bfloat16)
        vb = np.empty((t, nkv), bfloat16)
        H.head_post(
            qkv, t, DQ, S.KV_HEADS, DH, None, p["kn"], eps, rope, 1.0, kb,
            DH, nkv,
        )  # fmt: skip
        H.head_post(
            qkv, t, DQ + nkv, S.KV_HEADS, DH, None, None, eps, None, 1.0,
            vb, DH, nkv,
        )  # fmt: skip
        self.kv[j][0].append(kb)
        self.kv[j][1].append(vb)
        h0 = 0
        for part in kvb["parts"]:
            g = self.cfg.attn[part["a"]]
            b0, rec = r0 // g.lkp, self.kv_rec(g)
            nblk = part["m"].shape[1]
            nb = -(-t // g.lkp)
            for h in range(g.kv_heads):
                self.kv_write(kb, vb, (h0 + h) * DH, t, g, part["m"][h, b0])
                part["bo"].sync(TO, nb * rec * 2, (h * nblk + b0) * rec * 2)
            h0 += g.kv_heads

    # ---- MoE ----

    def _moe(self, j, x, pend, chunks):
        """The attention's residual add (of pend's o GEMMs; none when it is done), then the MoE, in place on x."""
        eps = self.W.EPS
        for i, (r0, t) in enumerate(chunks if pend else []):
            o = self.gemm_wait(pend[i], t)
            t0 = time.perf_counter()
            xc = x[r0 - self.x0 : r0 - self.x0 + t]
            H.add_rms_tile(xc, o, t, None, eps, None, None, D.TM, D.TK)
            self._t("host", t0)
        t0 = time.perf_counter()
        if self.stream:
            lb = self.SLOTS * self.xeng.expert_bytes
            self.xeng.pack(self.layer_experts(self.layers[j]), self.we_map[:lb])
            self.xeng.we_bo.sync(TO, lb, 0)
        self._t("stream", t0)
        t0 = time.perf_counter()
        p = self.p[j]
        h = H.round_bf16(H.rms(x, p["n2"], eps))
        top_i, top_v = self.route(p, h)
        self._t("router", t0)
        x += self._experts(j, h, top_i, top_v)

    @staticmethod
    def row_gemm(h, w):
        """h @ w (torch), each row's product the one it has in any batch. A
        CPU BLAS product of a few rows can take other kernels than a larger
        one's, so a batch of fewer than 32 rows gets zero rows to 32: a
        continuation's few rows then route as in the whole prompt."""
        t = torch.from_numpy(h)
        if len(h) >= 32:
            return t @ w
        return (torch.cat([t, t.new_zeros(32 - len(h), t.shape[1])]) @ w)[: len(h)]

    def _experts(self, j, h, top_i, top_v):
        """The routed experts' weighted sum of h [n, D], on the experts device."""
        t0 = time.perf_counter()
        out = self.xeng.run(h, top_i, top_v, 0 if self.stream else j)
        self._t("experts", t0)
        return out

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Qwen4-35B-A3B prefill on the shared fused prefill device (fused_spec.py),
as FastFlowLM's prefill (qwen4_moe_prefill.cpp): the matrix products on the
NPU, the rest on the host.

The model is reference.py's: this class overrides its projections (the
hyper-connection mixers' down and up, the GDN and attention input and output
projections, the shared expert) with the device's row-split GEMM
(device._gemm_rs) on four 128-row chunks per dispatch, reading their Q8_0
weights natively (packing.rs_pack_q8). The host keeps the hyper-connection
mix (q4_host.c), the n-gram block (its key and value products too, as FLM),
the conv, delta rule and gated norm (Qwen3.5's host C, kernels/q4_host.c, as
Qwen3.6's prefill), the indexer and the router, and the attention core
(kernels/attn_host.c, as FastFlowLM's attn_dense / attn_sparse: the device's
32 cores are all GEMM). The routed experts (Q4_K) run as FastFlowLM's
(RSEngine.experts): their blocks laid out for the device in a WE buffer,
every layer's; per layer one run through the up | gate GEMM for every
expert's rows, the GLU on the host, one run through the down GEMM.

forward(ids) leaves what the decode takes (Q4Decoder.seed): per attention
layer K and V and the indexer's raw keys, per GDN layer the conv history and
the state, the n-gram block's tokens and history.
"""

import ctypes
import math
import threading
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(HERE.parents[1])
]

import qwen4_35b_a3b_q4nx_weights as W  # noqa: E402
from air_examples.llms.qwen4_35b_a3b_q4nx import fused_spec as S  # noqa: E402
from air_examples.llms.shared.fused_prefill import device as D  # noqa: E402
from air_examples.llms.shared.fused_prefill import hostops as HO  # noqa: E402
from air_examples.llms.shared.fused_prefill import packing as PK  # noqa: E402
from air_examples.llms.shared.fused_prefill.engine import (
    TO,
    RSEngine,
    built_max_len,
)  # noqa: E402
from qwen4_35b_a3b_q4nx_decode import (
    RG_GU,
    NCB_X,
    G_EXP,
    expert_units,
)  # noqa: E402
from reference import Reference, rmsnorm, rope, t  # noqa: E402

HOST_THREADS = 16
HOST_C = HERE / "kernels" / "q4_host.c"
ATTN_C = HERE / "kernels" / "attn_host.c"  # HOST_C includes it
Q35_HOST_C = (
    HERE.parent / "qwen35_0_8b_q4nx" / "kernels" / "q35_host.c"
)  # HOST_C's body
_p, _i = ctypes.c_void_p, ctypes.c_int
GROUP = 4 * D.Q4K_PF_BYTES  # one column block of a 128-row group, laid out
GU, DN = "gu", "down"


def glu_units(units):
    """expert_units with the gate | up row groups laid out for the device's
    GLU drain (gemm_rs.cc rs_glu): each 64-row panel (two 32-row Q4_K
    blocks, a core pair's halves) is 32 channels' up then their gate, panel p
    channels 32 p .. 32 p + 31. Up / gate group pairs (2 s, 2 s + 1) hold
    blocks u_s[0..3], g_s[0..3]; they become [u0 g0 u1 g1], [u2 g2 u3 g3]."""
    units = np.array(units)
    E, nb = units.shape[0], RG_GU * NCB_X
    gu = units[:, :nb].reshape(E, RG_GU // 2, 2, NCB_X, 2, 2, *units.shape[2:][1:])
    # [e, s, up/gate, column block, h, i, unit] -> [e, s, h, column block, i, up/gate]
    units[:, :nb] = gu.transpose(0, 1, 4, 3, 5, 2, 6).reshape(units[:, :nb].shape)
    return units


class Qwen4Prefill(Reference):
    def __init__(self, build_dir, w, layers=None):
        super().__init__(w, layers)
        HO.build(build_dir, HOST_THREADS)
        so = Path(build_dir) / "libq4host.so"
        HO.build_lib(HOST_C, so, HOST_THREADS, [Q35_HOST_C, ATTN_C])
        self.q = ctypes.CDLL(str(so))
        self.q.gdn_chunk_z.argtypes = [_p, _i, _p, _i, _p, _i, _i] + [_p] * 9 + [_i]
        self.q.hc_norm_rows.argtypes = [_p] * 5 + [_i, ctypes.c_float, _i]
        self.q.hc_mix_rows.argtypes = [_p] * 3 + [_i, _i]
        self.q.hc_combine_rows.argtypes = [_p] * 3 + [_i, _i]
        self.q.hc_mix_tiles.argtypes = [_p, _p] + [_i] * 5 + [_p, _i, _i]
        self.q.router_logits.argtypes = [_p, _i, _i, _p, _i, _p, _i]
        self.q.attn_prefill.argtypes = [_p, _i, _p, _i, _p, _p] + [_i] * 4
        self.q.attn_prefill.argtypes += [_p, _p, _p, _i, _i]
        self.q.idx_select.argtypes = [_p] + [_i] * 5 + [_p, _p, _i]
        max_len = built_max_len(build_dir, S.max_len)
        self.eng = RSEngine(build_dir, S.config(max_len), max_len)
        self.max_len = max_len
        self.bufs = {}
        self._ple = None
        t0 = time.time()
        we = self.eng.hold_experts(
            len(self.layers), W.N_EXPERTS, G_EXP * GROUP, S.SHAPES[DN]
        )
        lb = W.N_EXPERTS * G_EXP * GROUP
        for j, l in enumerate(self.layers):
            self._load(l)
            HO.q4k_prefill(glu_units(expert_units(w, l)), out=we[j * lb : (j + 1) * lb])
        self.eng.we_bo.sync(TO)
        self.j = {l: j for j, l in enumerate(self.layers)}
        self.load_s = time.time() - t0

    # ---- weights ----

    def _site(self, name, shape, parts, ds=1.0):
        """A Q8 site from the stacked matrices `parts` (tensor names)."""
        w = self.w
        q, sc = zip(*(w.q8(p, *self._rk(p)) for p in parts))
        q, sc = np.concatenate(q), np.concatenate(sc)
        k, n = S.SHAPES[shape]
        assert q.shape == (n, k), (name, q.shape, k, n)
        self.eng.gemm_site(
            name, k, n, PK.rs_pack_q8(q, sc * ds, self.eng.cfg.gnc), D.FMT_Q8
        )

    def _rk(self, name):
        nbi, nbj, _ = self.w.shape(name)
        return nbi * 32, nbj * 256

    def _load(self, l):
        nm = lambda p: self.w.name(l, p)  # noqa: E731
        for m in ("hc_attn", "hc_ffn"):
            self._site(f"{l}.{m}.down", "hc_down", [nm(f"{m}.down.weight")])
            self._site(f"{l}.{m}.up", "hc_up", [nm(f"{m}.up.weight")])
        if W.is_attention(l):
            sa = "self_attn."
            self._site(
                f"{l}.in", "attn_in", [nm(sa + n + "_proj.weight") for n in "qkv"]
            )
            self._site(f"{l}.out", "out", [nm(sa + "o_proj.weight")])
        else:
            la = "linear_attn."
            self._site(
                f"{l}.in",
                "gdn_in",
                [nm(la + "qkv_proj.weight"), nm("self_attn.gate_proj.weight")],
            )
            self._site(f"{l}.out", "out", [nm(la + "ssm_out_proj.weight")])
        mp = "mlp.share_"
        self._site(
            f"{l}.sgu",
            "sgu",
            [nm(mp + "gate_exps_proj.weight"), nm(mp + "up_exps_proj.weight")],
        )
        self._site(f"{l}.sdn", "sdn", [nm(mp + "down_exps_proj.weight")])

    # ---- the device's GEMMs ----

    def _mm(self, site, x, bf16=False):
        """x [n, k] (float32 torch) through Q8 site `site`: float32 torch
        [n, out], or with bf16 the device's bf16 rows (uint16 numpy)."""
        return self._mm_finish(self._mm_start(site, x), bf16)

    def _mm_start(self, site, x):
        """Queue site's GEMM on x, every 128-row chunk before any is waited
        on, four chunks sharing a weight read (RSEngine.gemm_start)."""
        e = self.eng
        x = np.ascontiguousarray(x.numpy(), np.float32)
        s = e.sites[site]
        chunks = e.chunk_rows(x.shape[0])
        pend = []
        for c, (r0, rows) in enumerate(chunks):
            a = e.a_chunk(s["k"], c)
            HO.tile_a_rows(x, np.arange(r0, r0 + rows), a[1], D.TM, D.TK)
            a[0].sync(TO)
            pend.append(e.gemm_start(site, c))
        return s, chunks, pend

    def _mm_finish(self, started, bf16=False):
        # the device's tiles untiled straight into the rows (RSEngine.gemm_wait)
        s, chunks, pend = started
        L = chunks[-1][0] + chunks[-1][1]
        out = np.empty((L, s["n"]), np.uint16 if bf16 else np.float32)
        for c, (r0, rows) in enumerate(chunks):
            self.eng.gemm_wait(pend[c], rows, out[r0 : r0 + rows])
        return out if bf16 else t(out)

    # ---- hyper-connections: the host C (q4_host.c), the GEMMs on the device

    def _buf(self, name, rows, width):
        """A float32 [rows, width] scratch array, kept for the next call."""
        k = (name, rows, width)
        if k not in self.bufs:
            self.bufs[k] = np.empty((rows, width), np.float32)
        return self.bufs[k]

    def mix(self, m, res, key=None):
        """The mixer, a 128-row chunk at a time through each phase, so the
        host's norm, SiLU and mix of one chunk group overlap the device's
        down and up GEMMs of the others: norm (q4_host.c) and tile a chunk,
        queue its down; SiLU and tile each down's rows, queue the up; mix each
        up's rows."""
        if key is None:  # the head mixer
            return Reference.mix(self, m, res, key)
        norm, _, _, inject = m
        e = self.eng
        f = lambda v: np.ascontiguousarray(v.numpy(), np.float32)  # noqa: E731
        r, L = f(res), res.shape[0]
        nw = f(norm)
        injw = None if inject is None else f(inject)
        # cached per row count (fresh pages of a large array cost a zero-fill
        # each call); x and inj outlive the call (the sublayer, the combine),
        # one pair per mixer
        xn, lo = (self._buf(n, L, w) for n, w in (("xn", W.HC * W.D), ("lo", S.RANK)))
        x, inj = self._buf(f"x.{key[1]}", L, W.D), self._buf(f"inj.{key[1]}", L, W.HC)
        dn, up = f"{key[0]}.{key[1]}.down", f"{key[0]}.{key[1]}.up"
        chunks = e.chunk_rows(L)
        pend = []
        for c, (r0, nr) in enumerate(chunks):
            self.q.hc_norm_rows(
                r[r0:].ctypes.data,
                nw.ctypes.data,
                None if injw is None else injw.ctypes.data,
                xn[r0:].ctypes.data,
                inj[r0:].ctypes.data,
                nr,
                W.EPS,
                HOST_THREADS,
            )
            a = e.a_chunk(e.sites[dn]["k"], c)
            HO.tile_a_rows(xn, np.arange(r0, r0 + nr), a[1], D.TM, D.TK)
            a[0].sync(TO)
            pend.append(e.gemm_start(dn, c))
        for c, (r0, nr) in enumerate(chunks):
            v = e.gemm_wait(pend[c], nr, lo[r0 : r0 + nr])
            v /= W.HC
            v *= 1.0 / (1.0 + np.exp(-v))  # SiLU
            a = e.a_chunk(e.sites[up]["k"], c)
            HO.tile_a_rows(lo, np.arange(r0, r0 + nr), a[1], D.TM, D.TK)
            a[0].sync(TO)
            pend[c] = e.gemm_start(up, c)
        for c, (r0, nr) in enumerate(chunks):
            # the gate straight from the device's tiles (q4_host.c hc_mix_tiles)
            tiles, rounds, mg, slot = e.gemm_wait_tiles(pend[c])
            self.q.hc_mix_tiles(
                xn[r0:].ctypes.data,
                tiles.ctypes.data,
                tiles.shape[0],
                rounds,
                mg,
                D.HR,
                slot,
                x[r0:].ctypes.data,
                nr,
                HOST_THREADS,
            )
        return t(x), (None if inject is None else t(inj))

    def forward(self, ids, collect=None, lm=True):
        """Reference.forward, with the n-gram block's key and value products
        (they read only the tokens) on a side thread from the start, as
        FastFlowLM's prefill does, so they run under the layers before it."""
        self._ple = None
        if W.PLE_LAYER in self.layers:
            toks, p0, L = self.tokens + list(ids), self.pos, len(ids)
            key_w, value_w = self.weights(W.PLE_LAYER)["ple"][:2]
            box = {}

            def products():
                emb = t(self.w.ngram.embed(toks, p0, L))
                box["kv"] = (emb @ key_w.T, emb @ value_w.T)

            th = threading.Thread(target=products)
            th.start()
            self._ple = (th, box)
        try:
            return Reference.forward(self, ids, collect, lm)
        finally:
            if self._ple is not None:
                self._ple[0].join()
            self._ple = None

    def ple_kv(self, l, L):
        if self._ple is None:
            return Reference.ple_kv(self, l, L)
        th, box = self._ple
        th.join()
        return box["kv"]

    def layer(self, l, res, collect=None):
        res = Reference.layer(self, l, res, collect)
        if collect is not None:  # combine works in place on later layers' res
            collect[l]["out"] = res.clone()
        return res

    def combine(self, res, out, inj):
        # in place: the layer replaces res with the result (reference.layer)
        r = res.numpy()
        assert r.dtype == np.float32 and r.flags.c_contiguous and r.flags.writeable
        o = np.ascontiguousarray(out.numpy(), np.float32)
        i = np.ascontiguousarray(inj.numpy(), np.float32)
        self.q.hc_combine_rows(
            r.ctypes.data, o.ctypes.data, i.ctypes.data, r.shape[0], HOST_THREADS
        )
        return t(r)

    def hc_down(self, key, m, xn):
        return (
            Reference.hc_down(self, key, m, xn)
            if key is None
            else self._mm(f"{key[0]}.{key[1]}.down", xn)
        )

    def hc_up(self, key, m, lo):
        return (
            Reference.hc_up(self, key, m, lo)
            if key is None
            else self._mm(f"{key[0]}.{key[1]}.up", lo)
        )

    def gdn_in(self, l, x):
        y = self._mm(f"{l}.in", x)
        al_w, be_w = self.weights(l)["mix"][3:5]  # the host's, as FLM's prefill
        return y[:, : W.QKV], y[:, W.QKV :], x @ al_w.T, x @ be_w.T

    def gdn(self, l, x):
        """The Gated DeltaNet mixer, a 128-row chunk at a time through the
        input GEMM, the host C's conv, delta rule and gated norm (bf16 rows
        in, as Qwen3.6's prefill) and the output GEMM: every chunk's input
        GEMM is queued first, and each chunk's output GEMM as soon as the
        host is through it, so the device's GEMMs of some chunks run under
        the host's work on others (FastFlowLM's prefill splits it in two
        halves for the same overlap)."""
        e = self.eng
        conv_w, norm_w, a, dt = (
            np.ascontiguousarray(v.numpy(), np.float32)
            for v in self.weights(l)["mix"][5:]
        )
        conv_w = np.ascontiguousarray(conv_w.T)  # [taps, QKV]
        si, so = e.sites[f"{l}.in"], e.sites[f"{l}.out"]
        xs = np.ascontiguousarray(x.numpy(), np.float32)
        L, nz = xs.shape[0], W.NVH * W.DV
        chunks = e.chunk_rows(L)
        pend = []
        for c, (r0, nr) in enumerate(chunks):
            ac = e.a_chunk(si["k"], c)
            HO.tile_a_rows(xs, np.arange(r0, r0 + nr), ac[1], D.TM, D.TK)
            ac[0].sync(TO)
            pend.append(e.gemm_start(f"{l}.in", c))
        # alpha and beta are the host's, as FLM's prefill
        al_w, be_w = self.weights(l)["mix"][3:5]
        al, be = x @ al_w.T, x @ be_w.T
        ba = np.ascontiguousarray(torch.cat([be, al], 1).numpy().astype(bfloat16))
        ba = ba.view(np.uint16)
        hist = np.ascontiguousarray(
            self.conv.get(l, torch.zeros(W.CONV - 1, W.QKV)).numpy(), np.float32
        )
        st = np.ascontiguousarray(
            self.state.get(l, torch.zeros(W.NVH, W.DK, W.DV)).numpy(), np.float32
        )
        u = np.empty((128 + W.CONV - 1, W.QKV), np.float32)
        y = np.empty((128, W.QKV), np.float32)
        # qkv and z as the device's bf16 rows [L, QKV + nz]; the mixer's rows
        lz = np.empty((L, si["n"]), np.uint16)
        ld = si["n"]
        out = np.empty((L, nz), np.float32)
        po = []
        for c, (r0, nr) in enumerate(chunks):
            e.gemm_wait(pend[c], nr, lz[r0 : r0 + nr])
            self.q.gdn_chunk_z(
                lz[r0:].ctypes.data,
                ld,
                lz[r0:, W.QKV :].ctypes.data,
                ld,
                ba[r0:].ctypes.data,
                2 * W.NVH,
                nr,
                hist.ctypes.data,
                conv_w.ctypes.data,
                a.ctypes.data,
                dt.ctypes.data,
                norm_w.ctypes.data,
                st.ctypes.data,
                u.ctypes.data,
                y.ctypes.data,
                out[r0:].ctypes.data,
                HOST_THREADS,
            )
            ac = e.a_chunk(so["k"], c)
            HO.tile_a_rows(out, np.arange(r0, r0 + nr), ac[1], D.TM, D.TK)
            ac[0].sync(TO)
            po.append(e.gemm_start(f"{l}.out", c))
        self.conv[l], self.state[l] = t(hist), t(st)
        y_out = np.empty((L, so["n"]), np.float32)
        for c, (r0, nr) in enumerate(chunks):
            e.gemm_wait(po[c], nr, y_out[r0 : r0 + nr])
        return t(y_out)

    def sel_keys(self, l, x, pos):
        """The indexer's selection (Reference.selection) as attn_host.c
        takes it: (off int32 [L + 1], sel int32, td) with token t's keys
        sel[off[t] .. off[t + 1]), td the first token that selects (L if
        none). The raw keys are kept for the decode."""
        iq_w, ik_w, iqn, ikn = self.weights(l)["indexer"]
        raw = x @ ik_w.T  # [L, IDX_DH]
        if l in self.idx_raw:
            raw = torch.cat([self.idx_raw[l], raw])
        self.idx_raw[l] = raw
        L, P0 = len(pos), int(pos[0])
        off = np.zeros(L + 1, np.int32)
        nv = (pos + 1) // W.IDX_POOL  # complete pools each query sees
        if not bool((nv > W.IDX_TOPK).any()):
            return off, off, L
        npool = raw.shape[0] // W.IDX_POOL
        starts = torch.arange(npool) * W.IDX_POOL
        pools = raw[: npool * W.IDX_POOL].view(npool, W.IDX_POOL, W.IDX_DH).mean(1)
        pools = rope(rmsnorm(pools, ikn)[:, None], starts)[:, 0]
        iq = rope(rmsnorm((x @ iq_w.T).view(L, W.IDX_NH, W.IDX_DH), iqn), pos)
        score = torch.einsum("thd,bd->thb", iq, pools).relu().sum(1)
        score = np.ascontiguousarray((score / math.sqrt(W.IDX_DH)).numpy())
        sel = np.empty(L * (W.IDX_TOPK + 1) * W.IDX_POOL, np.int32)
        self.q.idx_select(
            score.ctypes.data,
            npool,
            P0,
            L,
            W.IDX_POOL,
            W.IDX_TOPK,
            off.ctypes.data,
            sel.ctypes.data,
            HOST_THREADS,
        )
        return off, sel, int(np.argmax(np.diff(off) > 0))

    def attention(self, l, x):
        """Reference.attention with its core on the host C (attn_host.c, as
        FastFlowLM's attn_dense / attn_sparse): q, k norms and RoPE, then
        the gated attention over every key or the indexer's selection."""
        qn, kn = self.weights(l)["mix"][5:]
        L = x.shape[0]
        pos = torch.arange(self.pos, self.pos + L)
        dq, dk = W.NQ * W.DH, W.NKV * W.DH
        y = self._mm(f"{l}.in", x)  # q | gate | k | v
        q = rope(rmsnorm(y[:, :dq].view(L, W.NQ, W.DH), qn), pos).contiguous()
        k = rope(rmsnorm(y[:, 2 * dq : 2 * dq + dk].view(L, W.NKV, W.DH), kn), pos)
        v = y[:, 2 * dq + dk :].reshape(L, W.NKV, W.DH)
        if l in self.kv:
            k = torch.cat([self.kv[l][0], k])
            v = torch.cat([self.kv[l][1], v])
        k, v = k.contiguous(), v.contiguous()
        self.kv[l] = (k, v)
        off, sel, td = self.sel_keys(l, x, pos)
        o = self._buf("attn_o", L, dq)
        self.q.attn_prefill(
            q.data_ptr(),
            dq,
            y[:, dq:].data_ptr(),
            y.shape[1],
            k.data_ptr(),
            v.data_ptr(),
            dk,
            self.pos,
            L,
            td,
            off.ctypes.data,
            sel.ctypes.data,
            o.ctypes.data,
            dq,
            HOST_THREADS,
        )
        return self.out_proj(l, t(o))

    def attn_in(self, l, x):
        y = self._mm(f"{l}.in", x)
        dq, dk = W.NQ * W.DH, W.NKV * W.DH
        return (
            y[:, :dq],
            y[:, dq : 2 * dq],
            y[:, 2 * dq : 2 * dq + dk],
            y[:, 2 * dq + dk :],
        )

    def out_proj(self, l, o):
        return self._mm(f"{l}.out", o)

    def router_logits(self, l, x):
        """The router's logits on the host C (q4_host.c router_logits)."""
        if ("router", l) not in self.bufs:  # the router transposed, [D, E]
            w = self.weights(l)["router"][0].numpy()
            self.bufs[("router", l)] = np.ascontiguousarray(w.T, np.float32)
        wt = self.bufs[("router", l)]
        xs = np.ascontiguousarray(x.numpy(), np.float32)
        out = np.empty((xs.shape[0], wt.shape[1]), np.float32)
        self.q.router_logits(
            xs.ctypes.data,
            xs.shape[0],
            xs.shape[1],
            wt.ctypes.data,
            wt.shape[1],
            out.ctypes.data,
            HOST_THREADS,
        )
        return t(out)

    def moe(self, l, x):
        """Reference.moe with the shared expert's GEMMs under the routed
        experts' host work, as FastFlowLM's prefill: its gate | up queued
        before the router, its down once the routed experts' runs are queued
        (RSEngine.experts' `queued`), waited on after their scatter."""
        sgate = self.weights(l)["router"][1]
        sgu = self._mm_start(f"{l}.sgu", x)
        idx, top = self.route(l, x)
        sdn = []

        def shared_down():
            y = self._mm_finish(sgu)
            sg, su = y[:, : W.I_SHARED], y[:, W.I_SHARED :]
            sdn.append(self._mm_start(f"{l}.sdn", F.silu(sg) * su))

        out = self.experts(l, x, idx, top, shared_down)
        out = out + torch.sigmoid(x @ sgate)[:, None] * self._mm_finish(sdn[0])
        return out, (idx, top)

    def experts(self, l, x, idx, top, queued=None):
        """The routed experts' weighted sum (RSEngine.experts: a gate | up
        and a down run over all of the layer's experts); queued() runs once
        their runs are queued."""
        h = np.array(x.numpy(), np.float32)  # a copy: rounded in place
        HO.round_bf16(h)
        out = self.eng.experts(
            h,
            idx.numpy(),
            top.numpy().astype(np.float32),
            self.j[l],
            RG_GU * NCB_X * GROUP,
            S.SHAPES[GU],
            S.SHAPES[DN],
            queued=queued,
        )
        return t(out)

    def handoff(self):
        """The decode's inputs (Q4Decoder.seed's arguments)."""
        att = [l for l in self.layers if W.is_attention(l)]
        gdn = [l for l in self.layers if not W.is_attention(l)]
        n = self.pos
        return (
            [
                (
                    self.kv[l][0].reshape(n, -1).numpy(),
                    self.kv[l][1].reshape(n, -1).numpy(),
                )
                for l in att
            ],
            [self.conv[l].numpy() for l in gdn],
            [self.state[l].numpy() for l in gdn],
            self.tokens,
            self.ple_hist.numpy(),
        )

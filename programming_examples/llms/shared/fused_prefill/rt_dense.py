# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The dense models of models.py on the run-time shape GEMM prefill
(rt_prefill.py), beside their fused prefill (dense.py, affine.py, phi2.py): the
weights, norms, RoPE and multipliers are the loaded fused prefill's, the
weights put in the GEMMs' bfp16 B as Q4NX, and the attention's host steps are
kernels/rt_hostops.c's (q | k | v bias, q / k norms per head or over all
heads, partial or no RoPE).

build() makes the prefill's builds beside a fused prefill build (BUILD_DIR/rt,
dense_main.py build); dense.load then prefills on them (RtLayerPrefill) the
prompts they take, and the fused prefill keeps the embedding, the LM head and
the shorter and longer prompts."""

import json
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

from . import rt_attn as FA
from . import rt_gemm as G
from . import rt_prefill as RP
from .layer import WrappedPrefill
from .rt_models import RtDesc

RT_DIR = "rt"  # the builds' directory in a fused prefill build
HALVES = (512, 1024, 2048)
# RtLayerPrefill.last_path, and the host's share of such a prefill
PATH = "run-time shape GEMM prefill (fused prefill's embedding and LM head)"
HOST_WORK = [
    "prefill K pieces' sums, RMSNorms and residual adds",
    "prefill q / k norms, RoPE and the attention's operands",
    "prefill gated activation into down's A",
    "prefill final RMSNorm of the LM head's rows",
]


def takes(desc):
    """Whether this prefill computes desc's layers: a dense, affine or
    OpenELM decoder (OpenELM's layers zero-padded to its widest, as its fused
    prefill's), or Phi-2; full attention, head dim 64 or 128 (Phi-2's in
    attn_dh slots)."""
    return (
        desc.family in ("dense", "affine", "openelm", "phi2")
        and not desc.window
        and not desc.gemma
        and (desc.attn_dh or desc.dh) in (64, 128)
    )


def rt_desc(desc, max_len):
    phi2 = desc.family == "phi2"
    return RtDesc(
        desc.d, desc.attn_dh or desc.dh, desc.heads, desc.kv_heads, desc.inter,
        desc.layers, max_len=max_len, gms=HALVES, glu=not phi2, parallel=phi2,
    )  # fmt: skip


def build(desc, build_dir, max_len, j=4):
    """The builds for desc's prompts up to max_len in build_dir / RT_DIR, if
    this prefill takes desc."""
    if not takes(desc):
        return
    out = Path(build_dir) / RT_DIR
    out.mkdir(parents=True, exist_ok=True)
    n = FA.padded(max_len)
    RP.build(out, rt_desc(desc, n), j)
    (out / "rt_dense.json").write_text(json.dumps({"max_len": n}))


def built(build_dir):
    return (Path(build_dir) / RT_DIR / "rt_dense.json").is_file()


class RtDense(RP.RtPrefill):
    """pf's layers (pf a loaded fused prefill of a model takes() takes) on the
    builds in rt_dir."""

    def __init__(self, rt_dir, pf, threads=16, idle=False):
        self.pf, self.fd = pf, pf.desc
        self.eps = self.post_eps = pf.eps
        man = json.loads((Path(rt_dir) / "rt_dense.json").read_text())
        super().__init__(
            rt_dir, rt_desc(self.fd, man["max_len"]), None, None, threads, idle
        )
        ang = np.arange(self.max_len)[:, None] * pf.inv_freq["a"][None]
        self.cs = np.ascontiguousarray(np.cos(ang) * pf.rope_scale, np.float32)
        self.sn = np.ascontiguousarray(np.sin(ang) * pf.rope_scale, np.float32)
        self.qg = np.zeros((self.max_len, self.sp.rt["qgkv"][2]), bfloat16)
        # the attention holds the q heads in its own order (rt_attn.q_slots):
        # o's input columns are put in that order at load
        slots = FA.q_slots(self.desc)
        self.qslot = None if slots is None else np.ascontiguousarray(slots, np.int32)
        self.kshift = [
            np.zeros(self.desc.kv_heads * self.desc.dh, np.float32) for _ in self.layers
        ]
        self.kv = []
        self.load()

    def layer_weights(self, L):
        t = self.pf.layer_tensors(self.pf.bundle, L)
        self._lt = t
        rs = self.pf.res_scale
        o = self.pa_order(t["o"])

        def scaled(w):  # the residual multiplier folded into the weight
            return w if rs == 1.0 else (w[0], w[1] * rs, w[2] * rs)

        return dict(
            qkv=tuple(np.concatenate(a) for a in zip(*t["qkv"])),
            o=scaled(o),
            gate=t["gate"],
            up=t["up"],
            down=scaled(t["down"]),
        )

    def pa_order(self, o):
        """o's Q4NX triple with its input columns in the attention output's
        head order (rt_attn.q_slots)."""
        if self.qslot is None:
            return o
        order = np.argsort(self.qslot)  # pa's heads
        d, nh = self.fd.d, self.desc.heads
        return tuple(a.reshape(d, nh, -1)[:, order].reshape(d, -1) for a in o)

    def layer_norms(self, L):
        t, self._lt = self._lt, None
        nm = {k: np.ascontiguousarray(v, np.float32) for k, v in t["norms"].items()}
        if self.fd.post_norm:
            out = dict(attn=None, attn_post=nm["post_attn"], ffn=None)
            out["ffn_post"] = nm["post_ffn"]
        else:
            out = dict(attn=nm["input"], attn_post=None, ffn=nm["post_attn"])
            out["ffn_post"] = None
        bias = t.get("bias")
        out.update(
            qn=nm.get("q_norm"),
            kn=nm.get("k_norm"),
            bias=None if bias is None else np.ascontiguousarray(bias, np.float32),
        )
        return out

    def embed(self, ids):
        return self.pf._embed(ids)

    def windowed(self, L):
        return False

    def prefill(self, ids, past=0):
        """RtPrefill.prefill; the decode's kept keys and values (kv) start
        over, or with past (a continuation) keep their rows before the row it
        runs from (resume_row) and take its rows."""
        ids = [int(t) for t in np.asarray(ids).reshape(-1)]
        self.check(len(ids), past)
        keep = self.resume_row(ids, past)
        if not keep:
            self.kv = [([], []) for _ in self.layers]
        else:
            for j, (ks, vs) in enumerate(self.kv):
                self.kv[j] = ([np.concatenate(ks)[:keep]], [np.concatenate(vs)[:keep]])
        return super().prefill(ids, past)

    def attention_pre(self, j, h, cs, rc, r0, t):
        """Rows [r0, r0 + t) of the q | k | v GEMM summed into qg, q, K and V
        into the attention's operands and K and V into the layer's kept rows.
        The attention reads K less what the keys of the layer's first chunk
        share (kshift, qkv_post_fa's)."""
        # the attention's heads (Phi-2's dh in attn_dh slots, self.desc's)
        L, e, nm, fa = self.layers[j], self.desc, self.norms[j], self.fa
        dk = e.kv_heads * e.dh
        kb = np.empty((t, dk), bfloat16)
        vb = np.empty((t, dk), bfloat16)
        rope = self.pf.rope_layers is None or self.pf.rope_layers[L]

        def ptr(a):
            return None if a is None else a.ctypes.data

        self.lib.qkv_post_fa(
            *self._srcs(cs), self.g.M, rc, r0, t, self.qg.shape[1], e.heads,
            e.kv_heads, e.dh, e.heads * e.dh, ptr(nm["bias"]), ptr(nm["qn"]),
            ptr(nm["kn"]), int(self.fd.qk_norm_rows), self.eps,
            self.cs[r0:].ctypes.data if rope else None,
            self.sn[r0:].ctypes.data if rope else None, self.pf.rot // 2,
            float(self.pf.q_scale * np.log2(np.e) / np.sqrt(e.dh)),
            ptr(self.qslot), self.kshift[j].ctypes.data, int(r0 == 0), fa.nb,
            fa.qp.ctypes.data, fa.kvp[j].ctypes.data, self.qg[r0:].ctypes.data,
            self.qg.shape[1], kb.ctypes.data, vb.ctypes.data,
        )  # fmt: skip
        self.kv[j][0].append(self.decode_keys(kb))
        self.kv[j][1].append(vb)

    def decode_keys(self, kb):
        """K rows [t, kv_heads * dh] as the fused prefill hands them to the
        decode."""
        return kb

    def attention_keys(self, kb):
        """decode_keys' inverse: the decode's K rows as the attention's."""
        return kb

    def import_kv(self, ids, read):
        """Takes the keys and values of ids's rows (the tokens of the decode's
        KV rows) that this prefill did not leave, from the decode: rows from
        the 64-row block the kept ones end in, read(r0, r1) giving every
        layer's K and V [r1 - r0, kv_heads * dh] bf16 as the decode holds
        them. Only after a prefill on this one (its K centring, kshift, is
        that prefill's)."""
        ids = [int(t) for t in ids]
        n = len(ids)
        if not self.valid or n <= self.valid:
            return
        r0 = self.resume_row(ids, n)
        keys, values = read(r0, n)
        e, fa = self.desc, self.fa
        for j in range(len(self.layers)):
            kb = np.ascontiguousarray(self.attention_keys(np.array(keys[j])), bfloat16)
            vb = np.ascontiguousarray(values[j], bfloat16)
            self.lib.fa_pack_kv(
                kb.ctypes.data, vb.ctypes.data, r0, n - r0, e.kv_heads, e.dh,
                self.kshift[j].ctypes.data, fa.nb, fa.kvp[j].ctypes.data,
            )  # fmt: skip
            fa.sync_kv(j, r0, n)
            ks, vs = self.kv[j]
            self.kv[j] = (
                [np.concatenate(ks)[:r0], np.asarray(keys[j], bfloat16)],
                [np.concatenate(vs)[:r0], np.asarray(values[j], bfloat16)],
            )
        self.ids, self.valid = ids, n

    def attention_post(self, j, h, A):
        """The attention's output into the o GEMM's A."""
        import ctypes

        R0, t = self.rows[h]
        dsts = (ctypes.c_void_p * len(A))(*[a[1].ctypes.data for a in A])
        self.lib.fa_o_pack(
            self.fa.pa.ctypes.data, self.fa.nb, self.desc.heads, self.desc.dh,
            FA.PA_QMAP, R0, t, None, 0, 0, self.desc.heads * self.desc.dh, len(A),
            dsts,
        )  # fmt: skip


class RtPhi2(RtDense):
    """Phi-2 (phi2.py): one LayerNorm feeds the attention and the ungated
    GELU MLP, whose outputs (and their biases) add to the residual together.
    Its heads of dh values sit in attn_dh slots: q and k at the slot's start
    (RoPE rotates a head's first dims), v where phi2.py puts it (the dense
    weight's columns, phi2.head_cols), and the decode's K moved there too."""

    def layer_weights(self, L):
        from .phi2 import head_cols, spread_cols

        e, b = self.fd, self.pf.bundle
        p = f"model.layers.{L}."
        dq, adq = e.heads * e.dh, e.heads * e.attn_dh
        cols = head_cols(e.heads, e.dh, e.attn_dh)
        h, d = np.indices((e.heads, e.dh))
        qk = (h * e.attn_dh + d).ravel()  # q's and k's rows in their slots
        rows = np.concatenate([qk, adq + qk, 2 * adq + cols])
        self._rows = rows
        raw = [b.q4nx(p + f"self_attn.{n}_proj.weight", dq, e.d) for n in "qkv"]
        qkv = []
        for a in zip(*raw):
            a = np.concatenate(a)
            z = np.zeros((3 * adq,) + a.shape[1:], a.dtype)
            z[rows] = a
            qkv.append(z)
        dense = b.q4nx(p + "self_attn.dense.weight", e.d, dq)
        return dict(
            qkv=tuple(qkv),
            o=self.pa_order(spread_cols(dense, adq, cols)),
            up=b.q4nx(p + "mlp.fc1.weight", e.inter, e.d),
            down=b.q4nx(p + "mlp.fc2.weight", e.d, e.inter),
        )

    def layer_norms(self, L):
        e, ly = self.fd, self.pf.layers[L]
        qkv = np.zeros(3 * e.heads * e.attn_dh, np.float32)
        qkv[self._rows] = ly["qkv"]
        # the up GEMM's columns, padded to its units
        up = np.zeros(self.sp.gu_units * 2 * G.GU_UNIT, np.float32)
        up[: e.inter] = ly["fc1"]
        return dict(
            attn=ly["ln"][0],
            attn_b=ly["ln"][1],
            attn_post=None,
            ffn=None,
            ffn_post=None,
            qn=None,
            kn=None,
            bias=qkv,
            o_bias=ly["out"],
            up_bias=up,
        )

    def decode_keys(self, kb):
        from .phi2 import place

        e = self.fd
        t = kb.shape[0]
        place(kb.reshape(t, e.kv_heads, e.attn_dh).transpose(1, 0, 2), 0, e.dh)
        return kb

    def attention_keys(self, kb):
        from .phi2 import unplace

        e = self.fd
        t = kb.shape[0]
        unplace(kb.reshape(t, e.kv_heads, e.attn_dh).transpose(1, 0, 2), 0, e.dh)
        return kb


class RtLayerPrefill(WrappedPrefill):
    """pf's prefill (a loaded fused prefill) on RtDense for the prompts its
    build takes from min_len tokens on; the shorter and the longer
    ones are pf's, with RtDense's hw contexts closed (kernels of another
    prefill run slower beside open contexts). idle: they stay closed between
    its prompts too, for a prefill wrapped around this one that runs the
    short prompts on kernels of its own (layer.py's)."""

    def __init__(self, pf, build_dir, idle=False, min_len=1):
        super().__init__(pf)
        cls = RtPhi2 if pf.desc.family == "phi2" else RtDense
        self.rt = cls(Path(build_dir) / RT_DIR, pf, idle=idle)
        self.idle = idle
        self.min_len = min_len
        if idle:
            self.rt.suspend()

    def prefill(self, ids, logits_from=None, past=0):
        """past: ids continue the context the last prefill on rt left, whose
        first past tokens (ids[:past], the same) have their keys and values in
        place; only rt takes it (its attention reads the earlier keys where
        they are). The logits are those of ids[past:]."""
        ids = [int(t) for t in np.asarray(ids).reshape(-1)]
        n = len(ids)
        past = self.continues_from(ids, past)
        # rt's max_len is the build's padded to the attention's step
        if past:
            if n > min(self.rt.max_len, self.pf.max_len):
                raise ValueError(f"a context of {n} tokens exceeds max_len")
        elif not self.min_len <= n <= min(self.rt.max_len, self.pf.max_len):
            self.rt.suspend()
            self.forget()
            return self.fall_back(ids, logits_from)
        self.rt.resume()
        try:
            x = self.rt.prefill(ids, past)
        finally:
            if self.idle:
                self.rt.suspend()
        self.kv = self.rt.kv
        self.current_context_length = n
        self.last_path = PATH
        return self.logits(x, n - past, logits_from)

    def continues_from(self, ids, past):
        """past, when a prompt ids whose first past tokens continue the
        context can run as a continuation: rt still has some of those rows
        and its attention holds all of ids's keys. Otherwise 0, a whole
        prompt."""
        ids = [int(t) for t in np.asarray(ids).reshape(-1)]
        if not past or not self.rt.resume_row(ids, past):
            return 0
        return past if FA.padded(len(ids)) <= FA.caps(self.rt.desc)[1] else 0

    def forget(self):
        """The context moves on without rt's kept keys and values (another
        prefill ran the prompt)."""
        self.rt.valid = 0

    def import_kv(self, ids, read):
        """rt's import_kv (the decode's rows of ids past rt's kept ones)."""
        self.rt.import_kv(ids, read)

    def suspend(self):
        """Close both prefills' hw contexts (as before a decode); prefill
        reopens them."""
        self.rt.suspend()
        self.pf.suspend()

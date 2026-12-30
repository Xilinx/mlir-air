# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Dense decoders (llama / qwen / phi / gemma3) on the fused prefill device.

A model is a Desc (models.py): its bundle and the shape the device is built
for. spec() gives its device config, GEMMs and calibration points;
DensePrefill runs it, taking norm eps and rope from the bundle's config.json.
GQA attention takes columns 0 and 7, half the KV heads each, in one dispatch.
A sliding-window model has two attention ops, full ("f") and sliding ("s"),
which differ only in the window.
"""

import json
from pathlib import Path
import numpy as np
from ml_dtypes import bfloat16

from . import device as D
from . import hostops as H
from . import packing as P
from .engine import TO, Engine
from .models import layer_op, spec


def resolve(desc, model=None):
    """The desc's weights (or `model`'s, a file, directory or repo id): a
    model.q4nx, or for a full-precision checkpoint its config.json, which sits
    with the safetensors."""
    m = Path(model) if model else None
    if m and m.is_file():
        return m
    if m and (m / "model.q4nx").is_file():
        return m / "model.q4nx"
    from huggingface_hub import hf_hub_download, snapshot_download

    # an "hf" model reads its checkpoint unless pointed at a bundle
    other = model and str(model) != desc.repo
    if desc.codec == "hf" and not (other and P.is_bundle(model)):
        if m and m.is_dir():
            return m / "config.json"
        d = snapshot_download(
            model or desc.repo, allow_patterns=["*.safetensors", "*.json"]
        )
        return Path(d) / "config.json"
    if not desc.base and desc.codec != "hf":
        for f in ("config.json", "tokenizer.json", "tokenizer_config.json"):
            hf_hub_download(model or desc.repo, f)
    return Path(hf_hub_download(model or desc.repo, "model.q4nx"))


def meta_dir(desc, path):
    """The directory of the config.json and tokenizer that go with the weights
    at `path`: theirs, desc.base's when their repo ships only weights, or for a
    bundle of an "hf" model without them, its checkpoint's."""
    if desc.base:
        repo = desc.base
    elif (Path(path).parent / "config.json").is_file():
        return Path(path).parent
    elif desc.codec == "hf":
        repo = desc.repo
    else:
        return Path(path).parent
    from huggingface_hub import snapshot_download

    # chat_template.jinja: a tokenizer may keep its template there
    return Path(snapshot_download(repo, allow_patterns=["*.json", "*.txt", "*.jinja"]))


def config(desc, path, context=None):
    """(eps, {op: inv_freq}, rot, rope_scale) from the weights' config.json,
    after checking its shape against desc. `context`, the longest context the
    session runs to, picks a LongRoPE model's factor table; without it the
    short table is used."""
    c = json.loads((meta_dir(desc, path) / "config.json").read_text())
    c = c.get("text_config", c)
    got = (
        c["hidden_size"],
        c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"],
        c["num_attention_heads"],
        c["num_key_value_heads"],
        c["intermediate_size"],
        c["num_hidden_layers"],
        c["vocab_size"],
    )
    want = desc[1:8]
    if got != want:
        raise ValueError(f"{path}: config {got} does not match the build's {desc}")
    rot = int(desc.dh * c.get("partial_rotary_factor", 1.0))
    theta = c["rope_theta"]
    inv = 1.0 / theta ** (np.arange(0, rot, 2, dtype=np.float64) / rot)
    rs, scale = c.get("rope_scaling") or {}, 1.0
    kind = rs.get("rope_type", rs.get("type"))
    if kind == "llama3":
        old, lo, hi = (
            rs["original_max_position_embeddings"],
            rs["low_freq_factor"],
            rs["high_freq_factor"],
        )
        wl = 2 * np.pi / inv
        smooth = (old / wl - lo) / (hi - lo)
        med = (1 - smooth) * inv / rs["factor"] + smooth * inv
        inv = np.where(wl > old / lo, inv / rs["factor"], inv)
        inv = np.where((wl <= old / lo) & (wl >= old / hi), med, inv)
    elif kind == "longrope":
        # The table must match the decode's for the whole session: keys the
        # prefill rotates are attended by the decode's queries. HF's cos/sin
        # scaling applies at every length.
        orig = c["original_max_position_embeddings"]
        table = "long_factor" if (context or 0) > orig else "short_factor"
        inv = inv / np.asarray(rs[table], np.float64)
        mp = c["max_position_embeddings"]
        if mp > orig:
            scale = float(np.sqrt(1 + np.log(mp / orig) / np.log(orig)))
    elif kind == "linear":
        inv = inv / rs["factor"]
    elif kind is not None:
        raise ValueError(f"{path}: rope_scaling {kind} is not supported")
    eps = c["rms_norm_eps"] if "rms_norm_eps" in c else c["layer_norm_eps"]
    if not desc.window:
        return eps, {"a": inv}, rot, scale
    # the sliding layers rotate with their own base and no scaling
    local = c["rope_local_base_freq"]
    loc = 1.0 / local ** (np.arange(0, rot, 2, dtype=np.float64) / rot)
    return eps, {"f": inv, "s": loc}, rot, scale


def _bf(a):
    return np.asarray(a, np.float32).astype(bfloat16).astype(np.float32)


class DensePrefill(Engine):
    """prefill(ids) returns the last token's logits; kv_stack() the
    [layers, P, kv_heads * dh] roped K and raw V the fused decoder seeds from.

    q_scale multiplies q after rope, on top of the attention's 1 / sqrt(dh);
    res_scale multiplies each sublayer's output before its residual add;
    rope_layers, when set, says per layer whether q and k take rope."""

    q_scale = 1.0
    res_scale = 1.0
    rope_layers = None
    EMBED = "model.embed_tokens.weight"
    FINAL_NORM = "model.norm.weight"

    def __init__(self, build_dir, desc, context=None):
        self.desc = desc
        self.context = context
        super().__init__(build_dir, spec(desc).CFG, desc.max_len)
        self.current_context_length = 0
        self.rope_cache = {}
        self.kv = []

    def load_weights(self, model=None):
        e = self.desc
        path = resolve(e, model)
        self.eps, self.inv_freq, self.rot, self.rope_scale = config(
            e, path, self.context
        )
        self.load_bundle(P.open_weights(P.codec(e, path), path))

    def layer_tensors(self, b, L):
        """Layer L's weights from bundle b: "qkv" the (q, k, v) Q4 triples,
        "o", "gate", "up" and "down" Q4 triples, "norms" {role: weight} and,
        with qkv_bias, "bias" the q | k | v bias."""
        e = self.desc
        norms = {"input": "input_layernorm", "post_attn": "post_attention_layernorm"}
        if e.post_norm:
            norms = {
                "post_attn": "post_attention_layernorm",
                "post_ffn": "post_feedforward_layernorm",
            }
        if e.gemma:
            norms.update(
                pre_ffn="pre_feedforward_layernorm",
                post_ffn="post_feedforward_layernorm",
            )
        dq, dk = e.heads * e.dh, e.kv_heads * e.dh
        p = f"model.layers.{L}."
        w = {
            "qkv": [
                b.q4nx(p + f"self_attn.{n}_proj.weight", r, e.d)
                for n, r in (("q", dq), ("k", dk), ("v", dk))
            ]
        }
        for name, t, rows, k in (
            ("o", "self_attn.o_proj", e.d, dq),
            ("gate", "mlp.gate_proj", e.inter, e.d),
            ("up", "mlp.up_proj", e.inter, e.d),
            ("down", "mlp.down_proj", e.d, e.inter),
        ):
            w[name] = b.q4nx(p + t + ".weight", rows, k)
        nm = {k: b.bf16(p + n + ".weight") for k, n in norms.items()}
        if e.qk_norm:
            nm["q_norm"] = b.bf16(p + "self_attn.q_norm.weight")
            nm["k_norm"] = b.bf16(p + "self_attn.k_norm.weight")
        w["norms"] = nm
        if e.qkv_bias:
            w["bias"] = np.concatenate(
                [b.bf16(p + f"self_attn.{n}_proj.bias") for n in "qkv"]
            )
        return w

    def load_bundle(self, b):
        """Load the weights from bundle b (packing.Bundle's interface); norm
        eps and rope are already set."""
        e = self.desc
        self.bundle = b
        dq, dk = e.heads * e.dh, e.kv_heads * e.dh
        self.norms, self.bias = [], []
        for L in range(e.layers):
            w = self.layer_tensors(b, L)
            qkv = [np.concatenate(a) for a in zip(*w["qkv"])]
            self.gemm_site(f"{L}.qkv", e.d, dq + 2 * dk, self.pack_q4(*qkv), 1)
            for name, rows, k in (
                ("o", e.d, dq),
                ("gate", e.inter, e.d),
                ("up", e.inter, e.d),
                ("down", e.d, e.inter),
            ):
                self.gemm_site(f"{L}.{name}", k, rows, self.pack_q4(*w[name]), 1)
            self.norms.append(w["norms"])
            if e.qkv_bias:
                self.bias.append(w["bias"])
        self.final_norm = b.bf16(self.FINAL_NORM)
        self.lm = D.n_split(e.vocab)
        if e.tied:
            emb = b.bf16(self.EMBED)
        else:
            raw = b.q4nx("lm_head.weight", e.vocab, e.d)
        for i, (n0, n1) in enumerate(self.lm):
            if e.tied:
                self.gemm_site(f"lm.{i}", e.d, n1 - n0, self.pack_bf16(emb[n0:n1]), 0)
            else:
                self.gemm_site(
                    f"lm.{i}", e.d, n1 - n0, self.pack_q4(*(a[n0:n1] for a in raw)), 1
                )
        self.attn_setup()
        self.kvb = [self.kv_bo(layer_op(e, L)) for L in range(e.layers)]
        self.warm("0.up")

    def _rope(self, op, r0, t):
        if (op, r0, t) not in self.rope_cache:
            ang = np.arange(r0, r0 + t)[:, None] * self.inv_freq[op][None, :]
            self.rope_cache[(op, r0, t)] = tuple(
                np.ascontiguousarray(_bf(f(ang) * self.rope_scale))
                for f in (np.cos, np.sin)
            )
        return self.rope_cache[(op, r0, t)]

    def prefill(self, ids, logits_from=None):
        """The last token's logits, or with `logits_from` the [n - logits_from,
        vocab] logits of every row from there on, through the same NPU head."""
        self.resume()
        ids = [int(t) for t in np.asarray(ids).reshape(-1)]
        n = len(ids)
        if n > self.max_len:
            raise ValueError(f"prompt of {n} tokens exceeds max_len {self.max_len}")
        emb = self._embed(ids)
        self.kv = [([], []) for _ in range(self.desc.layers)]
        x = np.array(emb, np.float32, order="C")
        chunks = self.chunk_rows(n)
        for L in range(self.desc.layers):
            self._ffn_all(L, x, chunks, self._mix_all(L, x, chunks))
        self.current_context_length = n
        if logits_from is None:
            return self._logits(x[-1:])[0]
        rows = x[logits_from:]
        # The head takes at most one chunk (D.M rows) per dispatch.
        return np.concatenate(
            [self._logits(rows[r : r + D.M]) for r in range(0, len(rows), D.M)]
        )

    def _logits(self, x):
        """[t, vocab] logits of rows x [t, d], t <= D.M: the final norm and
        the LM head."""
        h = H.rms(x, self.final_norm, self.eps)
        return np.concatenate(
            [self.mm(f"lm.{i}", h) for i in range(len(self.lm))], axis=1
        )

    def _mix_all(self, L, x, chunks):
        """Attention of layer L over the prompt x [n, d], up to the queued
        output projections, one per chunk. Each stage queues one dispatch per
        chunk, so the host's work on a chunk overlaps the device's on the
        chunks after it."""
        e, nm, eps = self.desc, self.norms[L], self.eps
        dq, dk = e.heads * e.dh, e.kv_heads * e.dh
        op, TM, TK = layer_op(e, L), D.TM, D.TK
        kvb = self.kvb[L]
        rows = [x[r0 : r0 + t] for r0, t in chunks]
        pend = []
        for c, (r0, t) in enumerate(chunks):
            a = self.a_chunk(e.d, c)
            if e.post_norm:
                H.tile_a(rows[c], a[1], TM, TK)
            else:
                H.rms_tile(rows[c], nm["input"], eps, a[1], TM, TK)
            a[0].sync(TO)
            pend.append(self.gemm_start(f"{L}.qkv", c))
        att = []
        for c, (r0, t) in enumerate(chunks):
            qkv = self.gemm_wait(pend[c], t)
            self._qkv_post(L, kvb, c, r0, t, qkv, op)
            att.append(self.attn_start(kvb, c, r0, t))
        pend = []
        for c, (r0, t) in enumerate(chunks):
            a = self.a_chunk(dq, c)
            h0 = 0
            for p in self.attn_wait(att[c]):
                self.o_read(p, t, h0, dq, a[1])
                h0 += p["hg"]
            a[0].sync(TO)
            pend.append(self.gemm_start(f"{L}.o", c))
        return pend

    def _ffn_all(self, L, x, chunks, pend):
        """The rest of layer L: the residual adds and the FFN, in place on x;
        pend are the queued output projections of _mix_all."""
        e, nm, eps, TM, TK = self.desc, self.norms[L], self.eps, D.TM, D.TK
        rows = [x[r0 : r0 + t] for r0, t in chunks]
        post = nm.get("post_attn") if e.gemma or e.post_norm else None
        pre = nm["pre_ffn"] if e.gemma else None if e.post_norm else nm["post_attn"]
        gu = []
        for c, (r0, t) in enumerate(chunks):
            o = self.gemm_wait(pend[c], t)
            a = self.a_chunk(e.d, c)
            if pre is None:
                H.add_rms_tile(
                    rows[c], o, t, post, eps, None, None, TM, TK, self.res_scale
                )
                H.tile_a(rows[c], a[1], TM, TK)
            else:
                H.add_rms_tile(
                    rows[c], o, t, post, eps, pre, a[1], TM, TK, self.res_scale
                )
            a[0].sync(TO)
            gu.append(
                (self.gemm_start(f"{L}.gate", c, 1), self.gemm_start(f"{L}.up", c))
            )
        pend = []
        for c, (r0, t) in enumerate(chunks):
            g = self.gemm_wait(gu[c][0], t)
            u = self.gemm_wait(gu[c][1], t)
            a = self.a_chunk(e.inter, c)
            H.glu_tile(g, u, t, e.inter, a[1], TM, TK)
            a[0].sync(TO)
            pend.append(self.gemm_start(f"{L}.down", c))
        post = nm.get("post_ffn") if e.gemma or e.post_norm else None
        for c, (r0, t) in enumerate(chunks):
            f = self.gemm_wait(pend[c], t)
            H.add_rms_tile(rows[c], f, t, post, eps, None, None, TM, TK, self.res_scale)

    def _qkv_post(self, L, kvb, c, r0, t, qkv, op):
        """q into chunk c's attention buffers, K/V into the layer's records
        and the kept cache."""
        e, nm, eps = self.desc, self.norms[L], self.eps
        dq, dk, dh = e.heads * e.dh, e.kv_heads * e.dh, e.dh
        rope = None
        if self.rope_layers is None or self.rope_layers[L]:
            cs, sn = self._rope(op, r0, t)
            rope = (cs, sn, self.rot)
        bias = self.bias[L] if e.qkv_bias else None
        qn, kn = nm.get("q_norm"), nm.get("k_norm")
        if e.qk_norm_rows:
            # one RMSNorm over all heads' q (k) columns, before rope. On a
            # copy: host writes to the GEMM's output buffer would land in the
            # device's next output to it.
            qkv = np.array(qkv[:t])
            for c0, c1, w in ((0, dq, qn), (dq, dq + dk, kn)):
                qkv[:t, c0:c1] = H.rms(np.asarray(qkv[:t, c0:c1], np.float32), w, eps)
            qn = kn = None
        ch = self.attn_chunk(kvb["op"], c)
        h0 = 0
        for p in ch["parts"]:
            hg = p["hg"]
            qm = self.q_stage(p)
            H.head_post(
                qkv,
                t,
                h0 * dh,
                hg,
                dh,
                bias,
                qn,
                eps,
                rope,
                self.q_scale,
                qm,
                D.M * dh,
                dh,
            )
            if t < D.M:
                qm[:, t:] = 0
            self.q_write(p, qm)
            h0 += hg
        kb = np.empty((t, dk), bfloat16)
        vb = np.empty((t, dk), bfloat16)
        H.head_post(
            qkv,
            t,
            dq,
            e.kv_heads,
            dh,
            bias,
            kn,
            eps,
            rope,
            1.0,
            kb,
            dh,
            dk,
        )
        H.head_post(
            qkv, t, dq + dk, e.kv_heads, dh, bias, None, eps, None, 1.0, vb, dh, dk
        )
        self.kv[L][0].append(kb)
        self.kv[L][1].append(vb)
        h0 = 0
        for p in kvb["parts"]:
            g = self.cfg.attn[p["a"]]
            b0, rec = r0 // g.lkp, self.kv_rec(g)
            nblk = p["m"].shape[1]
            nb = -(-t // g.lkp)
            for h in range(g.kv_heads):
                self.kv_write(kb, vb, (h0 + h) * dh, t, g, p["m"][h, b0])
                p["bo"].sync(TO, nb * rec * 2, (h * nblk + b0) * rec * 2)
            h0 += g.kv_heads

    def _embed(self, ids):
        return self.bundle.rows(self.EMBED, ids)

    def get_current_context_length(self):
        return self.current_context_length

    def get_k_cache(self, L, idx=None):
        k = self.kv_view(L)[0]
        return k if idx is None else k[idx]

    def get_v_cache(self, L, idx=None):
        v = self.kv_view(L)[1]
        return v if idx is None else v[idx]

    def kv_view(self, L):
        return tuple(np.concatenate(a).astype(np.float32) for a in self.kv[L])

    def kv_stack(self):
        kv = [self.kv_view(L) for L in range(len(self.kv))]
        return tuple(np.stack([a[i] for a in kv]) for i in range(2))

    def clear_context(self):
        self.current_context_length = 0
        self.kv = []


# Models narrower than this keep the bfp16 layer kernel (layer.py) for the
# prompts it takes when they also have the run-time shape GEMM prefill: one
# kernel per layer beats the GEMM prefill's host steps and dispatches on their
# short prompts. Wider ones (7B and up) run the GEMM prefill from RT_MIN_LEN's
# first length on.
LAYER_KERNEL_D = 4096
# The shortest prompts the run-time shape GEMM prefill takes, on a model at
# least LAYER_KERNEL_D wide and on a narrower one: its smallest half is 512
# rows, so a shorter prompt pays for them, and the fused prefill's 128-row
# chunks are faster up to about 384 tokens on the former and 600 to 900 on
# the latter.
RT_MIN_LEN = (385, 769)


def load(name, build_dir, model=None, context=None):
    """The fused prefill of model `name` (models.py) from its build, with
    weights loaded from `model` (default: its repo). The longest prompt is the
    max_len the build was made for. `context` is the longest context the
    decode it feeds runs to (see config)."""
    from .models import MODELS

    desc = MODELS[name]
    man = json.loads((Path(build_dir) / "manifest.json").read_text())
    if man.get("max_len"):
        desc = desc._replace(max_len=man["max_len"])
    if desc.family == "lfm2":
        from .lfm2 import Lfm2Prefill as cls
    elif desc.family == "affine":
        from .affine import AffinePrefill as cls
    elif desc.family == "openelm":
        from .affine import OpenELMPrefill as cls
    elif desc.family == "phi2":
        from .phi2 import Phi2Prefill as cls
    else:
        cls = DensePrefill
    pf = cls(build_dir, desc, context)
    pf.load_weights(model)
    from . import rt_dense

    rt = rt_dense.built(build_dir)
    layer = False
    if desc.family in ("affine", "openelm") and (desc.d < LAYER_KERNEL_D or not rt):
        from .layer import LayerPrefill, supports

        # prompts up to 2048 tokens on the bfp16 layer kernel, when it computes
        # the model's layers
        layer = supports(pf)
    # the prompts the build's run-time shape GEMM prefill takes on it, when the
    # build has one
    if rt:
        short = RT_MIN_LEN[desc.d < LAYER_KERNEL_D]
        pf = rt_dense.RtLayerPrefill(pf, build_dir, idle=layer, min_len=short)
    if layer:
        return LayerPrefill(pf, Path(build_dir) / "layer_bfp16")
    return pf


def reference(desc, model, ids):
    """Last-token logits of the prompt in fp32 numpy, from the same Q4NX
    weights: the gate the fused prefill is checked against."""
    path = resolve(desc, model)
    eps, inv, rot, scale = config(desc, path)
    b = P.open_weights(P.codec(desc, path), path)
    e, n = desc, len(ids)
    dq, dk, G = e.heads * e.dh, e.kv_heads * e.dh, e.heads // e.kv_heads

    def w4(name, rows, k):
        q, s, m = b.q4nx(name, rows, k)
        return (q * np.repeat(s, 32, 1) + np.repeat(m, 32, 1)).astype(np.float32)

    def rms(x, w):
        return x / np.sqrt(np.mean(x * x, -1, keepdims=True) + eps) * w

    def rope(x, op):
        ang = np.arange(n)[:, None, None] * inv[op][None, None, :]
        c, s, h = np.cos(ang) * scale, np.sin(ang) * scale, rot // 2
        a, bb = x[..., :h].copy(), x[..., h:rot].copy()
        x[..., :h], x[..., h:rot] = a * c - bb * s, bb * c + a * s
        return x

    def act(g):
        if e.gemma:
            return 0.5 * g * (1 + np.tanh(np.sqrt(2 / np.pi) * (g + 0.044715 * g**3)))
        return g / (1 + np.exp(-g))

    x = b.rows("model.embed_tokens.weight", ids)
    pos = np.arange(n)
    for L in range(e.layers):
        p = f"model.layers.{L}."
        op = layer_op(e, L)
        masked = pos[None] > pos[:, None]
        if op == "s":
            # HF's sliding window: key k is visible to query q while q - k < window
            masked |= pos[None] <= pos[:, None] - e.window
        h = rms(x, b.bf16(p + "input_layernorm.weight"))
        qkv = np.concatenate(
            [
                h @ w4(p + f"self_attn.{w}_proj.weight", r, e.d).T
                for w, r in (("q", dq), ("k", dk), ("v", dk))
            ],
            1,
        )
        if e.qkv_bias:
            qkv += np.concatenate(
                [b.bf16(p + f"self_attn.{w}_proj.bias") for w in "qkv"]
            )
        q = qkv[:, :dq].reshape(n, e.heads, e.dh)
        k = qkv[:, dq : dq + dk].reshape(n, e.kv_heads, e.dh)
        v = qkv[:, dq + dk :].reshape(n, e.kv_heads, e.dh)
        if e.qk_norm:
            q = rms(q, b.bf16(p + "self_attn.q_norm.weight"))
            k = rms(k, b.bf16(p + "self_attn.k_norm.weight"))
        q, k = rope(q, op), rope(k, op)
        o = np.empty((n, e.heads, e.dh), np.float32)
        for hq in range(e.heads):
            s = q[:, hq] @ k[:, hq // G].T / np.sqrt(e.dh)
            s = np.where(masked, -np.inf, s)
            s = np.exp(s - s.max(-1, keepdims=True))
            o[:, hq] = s / s.sum(-1, keepdims=True) @ v[:, hq // G]
        a = o.reshape(n, dq) @ w4(p + "self_attn.o_proj.weight", e.d, dq).T
        if e.gemma:
            a = rms(a, b.bf16(p + "post_attention_layernorm.weight"))
            h = rms(x + a, b.bf16(p + "pre_feedforward_layernorm.weight"))
        else:
            h = rms(x + a, b.bf16(p + "post_attention_layernorm.weight"))
        x = x + a
        g = h @ w4(p + "mlp.gate_proj.weight", e.inter, e.d).T
        u = h @ w4(p + "mlp.up_proj.weight", e.inter, e.d).T
        f = (act(g) * u) @ w4(p + "mlp.down_proj.weight", e.d, e.inter).T
        if e.gemma:
            f = rms(f, b.bf16(p + "post_feedforward_layernorm.weight"))
        x = x + f
    last = rms(x[-1:], b.bf16("model.norm.weight"))
    if e.tied:
        head = b.bf16("model.embed_tokens.weight")
    else:
        head = w4("lm_head.weight", e.vocab, e.d)
    return (last @ head.T)[0]

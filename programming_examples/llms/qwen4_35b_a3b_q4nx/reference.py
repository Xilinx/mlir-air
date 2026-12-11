# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Qwen4-35B-A3B text model on the CPU, float32, on the bundle's dequantized
weights: the reference the NPU decode is checked against. Experts are
dequantized as the router picks them.

The math is FastFlowLM's (FLM_DLL/detail/qwen4_moe_npu/qwen4_moe_forward.cpp)
and transformers' qwen4_moe:

  res        4 streams [HC, D]; every stream starts as the token's embedding
  mixer      xn_s = rms(res_s) norm_s; gate = up . silu(down . xn / HC);
             x = mean_s xn_s * sigmoid(gate_s); inj_s = inject_s . xn / HC
  combine    res_s += 2 sigmoid(inj_s) out
  layer      [n-gram block] -> hc_attn mix -> GDN / attention -> combine ->
             hc_ffn mix -> MoE -> combine
  head       the head mixer (no inject), then lm_head (no final norm)

Reference(w).forward(ids) runs the new tokens `ids` after those already seen
(KV cache, conv and recurrent state, indexer keys and the n-gram block's
history carry over) and returns the logits of the last one.

Every dense projection goes through one method of the class (hc_down, hc_up,
gdn_in, attn_in, out_proj, shared_gu, shared_down) and the routed experts
through experts(): the NPU prefill (prefill.py) runs the same model with them
on the fused prefill device, the rest of it on the host as FastFlowLM's
prefill does.
"""

import argparse
import math
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import qwen4_35b_a3b_q4nx_weights as W


def rmsnorm(x, w, eps=W.EPS):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def l2norm(x, eps=1e-6):
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


def rope(x, pos):
    """Rotate-half RoPE on the first ROPE_DIM dims of x [L, heads, dim]
    (text positions: the interleaved M-RoPE's three sections all read the
    same position)."""
    half = W.ROPE_DIM // 2
    inv = 1.0 / (W.THETA ** (torch.arange(0, W.ROPE_DIM, 2).float() / W.ROPE_DIM))
    f = pos.float()[:, None] * inv[None]  # [L, half]
    cos, sin = f.cos()[:, None], f.sin()[:, None]
    x1, x2 = x[..., :half], x[..., half : W.ROPE_DIM]
    return torch.cat(
        [x1 * cos - x2 * sin, x2 * cos + x1 * sin, x[..., W.ROPE_DIM :]], -1
    )


def t(a):
    return torch.from_numpy(np.ascontiguousarray(a))


def streams(x):
    """[L, HCD] -> [L, HC, D]."""
    return x.view(x.shape[0], W.HC, W.D)


class Reference:
    def __init__(self, w, layers=None):
        self.w = w
        self.layers = list(range(W.N_LAYERS)) if layers is None else layers
        self.p = {}  # per-layer dense weights, as torch
        self.head_mixer = None
        self.reset()

    def reset(self):
        self.pos = 0
        self.tokens = []  # every token seen (the n-gram block's context)
        self.kv = {}  # attention layer -> (K [L, NKV, DH], V)
        self.idx_raw = {}  # attention layer -> raw indexer keys [L, IDX_DH]
        self.conv = {}  # GDN layer -> last CONV - 1 inputs [CONV - 1, QKV]
        self.state = {}  # GDN layer -> S [NVH, DK, DV]
        # n-gram block: normed conv inputs of the last (PLE_CONV - 1) * 3
        self.ple_hist = torch.zeros((W.PLE_CONV - 1) * W.PLE_NGRAM, W.HCD)

    def weights(self, l):
        if l not in self.p:
            w = self.w
            mix = w.attn(l) if W.is_attention(l) else w.gdn(l)
            p = dict(
                mix=[t(a) for a in mix],
                hc_attn=[t(a) for a in w.mixer(l, "hc_attn")],
                hc_ffn=[t(a) for a in w.mixer(l, "hc_ffn")],
                router=[t(a) for a in w.router(l)],
                shared=[t(a) for a in w.shared(l)],
            )
            if W.is_attention(l):
                p["indexer"] = [t(a) for a in w.indexer(l)]
            if l == W.PLE_LAYER:
                p["ple"] = [t(a) for a in w.ple(l)]
            self.p[l] = p
        return self.p[l]

    # ---- the projections (the NPU prefill's GEMMs) ----------------------

    def hc_down(self, key, m, xn):
        return xn @ m[1].T

    def hc_up(self, key, m, lo):
        return lo @ m[2].T

    def gdn_in(self, l, x):
        """(qkv, z, alpha, beta) projections."""
        qkv_w, z_w, _, al_w, be_w = self.weights(l)["mix"][:5]
        return x @ qkv_w.T, x @ z_w.T, x @ al_w.T, x @ be_w.T

    def attn_in(self, l, x):
        """(q, gate, k, v) projections."""
        q_w, g_w, k_w, v_w = self.weights(l)["mix"][:4]
        return x @ q_w.T, x @ g_w.T, x @ k_w.T, x @ v_w.T

    def out_proj(self, l, o):
        """ssm_out or o_proj."""
        return o @ self.weights(l)["mix"][2 if not W.is_attention(l) else 4].T

    def shared_gu(self, l, x):
        sg, su, _ = self.weights(l)["shared"]
        return x @ sg.T, x @ su.T

    def shared_down(self, l, h):
        return h @ self.weights(l)["shared"][2].T

    def experts(self, l, x, idx, top):
        """The routed experts' weighted sum, expert by expert over its rows."""
        out = torch.zeros_like(x)
        for e in torch.unique(idx).tolist():
            rows, slot = (idx == e).nonzero(as_tuple=True)
            eg, eu, ed = (t(a) for a in self.w.expert(l, e))
            xe = x[rows]
            y = (F.silu(xe @ eg.T) * (xe @ eu.T)) @ ed.T
            out.index_add_(0, rows, y * top[rows, slot][:, None])
        if x.shape[0] > 1:
            self.w.expert.cache_clear()  # a prompt's: the layer's every expert
        return out

    # ---- hyper-connections (forward.cpp hc_mix / hc_combine) -------------

    def mix(self, m, res, key=None):
        """(x [L, D], inj [L, HC] or None) of mixer m over res [L, HCD]."""
        norm, down, up, inject = m
        L = res.shape[0]
        xn = rmsnorm(streams(res), norm.view(W.HC, W.D)).reshape(L, W.HCD)
        gate = self.hc_up(key, m, F.silu(self.hc_down(key, m, xn) / W.HC))
        x = (streams(xn) * torch.sigmoid(streams(gate))).mean(1)
        inj = None if inject is None else xn @ inject.T / W.HC
        return x, inj

    @staticmethod
    def combine(res, out, inj):
        return res + (2 * torch.sigmoid(inj)[:, :, None] * out[:, None, :]).reshape(
            res.shape
        )

    # ---- n-gram block (forward.cpp ple_products / ple_block) -------------

    def ple_kv(self, l, L):
        """The n-gram block's key and value products of the last L tokens
        ([L, HCD], [L, D]): they read only the tokens."""
        key_w, value_w = self.weights(l)["ple"][:2]
        emb = t(self.w.ngram.embed(self.tokens, self.pos, L))
        return emb @ key_w.T, emb @ value_w.T

    def ple(self, l, res):
        _, _, conv_w, nk, nq, nc = self.weights(l)["ple"]
        L = res.shape[0]
        key, value = self.ple_kv(l, L)
        key = streams(key)  # [L, HC, D]
        k = rmsnorm(key, nk.view(W.HC, W.D))
        q = rmsnorm(streams(res), nq.view(W.HC, W.D))
        sc = (k * q).sum(-1) / math.sqrt(W.D)  # [L, HC]
        g = torch.sigmoid(sc.abs().clamp_min(1e-6).sqrt() * sc.sign())
        gated = (value[:, None, :] * g[:, :, None]).reshape(L, W.HCD)
        n = rmsnorm(streams(gated), nc.view(W.HC, W.D)).reshape(L, W.HCD)
        # causal depthwise conv, dilation PLE_NGRAM: tap k reads position
        # P - (PLE_CONV - 1 - k) * PLE_NGRAM
        H = self.ple_hist.shape[0]
        hist = torch.cat([self.ple_hist, n])  # [H + L, HCD]
        acc = sum(
            conv_w[:, k]
            * hist[
                H
                - (W.PLE_CONV - 1 - k) * W.PLE_NGRAM : H
                - (W.PLE_CONV - 1 - k) * W.PLE_NGRAM
                + L
            ]
            for k in range(W.PLE_CONV)
        )
        self.ple_hist = hist[-H:].clone()
        return res + gated + F.silu(acc)

    # ---- mixers ---------------------------------------------------------

    def gdn(self, l, x):
        conv_w, norm_w, a, dt = self.weights(l)["mix"][5:]
        L = x.shape[0]
        qkv, z, al, be = self.gdn_in(l, x)
        prev = self.conv.get(l, torch.zeros(W.CONV - 1, W.QKV))
        hist = torch.cat([prev, qkv])  # [CONV - 1 + L, QKV]
        self.conv[l] = hist[-(W.CONV - 1) :].clone()
        # causal depthwise conv: out[t] = sum_j conv_w[:, j] * in[t - 3 + j]
        conv = sum(conv_w[:, j] * hist[j : j + L] for j in range(W.CONV))
        conv = F.silu(conv)
        q, k, v = conv.split([W.NK * W.DK, W.NK * W.DK, W.NVH * W.DV], -1)
        q = l2norm(q.view(L, W.NK, W.DK)).repeat_interleave(W.NVH // W.NK, 1)
        k = l2norm(k.view(L, W.NK, W.DK)).repeat_interleave(W.NVH // W.NK, 1)
        v = v.view(L, W.NVH, W.DV)
        q = q * W.DK**-0.5
        beta = torch.sigmoid(be)  # [L, NVH]
        g = a * F.softplus(al + dt)  # a = -exp(A_log)
        S = self.state.get(l, torch.zeros(W.NVH, W.DK, W.DV))
        out = torch.empty(L, W.NVH, W.DV)
        for i in range(L):
            S = S * g[i].exp()[:, None, None]
            mem = (S * k[i][:, :, None]).sum(1)  # [NVH, DV]
            delta = (v[i] - mem) * beta[i][:, None]
            S = S + k[i][:, :, None] * delta[:, None, :]
            out[i] = (S * q[i][:, :, None]).sum(1)
        self.state[l] = S
        z = z.view(L, W.NVH, W.DV)
        o = rmsnorm(out, norm_w) * torch.sigmoid(z)  # output_gate_type sigmoid
        return self.out_proj(l, o.reshape(L, -1))

    def selection(self, l, x, pos):
        """The keys each query attends to, bool [L, n]: causal, and past
        IDX_TOPK complete pools of IDX_POOL keys the indexer's top IDX_TOPK
        pools plus the unfinished pool (forward.cpp attn_block)."""
        iq_w, ik_w, iqn, ikn = self.weights(l)["indexer"]
        raw = x @ ik_w.T  # [L, IDX_DH]
        if l in self.idx_raw:
            raw = torch.cat([self.idx_raw[l], raw])
        self.idx_raw[l] = raw
        n = raw.shape[0]
        allow = torch.arange(n)[None] <= pos[:, None]
        nv = (pos + 1) // W.IDX_POOL  # complete pools each query sees
        sparse = (nv > W.IDX_TOPK).nonzero().flatten().tolist()
        if not sparse:
            return allow
        npool = n // W.IDX_POOL
        starts = torch.arange(npool) * W.IDX_POOL
        pools = raw[: npool * W.IDX_POOL].view(npool, W.IDX_POOL, W.IDX_DH).mean(1)
        pools = rope(rmsnorm(pools, ikn)[:, None], starts)[
            :, 0
        ]  # rope at the pool's start
        iq = rope(rmsnorm((x @ iq_w.T).view(-1, W.IDX_NH, W.IDX_DH), iqn), pos)
        for i in sparse:
            v = int(nv[i])
            score = (iq[i] @ pools[:v].T).relu().sum(0) / math.sqrt(W.IDX_DH)
            keep = score.topk(W.IDX_TOPK).indices
            row = torch.zeros(n, dtype=torch.bool)
            for b in keep.tolist():
                row[b * W.IDX_POOL : (b + 1) * W.IDX_POOL] = True
            row[v * W.IDX_POOL : int(pos[i]) + 1] = True  # the unfinished pool
            allow[i] = row
        return allow

    def attention(self, l, x):
        qn, kn = self.weights(l)["mix"][5:]
        L = x.shape[0]
        pos = torch.arange(self.pos, self.pos + L)
        q, gate, k, v = self.attn_in(l, x)
        q = rope(rmsnorm(q.view(L, W.NQ, W.DH), qn), pos)
        k = rope(rmsnorm(k.view(L, W.NKV, W.DH), kn), pos)
        v = v.view(L, W.NKV, W.DH)
        if l in self.kv:
            k = torch.cat([self.kv[l][0], k])
            v = torch.cat([self.kv[l][1], v])
        self.kv[l] = (k, v)
        allow = self.selection(l, x, pos)
        rep = W.NQ // W.NKV
        kk, vv = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        s = torch.einsum("qhd,khd->hqk", q, kk) * W.DH**-0.5
        s = s.masked_fill(~allow[None], float("-inf"))
        o = torch.einsum("hqk,khd->qhd", s.softmax(-1), vv).reshape(L, -1)
        o = o * torch.sigmoid(gate)
        return self.out_proj(l, o)

    def router_logits(self, l, x):
        return x @ self.weights(l)["router"][0].T

    def route(self, l, x):
        """Each row's TOP_K experts and their normalized weights."""
        probs = self.router_logits(l, x).softmax(-1)
        top, idx = probs.topk(W.TOP_K, -1)
        return idx, top / top.sum(-1, keepdim=True)

    def moe(self, l, x):
        """The MoE block; also returns each row's (experts, weights)."""
        sgate = self.weights(l)["router"][1]
        idx, top = self.route(l, x)
        out = self.experts(l, x, idx, top)
        sg, su = self.shared_gu(l, x)
        shared = self.shared_down(l, F.silu(sg) * su)
        out = out + torch.sigmoid(x @ sgate)[:, None] * shared
        return out, (idx, top)

    def layer(self, l, res, collect=None):
        p = self.weights(l)
        if l == W.PLE_LAYER:
            res = self.ple(l, res)
        x, inj = self.mix(p["hc_attn"], res, (l, "hc_attn"))
        mix = self.attention(l, x) if W.is_attention(l) else self.gdn(l, x)
        res = self.combine(res, mix, inj)
        x, inj = self.mix(p["hc_ffn"], res, (l, "hc_ffn"))
        m, route = self.moe(l, x)
        res = self.combine(res, m, inj)
        if collect is not None:
            collect[l] = dict(mix=mix, route=route, out=res)
        return res

    def head(self, res):
        """The head mixer's output [L, D] (lm_head's input)."""
        if self.head_mixer is None:
            self.head_mixer = [
                None if a is None else t(a) for a in self.w.mixer(None, None)
            ]
        return Reference.mix(self, self.head_mixer, res, None)[0]

    def handoff(self):
        """The decode's inputs (Q4Decoder.seed's arguments) for every token so
        far: per attention layer its K and V rows and raw indexer keys, per
        GDN layer its conv history and state, the n-gram block's tokens and
        history."""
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
            [self.idx_raw[l].numpy() for l in att],
        )

    @torch.no_grad()
    def forward(self, ids, collect=None, lm=True):
        self.tokens += list(ids)
        res = t(self.w.embed(ids)).repeat(1, W.HC)  # [L, HCD]
        for l in self.layers:
            res = self.layer(l, res, collect)
        self.pos += len(ids)
        if not lm:
            return res
        return (self.head(res[-1:]) @ t(self.w.lm_head).T)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--steps", type=int, default=8)
    a = ap.parse_args()
    w = W.Qwen4Q4nx()
    tok = w.tokenizer()
    ids = tok.encode(a.prompt).ids
    ref = Reference(w)
    t0 = time.time()
    logits = ref.forward(ids)
    out = []
    for _ in range(a.steps):
        nxt = int(logits.argmax())
        out.append(nxt)
        logits = ref.forward([nxt])
    print(f"{a.prompt!r} -> {tok.decode(out)!r}  ids {out}  ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

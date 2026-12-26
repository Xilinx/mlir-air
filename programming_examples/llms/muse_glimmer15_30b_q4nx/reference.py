# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Muse Glimmer 1.5 30B text model on the CPU, float32, on the bundle's
dequantized weights: the reference the NPU is checked against.

Reference(w).forward(ids) runs the new tokens `ids` after those already seen
(the KV caches carry over) and returns the logits of the last one.

A layer dequantized to float32 is about 1.8 GB, all 52 about 92 GB, so the
reference keeps only the `cache_layers` most recently used layers (default
$MUSE_REF_CACHE_LAYERS, else 8) and dequantizes the others as it reaches
them; the LM head is applied in row slices.
"""

import argparse
import collections
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import muse_glimmer15_30b_q4nx_weights as W

LM_SLICE = 8192  # lm_head rows dequantized at a time


def rmsnorm(x, w=None, eps=W.EPS):
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return y if w is None else y * w


def rope(x, pos):
    """Rotate-half RoPE over the whole head of x [L, heads, DH]."""
    half = W.DH // 2
    inv = 1.0 / (W.THETA ** (torch.arange(0, W.DH, 2).float() / W.DH))
    f = pos.float()[:, None] * inv[None]  # [L, half]
    cos, sin = f.cos()[:, None], f.sin()[:, None]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1)


def t(a):
    return torch.from_numpy(np.ascontiguousarray(a))


def softcap(z):
    """The model's logits from the LM head's: cap * tanh(z * mult / cap)."""
    return W.SOFTCAP * torch.tanh(z * (W.OUTPUT_MULTIPLIER / W.SOFTCAP))


class Reference:
    def __init__(self, w, layers=None, cache_layers=None, window=W.WINDOW):
        self.w = w
        self.window = window
        self.layers = list(range(W.N_LAYERS)) if layers is None else layers
        if cache_layers is None:
            cache_layers = int(os.environ.get("MUSE_REF_CACHE_LAYERS", "8"))
        self.cache_layers = cache_layers
        self.p = collections.OrderedDict()  # layer -> weights as torch, LRU
        self.reset()

    def reset(self):
        self.pos = 0
        self.kv = {}  # layer -> (K [L, NKV, DH], V), every position

    def weights(self, l):
        if l in self.p:
            self.p.move_to_end(l)
            return self.p[l]
        w = self.w
        p = dict(
            attn=[t(a) for a in w.attn(l)],
            norms=[t(a) for a in w.norms(l)],
            mlp=[t(a) for a in w.mlp(l)],
        )
        if self.cache_layers > 0:
            self.p[l] = p
            while len(self.p) > self.cache_layers:
                self.p.popitem(last=False)
        return p

    def attention(self, l, x, p):
        q_w, g_w, k_w, v_w, o_w, qn, kn = p["attn"]
        L = x.shape[0]
        pos = torch.arange(self.pos, self.pos + L)
        q = rmsnorm((x @ q_w.T).view(L, W.NQ, W.DH), qn)
        k = rmsnorm((x @ k_w.T).view(L, W.NKV, W.DH), kn)
        v = (x @ v_w.T).view(L, W.NKV, W.DH)
        if not W.is_full(l):
            q, k = rope(q, pos), rope(k, pos)
        if l in self.kv:
            k = torch.cat([self.kv[l][0], k])
            v = torch.cat([self.kv[l][1], v])
        self.kv[l] = (k, v)
        rep = W.NQ // W.NKV
        kk, vv = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        s = torch.einsum("qhd,khd->hqk", q, kk) * W.DH**-0.5
        key = torch.arange(k.shape[0])[None]
        mask = key > pos[:, None]  # key after query
        if not W.is_full(l):  # a key is kept iff query - key < window
            mask |= pos[:, None] - key >= self.window
        s = s.masked_fill(mask[None], float("-inf"))
        o = torch.einsum("hqk,khd->qhd", s.softmax(-1), vv).reshape(L, -1)
        o = o * torch.sigmoid(x @ g_w.T)
        return o @ o_w.T

    @staticmethod
    def mlp(x, p):
        gate, up, down = p["mlp"]
        return (F.silu(x @ gate.T) * (x @ up.T)) @ down.T

    def layer(self, l, x, collect=None):
        p = self.weights(l)
        n_in, n_pa, n_pf, n_po = p["norms"]
        a = rmsnorm(self.attention(l, rmsnorm(x, n_in), p), n_pa, W.POST_EPS)
        x = x + a
        m = rmsnorm(self.mlp(rmsnorm(x, n_pf), p), n_po, W.POST_EPS)
        out = x + m
        if collect is not None:
            collect[l] = dict(attn=a, mlp=m, out=out)
        return out

    def lm_head(self, h):
        """Logits [VOCAB] of the final-normed row h [D], softcapped."""
        z = torch.cat(
            [
                t(self.w.lm_head_rows(r, min(r + LM_SLICE, W.VOCAB))) @ h
                for r in range(0, W.VOCAB, LM_SLICE)
            ]
        )
        return softcap(z)

    @torch.no_grad()
    def forward(self, ids, collect=None, lm=True):
        x = rmsnorm(t(self.w.embed(ids)))
        for l in self.layers:
            x = self.layer(l, x, collect)
        self.pos += len(ids)
        if not lm:
            return x
        return self.lm_head(rmsnorm(x[-1], t(self.w.final_norm())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--steps", type=int, default=8)
    a = ap.parse_args()
    w = W.MuseQ4nx()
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

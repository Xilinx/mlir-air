# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The 8-row verify pass of GPT-OSS-20B with every matmul and the attention
on the NPU, one kernel-test module at a time, and the host doing the rest
(norms, K/V bias and RoPE, routing, score weighting, residuals).

This stages the device arithmetic of the fused pass without its dataflow: a
prompt fills the cache through the CPU Reference, then 8 tokens go through
all 24 layers here and through the Reference, and the per-layer hidden
states and each row's next-token argmax are compared.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "kernel_tests"))

import model_b8 as M  # noqa: E402

g = M.g
TOK, R, BB, NCB = M.TOK, M.R, M.BB, M.NCB


def bf(a):
    return np.asarray(a, np.float32).astype(bfloat16)


class Module:
    """A kernel-test module compiled and loaded in its own directory."""

    def __init__(self, root, name, compile_kernel, module):
        from air.backend.xrt import XRTBackend

        self.dir = Path(root) / name
        self.dir.mkdir(parents=True, exist_ok=True)
        os.chdir(self.dir)
        compile_kernel()
        self.be = XRTBackend(
            instance_name=module[1], output_format="elf", stack_size=4096
        )
        self.run = self.be.load(self.be.compile(module[0]))
        self.calls, self.seconds = 0, 0.0

    def __call__(self, *args):
        os.chdir(self.dir)
        t0 = time.perf_counter()
        out = self.run(*args)
        self.seconds += time.perf_counter() - t0
        self.calls += 1
        return out


class StagedVerify:
    def __init__(self, w, root, pos):
        import attn_b8 as A
        import mx_b8 as X
        import q41_b8 as Q

        self.w, self.pos = w, pos
        L = pos + TOK
        self.nb = (L + 15) // 16
        b0 = max(0, pos - (M.WINDOW - 1)) // 16
        self.qkv = Module(
            root, "qkv", Q.compile_kernel, (Q.build_module(M.NRG_QKV, NCB), "q41_b8")
        )
        self.o = Module(
            root, "o", Q.compile_kernel, (Q.build_module(M.NRG_O, M.NCB_O), "q41_b8")
        )
        self.att = {
            0: Module(
                root,
                "att_full",
                A.compile_kernel,
                (A.build_module(self.nb, 0, self.nb, pos, 0), "attn_b8"),
            ),
            M.WINDOW: Module(
                root,
                "att_slide",
                A.compile_kernel,
                (A.build_module(self.nb, b0, self.nb, pos, M.WINDOW), "attn_b8"),
            ),
        }
        self.gu = Module(
            root, "gu", X.compile_kernel, (X.build_module(23, 2, "mx_gu"), "mx_gu")
        )
        self.dn = Module(
            root, "dn", X.compile_kernel, (X.build_module(23, 1, "mx_dn"), "mx_dn")
        )

    def raw(self, name):
        return self.w.raw(name).view(torch.uint8).numpy()

    def dense(self, mod, blocks, x, nrg, tiles=None):
        """x [8, K] (or its bfp16 tiles) through Q4_1 blocks [nrg, ncb, 4,
        BB] -> [8, nrg * 128]."""
        ncb = blocks.shape[1]
        xt = M.to_tiles2(x).reshape(ncb, M.CHUNK2) if tiles is None else tiles
        out = mod(
            np.ascontiguousarray(blocks), xt, np.zeros((nrg, R, TOK * M.RB), np.float32)
        )[2]
        return (
            np.asarray(out, np.float32)
            .reshape(nrg, R, TOK, M.RB)
            .transpose(2, 0, 1, 3)
            .reshape(TOK, -1)
        )

    def attention(self, layer, q, k_cache, v_cache, a):
        """q [8, 4096] raw; caches [L, 8 KV, 64] after bias and RoPE; -> the
        o_proj input tiles in two limbs [32 chunks, 2304]."""
        import attn_b8 as A

        win = M.WINDOW if M.is_sliding(layer) else 0
        cos, sin = (bf(t) for t in M.rope_rows(self.pos))
        nb = self.nb
        tiles = []
        for h in range(M.NKV):
            qr = bf(q[:, 512 * h : 512 * h + 512]).reshape(TOK, M.GQA, M.DH)
            bq = bf(a["bq"].numpy()[512 * h : 512 * h + 512])
            rw = np.concatenate([cos.ravel(), sin.ravel(), bq])
            sk = np.concatenate(
                [bf(a["sinks"].numpy()[8 * h : 8 * h + 8]), np.zeros(8, bfloat16)]
            )
            kc = np.zeros((16 * nb, M.DH), bfloat16)
            vc = np.zeros((16 * nb, M.DH), bfloat16)
            n = k_cache.shape[0]
            kc[:n] = bf(k_cache[:, h])
            vc[:n] = bf(v_cache[:, h])
            kb = kc.reshape(nb, 16, 8, 8).transpose(0, 2, 1, 3).reshape(nb, -1)
            vb = vc.reshape(nb, 2, 8, 8, 8).transpose(0, 1, 3, 2, 4).reshape(nb, -1)
            kv = np.ascontiguousarray(np.concatenate([kb, vb], 1))
            out = self.att[win](qr.ravel(), rw, sk, kv, np.zeros(A.OT, np.uint8))[4]
            tiles.append(np.asarray(out, np.uint8))
        return np.concatenate(tiles).reshape(M.NCB_O, M.CHUNK2)

    def expert(self, layer, e, x2):
        name = f"model.layers.{layer}.ffn_gate_up_down_exps.weight"
        t = self.w._f.get_slice(name)[e].view(torch.uint8).numpy()
        gu = np.ascontiguousarray(t[:46].reshape(23, 2, NCB, R, BB))
        dn = np.ascontiguousarray(t[46:].reshape(23, 1, NCB, R, BB))
        out = self.gu(
            gu,
            M.to_tiles2(x2).reshape(NCB, M.CHUNK2),
            np.zeros((23, R, TOK * M.RB), bfloat16),
        )[2]
        h = (
            np.asarray(out, np.float32)
            .reshape(23, R, TOK, M.RB)
            .transpose(2, 0, 1, 3)
            .reshape(TOK, -1)
        )
        out = self.dn(
            dn,
            M.to_tiles2(h).reshape(NCB, M.CHUNK2),
            np.zeros((23, R, TOK * M.RB), np.float32),
        )[2]
        y = (
            np.asarray(out, np.float32)
            .reshape(23, R, TOK, M.RB)
            .transpose(2, 0, 1, 3)
            .reshape(TOK, -1)
        )
        return y[:, : M.D].astype(np.float64)

    def layer(self, layer, h, cache):
        """h [8, D] float64 -> (h out, routed experts per row); cache = (k, v)
        [P, 8, 64] is extended by the 8 rows."""
        w, pos = self.w, self.pos
        n1, n2 = (t.double().numpy() for t in w.norms(layer))
        a = w.attn(layer)
        p = f"model.layers.{layer}.self_attn."
        qkv_blocks = np.concatenate(
            [self.raw(p + n + ".weight") for n in ("q_proj", "k_proj", "v_proj")]
        )
        y = self.dense(self.qkv, qkv_blocks, M.rmsnorm(h, n1), M.NRG_QKV)
        q, k, v = y[:, : M.DQ], y[:, M.DQ : M.DQ + M.DK], y[:, M.DQ + M.DK :]
        # front: bias, and RoPE on K, as the device's front core will
        cos, sin = M.rope_rows(pos)
        k = (k + a["bk"].numpy()).reshape(TOK, M.NKV, M.DH)
        k = np.concatenate(
            [
                k[..., :32] * cos[:, None] - k[..., 32:] * sin[:, None],
                k[..., 32:] * cos[:, None] + k[..., :32] * sin[:, None],
            ],
            -1,
        )
        v = (v + a["bv"].numpy()).reshape(TOK, M.NKV, M.DH)
        kc = np.concatenate([cache[0][:pos], k])
        vc = np.concatenate([cache[1][:pos], v])
        ot = self.attention(layer, q, kc, vc, a)
        o = self.dense(self.o, self.raw(p + "o_proj.weight"), None, M.NRG_O, tiles=ot)
        h = h + o[:, : M.D] + a["bo"].numpy()
        x2 = M.rmsnorm(h, n2)
        wr, br = (t.double().numpy() for t in w.router(layer))
        top, wts = M.route(x2, wr, br)
        ex, sc = M.plan(top, wts)
        moe = np.zeros((TOK, M.D))
        for e, s in zip(ex, sc):
            if e >= 0:
                moe += s[:, None] * self.expert(layer, int(e), x2)
        return h + moe, top


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--context", type=int, default=140)
    ap.add_argument("--root", default="/var/tmp/erweiw/stage_b8")
    ap.add_argument("--output")
    a = ap.parse_args()
    w = g.GptOssQ4nx()
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(w.path.parent / "tokenizer.json"))
    text = " ".join(
        ["Speculative decoding verifies a block of drafted tokens in one pass."]
        * (a.context // 8 + 8)
    )
    ids = tok.encode(text).ids[: a.context + TOK]
    assert len(ids) == a.context + TOK, "prompt shorter than the context"
    ref = g.Reference(w)
    ref.forward(ids[: a.context])
    caches = [
        (k.transpose(0, 1).double().numpy(), v.transpose(0, 1).double().numpy())
        for k, v in ref.kv
    ]
    collect = []
    ref.forward(ids[a.context :], collect=collect)
    sv = StagedVerify(w, a.root, a.context)
    h = w.embed(torch.tensor(ids[a.context :])).double().numpy()
    rows, t0 = [], time.time()
    for layer in range(M.LAYERS):
        h, top = sv.layer(layer, h, caches[layer])
        want, want_top = collect[layer]
        cos, rel = M.compare(h, want.numpy())
        same = sum(set(x) == set(y) for x, y in zip(top.tolist(), want_top.tolist()))
        rows.append(dict(layer=layer, cos=cos, rel=rel, same_experts=same))
        print(
            f"layer {layer:2d}: cos {cos:.6f} rel {rel:.2e} same experts {same}/8",
            flush=True,
        )
    head = w.lm_head().double().numpy()
    final = w.final_norm().double().numpy()
    got = (M.rmsnorm(h, final) @ head.T).argmax(-1)
    want = (M.rmsnorm(collect[-1][0].double().numpy(), final) @ head.T).argmax(-1)
    agree = int((got == want).sum())
    print(f"argmax agree {agree}/8: device {got.tolist()} reference {want.tolist()}")
    calls = {
        n: m.calls
        for n, m in (("qkv", sv.qkv), ("o", sv.o), ("gu", sv.gu), ("dn", sv.dn))
    }
    result = dict(
        context=a.context,
        layers=rows,
        argmax_agree=agree,
        device=got.tolist(),
        reference=want.tolist(),
        calls=calls,
        seconds=time.time() - t0,
        passed=bool(agree == TOK),
    )
    if a.output:
        Path(a.output).write_text(json.dumps(result, indent=2) + "\n")
    print("PASS!" if agree == TOK else "failed.")


if __name__ == "__main__":
    main()

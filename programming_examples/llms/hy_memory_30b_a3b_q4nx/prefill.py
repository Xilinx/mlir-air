# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Hy-Memory-30B-A3B prefill on the shared fused prefill device
(fused_spec.py): the projections and the attention are ops of the device;
the norms, RoPE and router run on the host.

A layer is its attention over the prompt's 128-token chunks, then the MoE over
every row: the q | k | v GEMM, q / k norm and RoPE on the host, attention, the
o GEMM; the router on the host (sigmoid, the top 8 by sigmoid + bias), then
the routed experts on the shared experts device (shared/moe/experts.py,
the row-split GEMM on all 32 cores: a layer's experts in one
up | gate run whose SiLU GLU drain writes the down's input, then one down
run). The shared
expert is one more expert, slot N_EXPERTS, every row's with weight 1; layer
0's dense FFN is its chunks in slots 0-7 and N_EXPERTS, all weight 1. The
GEMMs read the bundle's Q4_K blocks: the dense ones from this engine's copy,
the experts from the experts device's buffer, laid out as the decode's WE
with the up | gate row groups as the GLU drain takes them (Experts.pack),
plus the shared slot.

A prompt of 1025 to 2048 tokens runs each layer's attention half (input
norm, q | k | v, q / k norm, RoPE, attention, o) over the whole prompt in one
dispatch of the bfp16 kernel instead (shared/fused_prefill/attn_o.py; its
weights dequantized and packed on the first such prompt), the MoE as above.

prefill(ids) keeps each layer's K and V for the decode.
"""

import os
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

import moe_block as MB  # noqa: E402
import hy_memory_30b_a3b_q4nx_weights as W  # noqa: E402
from air_examples.llms.hy_memory_30b_a3b_q4nx import fused_spec as S  # noqa: E402
from air_examples.llms.shared.fused_prefill import device as D  # noqa: E402
from air_examples.llms.shared.fused_prefill import hostops as H  # noqa: E402
from air_examples.llms.shared.moe.experts import Experts, prefill_elf  # noqa: E402
from air_examples.llms.shared.fused_prefill.engine import (  # noqa: E402
    TO,
    Engine,
    built_max_len,
)

HOST_THREADS = 16
SPEC = "air_examples.llms.hy_memory_30b_a3b_q4nx.fused_spec"
BB = D.Q4K_BYTES
NCB_O = S.DQ // D.Q4K_COLS  # column blocks of the o projection


def row_groups(blocks):
    """A projection's row blocks [rows / 32, column blocks, BB] -> its row
    groups' column blocks [rows / 128 * column blocks, 4, BB]."""
    nb, ncb, _ = blocks.shape
    t = blocks.reshape(nb // 4, 4, ncb, BB).transpose(0, 2, 1, 3)
    return np.ascontiguousarray(t).reshape(-1, 4, BB)


def experts_we(w, layer):
    """A layer's expert slots as the decode's WE holds experts, [SLOTS,
    groups, 4, BB]: the routed experts, then the shared one."""
    gate, up, dn, (sg, su, sd) = w.ffn_blocks(layer)
    gu = np.concatenate([MB.interleave(up, gate, MB.E), MB.interleave(su, sg, 1)])
    d = np.concatenate([MB.down(dn, MB.E), MB.down(sd, 1)])
    return np.concatenate(
        [gu.reshape(S.SLOTS, -1, 4, BB), d.reshape(S.SLOTS, -1, 4, BB)], axis=1
    )


class HyPrefill(Engine):
    """The engine holds the experts in the device's layout of their blocks
    (hostops.q4k_prefill), apart from the decode's WE: every layer's, or with
    `we` "stream" one layer's, laid out before the layer's MoE."""

    def __init__(self, build_dir, w, layers=None, we=None):
        H.build(build_dir, HOST_THREADS)
        max_len = built_max_len(build_dir, S.max_len)
        from air_examples.llms.shared.fused_prefill.attn_o import AttnO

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
        spec = SPEC if max_len == S.max_len else f"{SPEC}:{max_len}"
        held = 1 if we == "stream" else len(self.layers)
        self.elf = prefill_elf(
            build_dir, spec, S.D_MODEL, S.I, held, S.SLOTS, [self.attn_o.module()]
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
        return np.asarray(self.w.raw(W.name(L, part))).reshape(-1, ncb, BB)

    def _load(self, we):
        w = self.w
        self.p = []
        lb = S.SLOTS * self.xeng.expert_bytes
        self.stream = we == "stream"
        if we not in (None, "stream"):
            raise ValueError(f"we is None or 'stream', not {we!r}")
        held = 1 if self.stream else len(self.layers)
        m = self.we_map = self.xeng.hold(held, S.SLOTS)
        sa = "self_attn."
        for j, L in enumerate(self.layers):
            raw = lambda part, n: self._raw(L, part, n)  # noqa: E731
            vec = lambda part: np.ascontiguousarray(  # noqa: E731
                w.vec(L, part), np.float32
            )
            n1, n2 = w.norms(L)
            router = bias = None
            if not W.is_dense(L):
                r, b = w.router(L)
                router = torch.from_numpy(np.ascontiguousarray(r.T, np.float32))
                bias = torch.from_numpy(np.ascontiguousarray(b, np.float32))
            qkv = np.concatenate(
                [raw(sa + f"{n}_proj.weight", MB.NCB_X) for n in "qkv"]
            )
            self._site(f"{j}.qkv", qkv, *S.SHAPES["qkv"])
            self._site(f"{j}.o", raw(sa + "o_proj.weight", NCB_O), *S.SHAPES["o"])
            self.p.append(
                dict(
                    n1=np.asarray(n1, np.float32),
                    n2=np.asarray(n2, np.float32),
                    router=router,
                    bias=bias,
                    qn=vec(sa + "q_norm.weight"),
                    kn=vec(sa + "k_norm.weight"),
                )
            )
            if not self.stream:
                self.xeng.pack(experts_we(w, L), m[j * lb : (j + 1) * lb])
        if not self.stream:
            self.xeng.we_bo.sync(TO)
        self.attn_setup()
        self.kvb = {j: self.kv_bo("a") for j in range(len(self.layers))}
        self.warm("0.qkv")

    # ---- a prompt ----

    def _t(self, k, t0):
        self.times[k] = self.times.get(k, 0.0) + time.perf_counter() - t0

    def prefill(self, ids):
        """The prompt's hidden states after the last layer, float32 [n, D]."""
        try:
            return self._prefill(ids)
        finally:
            self.elf.park()  # nothing resident while the context idles (elf_ctx)

    def _prefill(self, ids):
        self.resume()
        ids = [int(t) for t in np.asarray(ids).reshape(-1)]
        n = len(ids)
        if n > self.max_len:
            raise ValueError(f"prompt of {n} tokens exceeds max_len {self.max_len}")
        x = np.ascontiguousarray(self.w.embed(ids), np.float32)
        chunks = self.chunk_rows(n)
        self.kv = {}
        whole = self.attn_o.bucket(n) is not None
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
        return x

    def kv_rows(self):
        """Per layer (K, V) [n, NKV * DH]: K normed and roped, V raw; one
        layer's rows joined at a time."""
        for j in range(len(self.layers)):
            if self.kv[j] is None:
                yield self.attn_o.kv(j)
            else:
                yield np.concatenate(self.kv[j][0]), np.concatenate(self.kv[j][1])

    def _attn_all(self, j, x, chunks):
        kvb = self.kvb[j]
        t0 = time.perf_counter()
        for c, (r0, t) in enumerate(chunks):
            a = self.a_chunk(S.D_MODEL, c)
            H.rms_tile(x[r0 : r0 + t], self.p[j]["n1"], W.EPS, a[1], D.TM, D.TK)
            a[0].sync(TO)
        self._t("host", t0)
        pq = [self.gemm_start(f"{j}.qkv", c) for c in range(len(chunks))]
        att = []
        self.kv[j] = ([], [])
        for c, (r0, t) in enumerate(chunks):
            qkv = self.gemm_wait(pq[c], t)
            t0 = time.perf_counter()
            self._qk_post(j, kvb, c, r0, t, qkv)
            self._t("attn_pre", t0)
            att.append(self.attn_start(kvb, c, r0, t))
        pend = []
        for c, (r0, t) in enumerate(chunks):
            parts = self.attn_wait(att[c])
            t0 = time.perf_counter()
            a = self.a_chunk(S.DQ, c)
            h0 = 0
            for p in parts:
                self.o_read(p, t, h0, S.DQ, a[1])
                h0 += p["hg"]
            a[0].sync(TO)
            pend.append(self.gemm_start(f"{j}.o", c))
            self._t("attn_post", t0)
        return pend

    def _qk_post(self, j, kvb, c, r0, t, qkv):
        """q (normed, roped) into chunk c's attention q buffers; K (normed,
        roped) and V into the layer's records and the kept rows."""
        DQ, DH, p = S.DQ, S.DH, self.p[j]
        rope = (self.cs[r0 : r0 + t], self.sn[r0 : r0 + t], DH)
        ch = self.attn_chunk(kvb["op"], c)
        h0 = 0
        for part in ch["parts"]:
            hg = part["hg"]
            qm = self.q_stage(part)
            H.head_post(
                qkv, t, h0 * DH, hg, DH, None, p["qn"], W.EPS, rope, 1.0, qm,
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
            qkv, t, DQ, S.KV_HEADS, DH, None, p["kn"], W.EPS, rope, 1.0, kb,
            DH, nkv,
        )  # fmt: skip
        H.head_post(
            qkv, t, DQ + nkv, S.KV_HEADS, DH, None, None, W.EPS, None, 1.0,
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
        for c, (r0, t) in enumerate(chunks if pend else []):
            o = self.gemm_wait(pend[c], t)
            t0 = time.perf_counter()
            H.add_rms_tile(x[r0 : r0 + t], o, t, None, W.EPS, None, None, D.TM, D.TK)
            self._t("host", t0)
        t0 = time.perf_counter()
        if self.stream:
            lb = S.SLOTS * self.xeng.expert_bytes
            self.xeng.pack(experts_we(self.w, self.layers[j]), self.we_map[:lb])
            self.xeng.we_bo.sync(TO, lb, 0)
        self._t("stream", t0)
        t0 = time.perf_counter()
        p = self.p[j]
        h = H.round_bf16(H.rms(x, p["n2"], W.EPS))
        n = h.shape[0]
        top_i = np.empty((n, S.ROW_SLOTS), np.int64)
        top_v = np.ones((n, S.ROW_SLOTS), np.float32)
        # every row's last slot: the shared expert (a dense layer's chunk 8)
        top_i[:, W.TOP_K] = MB.E
        if p["router"] is None:  # a dense layer: chunks 0-7, weight 1
            top_i[:, : W.TOP_K] = np.arange(W.TOP_K)
        else:
            # transformers' HYV3TopKRouter: float32 sigmoid scores, the top
            # k by score + bias, their unbiased scores renormalized and scaled
            s = torch.sigmoid(torch.from_numpy(h) @ p["router"])
            _, ti = torch.topk(s + p["bias"], W.TOP_K, -1)
            tv = s.gather(1, ti)
            tv = tv / (tv.sum(-1, keepdim=True) + 1e-20) * W.ROUTER_SCALE
            top_i[:, : W.TOP_K], top_v[:, : W.TOP_K] = ti.numpy(), tv.numpy()
        self._t("router", t0)
        x += self._experts(j, h, top_i, top_v)

    def _experts(self, j, h, top_i, top_v):
        """The routed experts' weighted sum of h [n, D], on the experts device."""
        t0 = time.perf_counter()
        out = self.xeng.run(h, top_i, top_v, 0 if self.stream else j)
        self._t("experts", t0)
        return out


def _ref_logits(build_dir, w, ids, layers, fn, head):
    """The CPU reference's last-position logits for ids, kept in build_dir/ref_cache under a key of the bundle
    (path, size, modification time), the sources the logits come from (the reference module and the modules it
    imports, the modules of the weights' class and its bases), the layers and the ids: the reference runs float32
    over every layer (minutes at 2048 tokens) and gives the same logits every time.
    """
    import hashlib
    import inspect

    import reference as R

    mods = {R, *(sys.modules[c.__module__] for c in type(w).__mro__)}
    mods |= {m for m in vars(R).values() if inspect.ismodule(m)}
    mods |= {
        sys.modules[v.__module__]
        for v in vars(R).values()
        if hasattr(v, "__module__") and v.__module__ in sys.modules
    }
    srcs = sorted({m.__file__ for m in mods if getattr(m, "__file__", None)})
    st = os.stat(w.path)
    h = hashlib.sha256(repr((str(w.path), st.st_size, st.st_mtime_ns, layers)).encode())
    for src in srcs:
        h.update(Path(src).read_bytes())
    h.update(np.asarray(ids, np.int64).tobytes())
    path = Path(build_dir) / "ref_cache" / f"{h.hexdigest()[:24]}.npy"
    if path.exists():
        return np.load(path)
    ref = R.Reference(w, layers)
    want = (R.rmsnorm(ref.forward(ids, lm=False)[-1], fn) @ head.T).numpy()
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp.npy")
    np.save(tmp, want)
    os.replace(tmp, path)
    return want


def main():
    """The prefill of a prompt against the CPU reference: the last position's
    logits, by cosine and next token. The experts are streamed in a layer at a
    time unless --resident."""
    import argparse
    import tempfile

    import filelock
    import reference as R

    ap = argparse.ArgumentParser()
    ap.add_argument("build_dir", help="the fused prefill build (fused_build.py)")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--prompt-len", type=int, default=0, help="repeat to N tokens")
    ap.add_argument("--layers", type=int, default=W.N_LAYERS)
    ap.add_argument("--resident", action="store_true")
    ap.add_argument("--no-ref", action="store_true")
    ap.add_argument("--runs", type=int, default=1)
    args = ap.parse_args()

    w = W.HyMemoryQ4nx()
    ids = w.tokenizer().encode(args.prompt).ids
    if args.prompt_len:
        ids = (ids * (args.prompt_len // len(ids) + 1))[: args.prompt_len]
    layers = list(range(args.layers))
    t0 = time.perf_counter()
    # the device is held from the first context to the last dispatch
    with filelock.FileLock(os.path.join(tempfile.gettempdir(), "npu.lock")):
        pf = HyPrefill(args.build_dir, w, layers, None if args.resident else "stream")
        print(f"load {time.perf_counter() - t0:.1f} s")
        for _ in range(args.runs):
            pf.times, pf.by_op, pf.dev_t = {}, {}, 0.0
            pf.xeng.by_op, pf.xeng.dev_t = {}, 0.0
            t0 = time.perf_counter()
            x = pf.prefill(ids)
            dt = time.perf_counter() - t0
            ops = {
                k: round(v, 3) for k, v in sorted({**pf.by_op, **pf.xeng.by_op}.items())
            }
            tms = {k: round(v, 3) for k, v in sorted(pf.times.items())}
            print(f"{len(ids)} tokens: {dt:.3f} s; device {ops}; host {tms}")
        del pf
    if args.no_ref:
        return 0
    fn = torch.from_numpy(np.asarray(w.final_norm(), np.float32))
    head = torch.from_numpy(w.lm_head)
    got = R.rmsnorm(torch.from_numpy(x[-1]), fn) @ head.T
    want = torch.from_numpy(_ref_logits(args.build_dir, w, ids, layers, fn, head))
    cos = torch.nn.functional.cosine_similarity(got, want, dim=0)
    a, b = int(got.argmax()), int(want.argmax())
    print(f"{len(ids)} tokens: logits cos {cos:.5f}; next token {a} vs ref {b}")
    ok = a == b and cos > 0.98
    print("PASS!" if ok else "failed.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

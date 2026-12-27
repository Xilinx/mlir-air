# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# A Gated DeltaNet layer's step inputs on one core: the conv4 + SiLU of the new
# q/k/v projection against three earlier ones, q/k l2-normalized, alpha / beta
# from their projection, packed per value head as the step cores take them
# (shared/gdn/prep.py, or with --cc gdn_prep.cc as Qwen4 builds it).
import argparse
import os
import sys
import tempfile
import types
from pathlib import Path

import filelock
import numpy as np
import torch
import torch.nn.functional as F
from ml_dtypes import bfloat16

import common
import qwen36_35b_a3b_q4nx_weights as W
from air import api as air
from air.api import bf16, f32, i8, i32
from air.backend.xrt import XRTBackend

# llms/ is imported as the air_examples package, not through sys.path
sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(Path(__file__).resolve().parents[3])
]
from air_examples.llms.shared.gdn import prep as GP  # noqa: E402
from air_examples.llms.shared.moe import router as MR  # noqa: E402

# a check's bound on the relative L2 error
TOL = 0.03

HD, NV, NK = W.DK, W.NVH, W.NK
NCH = W.QKV // HD  # conv chunks of 128 channels
NRD = NCH // 4  # 512-row rounds of the projection
SLOT = HD + 32
RB, CB = 32, 256


def build_module(cc=False):
    """With cc, gdn_prep.o's kernels in place of prep.py's."""
    if cc:
        k_ = lambda n, s=(): air.extern(  # noqa: E731
            n, link_with="gdn_prep.o", scalars=list(s)
        )
        conv_k, l2n = k_("gdn_conv_cache", [i32]), k_("gdn_l2norm", [i32, i32])
        ab_zero, ab_mvm = k_("ab_zero"), k_("ab_mvm", [i32, i32])
        ab_act, pack = k_("ab_activate"), k_("gdn_pack", [i32])
    # each round's new projection rows; each chunk's cache and weights [x0, x1,
    # x2, w0, w1, w2, w3]
    U = air.tensor([NRD, 4 * HD], bf16)
    HX = air.tensor([NCH, 7 * HD], bf16)
    X = air.tensor([W.D], bf16)
    # [A | dt bias] f32 at the head of a block, then the projection's blocks
    AB = air.tensor([1 + 2 * W.D // CB, CB * RB], bf16)
    # the packed heads, then each chunk's next cache [x1, x2, x3]
    OUT = air.tensor([NV * 3 * SLOT + NCH * 3 * HD], bf16)
    # the other inputs in the order the core takes them, on one flow
    u_in, b_in, kvq_out = (air.channel(n) for n in ("UIn", "BIn", "KVQOut"))
    ho_out = air.channel("HOOut")

    with air.launch(name="gdn_prep") as launch:

        @launch.body
        def _():
            u_in.put(U)
            b_in.put(HX)
            b_in.put(X)
            b_in.put(AB)
            kvq_out.get(OUT[0 : NV * 3 * SLOT])
            ho_out.get(OUT[NV * 3 * SLOT :])
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    with air.herd(
                        [range(1)],
                        name="prep",
                        shape=(1,),
                        rounding_mode=None if cc else "downward",
                    ) as he:

                        @he.body
                        def _(tx):
                            p = he.private()
                            vec = None if cc else 16
                            u = air.alloc([4 * HD], bf16, scope=p, vector=vec)
                            hx = air.alloc([7 * HD], bf16, scope=p, vector=vec)
                            ho = air.alloc([3 * HD], bf16, scope=p, vector=vec)
                            cv = air.alloc([W.QKV], bf16, scope=p, vector=vec)
                            sf, a0, a1, st = (
                                air.alloc([16], f32, scope=p, vector=16)
                                for _ in range(4)
                            )
                            blk = air.alloc([CB * RB], bf16, scope=p)
                            x = air.alloc([W.D], bf16, scope=p)
                            xs = air.alloc([16], bf16, scope=p, vector=16)
                            ab = air.alloc([2 * NV], f32, scope=p)
                            if cc:
                                adt = air.alloc([4 * NV], bf16, scope=p)
                                kvq = air.alloc([3 * SLOT], bf16, scope=p)
                            else:
                                adt = air.alloc([8 * NV], i8, scope=p, vector=64)
                                kvq = air.alloc([6 * SLOT], i8, scope=p)
                            # q chunks (normed, scaled), k (normed), v
                            nq = NK // 4
                            for lo, hi, norm in (
                                (0, nq, 1),
                                (nq, 2 * nq, 0),
                                (2 * nq, NRD, None),
                            ):
                                for rd in air.sequential(lo, hi):
                                    u_in.get(u)
                                    for k in air.sequential(0, 4):
                                        c = rd * 4 + k
                                        b_in.get(hx)
                                        if cc:
                                            conv_k(hx, u, cv, ho, c)
                                        else:
                                            GP.gdn_conv_cache(hx, u, cv, ho, sf, c)
                                        ho_out.put(ho)
                                        if norm is None:
                                            continue
                                        if cc:
                                            l2n(cv, c, norm)
                                        else:
                                            GP.gdn_l2norm(cv, a0, a1, st, c, norm)
                            b_in.get(x)
                            b_in.get(blk)
                            if cc:
                                adt[:] = blk[0 : 4 * NV]
                                ab_zero(ab)
                            else:
                                GP.adt_bytes(adt, blk)
                                MR.router_zero(ab)
                            for rb in air.sequential(0, 2):
                                for cb in air.sequential(0, W.D // CB):
                                    b_in.get(blk)
                                    if cc:
                                        ab_mvm(blk, x, ab, rb, cb)
                                    else:
                                        MR.router_mvm(blk, x, ab, xs, rb, cb)
                            if cc:
                                ab_act(ab, adt)
                            else:
                                GP.ab_activate(ab, adt)
                            for h in air.sequential(0, NV):
                                if cc:
                                    pack(cv, ab, kvq, h)
                                else:
                                    GP.gdn_pack(cv, ab, kvq, h)
                                kvq_out.put(kvq)

    return launch.build(target="npu2")


def reference(w, layer, xs):
    """xs [4, D]: three earlier tokens' normed inputs, then this one's. ->
    (qkv, q, k, v, alpha, beta), exact math; q and k per key head, v, alpha
    and beta per value head."""
    qkv_w, _, _, al, be, conv, _, a, dt = (torch.from_numpy(t) for t in w.gdn(layer))
    x = torch.from_numpy(xs.astype(np.float32))
    qkv = (x @ qkv_w.T).to(torch.bfloat16).float()  # the projection's output
    y = F.silu(sum(conv[:, j] * qkv[j] for j in range(4)))
    q, k, v = y.split([NK * HD, NK * HD, NV * HD])
    q = F.normalize(q.view(NK, HD), dim=-1, eps=0) * HD**-0.5
    k = F.normalize(k.view(NK, HD), dim=-1, eps=0)
    alpha = torch.exp(a * F.softplus(x[3] @ al.T + dt))
    beta = torch.sigmoid(x[3] @ be.T)
    return qkv, q, k, v.view(NV, HD), alpha, beta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-p", "--print-module-only", action="store_true")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--cc",
        help="test gdn_prep.cc built with these flags instead (Qwen4: -DDECODE_F32_ACT)",
    )
    a = ap.parse_args()
    module = build_module(a.cc is not None)
    if a.print_module_only:
        print(module)
        raise SystemExit(0)
    if a.cc is not None:
        common.compile_kernel("gdn_prep", a.cc.split())
    w = W.Qwen36Q4nx()
    rng = np.random.default_rng(a.seed)
    xs = w.embed(rng.integers(0, W.VOCAB, 4))
    xs = (xs / np.sqrt((xs * xs).mean(-1, keepdims=True) + W.EPS)).astype(bfloat16)
    qkv, q, k, v, alpha, beta = reference(w, a.layer, xs)
    _, _, _, al, be, conv, _, A, dt = w.gdn(a.layer)
    # x3 this token's projection; each chunk's [x0, x1, x2, w0..w3]
    qb = qkv.numpy().astype(bfloat16).reshape(4, NCH, HD)
    wb = conv.astype(bfloat16).T.reshape(4, NCH, HD)
    hx = np.concatenate([qb[:3], wb], 0).transpose(1, 0, 2).reshape(NCH, 7 * HD)
    abw = np.concatenate([al, be]).reshape(2, RB, W.D // CB, CB).transpose(0, 2, 3, 1)
    abw = np.ascontiguousarray(abw.astype(bfloat16)).reshape(-1, CB * RB)
    adt = np.zeros((1, CB * RB), bfloat16)
    adt[0, : 4 * NV] = np.concatenate([A, dt]).astype(np.float32).view(bfloat16)
    abw = np.concatenate([adt, abw])
    be_ = XRTBackend(instance_name="gdn_prep")
    art = be_.compile(module)
    with filelock.FileLock(os.path.join(tempfile.gettempdir(), "npu.lock")):
        run = be_.load(art)
        out = run(
            qb[3],
            hx,
            xs[3],
            abw,
            np.zeros(NV * 3 * SLOT + NCH * 3 * HD, bfloat16),
        )
        be_.unload()
    out_kvq, out_ho = np.split(np.asarray(out[4]), [NV * 3 * SLOT])
    # the next conv cache: per chunk [x1, x2, x3], copies of bf16 rows, exact
    ho_want = np.concatenate(
        [hx.reshape(NCH, 7, HD)[:, 1:3].reshape(NCH, 2 * HD), qb[3].reshape(NCH, HD)],
        axis=1,
    )
    ho_got = out_ho.reshape(NCH, 3 * HD)
    ok = bool(np.array_equal(ho_got.view(np.uint16), ho_want.view(np.uint16)))
    print(f"conv cache [x1, x2, x3]: {'exact' if ok else 'BAD'}")
    kvq = out_kvq.reshape(NV, 3, SLOT)
    f32s = kvq.view(np.uint16)[:, :2, HD : HD + 2].copy().view(np.float32)[..., 0]
    got = dict(
        k=kvq[:, 0, :HD].astype(np.float32),
        v=kvq[:, 1, :HD].astype(np.float32),
        q=kvq[:, 2, :HD].astype(np.float32),
        alpha=f32s[:, 0],
        beta=f32s[:, 1],
    )
    rep = lambda t: t.repeat_interleave(NV // NK, 0).numpy()  # noqa: E731
    want = dict(k=rep(k), v=v.numpy(), q=rep(q), alpha=alpha.numpy(), beta=beta.numpy())
    for n in ("q", "k", "v", "alpha", "beta"):
        c, l2, e = common.compare(got[n], want[n])
        good = c > 0.999 and l2 < TOL
        ok &= good
        print(
            f"{n:5s} corr {c:.6f}  rel L2 {l2:.2e}  max rel err {e:.2e}"
            f"  {'ok' if good else 'BAD'}"
        )
    print("PASS!" if ok else "failed.")
    raise SystemExit(0 if ok else 1)

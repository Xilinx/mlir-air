# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# One KV head of GPT-OSS attention for 8 token rows through att_q, att_init,
# att_blk and att_fin on one core: its 8 query heads' q rows, the RoPE rows
# and q bias, its sinks, then the cache in 16-key blocks. Keys and values past
# P + 7 hold large garbage, which the masks and the V zeroing must keep out.
# Checked against float64 attention with sinks, sliding and full.
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import model_b8 as M  # noqa: E402
from air import api as air  # noqa: E402
from air.api import bf16, f32, i32, ui8  # noqa: E402

TOK, QH, DH = M.TOK, M.GQA, M.DH
DT = DH // 8
RW_LEN = 2 * TOK * 32 + QH * DH
OT = 2 * QH * DT * 72  # o_proj's x in two limbs
GARBAGE = 1e4


def compile_kernel():
    peano = os.environ["PEANO_INSTALL_DIR"]
    inc = Path(os.environ["MLIR_AIE_INSTALL_DIR"]) / "include"
    subprocess.run(
        [
            f"{peano}/bin/clang++",
            "-O2",
            "-std=c++20",
            "--target=aie2p-none-unknown-elf",
            "-DNDEBUG",
            "-D__AIE_API_AIE_ADF_HPP__",
            f"-I{inc}",
            "-c",
            str(HERE.parent / "kernels" / "attn_b8.cc"),
            "-o",
            "attn_b8.o",
        ],
        check=True,
    )


def build_module(nb, b0, b1, pos, win):
    k_ = lambda n, s=(): air.extern(
        n, link_with="attn_b8.o", scalars=list(s)
    )  # noqa: E731
    att_q, att_init = k_("att_q"), k_("att_init")
    att_blk, att_fin = k_("att_blk", [i32, i32, i32]), k_("att_fin")
    Q = air.tensor([TOK * QH * DH], bf16)
    RW = air.tensor([RW_LEN], bf16)
    SK = air.tensor([16], bf16)
    KV = air.tensor([nb, 2 * 16 * DH], bf16)
    O = air.tensor([OT], ui8)
    c_in, kv_in, o_out = air.channel("In"), air.channel("KvIn"), air.channel("Out")

    with air.launch(name="attn_b8") as launch:

        @launch.body
        def _():
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    c_in.put(Q)
                    c_in.put(RW)
                    c_in.put(SK)
                    for b in air.sequential(b0, b1):
                        kv_in.put(KV[b, :])
                    o_out.get(O)
                    with air.herd([range(1)], name="att", shape=(1,)) as h:

                        @h.body
                        def _(tx):
                            p = h.private()
                            qr = air.alloc([TOK * QH * DH], bf16, scope=p)
                            rw = air.alloc([RW_LEN], bf16, scope=p)
                            sk = air.alloc([16], bf16, scope=p)
                            qb = air.alloc([TOK * 2 * DT * 72], ui8, scope=p)
                            kvb = air.alloc([2 * 16 * DH], bf16, scope=p)
                            kf = air.alloc([4 * DT * 72], ui8, scope=p)
                            vf = air.alloc([4 * DT * 72], ui8, scope=p)
                            m = air.alloc([TOK * 16], bf16, scope=p)
                            s = air.alloc([160], bf16, scope=p)
                            y = air.alloc([TOK * (DT + 1) * 64], f32, scope=p)
                            ot = air.alloc([OT], ui8, scope=p)
                            c_in.get(qr)
                            c_in.get(rw)
                            c_in.get(sk)
                            att_q(qr, rw, qb)
                            att_init(sk, m, y)
                            for b in air.sequential(b0, b1):
                                kv_in.get(kvb)
                                att_blk(
                                    qb,
                                    kvb,
                                    kf,
                                    vf,
                                    m,
                                    s,
                                    y,
                                    b,
                                    pos,
                                    win,
                                )
                            att_fin(y, m, sk, ot)
                            o_out.put(ot)

    return launch.build(target="npu2")


def build_bench(reps, block, pos, win):
    """One core: att_blk `reps` times on one block already in L1, at the given
    block index and P, to time the kernel without its DMA."""
    k_ = lambda n, s=(): air.extern(
        n, link_with="attn_b8.o", scalars=list(s)
    )  # noqa: E731
    att_q, att_init = k_("att_q"), k_("att_init")
    att_blk, att_fin = k_("att_blk", [i32, i32, i32]), k_("att_fin")
    Q = air.tensor([TOK * QH * DH], bf16)
    RW = air.tensor([RW_LEN], bf16)
    SK = air.tensor([16], bf16)
    KV = air.tensor([2 * 16 * DH], bf16)
    O = air.tensor([OT], ui8)
    c_in, o_out = air.channel("In"), air.channel("Out")

    with air.launch(name="attn_bench") as launch:

        @launch.body
        def _():
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    for t in (Q, RW, SK, KV):
                        c_in.put(t)
                    o_out.get(O)
                    with air.herd([range(1)], name="att", shape=(1,)) as h:

                        @h.body
                        def _(tx):
                            p = h.private()
                            qr = air.alloc([TOK * QH * DH], bf16, scope=p)
                            rw = air.alloc([RW_LEN], bf16, scope=p)
                            sk = air.alloc([16], bf16, scope=p)
                            qb = air.alloc([TOK * 2 * DT * 72], ui8, scope=p)
                            kvb = air.alloc([2 * 16 * DH], bf16, scope=p)
                            kf = air.alloc([4 * DT * 72], ui8, scope=p)
                            vf = air.alloc([4 * DT * 72], ui8, scope=p)
                            m = air.alloc([TOK * 16], bf16, scope=p)
                            s = air.alloc([160], bf16, scope=p)
                            y = air.alloc([TOK * (DT + 1) * 64], f32, scope=p)
                            ot = air.alloc([OT], ui8, scope=p)
                            for b in (qr, rw, sk, kvb):
                                c_in.get(b)
                            att_q(qr, rw, qb)
                            att_init(sk, m, y)
                            for _ in air.sequential(0, reps):
                                att_blk(qb, kvb, kf, vf, m, s, y, block, pos, win)
                            att_fin(y, m, sk, ot)
                            o_out.put(ot)

    return launch.build(target="npu2")


def bench_inputs(pos, nb):
    """Random q rows, RW rows at P, sinks and nb KV blocks for the benches."""
    rng = np.random.default_rng(0)
    bf = lambda a: np.asarray(a, np.float32).astype(bfloat16)  # noqa: E731
    qr = bf(rng.normal(0, 2, (TOK, QH, DH)))
    rw = np.concatenate(
        [t.ravel() for t in (bf(t) for t in M.rope_rows(pos))]
        + [bf(rng.normal(0, 0.5, (QH, DH))).ravel()]
    )
    sk = np.concatenate([bf(rng.normal(0, 2, QH)), np.zeros(8, bfloat16)])
    kv = bf(rng.normal(0, 1.5, (nb, 2 * 16 * DH)))
    return qr.ravel(), rw, sk, kv


def bench(block, pos, win, reps=20000):
    """Microseconds per att_blk call on one core, from two dispatch lengths
    (the difference removes the dispatch overhead)."""
    from air.backend.xrt import XRTBackend

    qr, rw, sk, kv = bench_inputs(pos, 1)
    per = {}
    for n in (reps, 3 * reps):
        be = XRTBackend(
            instance_name="attn_bench", output_format="elf", stack_size=4096
        )
        run = be.load(be.compile(build_bench(n, block, pos, win)))
        ts = []
        for _ in range(5):
            t0 = time.perf_counter()
            run(qr, rw, sk, kv[0], np.zeros(OT, np.uint8))
            ts.append(time.perf_counter() - t0)
        be.unload()
        per[n] = min(ts)
    return (per[3 * reps] - per[reps]) * 1e6 / (2 * reps)


def bench_stream(nbs=(128, 512)):
    """Microseconds per streamed block: build_module over all-interior
    blocks (P = 16 nb, full attention), two lengths."""
    from air.backend.xrt import XRTBackend

    per = {}
    for nb in nbs:
        pos = 16 * nb
        qr, rw, sk, kv = bench_inputs(pos, nb)
        be = XRTBackend(instance_name="attn_b8", output_format="elf", stack_size=4096)
        run = be.load(be.compile(build_module(nb, 0, nb, pos, 0)))
        ts = []
        for _ in range(5):
            t0 = time.perf_counter()
            run(qr, rw, sk, kv, np.zeros(OT, np.uint8))
            ts.append(time.perf_counter() - t0)
        be.unload()
        per[nb] = min(ts)
    a, b = nbs
    return (per[b] - per[a]) * 1e6 / (b - a)


def reference(qr, bq, cos, sin, kc, vc, sinks, pos, win):
    """o [8 tokens][8 heads][64] float64 from the same bf16 inputs."""
    q = qr.astype(np.float64) + bq[None].astype(np.float64)
    a, b = q[..., :32], q[..., 32:]
    c, s_ = cos[:, None].astype(np.float64), sin[:, None].astype(np.float64)
    q = np.concatenate([a * c - b * s_, b * c + a * s_], -1) / 8
    L = pos + TOK
    k, v = kc[:L].astype(np.float64), vc[:L].astype(np.float64)
    sc = np.einsum("thd,kd->thk", q, k)
    qp = pos + np.arange(TOK)[:, None]
    kp = np.arange(L)[None]
    keep = kp <= qp
    if win:
        keep &= kp > qp - win
    sc = np.where(keep[:, None], sc, -np.inf)
    sk = sinks.astype(np.float64)[None, :, None]
    mx = np.maximum(sc.max(-1, keepdims=True), sk)
    p = np.exp(sc - mx)
    return np.einsum("thk,kd->thd", p, v) / (p.sum(-1, keepdims=True) + np.exp(sk - mx))


def emulate(qr, bq, cos, sin, kc, vc, sinks, pos, win):
    """reference() with the kernel's operand formats: q, K, P, V and the
    output in two-limb bfp16 groups of 8 as the core tiles them (q and K over
    8 dims, P over 8 keys of a head, V over 8 keys of a dim, the output over
    8 dims of a token). V is zeroed past P + 7 only: keys a token must not
    see but that hold data share its tiles."""
    r = lambda a: sum(M.two_limbs(np.ascontiguousarray(a, np.float32)))  # noqa: E731
    bf = (
        lambda a: np.asarray(a, np.float32).astype(bfloat16).astype(np.float64)
    )  # noqa: E731
    q = bf(qr.astype(np.float32) + bq[None].astype(np.float32))
    a, b = q[..., :32], q[..., 32:]
    c, s_ = cos[:, None].astype(np.float64), sin[:, None].astype(np.float64)
    q = np.concatenate([bf(a * c - b * s_), bf(b * c + a * s_)], -1) / 8
    q = r(q).astype(np.float64)  # [t, h, 64], groups of 8 dims
    L = pos + TOK
    nk = -(-L // 16) * 16
    k = r(kc[:nk].astype(np.float32)).astype(np.float64)  # groups of 8 dims
    qp = pos + np.arange(TOK)[:, None]
    kp = np.arange(nk)[None]
    keep = kp <= qp
    if win:
        keep &= kp > qp - win
    sc = np.einsum("thd,kd->thk", q, k)
    sc = np.where(keep[:, None], sc, -np.inf)
    sk = sinks.astype(np.float64)[None, :, None]
    mx = np.maximum(sc.max(-1, keepdims=True), sk)
    pr = r(np.exp(sc - mx).astype(np.float32)).astype(np.float64)  # 8 keys
    out = np.zeros((TOK, QH, DH))
    v = np.where((kp[0] < L)[:, None], vc[:nk].astype(np.float32), 0)
    v = r(v.reshape(nk // 8, 8, DH).transpose(0, 2, 1)).reshape(nk // 8, DH, 8)
    v = v.transpose(0, 2, 1).reshape(nk, DH).astype(np.float64)
    for t in range(TOK):
        out[t] = pr[t] @ v / (pr[t].sum(-1, keepdims=True) + np.exp(sk[0] - mx[t]))
    return r(out).astype(np.float64)


def decode_ot(ot):
    """o_proj's x in two limbs (to_tiles2 chunks) -> [8 tokens][8 heads][64]."""
    return M.from_tiles2(ot, QH * DH).reshape(TOK, QH, DH)


def run_case(pos, win, seed, workdir):
    rng = np.random.default_rng(seed)
    bf = lambda a: np.asarray(a, np.float32).astype(bfloat16)  # noqa: E731
    qr = bf(rng.normal(0, 2, (TOK, QH, DH)))
    bq = bf(rng.normal(0, 0.5, (QH, DH)))
    cos, sin = (bf(t) for t in M.rope_rows(pos))
    sinks = bf(rng.normal(0, 2, QH))
    L = pos + TOK
    nb = (L + 15) // 16 + 1  # and one block of garbage past the end
    kc = bf(rng.normal(0, 1.5, (16 * nb, DH)))
    vc = bf(rng.normal(0, 1, (16 * nb, DH)))
    kc[L:] = bf(GARBAGE)
    vc[L:] = bf(GARBAGE)
    kb = kc.reshape(nb, 16, DT, 8).transpose(0, 2, 1, 3).reshape(nb, -1)
    vb = vc.reshape(nb, 2, 8, DT, 8).transpose(0, 1, 3, 2, 4).reshape(nb, -1)
    kv = np.ascontiguousarray(np.concatenate([kb, vb], 1))
    rw = np.concatenate([cos.ravel(), sin.ravel(), bq.ravel()])
    sk = np.concatenate([sinks, np.zeros(8, bfloat16)])
    b0 = max(0, pos - (win - 1)) // 16 if win else 0
    b1 = nb
    from air.backend.xrt import XRTBackend

    os.chdir(workdir)
    be = XRTBackend(instance_name="attn_b8", output_format="elf", stack_size=4096)
    run = be.load(be.compile(build_module(nb, b0, b1, pos, win)))
    out = run(qr.ravel(), rw, sk, kv, np.zeros(OT, np.uint8))[4]
    be.unload()
    got = decode_ot(out)
    exact = reference(qr, bq, cos, sin, kc, vc, sinks, pos, win)
    emul = emulate(qr, bq, cos, sin, kc, vc, sinks, pos, win)
    return M.compare(got, emul), M.compare(emul, exact), M.compare(got, exact)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output")
    ap.add_argument("--bench", action="store_true", help="time att_blk only")
    ap.add_argument("--bench-cases", default="interior,causal edge,window edge")
    ap.add_argument(
        "--bench-stream", action="store_true", help="and with the KV from DDR"
    )
    a = ap.parse_args()
    workdir = Path.cwd()
    compile_kernel()
    # (label, block, P, window): an interior block every token sees whole,
    # the block holding P .. P + 7 (causal edge), and a window's first block
    bench_cases = [
        ("interior", 2, 1000, 0),
        ("causal edge", 62, 1000, 0),
        ("window edge", 54, 1000, 128),
    ]
    if a.bench:
        if a.bench_stream:
            us = bench_stream()
            print(f"bench streamed interior blocks: {us:.2f} us per block", flush=True)
        for label, *c in bench_cases:
            if label in a.bench_cases.split(","):
                print(f"bench {label}: {bench(*c):.2f} us per block", flush=True)
        return
    cases = [(0, 0), (5, 128), (120, 128), (133, 128), (133, 0), (1000, 128), (1000, 0)]
    rows, ok = [], True
    for i, (pos, win) in enumerate(cases):
        (c_e, r_e), (c_f, r_f), (c_x, r_x) = run_case(pos, win, i, workdir)
        # With two-limb operands the bf16 intermediates (q after RoPE, the
        # scores, P) dominate what is left, which the format emulation does
        # not model: the kernel passes on its error against exact attention.
        passed = r_x < 1e-2
        ok &= passed
        rows.append(
            dict(
                pos=pos,
                window=win,
                vs_emulation=dict(cos=c_e, rel=r_e),
                emulation_vs_exact=dict(cos=c_f, rel=r_f),
                vs_exact=dict(cos=c_x, rel=r_x),
                passed=bool(passed),
            )
        )
        print(
            f"P={pos:5d} {'sliding' if win else 'full   '}: vs emulation {r_e:.2e}, "
            f"emulation vs exact {r_f:.2e}, vs exact {r_x:.2e} (cos {c_x:.6f})"
        )
    if a.output:
        Path(a.output).write_text(
            json.dumps(dict(passed=bool(ok), cases=rows), indent=2) + "\n"
        )
    print("PASS!" if ok else "failed.")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()

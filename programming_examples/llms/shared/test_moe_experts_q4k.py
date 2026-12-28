# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The Q4_K MoE experts kernel (builders/moe_experts_q4k.py) on the NPU against a float64 reference: J jobs of 256
rows, each of an expert picked at dispatch, at Hy-Memory-30B-A3B's / Qwen3-Coder-30B-A3B's expert shapes (E 2048,
intermediate 768). The experts are random Q4_K blocks as the model bundle stores them, laid out as the fused prefill
holds a layer's experts (the decode's WE order through hostops.q4k_prefill); the reference dequantizes them as
q4k_prefill rounds the constants. Two dispatches with different expert orders check that the per-job expert really
comes from the scalar arguments. argv[1] (optional): timed dispatches per order; argv[2]: jobs (default 8).
"""

import sys
import time
import types
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(Path(__file__).resolve().parents[2])
]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llama32_1b"))

import llama32_1b_prefill as P  # noqa: E402
from air_examples.llms.shared.builders import moe_experts_q4k as X  # noqa: E402
from air_examples.llms.shared.builders.bfp16_parts import kernel_objects  # noqa: E402
from air_examples.llms.shared.fused_prefill import hostops as H  # noqa: E402

E, INTER, NE = 2048, 768, 8
BB = 4736  # a Q4_K block as the bundle stores it: 32 output columns x 256 K


def bf(a):
    return np.asarray(a, np.float32).astype(bfloat16).astype(np.float64)


def q4k_blocks(rng, n, k, d):
    """Random Q4_K blocks of an [n][k] matrix (rows = output columns) of values about d * N(0, 1) wide: (blocks
    [n / 32][k / 256][BB] uint8, the values they hold [k][n] (x @ W orientation), as q4k_prefill rounds them).
    """
    nb, kb = n // 32, k // 256
    sc = rng.integers(20, 41, (nb, kb, 8, 32)).astype(np.uint8)  # [group][n]
    mn = rng.integers(20, 41, (nb, kb, 8, 32)).astype(np.uint8)
    q = rng.integers(0, 16, (nb, kb, 256, 32)).astype(np.uint8)  # [k][n]
    S = (
        np.full((nb, kb, 32), d / 4.6 / 30) * rng.uniform(0.8, 1.2, (nb, kb, 32))
    ).astype(bfloat16)
    M = (-7.5 * S.astype(np.float32) * rng.uniform(0.9, 1.1, (nb, kb, 32))).astype(
        bfloat16
    )
    blk = np.zeros((nb, kb, BB), np.uint8)
    blk[..., 0:256] = sc.reshape(nb, kb, 256)
    blk[..., 256:512] = mn.reshape(nb, kb, 256)
    blk[..., 512:4608] = (q[..., 0::2] | (q[..., 1::2] << 4)).reshape(nb, kb, 4096)
    blk[..., 4608:4672] = S.view(np.uint8)
    blk[..., 4672:4736] = M.view(np.uint8)
    # the packets' constants: bf16(sc S) and bf16(m M) in float32 arithmetic
    s = bf(
        sc.astype(np.float32) * S.astype(np.float32)[:, :, None, :]
    )  # [nb][kb][group][32]
    m = bf(mn.astype(np.float32) * M.astype(np.float32)[:, :, None, :])
    w = q * np.repeat(s, 32, axis=2) + np.repeat(m, 32, axis=2)  # [nb][kb][256 k][32 n]
    return blk, w.transpose(1, 2, 0, 3).reshape(k, n)


def row_groups(blocks):
    """[n / 32][k / 256][BB] -> [n / 128][k / 256][4][BB] (the row groups' column blocks)."""
    nb, kb, _ = blocks.shape
    return blocks.reshape(nb // 4, 4, kb, BB).transpose(0, 2, 1, 3)


def expert_we(gate, up, down):
    """An expert's groups as the fused prefill holds them: gate|up's slices [up slice s, gate slice s], then down's
    row groups, each its column blocks of 4 packets pairs -> q4k_prefill."""
    u, g = row_groups(up), row_groups(gate)
    gu = np.stack([u, g], axis=1).reshape(-1, 4, BB)
    raw = np.concatenate([gu, row_groups(down).reshape(-1, 4, BB)])
    return H.q4k_prefill(raw)


def main():
    from air.backend.xrt import XRTBackend

    iters = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    J = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    sh = X.Shapes(J, E, INTER, NE)
    H.build(".", 8)
    H.load(".")
    rng = np.random.default_rng(0)
    we, ws = [], []
    for e in range(NE):
        gb, gw = q4k_blocks(rng, INTER, E, 1 / np.sqrt(E))
        ub, uw = q4k_blocks(rng, INTER, E, 1 / np.sqrt(E))
        db, dw = q4k_blocks(rng, E, INTER, 1 / np.sqrt(INTER))
        we.append(expert_we(gb, ub, db))
        ws.append((gw, uw, dw))
    we = np.concatenate(we).view(np.int32).reshape(NE * sh.stride, 8, -1)
    x = rng.standard_normal((J, sh.R, E)).astype(bfloat16).astype(np.float32)
    pa = np.concatenate([X.pack_rows(sh, x[j]) for j in range(J)])

    kernel_objects(E, sh.tiles, q4k=True)
    mod = X.build_moe_experts_q4k(J, E, INTER, NE)
    backend = XRTBackend(
        **P._bfp16_backend("experts"),
        n_perf_iters=iters,
        n_warmup_iters=2 if iters else 0,
    )
    run = backend.compile_and_load(mod)
    ok = True
    for order in (np.resize(rng.permutation(NE), J), rng.integers(0, NE, J)):
        es = [np.int32(e) for e in order]
        ps = np.zeros((J * sh.R // 64, sh.d.kt, sh.d.a_strip // 2), bfloat16)
        out = np.zeros((J, sh.d.hm * sh.d.tm, sh.d.gn, sh.d.hn, sh.d.tn), bfloat16)
        t0 = time.perf_counter()
        r = run(pa, we, ps, out, *es)
        dt = time.perf_counter() - t0
        got = np.asarray(r[3], np.float32).reshape(J, sh.R, E)
        for j, e in enumerate(order):
            gw, uw, dw = ws[e]
            xf = np.asarray(x[j], np.float64)
            g, u = xf @ gw, xf @ uw
            ref = (g / (1 + np.exp(-g)) * u) @ dw
            # per row, against the row's largest output (bfp16 blocks share an exponent), as test_o_ffn_bfp16
            err = np.abs(got[j] - ref) / np.abs(ref).max(axis=1, keepdims=True)
            good = (
                bool(np.isfinite(got[j]).all())
                and err.max() < 0.1
                and err.mean() < 0.006
            )
            ok &= good
            if not good or j == 0:
                print(
                    f"job {j} expert {e}: max err {err.max():.2e} mean err {err.mean():.2e}"
                )
        lat = getattr(backend, "last_latency_us", None) if iters else None
        dev = f", device {lat / 1e3:.3f} ms per dispatch of {J} jobs" if lat else ""
        print(
            f"experts {list(order)}: {'PASS' if ok else 'FAIL'} (call {dt * 1e3:.1f} ms incl. host copies{dev})"
        )
    print("PASS!" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

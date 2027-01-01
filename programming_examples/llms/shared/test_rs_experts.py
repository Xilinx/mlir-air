# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The shared routed experts device (moe/experts.py: the row-split GEMM, a layer's experts one gate | up run
whose GLU drain writes the down's A and one down run, each a txn_batch sequence of many jobs) on the NPU against a float64
reference, at Hy-Memory-30B-A3B's / Qwen3-Coder-30B-A3B's expert shapes (E 2048, intermediate 768). At 768 the gate |
up op's GLU drain is three C tasks per shim channel (AIR splits it per round), so two jobs in flight would put six on
a channel's four-deep task queue: txn_batch has each job's C task k wait for the job before's first. The experts are
random Q4_K blocks as the model bundle stores them, laid out by Experts.pack; the reference dequantizes them as
hostops.q4k_prefill rounds the constants. python3 test_rs_experts.py BUILD_DIR builds the device into BUILD_DIR unless
it is there, then runs the cases; the last checks a row's sum is the same run alone as in its batch.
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
E, I = 2048, 768
BB = 4736  # a Q4_K block as the bundle stores it: 32 output columns x 256 K


def bf(a):
    return np.asarray(a, np.float32).astype(bfloat16).astype(np.float64)


def q4k_blocks(rng, n, k, d):
    """Random Q4_K blocks of an [n][k] matrix (rows = output columns): (blocks [n / 32][k / 256][BB] uint8, the
    values they hold [k][n], as q4k_prefill rounds them)."""
    nb, kb = n // 32, k // 256
    sc = rng.integers(20, 41, (nb, kb, 8, 32)).astype(np.uint8)
    mn = rng.integers(20, 41, (nb, kb, 8, 32)).astype(np.uint8)
    q = rng.integers(0, 16, (nb, kb, 256, 32)).astype(np.uint8)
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
    s = bf(sc.astype(np.float32) * S.astype(np.float32)[:, :, None, :])
    m = bf(mn.astype(np.float32) * M.astype(np.float32)[:, :, None, :])
    w = q * np.repeat(s, 32, axis=2) + np.repeat(m, 32, axis=2)
    return blk, w.transpose(1, 2, 0, 3).reshape(k, n)


def row_groups(blocks):
    """[n / 32][k / 256] blocks as 128-row groups of 4 blocks: [n / 128][k / 256][4]."""
    nb, kb, _ = blocks.shape
    return blocks.reshape(nb // 4, 4, kb, BB).transpose(0, 2, 1, 3)


def expert_units(gate, up, down):
    """An expert as the decode's WE holds it: gate | up row groups (up slice s, then gate slice s), then down's."""
    u, g = row_groups(up), row_groups(gate)
    gu = np.stack([u, g], axis=1).reshape(-1, 4, BB)
    return np.concatenate([gu, row_groups(down).reshape(-1, 4, BB)])


def main(build_dir, n_experts=8):
    from air_examples.llms.shared.fused_prefill import build as B
    from air_examples.llms.shared.fused_prefill.engine import TO
    from air_examples.llms.shared.moe.experts import Experts

    if not (Path(build_dir) / "manifest.json").exists():
        B.main(f"experts:{E}:{I}", [build_dir])
    eng = Experts(build_dir, E, I)
    rng = np.random.default_rng(0)
    units, ws = [], []
    for _ in range(n_experts):
        gb, gw = q4k_blocks(rng, I, E, 1 / np.sqrt(E))
        ub, uw = q4k_blocks(rng, I, E, 1 / np.sqrt(E))
        db, dw = q4k_blocks(rng, E, I, 1 / np.sqrt(I))
        units.append(expert_units(gb, ub, db))
        ws.append((gw, uw, dw))
    we = eng.hold(1, n_experts)
    eng.pack(np.stack(units), we[: n_experts * eng.expert_bytes])
    eng.we_bo.sync(TO)

    def ref(h, top_i, top_v):
        out = np.zeros((h.shape[0], E))
        hf = np.asarray(h, np.float64)
        for e in range(n_experts):
            rows, slot = np.nonzero(top_i == e)
            if not len(rows):
                continue
            gw, uw, dw = ws[e]
            g, u = hf[rows] @ gw, hf[rows] @ uw
            np.add.at(
                out,
                rows,
                top_v[rows, slot][:, None] * ((g / (1 + np.exp(-g)) * u) @ dw),
            )
        return out

    ok = True

    def case(name, top_i, top_v, parts):
        nonlocal ok
        h = rng.standard_normal((top_i.shape[0], E)).astype(bfloat16).astype(np.float32)
        t0 = time.perf_counter()
        got = eng.run(h, top_i, top_v, 0, parts=parts)
        dt = time.perf_counter() - t0
        want = ref(h, top_i, top_v)
        err = np.abs(got - want) / np.abs(want).max(axis=1, keepdims=True)
        good = bool(np.isfinite(got).all()) and err.max() < 0.1 and err.mean() < 0.01
        print(
            f"{name}: max err {err.max():.2e} mean err {err.mean():.2e} {dt * 1e3:.1f} ms {'PASS' if good else 'FAIL'}",
            flush=True,
        )
        ok &= good

    # one batch (parts 1): ne experts of `rows` rows each, so ne jobs back to back in each run
    for ne, rows in ((2, 100), (3, 64), (2, 300), (2, 512)):
        ti = np.repeat(np.arange(ne), rows)[:, None].astype(np.int64)
        case(
            f"{ne} experts x {rows} rows, one part",
            ti,
            np.ones((ne * rows, 1), np.float32),
            1,
        )
    # a top-8 routing of 300 rows over all the experts, in the engine's default parts
    ti = np.argsort(rng.random((300, n_experts)), axis=1)[:, :8].astype(np.int64)
    tv = rng.uniform(0.05, 0.3, ti.shape).astype(np.float32)
    case(f"top-8 routing of 300 rows over {n_experts} experts", ti, tv, 4)
    # a row's sum does not depend on the rest of the batch (expert_blocks): a skewed routing (experts of several
    # blocks, parts of mixed mg), its tails and a 128-row chunk run alone equal the whole batch's rows bit for bit
    p = 1.0 / np.arange(1, n_experts + 1) ** 1.5
    ti = np.stack(
        [rng.choice(n_experts, 4, replace=False, p=p / p.sum()) for _ in range(700)]
    ).astype(np.int64)
    tv = rng.uniform(0.05, 0.3, ti.shape).astype(np.float32)
    h = rng.standard_normal((700, E)).astype(bfloat16).astype(np.float32)
    whole = eng.run(h, ti, tv, 0)
    same = True
    for sl in (slice(1, 700), slice(129, 700), slice(256, 384)):
        same &= bool(np.array_equal(eng.run(h[sl], ti[sl], tv[sl], 0), whole[sl]))
    print(f"batch independence of 700 rows: {'PASS' if same else 'FAIL'}", flush=True)
    ok &= same
    print("PASS!" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1]) else 1)

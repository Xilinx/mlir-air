# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Two-tile-per-column matvec with fused residual add: D[M] = A[M, K] @ B[K] + R[M].
# BF16 input/output. 4-arg func signature (A, B, R, D) so the host can keep
# A and R as separate L3 BOs (no pre-pack).
#
# Each column runs two stacked herds connected by an intra-column
# npu_cascade channel:
#   - matvec_h (north): streams A and B from L3, accumulates a partial
#     dot product into a 32-lane L1 buffer.
#   - addr_h (south):   receives the partial via cascade, adds the
#     corresponding slice of R, writes D back to L3.
#
# AIE2P cascade payloads are fixed 512 bits = vector<32xbf16>, so the L1
# partial buffer is widened to 32 lanes even though only the first `m`
# (=8 default) are written. The cascade flows north→south on AIE2P, so
# matvec_h is pinned to a higher row than addr_h.
#
# Each row's dot product is a 32-lane f32 accumulator reduced once; the partial
# and the residual add round to nearest even.

import argparse

import numpy as np
from ml_dtypes import bfloat16

from air import api as air
from air.api import ops
from air.api.types import bf16, f32
from air.backend.xrt_runner import XRTRunner

CASCADE_WIDTH = 32  # AIE2P cascade payload, in bf16 lanes.
LANES = 32


def _matvec_rows(a, b, c, m, k, scope):
    """c[r] = bf16(c[r] + a[r, :] . b) for r < m, two rows at a time so the
    multiplies of one fill the load slots of the other."""
    for r in air.sequential(0, m, 2):
        # Allocated in the loop that uses them, so ping-pong sees core scratch.
        acc = [air.alloc([LANES], f32, scope=scope, vector=LANES) for _ in range(2)]
        s = air.alloc([16], f32, scope=scope, vector=16)
        sb = air.alloc([16], bf16, scope=scope, vector=16)
        for q in range(2):
            acc[q][:] = 0.0
        for i in air.sequential(0, k, LANES):
            for q in range(2):
                acc[q][:] = ops.fma(
                    ops.cast(a[r + q, i : i + LANES], f32),
                    ops.cast(b[i : i + LANES], f32),
                    acc[q][:],
                )
        for q in range(2):
            s[0:1] = ops.reduce_add(acc[q][:])
            s[0:1] = s[0:1] + ops.cast(c[r + q : r + q + 1], f32)
            # Rounded as a vector: a scalar f32 -> bf16 cast truncates.
            sb[:] = ops.cast(s[:], bf16)
            c[r + q : r + q + 1] = sb[0:1]


def build_module(M, K, m=8, k=512, n_cores=8, target="npu2"):
    """Build the 2-tile-per-column matvec+add module.

    Args:
        M: output / row count of A.
        K: inner dimension (must be divisible by `k`).
        m: rows per matvec micro-tile (must divide M / n_cores).
        k: K-chunk per matvec micro-tile (must divide K).
        n_cores: column count of each herd.
    """
    assert M % (m * n_cores) == 0
    assert K % k == 0
    assert k % LANES == 0 and m % 2 == 0 and m <= CASCADE_WIDTH

    M_per_core = M // n_cores
    M_div_m_per_core = M_per_core // m
    K_div_k = K // k

    A = air.tensor([M, K], bf16)
    B = air.tensor([K], bf16)
    R = air.tensor([M], bf16)
    D = air.tensor([M], bf16)

    mem_a = air.channel("memA", size=[n_cores])
    in_a = air.channel("inA", size=[n_cores])
    in_b = air.channel("inB", size=[1, 1], broadcast_shape=[n_cores, 1])
    in_r = air.channel("inR", size=[1, 1], broadcast_shape=[n_cores, 1])
    partial_cas = air.channel("partial_cas", size=[n_cores], channel_type="npu_cascade")
    out_d = air.channel("outD", size=[n_cores])

    with air.launch([range(1), range(1)], name="matvec_2tile_add") as launch:

        @launch.body
        def _(li, lj):
            for i in range(n_cores):
                # A: stream (m x k) micro-tiles to col i's memtile.
                rows = A[i * M_per_core : (i + 1) * M_per_core, :]
                mem_a.put(
                    rows.reshape(M_div_m_per_core, m, K_div_k, k).transpose(0, 2, 1, 3),
                    indices=[i],
                )
            # B: replay the same K-chunk stream per outer iter. R: broadcast
            # the full vector once and reuse via per-iter offset inside addr_h.
            in_b.put(B.reshape(K_div_k, k).broadcast_to(M_div_m_per_core, K_div_k, k))
            in_r.put(R)

            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    for i in range(n_cores):
                        for _ in air.sequential(0, M_div_m_per_core * K_div_k):
                            l2_a = air.alloc([m * k], bf16, scope=seg.private())
                            mem_a.get(l2_a, indices=[i])
                            in_a.put(l2_a, indices=[i])
                            air.dealloc(l2_a)

                    with air.herd(
                        [range(n_cores), range(1)],
                        name="matvec_h",
                        shape=(n_cores, 1),
                        at=(0, 3),
                        rounding_mode="to_nearest_even",
                    ) as h:

                        @h.body
                        def _(tx, ty):
                            p = h.private()
                            for _outer in air.sequential(0, M_div_m_per_core):
                                l1_part = air.alloc([CASCADE_WIDTH], bf16, scope=p)
                                l1_part[0:m] = 0.0
                                for _kc in air.sequential(0, K_div_k):
                                    l1_b = air.alloc([k], bf16, scope=p)
                                    in_b.get(l1_b, indices=[tx, ty])
                                    l1_a = air.alloc([m, k], bf16, scope=p)
                                    in_a.get(l1_a, indices=[tx])
                                    _matvec_rows(l1_a, l1_b, l1_part, m, k, p)
                                    air.dealloc(l1_a)
                                    air.dealloc(l1_b)
                                partial_cas.put(l1_part, indices=[tx])
                                air.dealloc(l1_part)

                    with air.herd(
                        [range(n_cores), range(1)],
                        name="addr_h",
                        shape=(n_cores, 1),
                        at=(0, 2),
                        # The C++ add never set a mode: the core's default.
                        rounding_mode="downward",
                    ) as h:

                        @h.body
                        def _(tx, ty):
                            p = h.private()
                            # Pull R once and reuse across all outer iters.
                            l1_r = air.alloc([M], bf16, scope=p)
                            in_r.get(l1_r, indices=[tx, ty])
                            for outer in air.sequential(0, M_div_m_per_core):
                                l1_part = air.alloc([CASCADE_WIDTH], bf16, scope=p)
                                l1_d = air.alloc([m], bf16, scope=p)
                                s = air.alloc([CASCADE_WIDTH], f32, scope=p, vector=16)
                                sb = air.alloc(
                                    [CASCADE_WIDTH], bf16, scope=p, vector=16
                                )
                                partial_cas.get(l1_part, indices=[tx])
                                at = tx * M_per_core + outer * m
                                s[0:m] = ops.cast(l1_part[0:m], f32) + ops.cast(
                                    l1_r[at : at + m], f32
                                )
                                sb[:] = ops.cast(s[:], bf16)
                                l1_d[:] = sb[0:m]
                                out_d.put(l1_d, indices=[tx])
                                air.dealloc(l1_d)
                                air.dealloc(l1_part)

            # Per-core D gets, after the segment so program order encodes
            # producer→consumer (#1671).
            for i in range(n_cores):
                out_d.get(D[i * M_per_core : (i + 1) * M_per_core], indices=[i])

    return launch.build(target=target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="matvec_2tile_add.py",
        description="Two-tile-per-col BF16 matvec with fused residual add: "
        "D = A @ B + R",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("-p", "--print-module-only", action="store_true")
    parser.add_argument("--m", type=int, default=2048)
    parser.add_argument("--k", type=int, default=2048)
    parser.add_argument("--tile-m", type=int, default=8, dest="tile_m")
    parser.add_argument("--k-chunk", type=int, default=512, dest="k_chunk")
    parser.add_argument("--herd-cols", type=int, default=8, dest="herd_cols")
    parser.add_argument(
        "--output-format",
        type=str,
        choices=["xclbin", "elf"],
        default="elf",
    )
    args = parser.parse_args()

    module = build_module(args.m, args.k, args.tile_m, args.k_chunk, args.herd_cols)
    if args.print_module_only:
        print(module)
        exit(0)

    np.random.seed(42)
    A = (np.random.randn(args.m, args.k) * 0.02).astype(bfloat16)
    B = np.random.randn(args.k).astype(bfloat16)
    R = np.random.randn(args.m).astype(bfloat16)
    D_ref = (A.astype(np.float32) @ B.astype(np.float32) + R.astype(np.float32)).astype(
        bfloat16
    )

    runner = XRTRunner(
        verbose=args.verbose,
        omit_while_true_loop=False,
        output_format=args.output_format,
        instance_name="matvec_2tile_add",
        use_lock_race_condition_fix=False,
    )
    exit(
        runner.run_test(
            module,
            inputs=[A, B, R],
            expected_outputs=[D_ref],
            rtol=0.05,
            atol=2.0,
            min_correlation=0.99,
        )
    )

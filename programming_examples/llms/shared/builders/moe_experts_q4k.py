# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A MoE layer's experts straight from their Q4_K weights: one air.api kernel that runs J jobs, each `rows` rows of
one expert, as two launches (each configured once per dispatch):

  1. gate|up  pa[j] x we[e_j] gate|up, its epilogue writing SiLU(gate) * up straight into ps[j], the down GEMM's
              packed bfp16 A
  2. down     ps[j] x we[e_j] down                    -> out[j] [rows][E] bf16

The weights are the layer's experts as the fused prefill holds them (hostops.q4k_prefill of the decode's WE layout:
per expert, gate|up's 128-row slices [up slice s, gate slice s] then down's 128-row groups, each a run of 256-K column
blocks of [block pair][K half][block][2560 B] Q4_K packets of 32 columns x 128 K). Each core dequantizes its K step's
two packets on-core (fused_prefill's dq4k_bfp16) into the bfp16 B tile of the generated GEMM microkernel
(bfp16_generated_asm, tm 64 x tn 64 x tk 128, f32 accumulation in L1). A gate|up core's 64 columns are 32 up and 32
gate columns (a packet of each), its epilogue SiLU(gate) * up as 32 columns of the down GEMM's A.

e_j, the expert of job j, is a scalar argument per job: the weights' DDR offset of each job's transfers is set at
dispatch (a scratchpad parameter of the ELF), so the instruction stream does not depend on the routing. The host
gathers each expert's rows into jobs (padding the last), packs them (pa) and adds the experts' outputs back.

Args, in order: pa (input), we (input, the layer's experts), ps (intermediate), out (output), then e_0 .. e_{J-1}.
"""

import sys
import types
from pathlib import Path

import numpy as np

sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(Path(__file__).resolve().parents[3])
]

from air import api as air  # noqa: E402
from air.api._index import coerce_index  # noqa: E402
from air.api.types import bf16, i8, i32  # noqa: E402

from air_examples.matrix_multiplication.bfp16_generated_asm import (
    gemm as bg,
)  # noqa: E402
from air_examples.llms.shared.builders.bfp16_parts import (  # noqa: E402
    externs,
    swiglu32_epilogue,
)

Q4K = bg.Q4K_PACKET  # bytes of a packet: 32 columns x 128 K
GROUP = (
    8 * Q4K
)  # a 128-column group's 256-K column block: [pair 2][K half 2][block 2] packets


class Shapes:
    """J jobs of `rows` rows (256: the herd's 4 rows of 64) of experts with embedding E and intermediate size I (a
    multiple of 256, so that gate|up's N = 2 I is whole column groups of 8 x 64), every expert's weights
    `stride` column-block groups (GROUP bytes) apart in we, n_experts of them."""

    def __init__(self, jobs, emb, inter, n_experts, rows=256, stride=None):
        self.J, self.E, self.I, self.NE, self.R = jobs, emb, inter, n_experts, rows
        assert rows == 256 and emb % 512 == 0 and inter % 256 == 0
        self.gu_groups = (
            2 * inter // 128 * (emb // 256)
        )  # gate|up's column-block groups
        self.dn_groups = emb // 128 * (inter // 256)
        self.stride = stride or self.gu_groups + self.dn_groups
        assert self.stride >= self.gu_groups + self.dn_groups

        # B streamed in K steps (held in the memtile, 16 jobs per segment deadlock)
        cfg = lambda K, N: bg.Config(  # noqa: E731
            rows, K, N, tm=64, tn=64, tk=128, q4k=True, order="s"
        )
        self.gu, self.d = cfg(emb, 2 * inter), cfg(inter, emb)
        # down's A is bf16 (gate|up's is i8): a symbol of its own
        self.tiles = {(64, 64, "", 128), (64, 64, "_dn", 128)}


def tensors(sh):
    """The kernel's tensors, in argument order (a namespace)."""
    from types import SimpleNamespace

    g, d, R = sh.gu, sh.d, sh.R
    t = SimpleNamespace(
        # job / expert axes folded into the first: a job's or an expert's slice is a run-time offset of static
        # size, so the GEMMs see the rank they take
        pa=air.tensor([sh.J * R // 64, g.kt, g.a_strip], i8, name="pa"),
        # as 32-bit words: a packet is then one DMA dimension (of at most 1023 elements), and a column's K steps of
        # packets from two row groups one descriptor
        we=air.tensor([sh.NE * sh.stride, 8, Q4K // 4], i32, name="we"),
        # the down GEMM's A: per 64 rows, K steps of 128 (16-bit slots of packed bfp16)
        ps=air.tensor([sh.J * R // 64, d.kt, d.a_strip // 2], bf16, name="ps"),
        # [job][rows][E] as the down GEMM's C tiles walk it (rows = one row group: hm x tm)
        out=air.tensor([sh.J, d.hm * d.tm, d.gn, d.hn, d.tn], bf16, name="out"),
    )
    t.e = [air.tensor([], i32, name=f"e{j}") for j in range(sh.J)]
    return t


def bodies(launch, sh, t, k):
    """Register the two launch bodies on `launch`: gate|up then down, each one segment that runs every job."""
    g, d, R = sh.gu, sh.d, sh.R // 64
    nkb_x, nkb_h = (
        sh.E // 256,
        sh.I // 256,
    )  # 256-K column blocks of gate|up and of down

    def expert(j, first, n):
        """Groups [first, first + n) of job j's expert, its offset read from the scalar argument inside the
        segment."""

        def region():
            e = coerce_index(t.e[j])
            return t.we[e * sh.stride + first : e * sh.stride + first + n, :, :]

        return region

    def gu_cols(B, gg, x):
        # 32 act columns c = gg * 8 + x: slice c // 4's up and gate rows, pair c % 4 // 2, block c % 2; per K step
        # (column block, K half) the up packet, then the gate packet
        c = gg * g.hn + x
        s, p, b = c // 4, c % 4 // 2, c % 2
        v = B.reshape(sh.I // 128, 2, nkb_x, 2, 2, 2, Q4K // 4)
        v = v[s : s + 1, :, :, p : p + 1, :, b : b + 1, :]
        return v.transpose(0, 3, 5, 2, 4, 1, 6)

    def dn_cols(B, gg, x):
        # 64 output columns c = gg * 8 + x: group c // 2's pair c % 2; per K step its two blocks
        c = gg * d.hn + x
        v = B.reshape(sh.E // 128, nkb_h, 2, 4, Q4K // 4)
        return v[c // 2 : c // 2 + 1, :, c % 2 : c % 2 + 1, :, :]

    # the gate|up epilogue's 32 act columns c: quarter c % 4 of each row group's blocks of ps K step c // 4
    psv = t.ps.reshape(sh.J * R, d.kt, 4, 4, d.a_strip // 32)

    @launch.body
    def _():
        def job(j):
            pa = lambda r: t.pa[j * R + r : j * R + r + 1, :, :]  # noqa: E731

            def c_pass(gg, xx, r):
                c = gg * g.hn + xx
                rows = slice(j * R + r * g.hm, j * R + (r + 1) * g.hm)
                return psv[rows, c // 4 : c // 4 + 1, :, c % 4 : c % 4 + 1, :]

            return pa, expert(j, 0, sh.gu_groups), c_pass

        bg.emit(
            g,
            t.pa,
            None,
            t.ps,
            k.gemm(64, 64, "", 128),
            prefix="gu",
            c_pass=lambda *_: None,  # every job brings its own
            epi=swiglu32_epilogue(k.swiglu32),
            c_out=g.c_tile // 2 * 9 // 16,  # 64 x 32 bfp16 values, as 16-bit slots
            jobs=[job(j) for j in range(sh.J)],
            # the up packet (first) dequantizes to columns 0..31, the gate packet to 32..63 (swiglu32's order)
            dq=k.dq4k,
            b_cols=gu_cols,
        )

    @launch.body
    def _():
        def job(j):
            ps = lambda r: t.ps[j * R + r : j * R + r + 1, :, :]  # noqa: E731
            c_pass = lambda gg, x, r: t.out[  # noqa: E731
                j : j + 1, :, gg : gg + 1, x : x + 1, :
            ]
            return ps, expert(j, sh.gu_groups, sh.dn_groups), c_pass

        bg.emit(
            d,
            t.ps,
            None,
            t.out,
            k.gemm(64, 64, "_dn", 128),
            crow=True,
            prefix="dn",
            c_pass=lambda *_: None,  # every job brings its own
            jobs=[job(j) for j in range(sh.J)],
            dq=k.dq4k,
            b_cols=dn_cols,
        )


def build_moe_experts_q4k(jobs, emb, inter, n_experts, rows=256, stride=None):
    """The kernel as an MLIR module; its objects come from bfp16_parts.kernel_objects(emb, Shapes(...).tiles,
    q4k=True)."""
    sh = Shapes(jobs, emb, inter, n_experts, rows, stride)
    k = externs(emb)
    t = tensors(sh)
    with air.launch(name="experts") as launch:
        bodies(launch, sh, t, k)
    return launch.build(target="npu2")


def pack_rows(sh, x):
    """One job's rows x [rows][E] (float) -> its pa slice (int8 view)."""
    return (
        bg.pack_a(sh.gu, np.asarray(x, np.float32))
        .view(np.int8)
        .reshape(sh.R // 64, sh.gu.kt, -1)
    )

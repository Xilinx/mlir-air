# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""GPT-OSS prefill expert dequant, as air.api ops (after FastFlowLM
FLM_Xclbin/GPTOSS/gpt_dequant_mxfp4_npu_bin, dequant_Q4NX_block_32_128_16):
one MXFP4 block, 32 rows by 128 columns, to bf16, laid out as the prefill
GEMM reads its weights.

The block arrives as i16 words: the e8m0 scales [column group of 32][row]
(bytes), then from byte 512 the nibbles of two stripes of 16 rows, row 2k in
the low nibble of byte k. In the bundle a column's 8 bytes follow the last's;
the DMA hands them over in 4-byte words [stripe][four columns][row half]
[column], so that 16 bytes are one store of the output. A nibble is twice an
FP4 value and a scale s is 2^(s - 128). The output is [column / 32][row / 8]
[column % 32 / 8][column % 8][row % 8]. The core rounds toward -inf."""

from air import api as air
from air.api import ops
from air.api.types import bf16, i4, i8, i16

ROWS, COLS, STRIPE, GROUPS = 32, 128, 16, 4
DATA_AT = 256  # in i16 words


def _fp4_bits(run):
    """The bf16 bits of twice the FP4 (e2m1) value of each nibble of run:
    exponent and mantissa bit straight from the nibble from 2 on, 1.0 for 1,
    and +0 for both zeros. The sign is a select: the core shifts by adding,
    once per bit."""
    n = ops.cast(ops.bitcast(run, i4), i16, signed=False)
    m = n & 7
    mag = ops.select(m < 2, 0x3F80, 0x3F80 + (m << 6)) | ops.select(n >= 8, -0x8000, 0)
    return ops.select(ops.equal(m, 0), 0, mag)


class Scratch:
    """The core's working buffers."""

    def __init__(self, scope):
        def buf(n, dtype, lanes):
            return air.alloc([n], dtype, scope=scope, vector=lanes)

        self.sb = buf(GROUPS * ROWS, i16, 32)  # the scales' bf16 bits
        self.sf = buf(GROUPS * ROWS, bf16, 32)  # and the scales
        self.s4 = buf(64, bf16, 32)  # [row half][column % 4][row % 8]


def dequant(w, out, sc):
    """out = block w as bf16 in the prefill GEMM's layout."""
    # the scales' bf16 bits: 2^(s - 128)
    for g in range(GROUPS):
        sb = sc.sb[ROWS * g : ROWS * g + ROWS]
        sb[...] = ops.cast(ops.bitcast(w[16 * g : 16 * g + 16], i8), i16, signed=False)
        sb[...] = ops.select(sb >= 2, (sb - 1) << 7, (sb + 1) << 5)
    sc.sf[:] = ops.bitcast(sc.sb[:], bf16)
    for s in range(ROWS // STRIPE):
        for g in air.sequential(0, GROUPS):
            # each half stripe's scales, for four columns at once
            for rh in range(2):
                at = ROWS * g + STRIPE * s + 8 * rh
                sc.s4[32 * rh : 32 * rh + 32].reshape(4, 8)[...] = (
                    sc.sf[at : at + 8].reshape(1, 8).broadcast_to(4, 8)
                )
            for q in air.sequential(0, 8):
                for rh in range(2):
                    # rows 8 rh .. 8 rh + 7 of four columns, as the DMA laid
                    # them out: [column % 4][row % 8]
                    at = DATA_AT + 512 * s + 128 * g + 16 * q + 8 * rh
                    dst = 1024 * g + 512 * s + 256 * rh + 32 * q
                    out[dst : dst + 32] = (
                        ops.bitcast(_fp4_bits(w[at : at + 8]), bf16)
                        * sc.s4[32 * rh : 32 * rh + 32]
                    )

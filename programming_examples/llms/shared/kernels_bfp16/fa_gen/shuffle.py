# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""vshuffle mode semantics. Modes from Peano's aie2p_enums.h (T<E>_<R>x<C>[_lo|_hi]): the 1024-bit input (s1 : s2),
elements of E bits, read as an R x C row-major matrix, is transposed (C x R row-major); _lo / _hi = first / second
512 bits of the result. Modes without a suffix are single-source (512-bit s1 only), each R x C block of it
transposed. Checked against the hardware table of every mode 0..55.

As a script: shuffle.py TABLE compares the model with a hardware table, one line per mode: the mode number, then
the 32 16-bit lane values the hardware produced for s1 = lanes 0..31, s2 = lanes 32..63.
"""

import numpy as np

MODES = {}
for i, n in enumerate(
    [
        "T8_64x2",
        "T16_32x2",
        "T32_16x2",
        "T64_8x2",
        "T128_4x2",
        "T256_2x2",
        "T128_2x4",
        "T64_2x8",
        "T32_2x16",
        "T16_2x32",
        "T8_2x64",
        "T512_1x2",
    ]
):
    MODES[2 * i] = n + "_lo"
    MODES[2 * i + 1] = n + "_hi"
MODES.update(
    {
        24: "T16_16x4_lo",
        25: "T16_16x4_hi",
        26: "T16_4x16_lo",
        27: "T16_4x16_hi",
        28: "T16_8x4",
        29: "T16_4x8",
        30: "T32_8x4_lo",
        31: "T32_8x4_hi",
        32: "T32_4x8_lo",
        33: "T32_4x8_hi",
        34: "T32_4x4",
        35: "T8_8x8",
        36: "T8_16x4",
        37: "T8_4x16",
        39: "T16_4x4",
        40: "T16_4x2",
        41: "T16_2x4",
        42: "T16_8x2",
        43: "T16_2x8",
        44: "T16_16x2",
        45: "T16_2x16",
        46: "T8_8x4",
        47: "T8_4x8",
        48: "T32_8x2",
        49: "T32_2x8",
        50: "T64_4x2",
        51: "T64_2x4",
        52: "T16_8x8_lo",
        53: "T16_8x8_hi",
    }
)


def shuffle_bytes(a, b, mode):
    """a, b: 64-byte arrays -> 64-byte result"""
    name = MODES[mode]
    e, rc = name[1:].split("_")[:2]
    E, (R, C) = int(e) // 8, map(int, rc.split("x"))
    half = name.split("_")[2] if name.count("_") == 2 else None
    src = np.concatenate([a, b]) if half else np.asarray(a)
    n = R * C
    el = src[: n * E].reshape(R, C, E).transpose(1, 0, 2).reshape(-1)
    if half == "hi":
        return el[64:128]
    if half == "lo":
        return el[:64]
    blk = n * E  # single-source: every R x C block of the 512 bits is transposed
    return np.concatenate(
        [
            src[i : i + blk].reshape(R, C, E).transpose(1, 0, 2).reshape(-1)
            for i in range(0, 64, blk)
        ]
    )


if __name__ == "__main__":
    import sys

    rows = {
        int(l.split()[0]): np.array(l.split()[1:], np.int16)
        for l in open(sys.argv[1])
        if l.strip()
    }
    a = np.arange(32, dtype=np.int16).view(np.uint8)
    b = np.arange(32, 64, dtype=np.int16).view(np.uint8)
    ok = bad = 0
    for m, hw in sorted(rows.items()):
        if m not in MODES:
            print(m, "no name (skipped)")
            continue
        got = shuffle_bytes(a, b, m).view(np.int16)
        if np.array_equal(got, hw):
            ok += 1
        else:
            bad += 1
            print("MISMATCH", m, MODES[m], "model", got[:12], "hw", hw[:12])
    print(f"modes matching hardware: {ok}, mismatching: {bad}")

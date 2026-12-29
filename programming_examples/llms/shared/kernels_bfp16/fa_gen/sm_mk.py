# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""sm_mk.py OUTDIR: lays out the generated softmax kernels (sm_gen.py) and writes them to OUTDIR/sm.s; needs Peano.

A zero-overhead loop must start on a 16-byte boundary and end with a 16-byte bundle whose end is 16-byte aligned, as
Peano lays out its own loops. Pass 1 assembles the kernels unpadded and reads the label addresses; each kernel then
gets one nop bundle ahead of its loop (pad) and some body bundles in their 16-byte form (grow), so that the loop
starts aligned and its body is a multiple of 16 bytes. Pass 2 assembles that layout and checks it.
"""

import json
import os
import subprocess
import sys

O = sys.argv[1]
os.makedirs(O, exist_ok=True)
G = os.path.dirname(os.path.abspath(__file__))
B = os.environ["PEANO_INSTALL_DIR"] + "/bin"
KERNELS = (
    "smax",
    "smp",
    "resc",
    "zero",
    "merge",
    "cput",
    "cget",
    "swiglu",
    "geglu",
    "pk",
)
# the flash attention functions (sm.s) and the gate|up GEMM's epilogues (swiglu.s, geglu.s), in objects of their own
FA = "fa2_smax_asm,fa2_smp_asm,fa2_resc_asm,fa2_zero8k_asm,fa2_merge_asm,fa2_cput_asm,fa2_cget_asm,fa2_init_asm,fa2_mask_asm,fa2_pk_asm"


def asm(layout, tag):
    json.dump(layout, open(f"{O}/layout.json", "w"))
    subprocess.run(
        f"{sys.executable} {G}/sm_gen.py --layout {O}/layout.json --asm {O}/{tag}.s",
        shell=True,
        check=True,
    )
    subprocess.run(
        f"{B}/clang --target=aie2p-none-unknown-elf -c {O}/{tag}.s -o {O}/{tag}.o",
        shell=True,
        check=True,
    )
    sym = {}
    for l in subprocess.run(
        f"{B}/llvm-nm {O}/{tag}.o", shell=True, capture_output=True, text=True
    ).stdout.split("\n"):
        f = l.split()
        if len(f) == 3:
            sym[f[2]] = int(f[0], 16)
    return sym


def plan(sym, name):
    st = sym[".L%s_ls_0" % name] - sym[name]
    pad = (16 - st % 16) % 16
    bs = []
    prev = sym[".L%s_ls_0" % name]
    i = 1
    while "SZ%s_b%d_0" % (name, i) in sym:
        bs.append(sym["SZ%s_b%d_0" % (name, i)] - prev)
        prev = sym["SZ%s_b%d_0" % (name, i)]
        i += 1
    tot = sum(bs[:-1]) + 16  # the last bundle is emitted as a 16-byte bundle
    need = (16 - tot % 16) % 16
    # pick body bundles whose growth (16 - size) sums to need (mod 16): small DP over the first ones
    reach = {0: []}
    for k, sz in enumerate(bs[:-1]):
        inc = 16 - sz
        if inc == 0:
            continue
        for r, path in list(reach.items()):
            r2 = (r + inc) % 16
            if r2 not in reach:
                reach[r2] = path + [k]
        if need in reach:
            break
    assert need in reach, (name, need, bs)
    return dict(pad=pad, grow=reach[need])


s1 = asm({}, "p1")
lay = {n: plan(s1, n) for n in KERNELS}
s2 = asm(lay, "p2")
for n in KERNELS:
    ls, le = s2[".L%s_ls_0" % n] - s2[n], s2[".L%s_le_0" % n] - s2[n]
    last = (
        s2["SZ%s_b%d_0" % (n, len([k for k in s2 if k.startswith("SZ%s_b" % n)]))]
        - s2[n]
    )
    print(
        f'{n}: pad {lay[n]["pad"]} grow {lay[n]["grow"]} loop start {ls} (mod 16 = {ls % 16}), last bundle at {le}, '
        f"body end {last} (mod 16 = {last % 16}), last bundle {last - le} B"
    )
    assert ls % 16 == 0 and last % 16 == 0 and last - le == 16, n
subprocess.run(
    f"{sys.executable} {G}/sm_gen.py --sim --layout {O}/layout.json --obj-asm {O}/sm.s --funcs {FA}",
    shell=True,
    check=True,
)
subprocess.run(
    f"{sys.executable} {G}/sm_gen.py --layout {O}/layout.json --obj-asm {O}/swiglu.s --funcs swiglu_asm",
    shell=True,
    check=True,
)
subprocess.run(
    f"{sys.executable} {G}/sm_gen.py --layout {O}/layout.json --obj-asm {O}/geglu.s --funcs geglu_asm",
    shell=True,
    check=True,
)
# the sliding window's mask, in an object of its own: causal-only kernels do not carry it
subprocess.run(
    f"{sys.executable} {G}/sm_gen.py --obj-asm {O}/maskw.s --funcs fa2_maskw_asm",
    shell=True,
    check=True,
)
print("wrote", f"{O}/sm.s", f"{O}/swiglu.s", f"{O}/geglu.s", f"{O}/maskw.s")

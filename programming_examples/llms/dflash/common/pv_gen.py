# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""pv_gen.py: the attention shard's S V step for a block whose corrections are all exactly 1, as a generated AIE2P
assembler function.

  pv_seed_asm(s, v, y, y2, group)
for one row group of both query pairs: y, y2 = y, y2 + S V over the group's sixteen 8-wide d blocks, the arithmetic of
attn_ops._pv_full's seeded path (the block product accumulated onto the stored y). Layouts as in attn_ops:
  s   [pair][group][16 keys][8 rows] bf16      a pair's two key halves, each an 8x8 block stored [key][row]
  v   [key half][group][DH / 8][8 keys][8] bf16
  y   [pair][group][DH / 8][4 heads][8] f32    (y2 the same for each pair's second query)
Per d block, for each pair, the 8x8 f32 product block is rows 0..3 of y and rows 4..7 of y2: it is loaded as one
accumulator (y into its low half, y2 into its high half), takes one bfp16 8x8x8 VMAC per key half, and is stored back.

Both operands are bfp16 converted the way Peano converts a bf16 block product: the 64 bf16 of a block transposed by
vshuffle T16_8x8 lo / hi (so that a block row runs along the keys), widened to f32 and converted with
vconv.bfp16ebs8.fp32 under crRnd = 12. S's four blocks (pair x key half) are converted once, in the prologue, by
vconv.fp32.bf16; each V block in the loop is widened by a vmul by 64 ones, as the compiled ops.dot does it.

Timing: the store slot carries 8 stores of y / y2 and 2 bfp16 conversions per d block, so the loop body is 10 cycles
a block, two blocks (20 cycles) a trip, as the accumulators alternate between blocks. The core's data memory is four
16 KB banks, and two accesses to one bank in one cycle cost a stall cycle: a load of y shares its cycle with a store of
y2 or with nothing, and a load of y2 with a store of y, so the loop does not stall when y and y2 are in different banks.
Ops are listed in program order and placed by sm_gen's list scheduler against the itineraries of itin.py; loopify
folds the periodic part into a zero-overhead loop.

usage: python3 pv_gen.py [--sim] [--object DIR]
kernel_object(DIR) writes DIR/pv_seed.o (needs Peano): the zero-overhead loop laid out as sm_mk.py lays out the
softmax kernels, starting on a 16-byte boundary with a body a multiple of 16 bytes.
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "../../shared/kernels_bfp16/fa_gen"
    ),
)

import itin  # noqa: E402
import sm_gen  # noqa: E402
from sm_gen import (  # noqa: E402
    Op,
    Sim,
    bf16_bytes,
    bfp16_blocks,
    bfp16_decode,
    bytes_bf16,
    gen_loop,
    loopify,
    movxm,
    movxm_lbl,
    obj_func,
    schedule,
    vbcst16,
    vconv_bfp,
    vconv_toacc,
    vldb_x,
    vlda_x,
    vmac_bfp,
    vmul_yy,
    vshuffle,
)

# Loads and stores with a modifier-register post-increment, from llvm-aie's AIE2PGenSchedule.td
# (python3 itin.py <llvm-aie>/llvm/lib/Target/AIE/aie2p VLDA_dmx_lda_bm_pstm_nrm VST_dmx_sts_bm_pstm_nrm).
itin.TABLE.setdefault(
    "VLDA_dmx_lda_bm_pstm_nrm",
    (
        "II_VLDA_dmx_lda_bm_pstm_nrm",
        "lda",
        {"dst": 7, "ptr_out": 1, "ptr": 1, "mod": 1},
        {},
        [
            ("AGUA__AGI_I", 0),
            ("AGUA__AGU_C1", 0),
            ("AGUA__AG_P", 0),
            ("M_RA_PORT", 0),
            ("DM_ADA", 1),
            ("DM_WM_L0_PORT", 6),
        ],
        5,
    ),
)
itin.TABLE.setdefault(
    "VST_dmx_sts_bm_pstm_nrm",
    (
        "II_VST_dmx_sts_bm_pstm_nrm",
        "st",
        {"ptr_out": 1, "src": 1, "ptr": 1, "mod": 1},
        {},
        [("P_DMV_WRS", 0), ("DMX_WRS", 1), ("DM_ADS", 1)],
        5,
    ),
)

NAME = "pv_seed_asm"
KEY = "pvseed"
BLOCKS = 16  # DH / 8 d blocks of a row group
PAIR_BYTES = 4096  # y (and y2) of the next pair: GROUPS * DH / 8 * 32 f32
HALF_BYTES = 4096  # v of the next key half: GROUPS * DH / 8 * 64 bf16
CFG_MUL = "r1"  # 60: 64 bf16 x bf16 elementwise, f32 out (the widening vmul)
CFG_MAC = "r2"  # 780: bfp16 8x8x8, B transposed
T_LO, T_HI = "r3", "r4"  # vshuffle T16_8x8_lo / _hi
STEP = 4096 - 64  # the m0 step from a pair's y (low 64 B) to the next pair's
BACK = -(4096 + 64 - 128)  # m1: from pair 1's high 64 B to pair 0 of the next d block


def vlda_bm(bm, p, step):
    """bm = 64 bytes at p; p += step (an immediate, or a modifier register)"""
    if isinstance(step, int):
        return sm_gen.vlda_bm(bm, p, step)
    return Op(
        "VLDA_dmx_lda_bm_pstm_nrm",
        f"vlda {bm}, [{p}], {step}",
        [(p, "ptr"), (step, "mod")],
        [(bm, "dst"), (p, "ptr_out")],
        ("ldm", bm, p, step),
    )


def vst_bm(bm, p, step):
    if isinstance(step, int):
        return sm_gen.vst_bm(bm, p, step)
    return Op(
        "VST_dmx_sts_bm_pstm_nrm",
        f"vst {bm}, [{p}], {step}",
        [(bm, "src"), (p, "ptr"), (step, "mod")],
        [(p, "ptr_out")],
        ("stm", bm, p, step),
    )


def pv_ops():
    """Pointers on entry (pv_seed_asm's derive): p0 / p1 y / y2 loads, p2 / p3 y / y2 stores, p4 / p5 v of key half
    0 / 1, p6 s, all at the group's first d block. Within a d block a pair's 128 B of y (and of y2) go as two 64 B
    halves, pair 0 then pair 1: steps +64, m0, +64, m1."""
    ops = [
        movxm(CFG_MUL, 60, True),
        movxm(CFG_MAC, 780, True),
        movxm(T_LO, 52, True),
        movxm(T_HI, 53, True),
        movxm("r5", 0x3F80),  # bf16 1.0
        movxm("m0", STEP),
        movxm("m1", BACK),
        vbcst16("x6", "r5"),
        vbcst16("x7", "r5"),  # y3 = 64 ones
    ]
    # S's blocks (pair p, key half h) at s + 512 p + 128 h bytes -> ex8 + 2 h + p
    walk = [(0, 0), (0, 1), (1, 0), (1, 1)]
    for i, (p, h) in enumerate(walk):
        nxt = walk[i + 1] if i + 1 < len(walk) else None
        step = (512 * nxt[0] + 128 * nxt[1]) - (512 * p + 128 * h) - 64 if nxt else 64
        lo, hi = ("x0", "x1") if i % 2 == 0 else ("x2", "x3")
        ops += [vlda_x(lo, "p6", 64), vlda_x(hi, "p6", step)]
        ops += [vshuffle("x4", lo, hi, T_LO), vshuffle("x5", lo, hi, T_HI)]
        ops += [vconv_toacc("cml4", "x4"), vconv_toacc("cmh4", "x5")]
        ops += [vconv_bfp("ex%d" % (8 + 2 * h + p), "dm4")]

    # one d block every 10 cycles from B0; offsets in the block's template (slot residues mod 10 all distinct):
    #   ldb   V loads 0 1 (key half 0) 3 4 (key half 1)        mv   shuffles 8 9 / 11 12
    #   lda   seed loads 10..13 (y2) 15..18 (y)                vec  vmuls 11 14, VMACs 22 23 (half 0) 25 26 (half 1)
    #   st    bfp16 conversions 17 20, stores 31..34 (y) 35 36 38 39 (y2)
    def at(op, c):
        op.at = B0 + 10 * d + c
        return op

    for d in range(BLOCKS):
        par = d % 2
        acc = ("dm%d" % par, "dm%d" % (2 + par))  # pair 0, pair 1
        n = acc[0][2:], acc[1][2:]
        # seeds: y2 -> high half (10..13), y -> low half (15..18); a load of y shares no cycle with a store of y,
        # nor y2 with y2 (a load and a store of one bank in one cycle stall the core)
        for p_, lo, hi, t in (("p1", "bmhl", "bmhh", 10), ("p0", "bmll", "bmlh", 15)):
            ops += [
                at(vlda_bm(lo + n[0], p_, 64), t),
                at(vlda_bm(hi + n[0], p_, "m0"), t + 1),
                at(vlda_bm(lo + n[1], p_, 64), t + 2),
                at(vlda_bm(hi + n[1], p_, "m1"), t + 3),
            ]
        # V's key half h: loads -> x0 x1, transposed -> y1, widened -> dm4, bfp16 -> ex4 + h
        for h, (l0, s0, m0, c0) in enumerate(((0, 8, 11, 17), (3, 11, 14, 20))):
            pv = "p%d" % (4 + h)
            ops += [at(vldb_x("x0", pv), l0), at(vldb_x("x1", pv), l0 + 1)]
            ops += [
                at(vshuffle("x2", "x0", "x1", T_LO), s0),
                at(vshuffle("x3", "x0", "x1", T_HI), s0 + 1),
            ]
            ops += [
                at(vmul_yy("dm4", "y1", "y3", CFG_MUL), m0),
                at(vconv_bfp("ex%d" % (4 + h), "dm4"), c0),
            ]
        for h, t0 in ((0, 22), (1, 25)):
            for p in range(2):
                ops.append(
                    at(
                        vmac_bfp(
                            acc[p],
                            acc[p],
                            "ex%d" % (8 + 2 * h + p),
                            "ex%d" % (4 + h),
                            CFG_MAC,
                        ),
                        t0 + p,
                    )
                )
        st = iter((31, 32, 33, 34, 35, 36, 38, 39))
        for p_, lo, hi in (("p2", "bmll", "bmlh"), ("p3", "bmhl", "bmhh")):
            ops += [
                at(vst_bm(lo + n[0], p_, 64), next(st)),
                at(vst_bm(hi + n[0], p_, "m0"), next(st)),
                at(vst_bm(lo + n[1], p_, 64), next(st)),
                at(vst_bm(hi + n[1], p_, "m1"), next(st)),
            ]
    return ops


PER = 20  # two d blocks: the accumulators alternate
B0 = 24  # the first d block's template start, after the prologue


def kernel():
    """The scheduled bundles, with the hardware loop set up for the trips loopify finds."""
    setup = lambda n: [  # noqa: E731
        movxm_lbl("ls", ".L%s_ls_UID" % KEY),
        movxm_lbl("le", ".L%s_le_UID" % KEY),
        movxm("lc", n),
    ]
    n = loopify(schedule(setup(1) + pv_ops()), PER)[2]
    ops = setup(n) + pv_ops()
    b = schedule(ops)
    pro, body, n2, epi = loopify(b, PER)
    assert n2 == n and max(o.T for o in ops[:3]) < len(pro)
    return b


# pv_seed_asm(s, v, y, y2, group): the group's offsets are group * 2048 B into v, y and y2 and group * 256 B into s
sm_gen.ARGS[NAME] = (
    4,
    [
        "mova r1, #11",
        "lshl r2, r0, r1",
        "mova r1, #8",
        "lshl r3, r0, r1",
        "mov p6, p0",
        "mov m0, r3",
        "padda [p6], m0",
        "mov p4, p1",
        "mov m0, r2",
        "padda [p4], m0",
        "mov p5, p4",
        "movxm m1, #%d" % HALF_BYTES,
        "padda [p5], m1",
        "mov p0, p2",
        "padda [p0], m0",
        "mov p2, p0",
        "mov p1, p3",
        "padda [p1], m0",
        "mov p3, p1",
    ],
)


class PvSim(Sim):
    def compute(self, op, v):
        k = op.sem[0]
        if k == "ldm":
            p = v["ptr"]
            return [
                (op.sem[1], self.mem[p : p + 64].copy(), op.it["ops"]["dst"]),
                (op.sem[2], p + int(v["mod"]), op.it["ops"]["ptr_out"]),
            ]
        if k == "stm":
            p = v["ptr"]
            self.mem[p : p + 64] = v["src"][:64]
            return [(op.sem[2], p + int(v["mod"]), op.it["ops"]["ptr_out"])]
        return super().compute(op, v)


def model(S, V, Y, Y2):
    """numpy: S [2 pairs][2 halves][8 keys][8 rows], V [2 halves][16 d][8 keys][8], Y / Y2 [2 pairs][16 d][32] f32"""

    def bfp(rows):  # 8x8 f32, a block row per row
        e, m = bfp16_blocks(rows.reshape(-1))
        return bfp16_decode(e, m).reshape(8, 8)

    Y, Y2 = Y.copy(), Y2.copy()
    A = [[bfp(S[p, h].T) for h in range(2)] for p in range(2)]
    for d in range(BLOCKS):
        B = [bfp(V[h, d].T) for h in range(2)]
        for p in range(2):
            acc = np.concatenate([Y[p, d], Y2[p, d]]).astype(np.float64)
            for h in range(2):
                acc = (acc + (A[p][h] @ B[h].T).reshape(-1)).astype(np.float32)
                acc = acc.astype(np.float64)
            Y[p, d], Y2[p, d] = acc[:32], acc[32:]
    return Y.astype(np.float32), Y2.astype(np.float32)


def sim(bundles, seed=0):
    """Runs the schedule on random group-0 data in sm_gen's cycle simulator; returns the y / y2 lanes whose bits
    differ from model(), empty when none do."""
    rng = np.random.default_rng(seed)

    def bf(a):  # rounded to bf16, kept as f32
        return bytes_bf16(bf16_bytes(np.asarray(a, np.float32))).reshape(np.shape(a))

    S = bf(rng.random((2, 2, 8, 8)))
    V = bf(rng.normal(size=(2, 16, 8, 8)))
    Y = rng.normal(size=(2, 16, 32)).astype(np.float32)
    Y2 = rng.normal(size=(2, 16, 32)).astype(np.float32)
    mem = np.zeros(65536, np.uint8)
    s_at, v_at, y_at, y2_at = 0, 4096, 16384, 32768
    # s: [pair][group 0][16 keys][8 rows]; group 1 unused here
    for p in range(2):
        for h in range(2):
            o = s_at + 512 * p + 128 * h
            mem[o : o + 128] = bf16_bytes(S[p, h].reshape(-1))
    # v: [half][group 0][d][8 keys][8]
    for h in range(2):
        for d in range(BLOCKS):
            o = v_at + HALF_BYTES * h + 128 * d
            mem[o : o + 128] = bf16_bytes(V[h, d].reshape(-1))
    for p in range(2):
        for d in range(BLOCKS):
            o = PAIR_BYTES * p + 128 * d
            mem[y_at + o : y_at + o + 128] = Y[p, d].view(np.uint8)
            mem[y2_at + o : y2_at + o + 128] = Y2[p, d].view(np.uint8)
    regs = dict(
        p0=y_at,
        p1=y2_at,
        p2=y_at,
        p3=y2_at,
        p4=v_at,
        p5=v_at + HALF_BYTES,
        p6=s_at,
    )
    sm = PvSim(mem, regs)
    sm.run2(bundles)
    gotY = np.stack(
        [
            np.stack(
                [
                    mem[y_at + PAIR_BYTES * p + 128 * d :][:128].view(np.float32)
                    for d in range(BLOCKS)
                ]
            )
            for p in range(2)
        ]
    )
    gotY2 = np.stack(
        [
            np.stack(
                [
                    mem[y2_at + PAIR_BYTES * p + 128 * d :][:128].view(np.float32)
                    for d in range(BLOCKS)
                ]
            )
            for p in range(2)
        ]
    )
    wantY, wantY2 = model(S, V, Y, Y2)
    errs = []
    for nm, g, w in (("y", gotY, wantY), ("y2", gotY2, wantY2)):
        bad = np.argwhere(g.view(np.uint32) != w.view(np.uint32))
        if len(bad):
            errs.append((nm, len(bad), bad[:3].tolist()))
    return errs


def _layout(sym):
    """(pad, grow) that put the loop start on a 16-byte boundary and make its body a multiple of 16 bytes"""
    st = sym[".L%s_ls_0" % KEY] - sym[NAME]
    pad = (16 - st % 16) % 16
    sizes, prev = [], sym[".L%s_ls_0" % KEY]
    for i in range(1, PER + 1):
        sizes.append(sym["SZ%s_b%d_0" % (KEY, i)] - prev)
        prev = sym["SZ%s_b%d_0" % (KEY, i)]
    need = (16 - (sum(sizes[:-1]) + 16) % 16) % 16
    reach = {0: []}
    for k, size in enumerate(sizes[:-1]):
        if size == 16:
            continue
        for r, path in list(reach.items()):
            reach.setdefault((r + 16 - size) % 16, path + [k])
    return pad, set(reach[need])


def kernel_object(directory):
    """Writes directory/pv_seed.o and returns its path."""
    import subprocess

    out = os.path.join(directory, "pv_seed.o")
    peano = os.path.join(os.environ["PEANO_INSTALL_DIR"], "bin")
    b = kernel()

    def assemble(pad, grow, stem):
        lines, _ = gen_loop(b, PER, KEY, pad, grow)
        s, o = os.path.join(directory, stem + ".s"), os.path.join(
            directory, stem + ".o"
        )
        with open(s, "w") as f:
            f.write(obj_func(NAME, KEY, 4, b, lines))
        subprocess.check_call(
            [
                os.path.join(peano, "clang"),
                "--target=aie2p-none-unknown-elf",
                "-c",
                s,
                "-o",
                o,
            ]
        )
        nm = subprocess.run(
            [os.path.join(peano, "llvm-nm"), o],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        return {
            f[2]: int(f[0], 16) for f in map(str.split, nm.splitlines()) if len(f) == 3
        }

    pad, grow = _layout(assemble(0, set(), "pv_seed_probe"))
    sym = assemble(pad, grow, "pv_seed")
    start, end = sym[".L%s_ls_0" % KEY], sym["SZ%s_b%d_0" % (KEY, PER)]
    assert (start - sym[NAME]) % 16 == 0 and (end - sym[NAME]) % 16 == 0, (start, end)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--object", default=None, help="write DIR/pv_seed.o")
    a = ap.parse_args()
    b = kernel()
    pro, body, n, epi = loopify(b, PER)
    print(
        f"{NAME}: {len(b)} cycles, emitted {len(pro)} + {len(body)} x {n} + {len(epi)} bundles"
    )
    if a.sim:
        errs = sim(b)
        print("sim", "OK" if not errs else errs)
        if errs:
            sys.exit(1)
    if a.object:
        print(kernel_object(a.object))


if __name__ == "__main__":
    main()

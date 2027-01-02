# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""sm_gen: generator of the bfp16 layer's vector sweeps as AIE2P assembler functions.

Flash attention:
  fa2_smax_asm    per row block the elementwise max over its S tiles, the row max, the new running max and the
                  rescale factors r = exp2(old max - new max)
  fa2_smp_asm     P = exp2(S - max) pushed as the bfp16 A operand of the PV GEMM, the row sums of P, the running sum
  fa2_resc_asm    O = O * r per row, in place
  fa2_merge_asm   O = O * fc + Op * fl per row (two partial results of a cascade), in place
  fa2_mask_asm    the causal mask of a diagonal score block
  fa2_maskw_asm   the sliding window's mask of a score block a window behind the diagonal
  fa2_pk_asm      the finished O as the O GEMM's packed bfp16 A
  fa2_zero8k_asm  8 KB of zeros
  fa2_init_asm    the row-sum table
  fa2_cput_asm, fa2_cget_asm  an 8 KB tile out / in over the cascade
The gate|up GEMM's epilogue:
  swiglu_asm      SiLU(gate) * up as the down GEMM's packed bfp16 A
  geglu_asm       GELU(gate) * up (tanh form), likewise

Ops are listed in program order with fixed registers; a list scheduler places each at the earliest cycle that
satisfies the timing of itin (an op issued at T reads an operand of cycle u at T+u-1; a def of cycle d is visible
from T+d):
  RAW  read cycle T+u-1 >= visible cycle of the value;
  WAW  new value visible strictly after the previous one;
  WAR  new value visible strictly after the last read of the old one (+1 if the def has a bypass class);
  one op per slot per cycle (lng = alu + mv), the functional-unit stages of the itinerary, and one load per cycle
  of a buffer whose stores share its bank (ops with the same tag).
Each sweep is a zero-overhead loop over its periodic part. --sim runs the emitted bundles in a numeric simulator
and compares them with a numpy model.

usage: python3 -m air.generators.fa.sm_gen [--sim] [--layout L.json] [--asm OUT.s] [--obj-asm OUT.s]   (sm_mk runs it)
"""

import argparse
import sys

import numpy as np

from .itin import itin

# ---------------------------------------------------------------- registers


def atoms(reg):
    """smallest independently written pieces of a register name"""
    if ":" in reg:  # a 64-bit scalar pair, high:low
        return reg.split(":")[::-1]
    if reg.startswith("dm"):
        i = reg[2:]
        return ["bmll" + i, "bmlh" + i, "bmhl" + i, "bmhh" + i]
    if reg.startswith("cml"):
        return ["bmll" + reg[3:], "bmlh" + reg[3:]]
    if reg.startswith("cmh"):
        return ["bmhl" + reg[3:], "bmhh" + reg[3:]]
    if reg.startswith("bm"):
        return [reg]
    if reg.startswith("ex"):
        i = reg[2:]
        return ["wl" + i, "wh" + i, "e" + i]
    if reg.startswith("y"):
        i = int(reg[1:])
        return [
            "wl%d" % (2 * i),
            "wh%d" % (2 * i),
            "wl%d" % (2 * i + 1),
            "wh%d" % (2 * i + 1),
        ]
    if reg.startswith("x"):
        return ["wl" + reg[1:], "wh" + reg[1:]]
    return [reg]  # wl/wh, scalars, p, sf


def clobber_name(a):
    """LLVM clobber name covering an atom"""
    for p, q in (
        ("bmll", "dm"),
        ("bmlh", "dm"),
        ("bmhl", "dm"),
        ("bmhh", "dm"),
        ("wl", "ex"),
        ("wh", "ex"),
        ("e", "ex"),
    ):
        if a.startswith(p) and a[len(p) :].isdigit():
            return q + a[len(p) :]
    return a


# ---------------------------------------------------------------- ops


class Op:
    def __init__(self, defn, text, reads, writes, sem, tag=None):
        self.it = itin(defn)
        self.defn, self.text, self.reads, self.writes, self.sem, self.tag = (
            defn,
            text,
            reads,
            writes,
            sem,
            tag,
        )
        self.T = None
        self.at = 0  # earliest cycle (template hint)

    def slots(self):
        s = self.it["slot"]
        return ["alu", "mv"] if s == "lng" else [s]


def vldb_x(x, p, imm=64, tag=None):
    return Op(
        "VLDB_dmx_ldb_x_pstm_nrm_imm",
        f"vldb {x}, [{p}], #{imm}",
        [(p, "ptr")],
        [(x, "dst"), (p, "ptr_out")],
        ("ldx", x, p, imm),
        tag,
    )


def vlda_x(x, p, imm=64, tag=None):
    return Op(
        "VLDA_dmx_lda_x_pstm_nrm_imm",
        f"vlda {x}, [{p}], #{imm}",
        [(p, "ptr")],
        [(x, "dst"), (p, "ptr_out")],
        ("ldx", x, p, imm),
        tag,
    )


def vlda_conv(cm, p, imm=64):
    return Op(
        "VLDA_CONV_fp32_bf16_dmx_lda_ups_bf_pstm_nrm_imm",
        f"vlda.conv.fp32.bf16 {cm}, [{p}], #{imm}",
        [(p, "ptr")],
        [(cm, "op"), (p, "ptr_out")],
        ("ldconv", cm, p, imm),
    )


def vlda_bm(bm, p, imm=64):
    return Op(
        "VLDA_dmx_lda_bm_pstm_nrm_imm",
        f"vlda {bm}, [{p}], #{imm}",
        [(p, "ptr")],
        [(bm, "dst"), (p, "ptr_out")],
        ("ldx", bm, p, imm),
    )


def vtanh(w, bm):  # 16 f32 -> 16 bf16 tanh (mv slot)
    return Op("VTANH", f"vtanh {w}, {bm}", [(bm, "src")], [(w, "dst")], ("tanh", w, bm))


def vconv_toacc(cm, x):  # 32 bf16 -> 32 f32
    return Op(
        "VCONV_fp32_bf16_mv_ups_xbf",
        f"vconv.fp32.bf16 {cm}, {x}",
        [(x, "src")],
        [(cm, "dst")],
        ("toacc", cm, x),
    )


def vmac_yy(d, acc, s1, s2, cfg):
    return Op(
        "VMAC_f_vmac_bf_vmul_bf_core_Y_Y",
        f"vmac.f {d}, {acc}, {s1}, {s2}, {cfg}",
        [(acc, "acc1"), (s1, "s1"), (s2, "s2"), (cfg, "acc")],
        [(d, "dst")],
        ("macyy", d, acc, s1, s2),
    )


def vmul_yy(d, s1, s2, cfg):
    return Op(
        "VMUL_f_vmul_bf_vmul_bf_core_Y_Y",
        f"vmul.f {d}, {s1}, {s2}, {cfg}",
        [(s1, "s1"), (s2, "s2"), (cfg, "acc")],
        [(d, "dst")],
        ("mulyy", d, s1, s2),
    )


def vexp2(w, bm):
    return Op("VEXP2", f"vexp2 {w}, {bm}", [(bm, "src")], [(w, "dst")], ("exp2", w, bm))


def vconv_bfp(ex, dm):
    return Op(
        "VCONV_bfp16ebs8_fp32",
        f"vconv.bfp16ebs8.fp32 {ex}, {dm}",
        [(dm, "src")],
        [(ex, "dst")],
        ("tobfp", ex, dm),
    )


def push(ex):
    return Op(
        "VST_PUSH_576",
        f"vst.push.576 {ex}, [p2, sf, r26]",
        [("sf", "fifo_reg"), (ex, "src"), ("p2", "ptr"), ("r26", "avail")],
        [("sf", "fifo_reg_out"), ("p2", "ptr_out"), ("r26", "avail_out")],
        ("push", ex),
    )


def flush():
    return Op(
        "VST_FLUSH_512_normal_flush",
        "vst.flush.512 [p2, sf, r26]",
        [("sf", "fifo_reg"), ("p2", "ptr"), ("r26", "avail")],
        [("sf", "fifo_reg_out"), ("p2", "ptr_out"), ("r26", "avail_out")],
        ("flush",),
    )


def vmac_bfp(d, acc, s1, s2, cfg):
    return Op(
        "VMAC_f_vmac_bfp_vmul_bfp_core_EX_EX",
        f"vmac.f {d}, {acc}, {s1}, {s2}, {cfg}",
        [(acc, "acc1"), (s1, "s1"), (s2, "s2"), (cfg, "acc")],
        [(d, "dst")],
        ("macbfp", d, acc, s1, s2),
    )


def vmul_bfp(d, s1, s2, cfg):
    return Op(
        "VMUL_f_vmul_bfp_vmul_bfp_core_EX_EX",
        f"vmul.f {d}, {s1}, {s2}, {cfg}",
        [(s1, "s1"), (s2, "s2"), (cfg, "acc")],
        [(d, "dst")],
        ("mulbfp", d, s1, s2),
    )


def vst_bm(bm, p, imm=64):
    return Op(
        "VST_dmx_sts_bm_pstm_nrm_imm",
        f"vst {bm}, [{p}], #{imm}",
        [(bm, "src"), (p, "ptr")],
        [(p, "ptr_out")],
        ("st", bm, p, imm),
    )


def vst_x(x, p, imm=64):
    return Op(
        "VST_dmx_sts_x_pstm_nrm_imm",
        f"vst {x}, [{p}], #{imm}",
        [(x, "src"), (p, "ptr")],
        [(p, "ptr_out")],
        ("st", x, p, imm),
    )


def vmax(d, s1, s2):
    return Op(
        "VMAX_LT_bf16",
        f"vmax_lt.bf16 {d}, r16, {s1}, {s2}",
        [(s1, "s1"), (s2, "s2")],
        [(d, "d"), ("r16", "cmp")],
        ("max", d, s1, s2),
    )


def vlt_bf16(cmp, s1, s2):  # lane i of cmp = s1[i] < s2[i] (bf16, 32 lanes of one x)
    return Op(
        "VLT_bf16",
        f"vlt.bf16 {cmp}, {s1}, {s2}",
        [(s1, "s1"), (s2, "s2")],
        [(cmp, "cmp")],
        ("lt", cmp, s1, s2),
    )


def vsel16(
    d, s1, s2, sel
):  # modelled as d[i] = sel bit i ? s2[i] : s1[i] (checked on hardware by sm_k1.py)
    return Op(
        "VSEL_16",
        f"vsel.16 {d}, {s1}, {s2}, {sel}",
        [(s1, "s1"), (s2, "s2"), (sel, "sel")],
        [(d, "d")],
        ("sel", d, s1, s2),
    )


def and_r(d, a, b):
    return Op(
        "AND",
        f"and {d}, {a}, {b}",
        [(a, "s0"), (b, "s1")],
        [(d, "d0")],
        ("and", d, a, b),
    )


def or_r(d, a, b):
    return Op(
        "OR", f"or {d}, {a}, {b}", [(a, "s0"), (b, "s1")], [(d, "d0")], ("or", d, a, b)
    )


def st_w(src, p, imm):  # 32-bit scalar store [p + imm]
    return Op(
        "ST_dms_sts_idx_imm",
        f"st {src}, [{p}, #{imm}]",
        [(src, "src"), (p, "ptr")],
        [],
        ("stw", src, p, imm),
    )


def vbcst16(x, r):
    return Op(
        "VBCST_16", f"vbcst.16 {x}, {r}", [(r, "src")], [(x, "dst")], ("bcst16", x, r)
    )


def vshuffle(d, s1, s2, rm):
    return Op(
        "VSHUFFLE_vec_shuffle_x",
        f"vshuffle {d}, {s1}, {s2}, {rm}",
        [(s1, "s1"), (s2, "s2"), (rm, "mod")],
        [(d, "dst")],
        ("shf", d, s1, s2),
    )


def vst_conv(cm, p, imm=64, tag=None):
    return Op(
        "VST_CONV_bf16_fp32_dmx_sts_srs_bf_pstm_nrm_imm",
        f"vst.conv.bf16.fp32 {cm}, [{p}], #{imm}",
        [(cm, "src"), (p, "ptr")],
        [(p, "ptr_out")],
        ("stconv", cm, p, imm),
        tag,
    )


def vldb_xi(x, p, imm):
    return Op(
        "VLDB_dmx_ldb_x_idx_imm",
        f"vldb {x}, [{p}, #{imm}]",
        [(p, "ptr")],
        [(x, "dst")],
        ("ldxi", x, p, imm),
    )


def vst_xi(x, p, imm):
    return Op(
        "VST_dmx_sts_x_idx_imm",
        f"vst {x}, [{p}, #{imm}]",
        [(x, "src"), (p, "ptr")],
        [],
        ("stxi", x, p, imm),
    )


def vst_convi(cm, p, imm):
    return Op(
        "VST_CONV_bf16_fp32_dmx_sts_srs_bf_idx_imm",
        f"vst.conv.bf16.fp32 {cm}, [{p}, #{imm}]",
        [(cm, "src"), (p, "ptr")],
        [],
        ("stconvi", cm, p, imm),
    )


def vconv_tox(x, cm):  # f32 (32 lanes) -> bf16 x, crRnd rounding (st slot)
    return Op(
        "VCONV_bf16_fp32_mv_x_srs_bf",
        f"vconv.bf16.fp32 {x}, {cm}",
        [(cm, "src")],
        [(x, "dst")],
        ("tox", x, cm),
    )


def vmov_bm(bm, x):  # 512 raw bits x -> accumulator quarter
    return Op(
        "VMOV_alu_mv_mv_x",
        f"vmov {bm}, {x}",
        [(x, "src")],
        [(bm, "dst")],
        ("mov", bm, x),
    )


class XA:
    """in-order allocator of x / y registers (the scheduler's WAR rule decides when a freed register is rewritten)"""

    def __init__(self, free):
        self.free = list(free)

    def x(self):
        return self.free.pop(0)

    def y(self):
        for i in range(0, 12, 2):
            if "x%d" % i in self.free and "x%d" % (i + 1) in self.free:
                self.free.remove("x%d" % i)
                self.free.remove("x%d" % (i + 1))
                return "y%d" % (i // 2)
        raise RuntimeError("no free y")

    def rel(self, *regs):
        for r in regs:
            if r.startswith("y"):
                i = int(r[1:])
                self.free += ["x%d" % (2 * i), "x%d" % (2 * i + 1)]
            else:
                self.free.append(r)


def yx(y):
    i = int(y[1:])
    return "x%d" % (2 * i), "x%d" % (2 * i + 1)


def movxm_lbl(
    r, lbl
):  # loop registers ls / le (zero-overhead loop start and last bundle)
    return Op("MOVXM", f"movxm {r}, #{lbl}", [], [(r, "dst")], ("nop",))


def movxm(
    r, v, lda=False
):  # lda: small immediate to an r register by mova (lda slot, c11s); else movxm (lng)
    if lda and r.startswith("r") and -1024 <= v <= 1023:
        return Op("MOVA", f"mova {r}, #{v}", [], [(r, "dst")], ("movi", r, v))
    return Op("MOVXM", f"movxm {r}, #{v}", [], [(r, "dst")], ("movi", r, v))


# ---------------------------------------------------------------- scheduler

NEG = -(10**9)


def schedule(ops):
    # issued: the cycle a register's latest writer issues; a reader never issues before it (in order, a younger
    # instruction cannot feed an older one, even when the reader's operand cycle comes after the write lands)
    vis, lastread, issued = {}, {}, {}
    slot_busy, fu_busy, tag_busy = set(), set(), set()
    for op in ops:
        it = op.it
        T0 = op.at
        for reg, name in op.reads:
            u = it["ops"][name]
            for a in atoms(reg):
                T0 = max(T0, vis.get(a, NEG) - (u - 1), issued.get(a, NEG))
        for reg, name in op.writes:
            d = it["ops"][name]
            margin = 1 if it["byp"].get(name, "NoBypass") != "NoBypass" else 0
            for a in atoms(reg):
                T0 = max(
                    T0, vis.get(a, NEG) - d + 1, lastread.get(a, NEG) + 1 + margin - d
                )
        T = T0
        while True:
            if (
                any((s, T) in slot_busy for s in op.slots())
                or any((u, T + o) in fu_busy for u, o in it["stages"])
                or (op.tag and (op.tag, T) in tag_busy)
            ):
                T += 1
                continue
            break
        op.T = T
        for s in op.slots():
            slot_busy.add((s, T))
        for u, o in it["stages"]:
            fu_busy.add((u, T + o))
        if op.tag:
            tag_busy.add((op.tag, T))
        for reg, name in op.reads:
            u = it["ops"][name]
            for a in atoms(reg):
                lastread[a] = max(lastread.get(a, NEG), T + u - 1)
        for reg, name in op.writes:
            d = it["ops"][name]
            for a in atoms(reg):
                vis[a] = T + d
                issued[a] = T
                lastread[a] = NEG
    end = 0
    for op in ops:
        it = op.it
        done = max(
            [op.T + it["ops"][n] for _, n in op.writes]
            + [op.T + (it["mem"] or 0) + 1, op.T + 1]
        )
        end = max(end, done)
    bundles = [[] for _ in range(end)]
    for op in ops:
        bundles[op.T].append(op)
    return bundles


def bundle_text(b):
    if not b:
        return "nop"
    return "; ".join(
        op.text
        for op in sorted(
            b,
            key=lambda o: ["lda", "ldb", "st", "alu", "mv", "lng", "vec"].index(
                o.it["slot"]
            ),
        )
    )


# ---------------------------------------------------------------- kernels

CFG_BF = "r1"  # 828: bf16 x bf16 elementwise, f32 accumulate (as Peano emits for aie::mul / aie::mac on 64 bf16)
CFG_BFP = "r2"  # 780: bfp16 8x8x8, B transposed


def smp_ops(
    S=("y1",),
    E=("y2", "y3"),
    P=("ex8",),
    X="dm3",
    Ed="dm4",
    NU=("dm0", "dm1"),
    RS="dm2",
    A=("ex10", "ex11"),
    S0=12,
    per=4,
    off=None,
    gap=0,
):
    """P sweep. Pointers: p0 S m1=0 half, p1 S m1=1 half, p2 ka (push), p3 nrep m1=0, p4 nrep m1=1, p5 rsb, p6 cst.
    Tile k = (mi, cb, m1) starts at s = S0 + per*k; each op gets a template cycle s + off[op] (a hint: the scheduler
    places it there or later if a rule forbids)."""
    o = dict(
        lda=-8,
        ldb=-7,
        mac=0,
        exp=6,
        mul=11,
        cv=17,
        rs=21,
        push=23,
        flush=24,
        nu0=-10,
        nu1=-6,
        st=30,
    )
    o.update(off or {})

    def at(op, c):
        op.at = max(0, c)
        return op

    ops = [
        movxm("r0", 0x3F80),
        movxm(CFG_BF, 828),
        movxm(CFG_BFP, 780),
        movxm("r26", 0),
        vbcst16("x0", "r0"),
        vbcst16("x1", "r0"),
    ]
    for m1 in range(2):  # the ones-row matrices A0 / A1 (bfp16) from cst
        ops += [
            vlda_conv("cml" + Ed[2:], "p6"),
            vlda_conv("cmh" + Ed[2:], "p6"),
            vconv_bfp(A[m1], Ed),
        ]
    t = 0
    base = (
        lambda t: S0 + per * t + gap * (t // 16)
    )  # noqa: E731  (gap: room for the rsb store at mi boundaries)
    for mi in range(4):
        s0 = base(t)
        for m1 in range(2):
            nu = NU[m1]
            c = s0 + o["nu%d" % m1]
            ops += [
                at(vlda_conv("cml" + nu[2:], "p3" if m1 == 0 else "p4"), c),
                at(vlda_conv("cmh" + nu[2:], "p3" if m1 == 0 else "p4"), c + 1),
            ]
        for cb in range(8):
            for m1 in range(2):
                s = base(t)
                ys, ye, ep = S[t % len(S)], E[t % len(E)], P[t % len(P)]
                ps = "p0" if m1 == 0 else "p1"
                xs = int(ys[1:])
                ops += [
                    at(vldb_x("x%d" % (2 * xs), ps, tag="S"), s + o["lda"]),
                    at(vldb_x("x%d" % (2 * xs + 1), ps, tag="S"), s + o["ldb"]),
                    at(vmac_yy(X, NU[m1], ys, "y0", CFG_BF), s + o["mac"]),
                ]
                xe = 2 * int(ye[1:])
                n = X[2:]
                ops += [
                    at(vexp2("wl%d" % xe, "bmll" + n), s + o["exp"]),
                    at(vexp2("wh%d" % xe, "bmlh" + n), s + o["exp"] + 1),
                    at(vexp2("wl%d" % (xe + 1), "bmhl" + n), s + o["exp"] + 2),
                    at(vexp2("wh%d" % (xe + 1), "bmhh" + n), s + o["exp"] + 3),
                ]
                ops += [
                    at(vmul_yy(Ed, ye, "y0", CFG_BF), s + o["mul"]),
                    at(vconv_bfp(ep, Ed), s + o["cv"]),
                ]
                if cb == 0 and m1 == 0:
                    ops.append(at(vmul_bfp(RS, A[0], ep, CFG_BFP), s + o["rs"]))
                else:
                    ops.append(at(vmac_bfp(RS, RS, A[m1], ep, CFG_BFP), s + o["rs"]))
                ops += [at(push(ep), s + o["push"]), at(flush(), s + o["flush"])]
                t += 1
        ops.append(at(vst_bm("bmll" + RS[2:], "p5"), base(t - 1) + o["st"]))
    return ops


def smax_ops(
    L=("x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7"),
    ACC=(("x8", "x9"),),
    M0=0,
    per=16,
):
    """max sweep. Pointers: p0 S, p1 mt. Row block qb starts at b = M0 + per*qb: 16 S loads at b..b+15 (lo half of
    tile cb at b+2cb, hi at b+2cb+1), chains lo: vmax k at b+2k+7, hi at b+2k+8 (k = 1..7), stores at b+23, b+24.
    """
    ops = []
    k = 0

    def at(op, c):
        op.at = max(0, c)
        return op

    for qb in range(8):
        b = M0 + per * qb
        acc = ACC[qb % len(ACC)]
        prev = [None, None]
        for cb in range(8):
            cur = []
            for h in range(2):
                x = L[k % len(L)]
                k += 1
                ops.append(at(vldb_x(x, "p0", tag="S"), b + 2 * cb + h))
                cur.append(x)
            for h in range(2):
                if cb == 0:
                    prev[h] = cur[h]
                else:
                    ops.append(at(vmax(acc[h], prev[h], cur[h]), b + 2 * cb + 7 + h))
                    prev[h] = acc[h]
        ops += [at(vst_x(acc[0], "p1"), b + 23), at(vst_x(acc[1], "p1"), b + 24)]
    return ops


def resc_ops(B0=24):
    """O rescale (fa2_pvb): O[row][c] = bf16(O[row][c] * r[row]) in place. Pointers: p0 O (loads), p1 O (stores),
    p2 r, p3 scratch (8 x 64 B). Prologue: r (2 x) -> T16_2x32 / T32_2x16 shuffles -> per qb the vector [r_qb*8+i x 4]
    (32 lanes) stored to scratch. Row block qb at b = B0 + 32 qb: scratch load b-3, T64_2x8 lo / hi -> y1 (the row
    factors as a tile) b+5 / b+6; tile t at s = B0 + 4t: O loads s, s+1, vmul s+8, conv stores s+14, s+15 (loads and
    stores of O share a bank and never a cycle: tag G)."""

    def at(op, c):
        op.at = max(0, c)
        return op

    M = dict(i16=18, i16h=19, i32=16, i32h=17, i64=14, i64h=15)
    R = dict(i16="r2", i16h="r3", i32="r4", i32h="r5", i64="r6", i64h="r7")
    ops = [movxm(CFG_BF, 828, True)] + [movxm(R[k], M[k], True) for k in M]
    ops += [vlda_x("x6", "p2", 64), vlda_x("x7", "p2", 64)]
    tmp = ["x8", "x9", "x10", "x11"]
    outs = ["x0", "x1", "x2", "x3", "x4", "x5"]
    k = 0
    for h, xr in enumerate(("x6", "x7")):
        a_lo, a_hi = tmp[2 * h], tmp[2 * h + 1]
        ops += [vshuffle(a_lo, xr, xr, R["i16"]), vshuffle(a_hi, xr, xr, R["i16h"])]
        for a in (a_lo, a_hi):
            for kk in ("i32", "i32h"):
                o = outs[k % len(outs)]
                k += 1
                ops += [vshuffle(o, a, a, R[kk]), vst_x(o, "p3")]
    ops.append(
        Op(
            "PADDA_pstm_nrm_imm",
            "padda [p3], #-512",
            [("p3", "ptr")],
            [("p3", "ptr_out")],
            ("padd", "p3", -512),
        )
    )
    for qb in range(8):
        b = B0 + 32 * qb
        ops += [
            at(vlda_x("x6", "p3", 64), b - 3),
            at(vshuffle("x2", "x6", "x6", R["i64"]), b + 5),
            at(vshuffle("x3", "x6", "x6", R["i64h"]), b + 6),
        ]
        for cb in range(8):
            sb = B0 + 4 * (qb * 8 + cb)
            ops += [
                at(vldb_x("x0", "p0", tag="G"), sb),
                at(vldb_x("x1", "p0", tag="G"), sb + 1),
                at(vmul_yy("dm0", "y0", "y1", CFG_BF), sb + 8),
                at(vst_conv("cml0", "p1", tag="G"), sb + 14),
                at(vst_conv("cmh0", "p1", tag="G"), sb + 15),
            ]
    return ops


def merge_ops(B0=40):
    """cascade merge (fa2_merge): Oc[row][c] = bf16(Oc * fc[row] + Op * fl[row]) in place, f32 accumulate.
    Pointers: p0 Oc (loads), p1 Oc (stores), p2 fc, p3 scratch (1 KB: fc rows replicated, then fl rows), p4 Op
    (loads), p5 fl. Prologue as resc_ops for both factor vectors; per row block qb the two factor tiles (T64_2x8 lo /
    hi of the scratch rows) in y1 (fc) and y3 (fl); tile t at s = B0 + 4t: Oc loads (ldb) s, s+1, Op loads (lda) s,
    s+1, vmul dm0 = y0 y1 at s+8, vmac dm1 = dm0 + y2 y3 at s+14, conv stores s+20, s+21 (Oc loads / stores never in
    one cycle: they share a bank, tag G)."""

    def at(op, c):
        op.at = max(0, c)
        return op

    M = dict(i16=18, i16h=19, i32=16, i32h=17, i64=14, i64h=15)
    R = dict(i16="r2", i16h="r3", i32="r4", i32h="r5", i64="r6", i64h="r7")
    ops = [movxm(CFG_BF, 828, True)] + [movxm(R[k], M[k], True) for k in M]
    tmp = ["x8", "x9", "x10", "x11"]
    outs = ["x0", "x1", "x2", "x3", "x4", "x5"]
    k = 0
    for src in ("p2", "p5"):  # fc rows -> scratch[0:512], fl rows -> scratch[512:1024]
        xa, xb = ("x6", "x7")
        ops += [vlda_x(xa, src, 64), vlda_x(xb, src, 64)]
        for h, xr in enumerate((xa, xb)):
            a_lo, a_hi = tmp[2 * h], tmp[2 * h + 1]
            ops += [vshuffle(a_lo, xr, xr, R["i16"]), vshuffle(a_hi, xr, xr, R["i16h"])]
            for a in (a_lo, a_hi):
                for kk in ("i32", "i32h"):
                    o = outs[k % len(outs)]
                    k += 1
                    ops += [vshuffle(o, a, a, R[kk]), vst_x(o, "p3")]
    pad = lambda p, v: Op(
        "PADDA_pstm_nrm_imm",
        "padda [%s], #%d" % (p, v),
        [(p, "ptr")],
        [(p, "ptr_out")],  # noqa: E731
        ("padd", p, v),
    )  # immediates in [-512, 511]
    ops += [pad("p3", -512), pad("p3", -512)]
    ops += [
        Op(
            "MOVS",
            "movs p6, p3",
            [("p3", "src")],
            [("p6", "dst")],
            ("movp", "p6", "p3"),
        ),
        pad("p6", 256),
        pad("p6", 256),
    ]
    for qb in range(8):
        b = B0 + 32 * qb
        ops += [
            at(vldb_x("x8", "p3"), b - 3),
            at(vldb_x("x9", "p6"), b - 4),
            at(vshuffle("x2", "x8", "x8", R["i64"]), b + 5),
            at(vshuffle("x3", "x8", "x8", R["i64h"]), b + 6),
            at(vshuffle("x6", "x9", "x9", R["i64"]), b + 11),
            at(vshuffle("x7", "x9", "x9", R["i64h"]), b + 12),
        ]
        for cb in range(8):
            sb = B0 + 4 * (qb * 8 + cb)
            ops += [
                at(vldb_x("x0", "p0", tag="G"), sb),
                at(vldb_x("x1", "p0", tag="G"), sb + 1),
                at(vlda_x("x4", "p4"), sb),
                at(vlda_x("x5", "p4"), sb + 1),
                at(vmul_yy("dm0", "y0", "y1", CFG_BF), sb + 8),
                at(vmac_yy("dm1", "dm0", "y2", "y3", CFG_BF), sb + 14),
                at(vst_conv("cml1", "p1", tag="G"), sb + 20),
                at(vst_conv("cmh1", "p1", tag="G"), sb + 21),
            ]
    return ops


def sim_merge(bundles, seed=0):
    rng = np.random.default_rng(seed)
    Oc = bf16_round((rng.standard_normal(4096) * 2).astype(np.float32))
    Op = bf16_round((rng.standard_normal(4096) * 2).astype(np.float32))
    fc = bf16_round(rng.uniform(0, 1, 64).astype(np.float32))
    fl = bf16_round(rng.uniform(0, 1, 64).astype(np.float32))
    mem = np.zeros(1 << 17, np.uint8)
    BO, BP, BC, BL, BQ = 0x1000, 0x4000, 0x7000, 0x7100, 0x8000
    mem[BO : BO + 8192] = bf16_bytes(Oc)
    mem[BP : BP + 8192] = bf16_bytes(Op)
    mem[BC : BC + 128] = bf16_bytes(fc)
    mem[BL : BL + 128] = bf16_bytes(fl)
    sim = Sim(mem, {"p0": BO, "p1": BO, "p2": BC, "p3": BQ, "p4": BP, "p5": BL})
    sim.run2(bundles)
    a = (Oc.reshape(8, 8, 8, 8) * fc.reshape(8, 1, 8, 1)).astype(np.float32)
    a = (
        a + (Op.reshape(8, 8, 8, 8) * fl.reshape(8, 1, 8, 1)).astype(np.float32)
    ).astype(np.float32)
    ref = bytes_bf16(bf16_bytes(a.reshape(-1)))
    got = bytes_bf16(mem[BO : BO + 8192])
    return (
        []
        if np.array_equal(got, ref)
        else ["Oc differs at %d elements" % int(np.count_nonzero(got != ref))]
    )


def vmov_mcd(x):  # cascade write of one 512-bit vector (st slot)
    return Op("VMOV_st_mv_mcd_x", f"vmov mcd, {x}", [(x, "src")], [], ("mcd", x))


def vmov_scd(x):  # cascade read of one 512-bit vector (lda slot)
    return Op("VMOV_lda_mv_scd_x", f"vmov {x}, scd", [], [(x, "dst")], ("scd", x))


def cput_ops():
    """fa2_cput_asm(p0): one 8 KB tile out over the cascade, loads of vector i+8 overlap the writes of vector i"""
    return [
        o
        for i in range(128)
        for o in (vldb_x("x%d" % (i % 8), "p0"), vmov_mcd("x%d" % (i % 8)))
    ]


def cget_ops():
    """fa2_cget_asm(p0): one 8 KB tile in from the cascade"""
    return [
        o
        for i in range(128)
        for o in (vmov_scd("x%d" % (i % 8)), vst_x("x%d" % (i % 8), "p0"))
    ]


def sim_casc(put, get):
    rng = np.random.default_rng(3)
    data = rng.integers(0, 256, 8192, dtype=np.uint8)
    mem = np.zeros(1 << 16, np.uint8)
    mem[0x1000:0x3000] = data
    sim = Sim(mem, {"p0": 0x1000})
    sim.casc_out = []
    sim.run2(put)
    out = np.concatenate(sim.casc_out) if sim.casc_out else np.zeros(0, np.uint8)
    errs = (
        []
        if out.size == 8192 and np.array_equal(out, data)
        else ["put stream wrong (%d B)" % out.size]
    )
    mem2 = np.zeros(1 << 16, np.uint8)
    sim2 = Sim(mem2, {"p0": 0x4000})
    sim2.casc_in = [data[i : i + 64] for i in range(0, 8192, 64)]
    sim2.run2(get)
    if not np.array_equal(mem2[0x4000:0x6000], data):
        errs.append("get wrong")
    return errs


def sim_resc(bundles, seed=0):
    rng = np.random.default_rng(seed)
    O = bf16_round((rng.standard_normal(4096) * 2).astype(np.float32))
    r = bf16_round(rng.uniform(0, 1, 64).astype(np.float32))
    mem = np.zeros(1 << 17, np.uint8)
    BO, BR, BQ = 0x1000, 0x4000, 0x5000
    mem[BO : BO + 8192] = bf16_bytes(O)
    mem[BR : BR + 128] = bf16_bytes(r)
    sim = Sim(mem, {"p0": BO, "p1": BO, "p2": BR, "p3": BQ})
    sim.run2(bundles)
    ref = bytes_bf16(bf16_bytes(O.reshape(8, 8, 8, 8) * r.reshape(8, 1, 8, 1))).reshape(
        -1
    )
    got = bytes_bf16(mem[BO : BO + 8192])
    return (
        []
        if np.array_equal(got, ref)
        else ["O differs at %d elements" % int(np.count_nonzero(got != ref))]
    )


# The running max moves only where a row's max exceeds it by more than LAZY_T (log2 units, a power of two), so most
# blocks keep r = 1 and O needs no rescale; exp2(S - max) stays below 2^LAZY_T. 0 = exact running max.
LAZY_T = 8
LAZY_BITS = (
    int(np.float32(LAZY_T).view(np.uint32)) >> 16
)  # bf16 bits of +T (exact for a power of two)


def glueA_ops():
    """after the max sweep (pointers p2 mt, p3 up, p4 r, p5 rep, p6 r copy): mx = row max of mt (T16_8x8 transposes +
    vmax, then T256_2x2 / T128_4x2 pairings), u = max(up, mx) -> up; r = exp2(f32(up) - f32(u)) -> r and r copy;
    rep[qb][row*8 + l] = -u (bf16 of -u, T16_2x32 / T32_2x16 / T64_2x8 doublings)."""
    M = dict(
        t8lo=52,
        t8hi=53,
        p256lo=10,
        p256hi=11,
        p128lo=8,
        p128hi=9,
        d16lo=18,
        d16hi=19,
        d32lo=16,
        d32hi=17,
        d64lo=14,
        d64hi=15,
    )
    R = {k: "r%d" % (2 + i) for i, k in enumerate(M)}
    ops = [movxm(CFG_BF, 828, True), movxm("r14", 0x3F80), movxm("r15", 0xBF80)] + [
        movxm(R[k], M[k], True) for k in M
    ]
    A = XA(["x%d" % i for i in range(12)])
    yone, yneg = A.y(), A.y()
    ops += [vbcst16(x, "r14") for x in yx(yone)] + [vbcst16(x, "r15") for x in yx(yneg)]
    my = A.y()
    a, b, mxs = [], [], list(yx(my))
    for qb in range(8):
        lo, hi = A.x(), A.x()
        ops += [vldb_x(lo, "p2"), vldb_x(hi, "p2")]
        t0, t1 = A.x(), A.x()
        ops += [vshuffle(t0, lo, hi, R["t8lo"]), vshuffle(t1, lo, hi, R["t8hi"])]
        A.rel(lo, hi)
        aq = A.x()
        ops.append(vmax(aq, t0, t1))
        A.rel(t0, t1)
        a.append(aq)
        if qb % 2:
            u0, u1 = A.x(), A.x()
            ops += [
                vshuffle(u0, a[-2], a[-1], R["p256lo"]),
                vshuffle(u1, a[-2], a[-1], R["p256hi"]),
            ]
            A.rel(a[-2], a[-1])
            bq = A.x()
            ops.append(vmax(bq, u0, u1))
            A.rel(u0, u1)
            b.append(bq)
            if qb % 4 == 3:
                v0, v1 = A.x(), A.x()
                ops += [
                    vshuffle(v0, b[-2], b[-1], R["p128lo"]),
                    vshuffle(v1, b[-2], b[-1], R["p128hi"]),
                ]
                A.rel(b[-2], b[-1])
                ops.append(vmax(mxs[qb // 4], v0, v1))
                A.rel(v0, v1)
    upy = A.y()
    ops += [vldb_xi(yx(upy)[0], "p3", 0), vldb_xi(yx(upy)[1], "p3", 64)]
    uy = A.y()
    if (
        LAZY_T
    ):  # lazy reference: u = mx where mx > bf16(up + T), else up (r = 1 exactly, O needs no rescale)
        yT = A.y()
        ops += [movxm("r0", LAZY_BITS)] + [vbcst16(x, "r0") for x in yx(yT)]
        ops += [
            vmul_yy("dm2", upy, yone, CFG_BF),
            vmac_yy("dm3", "dm2", yT, yone, CFG_BF),
        ]
        A.rel(yT)
        tY = A.y()
        ops += [vconv_tox(yx(tY)[0], "cml3"), vconv_tox(yx(tY)[1], "cmh3")]
        for h, mr in enumerate(("r18", "r19")):  # vlt / vsel masks: eRS16 = r16..r31
            ops += [
                vlt_bf16(mr, yx(tY)[h], yx(my)[h]),
                vsel16(yx(uy)[h], yx(upy)[h], yx(my)[h], mr),
            ]
        A.rel(tY)
        # rescale flag: some row moved that is not fresh (fresh rows: up = lowest, O = 0, r = 0 needs no rescale)
        ylo = A.y()
        ops += [movxm("r17", 0xFF7F)] + [vbcst16(x, "r17") for x in yx(ylo)]
        ops += [
            vlt_bf16("r20", yx(ylo)[0], yx(upy)[0]),
            vlt_bf16("r21", yx(ylo)[1], yx(upy)[1]),
        ]
        A.rel(ylo)
        ops += [
            and_r("r18", "r18", "r20"),
            and_r("r19", "r19", "r21"),
            or_r("r18", "r18", "r19"),
        ]
        flag_ops = [st_w("r18", "p5", 0)]  # after the rep stores: p5 = rep + 1024
    else:
        ops += [vmax(yx(uy)[h], yx(upy)[h], yx(my)[h]) for h in range(2)]
    A.rel(my)
    ops += [vst_xi(yx(uy)[0], "p3", 0), vst_xi(yx(uy)[1], "p3", 64)]
    ops += [vmul_yy("dm0", uy, yneg, CFG_BF), vmac_yy("dm1", "dm0", upy, yone, CFG_BF)]
    A.rel(uy, upy, yone, yneg)
    ry = A.y()
    xr = yx(ry)
    ops += [
        vexp2("wl" + xr[0][1:], "bmll1"),
        vexp2("wh" + xr[0][1:], "bmlh1"),
        vexp2("wl" + xr[1][1:], "bmhl1"),
        vexp2("wh" + xr[1][1:], "bmhh1"),
    ]
    ops += [
        vst_xi(xr[0], "p4", 0),
        vst_xi(xr[1], "p4", 64),
        vst_xi(xr[0], "p6", 0),
        vst_xi(xr[1], "p6", 64),
    ]
    A.rel(ry)
    for h, cm in enumerate(("cml0", "cmh0")):
        nx = A.x()
        ops.append(vconv_tox(nx, cm))
        s2 = [A.x(), A.x()]
        ops += [
            vshuffle(s2[0], nx, nx, R["d16lo"]),
            vshuffle(s2[1], nx, nx, R["d16hi"]),
        ]
        A.rel(nx)
        for sx in s2:
            q = [A.x(), A.x()]
            ops += [
                vshuffle(q[0], sx, sx, R["d32lo"]),
                vshuffle(q[1], sx, sx, R["d32hi"]),
            ]
            A.rel(sx)
            for qx in q:
                o = [A.x(), A.x()]
                ops += [
                    vshuffle(o[0], qx, qx, R["d64lo"]),
                    vshuffle(o[1], qx, qx, R["d64hi"]),
                    vst_x(o[0], "p5"),
                    vst_x(o[1], "p5"),
                ]
                A.rel(qx, *o)
    if LAZY_T:
        ops += flag_ops
    return ops


def glueB_ops():
    """after the P sweep (p5 = rsb + 256 after the four rsb stores, p6 = cst + 256 = r copy, p7 = sp):
    rs natural order = T256_2x2 of the rsb blocks ([mi][m1][8] f32) moved into dm3 quarters; sp = bf16(rs + sp * r).
    """
    ops = [movxm("r3", 10, True), movxm("r4", 11, True)]
    xa, xb, xc, xd = "x4", "x5", "x6", "x7"
    ops += [
        vldb_xi(xa, "p5", -256),
        vldb_xi(xb, "p5", -192),
        vldb_xi(xc, "p5", -128),
        vldb_xi(xd, "p5", -64),
    ]
    ops += [
        vshuffle("x8", xa, xb, "r3"),
        vshuffle("x9", xa, xb, "r4"),
        vshuffle("x10", xc, xd, "r3"),
        vshuffle("x11", xc, xd, "r4"),
    ]
    ops += [
        vmov_bm("bmll3", "x8"),
        vmov_bm("bmlh3", "x10"),
        vmov_bm("bmhl3", "x9"),
        vmov_bm("bmhh3", "x11"),
    ]
    ops += [
        vldb_xi("x0", "p7", 0),
        vldb_xi("x1", "p7", 64),
        vldb_xi("x2", "p6", 0),
        vldb_xi("x3", "p6", 64),
    ]
    ops += [
        vmac_yy("dm3", "dm3", "y0", "y1", CFG_BF),
        vst_convi("cml3", "p7", 0),
        vst_convi("cmh3", "p7", 64),
    ]
    return ops


def loopify(bundles, per):
    """flat schedule -> (prologue, body, n, epilogue) with bundles[B + per*j : B + per*(j+1)] textually equal for
    j < n; picks the (B, n) with the fewest emitted bundles"""
    txt = [bundle_text(b) for b in bundles]
    best = None
    for B in range(len(txt) - 2 * per + 1):
        n = 1
        while (
            B + per * (n + 1) <= len(txt)
            and txt[B + per * n : B + per * (n + 1)] == txt[B : B + per]
        ):
            n += 1
        if n < 2:
            continue
        size = len(txt) - per * (n - 1)
        if best is None or size < best[0]:
            best = (size, B, n)
    if best is None:
        return None
    _, B, n = best
    return bundles[:B], bundles[B : B + per], n, bundles[B + per * n :]


# ---------------------------------------------------------------- numeric simulator


def bf16_round(f):  # float32 array -> bf16-exact float32 (RNE)
    u = np.asarray(f, np.float32).view(np.uint32).astype(np.uint64)
    u = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    return u.astype(np.uint32).view(np.float32)


def bf16_bytes(f):
    return (bf16_round(f).view(np.uint32) >> 16).astype(np.uint16).view(np.uint8)


def bytes_bf16(b):
    return (
        np.frombuffer(np.ascontiguousarray(b).tobytes(), np.uint16).astype(np.uint32)
        << 16
    ).view(np.float32)


def bfp16_blocks(v):
    """64 f32 -> (8 exponent bytes, 64 int8 mantissas): max-|x| exponent, RNE, bump only outside [-128, 127] (R-bfp)"""
    rows = np.asarray(v, np.float32).reshape(8, 8).astype(np.float64)
    e = (
        ((np.abs(rows).astype(np.float32).view(np.uint32) >> 23) & 0xFF)
        .astype(np.int64)
        .max(axis=1, keepdims=True)
    )
    for _ in range(2):
        mant = np.rint(rows / np.ldexp(1.0, e - 127 - 6))
        over = ((mant > 127) | (mant < -128)).any(axis=1, keepdims=True)
        if not over.any():
            break
        e = e + over
    return np.clip(e[:, 0], 0, 255).astype(np.uint8), np.clip(mant, -128, 127).astype(
        np.int8
    ).reshape(-1)


def bfp16_decode(e, m):
    return (
        m.astype(np.float64).reshape(8, 8)
        * np.ldexp(1.0, e.astype(np.int64)[:, None] - 127 - 6)
    ).reshape(-1)


class Sim:
    """registers by atom: bm* = 64 bytes (16 f32), wl/wh = 32 bytes, e = 8 bytes; scalars / pointers = int"""

    def __init__(self, mem, regs):
        self.mem = mem
        self.R = dict(regs)
        self.fifo = bytearray()

    def get(self, reg):
        if reg.startswith(("dm", "cm", "bm", "ex", "y", "x", "wl", "wh")):
            return np.concatenate(
                [
                    self.R.get(
                        a,
                        np.zeros(
                            8 if a[0] == "e" else (64 if a.startswith("bm") else 32),
                            np.uint8,
                        ),
                    )
                    for a in atoms(reg)
                ]
            )
        if ":" in reg:
            hi, lo = reg.split(":")
            return (self.R.get(hi, 0) << 32) | self.R.get(lo, 0)
        return self.R.get(reg, 0)

    def put(self, reg, val):
        if isinstance(val, (int, np.integer)):
            if ":" in reg:
                hi, lo = reg.split(":")
                self.R[lo], self.R[hi] = int(val) & 0xFFFFFFFF, int(val) >> 32
                return
            self.R[reg] = int(val)
            return
        off = 0
        for a in atoms(reg):
            n = 8 if a[0] == "e" else (64 if a.startswith("bm") else 32)
            self.R[a] = np.array(val[off : off + n], np.uint8)
            off += n

    def run2(self, bundles):
        """cycle T: writes visible at T are applied, then every operand read at T is sampled; an op computes when its
        last operand has been read and its results become visible at issue + def cycle
        """
        pend, waiting, saved = {}, {}, {}
        for T in range(len(bundles) + 24):
            for reg, val in pend.pop(T, []):
                self.put(reg, val)
            if T < len(bundles):
                for op in bundles[T]:
                    # push / flush: the stream (fifo bytes, p2 advance) is modelled at issue, in program order
                    rc = (
                        [T]
                        if op.sem[0] in ("push", "flush")
                        else ([T + op.it["ops"][n] - 1 for _, n in op.reads] or [T])
                    )
                    waiting.setdefault(max(rc), []).append((op, T))
            for lst in list(waiting.values()):
                for op, T0 in lst:
                    for reg, n in op.reads:
                        if (
                            T
                            if op.sem[0] in ("push", "flush")
                            else T0 + op.it["ops"][n] - 1
                        ) == T:
                            saved[(id(op), n)] = self.get(reg)
            for op, T0 in waiting.pop(T, []):
                vals = {n: saved.pop((id(op), n)) for _, n in op.reads}
                for reg, val, d in self.compute(op, vals):
                    pend.setdefault(T0 + d, []).append((reg, val))
        assert not pend and not waiting, (pend, waiting)

    def compute(self, op, v):
        k, it = op.sem[0], op.it
        d = lambda n: it["ops"][n]  # noqa: E731
        f32 = lambda b: np.frombuffer(
            np.ascontiguousarray(b).tobytes(), np.float32
        )  # noqa: E731
        fb = lambda a: np.asarray(a, np.float32).view(np.uint8)  # noqa: E731
        out = []
        if k == "nop":
            pass
        elif k == "movi":
            out.append((op.sem[1], op.sem[2], d("dst")))
        elif k == "bcst16":
            out.append(
                (
                    op.sem[1],
                    np.tile(np.array([v["src"]], np.uint16).view(np.uint8), 32),
                    d("dst"),
                )
            )
        elif k in ("ldx", "ldconv"):
            p = v["ptr"]
            raw = self.mem[p : p + 64].copy()
            if k == "ldconv":
                raw = fb(bytes_bf16(raw[:64]))  # 32 bf16 -> 32 f32 (128 B)
            out += [
                (op.sem[1], raw, d("dst" if k == "ldx" else "op")),
                (op.sem[2], p + op.sem[3], d("ptr_out")),
            ]
        elif k == "macyy":
            r = f32(v["acc1"]) + bytes_bf16(v["s1"]) * bytes_bf16(v["s2"])
            out.append((op.sem[1], fb(r), d("dst")))
        elif k == "mulyy":
            r = bytes_bf16(v["s1"]) * bytes_bf16(v["s2"])
            out.append((op.sem[1], fb(r), d("dst")))
        elif k == "exp2":
            x = f32(v["src"])
            out.append(
                (
                    op.sem[1],
                    bf16_bytes(np.exp2(x.astype(np.float64)).astype(np.float32)),
                    d("dst"),
                )
            )
        elif k == "tanh":
            x = f32(v["src"])
            out.append(
                (
                    op.sem[1],
                    bf16_bytes(np.tanh(x.astype(np.float64)).astype(np.float32)),
                    d("dst"),
                )
            )
        elif k == "toacc":
            out.append((op.sem[1], fb(bytes_bf16(v["src"][:64])), d("dst")))
        elif k == "tobfp":
            e, m = bfp16_blocks(f32(v["src"]))
            out.append(
                (op.sem[1], np.concatenate([m.view(np.uint8), e]), d("dst"))
            )  # x part = mantissas, e part
        elif k in ("macbfp", "mulbfp"):
            A = bfp16_decode(v["s1"][64:72], v["s1"][:64].view(np.int8)).reshape(8, 8)
            B = bfp16_decode(v["s2"][64:72], v["s2"][:64].view(np.int8)).reshape(8, 8)
            r = (A @ B.T).reshape(-1)
            if k == "macbfp":
                r = f32(v["acc1"]).astype(np.float64) + r
            out.append((op.sem[1], fb(r.astype(np.float32)), d("dst")))
        elif k == "push":
            ex = v["src"]
            e, m = ex[64:72], ex[:64].view(np.int8)
            blk = np.concatenate(
                [
                    np.concatenate([e[i : i + 1], m[i * 8 : i * 8 + 8].view(np.uint8)])
                    for i in range(8)
                ]
            )
            self.fifo += bytes(blk)
            out.append(("sf", 0, d("fifo_reg_out")))
        elif k == "flush":
            p = v["ptr"]
            while len(self.fifo) >= 64:
                self.mem[p : p + 64] = np.frombuffer(bytes(self.fifo[:64]), np.uint8)
                del self.fifo[:64]
                p += 64
            # a partial word goes out too; it stays in the stream, and the next push rewrites the word
            self.mem[p : p + len(self.fifo)] = np.frombuffer(bytes(self.fifo), np.uint8)
            out += [("p2", p, d("ptr_out"))]
        elif k == "st":
            p = v["ptr"]
            self.mem[p : p + 64] = v["src"][:64]
            out.append((op.sem[2], p + op.sem[3], d("ptr_out")))
        elif k == "shf":
            from .shuffle import shuffle_bytes

            out.append((op.sem[1], shuffle_bytes(v["s1"], v["s2"], v["mod"]), d("dst")))
        elif k == "stconv":
            p = v["ptr"]
            self.mem[p : p + 64] = bf16_bytes(f32(v["src"]))
            out.append((op.sem[2], p + op.sem[3], d("ptr_out")))
        elif k == "padd":
            out.append((op.sem[1], v["ptr"] + op.sem[2], d("ptr_out")))
        elif k == "ldxi":
            p = v["ptr"] + op.sem[3]
            out.append((op.sem[1], self.mem[p : p + 64].copy(), d("dst")))
        elif k == "stxi":
            p = v["ptr"] + op.sem[3]
            self.mem[p : p + 64] = v["src"][:64]
        elif k == "stconvi":
            p = v["ptr"] + op.sem[3]
            self.mem[p : p + 64] = bf16_bytes(f32(v["src"]))
        elif k == "tox":
            out.append((op.sem[1], bf16_bytes(f32(v["src"])), d("dst")))
        elif k == "mov":
            out.append((op.sem[1], np.array(v["src"][:64], np.uint8), d("dst")))
        elif k == "max":
            a, b = bytes_bf16(v["s1"]), bytes_bf16(v["s2"])
            out.append((op.sem[1], bf16_bytes(np.maximum(a, b)), d("d")))
        elif k == "mcd":
            self.casc_out.append(np.array(v["src"][:64], np.uint8))
        elif k == "scd":
            out.append((op.sem[1], np.array(self.casc_in.pop(0), np.uint8), d("dst")))
        elif k == "movp":
            out.append((op.sem[1], int(v["src"]), d("dst")))
        elif k in ("and", "or"):
            a, b = int(v["s0"]), int(v["s1"])
            out.append((op.sem[1], (a & b) if k == "and" else (a | b), d("d0")))
        elif k == "stw":
            p = int(v["ptr"]) + op.sem[3]
            self.mem[p : p + 4] = np.array(
                [int(v["src"]) & 0xFFFFFFFF], np.uint32
            ).view(np.uint8)
        elif k == "lt":
            a, b = bytes_bf16(v["s1"]), bytes_bf16(v["s2"])
            out.append(
                (
                    op.sem[1],
                    int(sum(1 << i for i in range(32) if a[i] < b[i])),
                    d("cmp"),
                )
            )
        elif k == "sel":
            a, b = np.asarray(v["s1"][:64], np.uint8).view(np.uint16), np.asarray(
                v["s2"][:64], np.uint8
            ).view(np.uint16)
            m = np.array([(int(v["sel"]) >> i) & 1 for i in range(32)], bool)
            out.append(
                (op.sem[1], np.where(m, b, a).astype(np.uint16).view(np.uint8), d("d"))
            )
        else:
            raise ValueError(k)
        return out


# ---------------------------------------------------------------- numpy models (same arithmetic as the sim)


def model_smp(S, nrep, cst):
    """S [64 tiles][64] bf16-exact f32 ([qb][cb]), nrep [8][64]: ka bytes (4608), rsb [4][16] f32"""
    one = np.ones(64, np.float32)
    A = []
    for m1 in range(2):
        e, m = bfp16_blocks(cst[m1])
        A.append(bfp16_decode(e, m).reshape(8, 8))
    ka = bytearray()
    rsb = np.zeros((4, 64), np.float32)
    for mi in range(4):
        rs = None
        for cb in range(8):
            for m1 in range(2):
                qb = m1 * 4 + mi
                x = nrep[qb] + S[qb * 8 + cb] * one
                e = bytes_bf16(
                    bf16_bytes(np.exp2(x.astype(np.float64)).astype(np.float32))
                )
                ee, mm = bfp16_blocks(e * one)
                ka += bytes(
                    np.concatenate(
                        [
                            np.concatenate(
                                [ee[i : i + 1], mm[i * 8 : i * 8 + 8].view(np.uint8)]
                            )
                            for i in range(8)
                        ]
                    )
                )
                Pm = bfp16_decode(ee, mm).reshape(8, 8)
                r = (A[m1] @ Pm.T).reshape(-1)
                rs = (
                    r.astype(np.float32)
                    if rs is None
                    else (rs.astype(np.float64) + r).astype(np.float32)
                )
        rsb[mi] = rs
    return np.frombuffer(bytes(ka), np.uint8), rsb[:, :16]


def sim_smp(bundles, seed=0, diag=False):
    rng = np.random.default_rng(seed)
    S = bf16_round((rng.standard_normal((64, 64)) * 3).astype(np.float32))
    if diag:
        low = np.float32(-3.3895314e38)
        for qb in range(8):
            for cb in range(8):
                if cb > qb:
                    S[qb * 8 + cb] = low
    u = np.array(
        [S[qb * 8 : qb * 8 + 8].reshape(8, 8, 8).max(axis=(0, 2)) for qb in range(8)]
    )  # [qb][row]
    nrep = np.repeat(-u, 8, axis=1).astype(np.float32)  # [qb][r*8+l]
    cst = np.zeros((2, 64), np.float32)
    cst[0, 0:8] = 1
    cst[1, 8:16] = 1
    mem = np.zeros(1 << 17, np.uint8)
    BS, BN, BK, BR, BC = 0x1000, 0x4000, 0x8000, 0xA000, 0xB000
    mem[BS : BS + 8192] = bf16_bytes(S.reshape(-1))
    mem[BN : BN + 1024] = bf16_bytes(nrep.reshape(-1))
    mem[BC : BC + 256] = bf16_bytes(cst.reshape(-1))
    sim = Sim(
        mem,
        {
            "p0": BS,
            "p1": BS + 4096,
            "p2": BK,
            "p3": BN,
            "p4": BN + 512,
            "p5": BR,
            "p6": BC,
        },
    )
    sim.run2(bundles)
    ka_ref, rs_ref = model_smp(S, nrep, cst)
    ka = mem[BK : BK + 4608]
    rs = np.frombuffer(mem[BR : BR + 256].tobytes(), np.float32).reshape(4, 16)
    errs = []
    if len(sim.fifo):
        errs.append("fifo not empty: %d bytes" % len(sim.fifo))
    nb = int(np.count_nonzero(ka != ka_ref))
    if nb:
        errs.append(
            "ka bytes differ: %d (first slot %d)"
            % (nb, int(np.nonzero(ka != ka_ref)[0][0]) // 72)
        )
    if not np.array_equal(rs, rs_ref):
        errs.append("rsb differs: max %g" % float(np.abs(rs - rs_ref).max()))
    return errs


def sim_smax(bundles, seed=0, glue=True):
    rng = np.random.default_rng(seed)
    S = bf16_round((rng.standard_normal((64, 64)) * 3).astype(np.float32))
    up = bf16_round((rng.standard_normal(64) * 3).astype(np.float32))
    up[::5] = np.float32(-3.3895314e38)  # lowest (fresh rows)
    mem = np.zeros(1 << 17, np.uint8)
    BS, BM, BU, BR, BP, BC = 0x1000, 0x4000, 0x5000, 0x5100, 0x6000, 0x7000
    mem[BS : BS + 8192] = bf16_bytes(S.reshape(-1))
    mem[BU : BU + 128] = bf16_bytes(up)
    ref = np.stack([S[qb * 8 : qb * 8 + 8].max(axis=0) for qb in range(8)])
    sim = Sim(
        mem, {"p0": BS, "p1": BM, "p2": BM, "p3": BU, "p4": BR, "p5": BP, "p6": BC}
    )
    sim.run2(bundles)
    errs = []
    if not glue:
        got = bytes_bf16(mem[BM : BM + 1024]).reshape(8, 64)
        return (
            []
            if np.array_equal(got, ref)
            else ["mt differs at %d elements" % int(np.count_nonzero(got != ref))]
        )
    mx = ref.reshape(8, 8, 8).max(axis=2).reshape(-1)  # [qb][row]
    if LAZY_T:  # lazy: move to mx only where mx > bf16(up + T)
        t = bf16_round((up.astype(np.float32) + np.float32(LAZY_T)).astype(np.float32))
        u = np.where(t < mx, mx, up)
    else:
        u = np.maximum(up, mx)
    d = (-u).astype(np.float32) + up * np.float32(1)
    r = bytes_bf16(bf16_bytes(np.exp2(d.astype(np.float64)).astype(np.float32)))
    rep = np.repeat(-u, 8)
    if LAZY_T:
        moved = (u != up) & (up > np.float32(-3.3895314e38))
        got = int(mem[BP + 1024 : BP + 1028].view(np.uint32)[0])
        if bool(got) != bool(moved.any()):
            errs.append("rescale flag %#x, want %s" % (got, bool(moved.any())))
    for nm, a, b, want in (
        ("up", BU, 128, u),
        ("r", BR, 128, r),
        ("r copy", BC, 128, r),
        ("rep", BP, 1024, rep),
    ):
        got = bytes_bf16(mem[a : a + b])
        if not np.array_equal(got, want):
            errs.append(
                "%s differs at %d elements" % (nm, int(np.count_nonzero(got != want)))
            )
    return errs


def sim_smpB(bundles, seed=2):
    """P sweep + glue B: sp = bf16(rs + sp * r) with rs the row sums of the bfp16 P"""
    rng = np.random.default_rng(seed)
    S = bf16_round((rng.standard_normal((64, 64)) * 3).astype(np.float32))
    u = np.array(
        [S[qb * 8 : qb * 8 + 8].reshape(8, 8, 8).max(axis=(0, 2)) for qb in range(8)]
    )
    nrep = np.repeat(-u, 8, axis=1).astype(np.float32)
    cst = np.zeros((2, 64), np.float32)
    cst[0, 0:8] = 1
    cst[1, 8:16] = 1
    sp = bf16_round(rng.uniform(1, 30, 64).astype(np.float32))
    r = bf16_round(rng.uniform(0, 1, 64).astype(np.float32))
    mem = np.zeros(1 << 17, np.uint8)
    BS, BN, BK, BR, BC, BSP = 0x1000, 0x4000, 0x8000, 0xA000, 0xB000, 0xC000
    mem[BS : BS + 8192] = bf16_bytes(S.reshape(-1))
    mem[BN : BN + 1024] = bf16_bytes(nrep.reshape(-1))
    mem[BC : BC + 256] = bf16_bytes(cst.reshape(-1))
    mem[BC + 256 : BC + 384] = bf16_bytes(r)
    mem[BSP : BSP + 128] = bf16_bytes(sp)
    sim = Sim(
        mem,
        {
            "p0": BS,
            "p1": BS + 4096,
            "p2": BK,
            "p3": BN,
            "p4": BN + 512,
            "p5": BR,
            "p6": BC,
            "p7": BSP,
        },
    )
    sim.run2(bundles)
    _, rsb = model_smp(S, nrep, cst)  # [mi][m1*8 + n]
    rs = np.zeros(64, np.float32)
    for qb in range(8):
        rs[qb * 8 : qb * 8 + 8] = rsb[qb % 4, (qb // 4) * 8 : (qb // 4) * 8 + 8]
    want = bytes_bf16(bf16_bytes(rs + sp * r))
    got = bytes_bf16(mem[BSP : BSP + 128])
    return (
        []
        if np.array_equal(got, want)
        else [
            "sp differs at %d elements (max %g)"
            % (int(np.count_nonzero(got != want)), float(np.abs(got - want).max()))
        ]
    )


# ---------------------------------------------------------------- assembly


FULL = (
    ("lda", "nopa"),
    ("ldb", "nopb"),
    ("st", "nops"),
    ("alu", "nopx"),
    ("mv", "nopm"),
    ("vec", "nopv"),
)


def full_text(
    b,
):  # the same ops with a nop in every free slot: the 16-byte bundle
    used = {sl for op in b for sl in op.slots()}
    return "; ".join(
        [bundle_text(b)] * bool(b) + [n for sl, n in FULL if sl not in used]
    )


def gen_loop(bundles, per, name, pad=0, grow=()):
    """asm lines of a flat schedule emitted as prologue + zero-overhead loop (body x n) + epilogue. pad: bytes of one
    nop bundle at the start (aligns the loop start); grow: body bundle indices emitted as 16-byte bundles (the
    last one always). Returns (lines, n)."""
    pro, body, n, epi = loopify(bundles, per)
    lines = [".p2align 4"] + ([PADB[pad]] if pad else [])
    lines += [bundle_text(b) for b in pro]
    lines.append(".L%s_ls_UID:" % name)
    for i, b in enumerate(body):
        if i == len(body) - 1:
            lines.append(".L%s_le_UID:" % name)
        lines.append(
            full_text(b) if (i in grow or i == len(body) - 1) else bundle_text(b)
        )
        lines.append("SZ%s_b%d_UID:" % (name, i + 1))
    lines += [bundle_text(b) for b in epi] + [".L%s_end_UID:" % name, ".p2align 4"]
    return lines, n


PADB = {
    2: "nop",
    4: "nopx",
    6: "nopxm",
    8: "nopa; nopv",
    10: "nopa; nopb; nopv",
    12: "nopa; nopb; nops; nopv",
    14: "nopa; nopb; nopx; nops; nopv",
    16: "nopa; nopb; nops; nopx; nopm; nopv",
}  # one nop bundle of each size


def zero_ops():
    """fa2_zero8k_asm(p0): 8 KB of zeros (one 64x64 bf16 O tile), one 64 B store per cycle"""
    return [movxm("r0", 0, True), vbcst16("x0", "r0")] + [
        vst_x("x0", "p0") for _ in range(128)
    ]


def sim_zero(bundles):
    mem = np.full(1 << 16, 0xAB, np.uint8)
    sim = Sim(mem, {"p0": 0x1000})
    sim.run2(bundles)
    ok = (
        not mem[0x1000:0x3000].any()
        and (mem[0x3000:0x3040] == 0xAB).all()
        and (mem[0xFC0:0x1000] == 0xAB).all()
    )
    return [] if ok else ["zero region wrong"]


def init_ops():
    """fa2_init_asm(cst): cst[0, 128) = the row-sum vmac's ones rows of flash attention's cores (tile m1 has row
    m1 = 1.0: values 0..7 and 72..79)."""
    ops = [
        movxm("r0", 0x3F80),
        movxm("r1", 0, True),
        vbcst16("x0", "r0"),
        vbcst16("x1", "r1"),
    ]
    for x, mask in (("x2", 0xFF), ("x3", 0xFF00)):
        ops += [movxm("r16", mask), vsel16(x, "x1", "x0", "r16")]
    return ops + [
        vst_x("x2", "p0"),
        vst_x("x1", "p0"),
        vst_x("x3", "p0"),
        vst_x("x1", "p0"),
    ]


def sim_init(bundles):
    mem = np.full(1 << 16, 0xAB, np.uint8)
    sim = Sim(mem, {"p0": 0x1000})
    sim.run2(bundles)
    cst = np.zeros(128, np.uint16)
    cst[0:8] = cst[72:80] = 0x3F80
    return (
        [] if np.array_equal(mem[0x1000:0x1100].view(np.uint16), cst) else ["cst wrong"]
    )


def mask_ops(window=False):
    """fa2_mask_asm(s): the diagonal score block masked for causal attention, in place: s is [qb][cb] 8 x 8 bf16
    tiles; the tiles past the diagonal (cb > qb) and the values past the diagonal of each diagonal tile become
    LOWEST, the most negative bf16, which exp2 turns into 0. p0 walks the diagonal tiles' loads, p1 the stores.

    With window (fa2_maskw_asm): the block of keys exactly a window behind the queries' block, where query r keeps
    key c only if c > r: the tiles before the diagonal (cb < qb) and the values on and before the diagonal of each
    diagonal tile become LOWEST -- the complement of the causal mask.
    """

    def signed(v):
        return v - (1 << 32) if v >= 1 << 31 else v

    def pad(p, v):  # immediates in [-512, 511]
        return Op(
            "PADDA_pstm_nrm_imm",
            "padda [%s], #%d" % (p, v),
            [(p, "ptr")],
            [(p, "ptr_out")],
            ("padd", p, v),
        )

    def step(p, v):
        out = []
        while v:
            d = max(-512, min(511 // 64 * 64, v))
            out.append(pad(p, d))
            v -= d
        return out

    # vsel lane bits (1: LOWEST) of a diagonal tile's rows 0-3 and 4-7: causal masks c > r, the window c <= r
    m_lo, m_hi = 0xF0F8FCFE, 0x0080C0E0
    if window:
        m_lo, m_hi = ~m_lo & 0xFFFFFFFF, ~m_hi & 0xFFFFFFFF
    low = "x0"
    ops = [
        movxm("r0", 0xFF7F),
        vbcst16(low, "r0"),
        movxm("r16", signed(m_lo)),
        movxm("r17", signed(m_hi)),
    ]
    for qb in range(8):
        lo, hi = ("x2", "x3") if qb % 2 == 0 else ("x4", "x5")
        mlo, mhi = ("x6", "x7") if qb % 2 == 0 else ("x8", "x9")
        if window:
            for _ in range(qb):  # the tiles before the diagonal
                ops += [vst_x(low, "p1"), vst_x(low, "p1")]
        ops += [vldb_x(lo, "p0"), vldb_x(hi, "p0")]
        ops += [vsel16(mlo, lo, low, "r16"), vsel16(mhi, hi, low, "r17")]
        ops += [vst_x(mlo, "p1"), vst_x(mhi, "p1")]
        if not window:
            for _ in range(qb + 1, 8):
                ops += [vst_x(low, "p1"), vst_x(low, "p1")]
        if qb < 7:
            ops += step("p0", 8 * 128)  # to the next diagonal tile: 9 tiles on, 1 read
            # to the next row's first written tile: causal wrote 8 - qb tiles, the window qb + 1 of 8
            ops += step("p1", (qb + 1) * 128 if not window else (7 - qb) * 128)
    return ops


def sim_mask(bundles, seed=0, window=False):
    rng = np.random.default_rng(seed)
    S = bf16_round(rng.standard_normal(4096).astype(np.float32))
    mem = np.zeros(1 << 16, np.uint8)
    mem[0x1000 : 0x1000 + 8192] = bf16_bytes(S)
    sim = Sim(mem, {"p0": 0x1000, "p1": 0x1000})
    sim.run2(bundles)
    want = S.reshape(8, 8, 8, 8).copy()  # [qb][cb][r][c]
    low = bytes_bf16(np.frombuffer(np.uint16(0xFF7F).tobytes(), np.uint8))[0]
    above = np.arange(8)[None, :] > np.arange(8)[:, None]  # c > r
    for qb in range(8):
        if window:
            want[qb, :qb] = low
            want[qb, qb][~above] = low
        else:
            want[qb, qb + 1 :] = low
            want[qb, qb][above] = low
    got = bytes_bf16(mem[0x1000 : 0x1000 + 8192])
    return (
        []
        if np.array_equal(got, want.reshape(-1))
        else ["S differs at %d values" % int(np.count_nonzero(got != want.reshape(-1)))]
    )


# GELU (tanh form): gelu(g) = g * (tanh(u) + 1) / 2, u = g * (C1 + C2 g^2) as bf16 constants
GELU_C1, GELU_C2 = 0.7978845608028654, 0.7978845608028654 * 0.044715


def bf16_bits(v):
    """the bf16 bits of v (round to nearest even)"""
    return int(bf16_round(np.array([v], np.float32)).view(np.uint32)[0]) >> 16


def glu_ops(act="silu"):
    """swiglu_asm / geglu_asm (c, m2): the gate|up GEMM's epilogue for row group m2 of its core's f32 C tile c (64 x
    128, the generated kernel's layout [m1 2][m2 4][n2 8][n1 2][m0 8][n0 8]: columns 0..63 gate, 64..127 up):
    act(gate) * up as blocks (m2, k1 0..7, m1 0..1) of the down GEMM's packed bfp16 A, pushed from c + m2 * 1152 B
    on. Per block of 64 values, g = bf16(gate), then
      act "silu" (as llms/ silu_and_mul in bf16): t = tanh(g / 2);
      act "gelu" (tanh form): q = bf16(g * g), a = bf16(C1 + q * C2), t = tanh(g * a);
    h = bf16((t + 1) / 2) (one vmac: t * 0.5 + 0.5, exact in f32), s = bf16(g * h), then s * bf16(up) in f32 ->
    bfp16 (= act(g) * up, the halving moved off up). Pointers (from c and m2): p0 / p1 the gate tiles of m1 = 0 / 1,
    p3 / p4 the up tiles, p2 the stream. y5 and dm4 hold 0.5; for gelu dm3 holds C1 and y4 C2.
    """
    assert act in ("silu", "gelu")
    gelu = act == "gelu"
    ops = [
        movxm(CFG_BF, 828, True),
        movxm("r26", 0),
        movxm("r5", 0x3F00),  # bf16 0.5
        vbcst16("x10", "r5"),
        vbcst16("x11", "r5"),
        vconv_toacc("cml4", "x10"),
        vconv_toacc("cmh4", "x11"),
    ]
    if gelu:
        ops += [
            movxm("r6", bf16_bits(GELU_C1)),
            vbcst16("x6", "r6"),
            vconv_toacc("cml3", "x6"),
            vconv_toacc("cmh3", "x6"),
            movxm("r7", bf16_bits(GELU_C2)),
            vbcst16("x8", "r7"),
            vbcst16("x9", "r7"),
        ]
    s_lo, s_hi = ("x4", "x5") if gelu else ("x8", "x9")  # s; y4 holds C2 for gelu
    s_y = "y2" if gelu else "y4"
    for k1 in range(8):
        for m1 in range(2):
            pg, pu = ("p0", "p3") if m1 == 0 else ("p1", "p4")
            ops += [vlda_bm("bmll0", pg), vlda_bm("bmlh0", pg), vconv_tox("x0", "cml0")]
            ops += [vlda_bm("bmhl0", pg), vlda_bm("bmhh0", pg), vconv_tox("x1", "cmh0")]
            if gelu:
                ops += [vmul_yy("dm1", "y0", "y0", CFG_BF)]  # g * g
            else:
                ops += [vmul_yy("dm1", "y0", "y5", CFG_BF)]  # g / 2
            ops += [vlda_bm("bmll0", pu), vlda_bm("bmlh0", pu), vconv_tox("x2", "cml0")]
            ops += [vlda_bm("bmhl0", pu), vlda_bm("bmhh0", pu), vconv_tox("x3", "cmh0")]
            if gelu:
                ops += [vconv_tox("x4", "cml1"), vconv_tox("x5", "cmh1")]  # q
                ops += [vmac_yy("dm1", "dm3", "y2", "y4", CFG_BF)]  # C1 + q * C2
                ops += [vconv_tox("x4", "cml1"), vconv_tox("x5", "cmh1")]  # a
                ops += [vmul_yy("dm1", "y0", "y2", CFG_BF)]  # u = g * a
            ops += [
                vtanh("wl4", "bmll1"),
                vtanh("wh4", "bmlh1"),
                vtanh("wl5", "bmhl1"),
                vtanh("wh5", "bmhh1"),
            ]
            ops += [vmac_yy("dm2", "dm4", "y2", "y5", CFG_BF)]  # t * 0.5 + 0.5
            ops += [vconv_tox("x6", "cml2"), vconv_tox("x7", "cmh2")]
            ops += [
                vmul_yy("dm1", "y0", "y3", CFG_BF),
                vconv_tox(s_lo, "cml1"),
                vconv_tox(s_hi, "cmh1"),
            ]
            ops += [
                vmul_yy("dm2", s_y, "y1", CFG_BF),
                vconv_bfp("ex6", "dm2"),
                push("ex6"),
                flush(),
            ]
    return ops


def swiglu_ops():
    return glu_ops("silu")


def geglu_ops():
    return glu_ops("gelu")


def sim_glu(bundles, act="silu", seed=0):
    rng = np.random.default_rng(seed)
    C = (rng.standard_normal(8192) * 3).astype(
        np.float32
    )  # [m1 2][m2 4][n2 8][n1 2][64]
    mem = np.zeros(1 << 17, np.uint8)
    BC, m2 = 0x4000, 2
    mem[BC : BC + 32768] = C.view(np.uint8)
    out0 = BC + m2 * 1152
    sim = Sim(
        mem,
        {
            "p0": BC + m2 * 4096,
            "p1": BC + m2 * 4096 + 16384,
            "p3": BC + m2 * 4096 + 2048,
            "p4": BC + m2 * 4096 + 16384 + 2048,
            "p2": out0,
        },
    )
    sim.run2(bundles)
    c = C.reshape(2, 4, 8, 2, 64)
    blocks = []
    for k1 in range(8):
        for m1 in range(2):
            g = bf16_round(c[m1, m2, k1 // 2, k1 % 2])
            u = bf16_round(c[m1, m2, 4 + k1 // 2, k1 % 2])
            if act == "gelu":
                q = bf16_round(g * g)
                c1, c2 = bf16_round(np.array([GELU_C1, GELU_C2], np.float32))
                a = bf16_round(c1 + q * c2)
                arg = g * a
            else:
                arg = g * np.float32(0.5)
            t = bf16_round(np.tanh(arg.astype(np.float64)).astype(np.float32))
            h = bf16_round(t * np.float32(0.5) + np.float32(0.5))
            s = bf16_round(g * h)
            e, m = bfp16_blocks(s * u)
            blocks.append(
                np.concatenate(
                    [
                        np.concatenate(
                            [e[i : i + 1], m[i * 8 : i * 8 + 8].view(np.uint8)]
                        )
                        for i in range(8)
                    ]
                )
            )
    want = np.concatenate(blocks)
    got = mem[out0 : out0 + 16 * 72]
    return (
        []
        if np.array_equal(got, want)
        else ["blocks differ at %d bytes" % int(np.count_nonzero(got != want))]
    )


def pk_ops(B0=4, P=48):
    """fa2_pk_asm(o, out): the finished O block (bf16 [qb][cb] 8 x 8 tiles) as the O GEMM's packed bfp16 A in out:
    block (mi, k1, m1) is tile (mi * 2 + m1, k1), widened to f32 and converted. p0 / p1 walk the tiles of row blocks
    mi * 2 / mi * 2 + 1 and skip the other's 8 tiles (m0 = 1024 B) after each row group; p2 is the stream. Tile j
    of row group mi starts at B0 + mi * P + 3 j: loads at +0, +1, conversion at +8, push and flush at +12, +13
    (three stream ops per tile)."""

    def at(op, c):
        op.at = max(0, c)
        return op

    def skip(p):
        return Op(
            "PADDA_pstm_nrm",
            "padda [%s], m0" % p,
            [(p, "ptr"), ("m0", "mod")],
            [(p, "ptr_out")],
            ("padd", p, 1024),
        )

    ops = [movxm("r26", 0), movxm("m0", 1024)]
    for mi in range(4):
        for j in range(16):
            k1, m1 = divmod(j, 2)
            s0 = B0 + mi * P + 3 * j
            pt = "p0" if m1 == 0 else "p1"
            d, ex = ("0", "ex0") if j % 2 == 0 else ("1", "ex2")
            ops += [
                at(vlda_conv("cml" + d, pt), s0),
                at(vlda_conv("cmh" + d, pt), s0 + 1),
            ]
            ops += [
                at(vconv_bfp(ex, "dm" + d), s0 + 8),
                at(push(ex), s0 + 12),
                at(flush(), s0 + 13),
            ]
            if mi < 3 and j == 14:
                ops.append(at(skip("p0"), s0 + 2))
            if mi < 3 and j == 15:
                ops.append(at(skip("p1"), s0 + 2))
    return ops


def sim_pk(bundles, seed=0):
    rng = np.random.default_rng(seed)
    O = bf16_round(rng.standard_normal(4096).astype(np.float32))
    mem = np.zeros(1 << 16, np.uint8)
    mem[0x1000 : 0x1000 + 8192] = bf16_bytes(O)
    sim = Sim(mem, {"p0": 0x1000, "p1": 0x1000 + 1024, "p2": 0x4000})
    sim.run2(bundles)
    t = O.reshape(8, 8, 64)  # [qb][cb][r c]
    want = []
    for mi in range(4):
        for k1 in range(8):
            for m1 in range(2):
                e, m = bfp16_blocks(t[mi * 2 + m1, k1])
                want.append(
                    np.concatenate(
                        [
                            np.concatenate(
                                [e[i : i + 1], m[i * 8 : i * 8 + 8].view(np.uint8)]
                            )
                            for i in range(8)
                        ]
                    )
                )
    want = np.concatenate(want)
    got = mem[0x4000 : 0x4000 + 4608]
    return (
        []
        if np.array_equal(got, want)
        else ["blocks differ at %d bytes" % int(np.count_nonzero(got != want))]
    )


GEGLU_PER = 88  # two blocks (m1 0, 1) per period


def kernels():
    """flat schedules of the kernels, with the hardware-loop setup (ls, le, lc) at the start"""
    out = {}
    for name, mk, per in (
        ("smax", lambda: smax_ops() + glueA_ops(), 16),
        ("smp", lambda: smp_ops() + glueB_ops(), 64),
        ("resc", resc_ops, 32),
        ("zero", zero_ops, 16),
        ("merge", merge_ops, 32),
        ("cput", cput_ops, 8),
        ("cget", cget_ops, 8),
        ("swiglu", swiglu_ops, 48),
        ("geglu", geglu_ops, GEGLU_PER),
        ("pk", pk_ops, 48),
    ):
        setup = lambda n: [
            movxm_lbl("ls", ".L%s_ls_UID" % name),
            movxm_lbl("le", ".L%s_le_UID" % name),  # noqa: E731
            movxm("lc", n),
        ]
        n = loopify(schedule(setup(1) + mk()), per)[2]
        ops = setup(n) + mk()
        b = schedule(ops)
        assert loopify(b, per)[2] == n and max(o.T for o in ops[:3]) < len(
            loopify(b, per)[0]
        ), name
        out[name] = (b, per)
    out["init"] = (schedule(init_ops()), None)
    out["mask"] = (schedule(mask_ops()), None)
    out["maskw"] = (schedule(mask_ops(window=True)), None)
    return out


def main():
    import json

    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--asm", default=None)
    ap.add_argument(
        "--funcs",
        default=None,
        help="with --obj-asm: comma-separated functions to write (default: all)",
    )
    ap.add_argument(
        "--layout", default=None, help="json {name: {pad, grow}} from sm_mk"
    )
    ap.add_argument(
        "--obj-asm",
        default=None,
        help="write the kernels as standalone assembler functions",
    )
    a = ap.parse_args()
    K = kernels()
    lay = json.load(open(a.layout)) if a.layout else {}
    lines = {}
    for name, (b, per) in K.items():
        if per is None:  # flat kernel, no loop
            lines[name] = [".p2align 4"] + [bundle_text(x) for x in b] + [".p2align 4"]
            print(f"{name}: {len(b)} cycles, flat")
            continue
        L = lay.get(name, {})
        lines[name], n = gen_loop(b, per, name, L.get("pad", 0), set(L.get("grow", [])))
        pro, body, n, epi = loopify(b, per)
        print(
            f"{name}: {len(b)} cycles, emitted {len(pro)} + {len(body)} x {n} + {len(epi)} bundles"
        )
    if a.sim:
        ok = True
        for nm, errs in (
            ("smp", sim_smp(K["smp"][0])),
            ("smp diag", sim_smp(K["smp"][0], 1, True)),
            ("smp sp", sim_smpB(K["smp"][0])),
            ("smax", sim_smax(K["smax"][0])),
            ("resc", sim_resc(K["resc"][0])),
            ("zero", sim_zero(K["zero"][0])),
            ("merge", sim_merge(K["merge"][0])),
            ("casc", sim_casc(K["cput"][0], K["cget"][0])),
            ("init", sim_init(K["init"][0])),
            ("mask", sim_mask(K["mask"][0])),
            ("maskw", sim_mask(K["maskw"][0], window=True)),
            ("swiglu", sim_glu(K["swiglu"][0])),
            ("geglu", sim_glu(K["geglu"][0], "gelu")),
            ("pk", sim_pk(K["pk"][0])),
        ):
            print("sim", nm, "OK" if not errs else errs)
            ok &= not errs
        if not ok:
            sys.exit(1)
    if a.asm:
        with open(a.asm, "w") as f:
            for name in (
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
            ):
                f.write(
                    "\t.text\n\t.globl %s\n%s:\n" % (name, name)
                    + "\n".join(lines[name]).replace("_UID", "_0")
                    + "\n"
                )
    if a.obj_asm:
        with open(a.obj_asm, "w") as f:
            for name, nptr, b, ls in asm_funcs(K, lines):
                if a.funcs is None or name in a.funcs.split(","):
                    f.write(obj_func(name, OBJ_KEYS[name], nptr, b, ls))


def obj_func(name, key, nptr, bundles, lines):
    """One generated kernel as a standalone assembler function for Peano's AIE2P calling convention: pointer
    arguments in p0..p5, the 7th and 8th on the stack at [sp - 4] and [sp - 8] on entry; r8..r15, p6, p7 and lr
    callee-saved; ret lr has 5 delay slots. The body (label `key`, aligned as sm_mk laid it out) reads its nptr
    pointers in p0..p{nptr-1} and crRnd = 12: argument i in p_i, or as ARGS[name] derives them from fewer
    arguments."""
    import re as _re

    used = set()
    for b in bundles:
        for op in b:
            for reg, _ in op.reads + op.writes:
                used.update(atoms(reg))
    text = "\n".join(lines)
    used |= set(_re.findall(r"(?<![\w.])(r\d+|p\d)(?!\w)", text))
    used |= {"p%d" % i for i in range(nptr)}
    csr = [r for r in ["r%d" % i for i in range(8, 16)] + ["p6", "p7"] if r in used]
    frame = (4 * len(csr) + 63) // 64 * 64
    out = [
        "\t.text",
        "\t.p2align 4",
        "\t.globl " + name,
        "\t.type " + name + ",@function",
        name + ":",
    ]
    if frame:
        out += ["paddxm [sp], #%d" % frame]
        out += ["st %s, [sp, #-%d]" % (r, frame - 4 * i) for i, r in enumerate(csr)]
    nargs, derive = ARGS.get(name, (nptr, []))
    for i in range(6, nargs):  # stack arguments, below the caller's sp (now sp - frame)
        out += ["lda p%d, [sp, #-%d]" % (i, frame + 4 * (i - 5))]
    out += derive
    out += ["mov crrnd, #12"] + ["nop"] * 7  # loads visible at +7
    out += [".p2align 4", "%s:" % key] + [l.replace("_UID", "_0") for l in lines]
    out += [".L%s_done:" % name] + ["nop"] * 4
    out += ["lda %s, [sp, #-%d]" % (r, frame - 4 * i) for i, r in enumerate(csr)]
    if csr:
        out += ["nop"] * 6
    out += [
        "ret lr",
        "nop",
        "nop",
        "nop",
        "paddxm [sp], #-%d" % frame if frame else "nop",
        "nop",
        ".p2align 4",
    ]
    return "\n".join(out) + "\n"


# Functions whose body reads pointers into one buffer: fa2_mask_asm(s) loads and stores s through two pointers; fa2_smax_asm(s, mt, up, r, rep, cst) reads the tile maxima
# through two pointers and the copy of r at cst + 256 B; fa2_smp_asm(s, ka, rep, rsb, cst, sp) reads S's halves at
# s and s + 4096 B and rep at rep and rep + 512 B.
ARGS = {
    # fa2_resc_asm(ld, st, r, scratch, rep): nothing to rescale (O * 1) when the 32-bit flag the max sweep leaves at
    # rep + 1024 B is 0
    "fa2_resc_asm": (
        5,
        ["movxm dj0, #1024", "lda r0, [p4, dj0]"]
        + ["nop"] * 7  # the flag is visible 7 cycles after its load
        + ["jz r0, #.Lfa2_resc_asm_done"]
        + ["nop"] * 5,  # delay slots
    ),
    # fa2_pk_asm(o, out): row blocks mi * 2 and mi * 2 + 1 of o through two pointers, 1024 B apart
    "fa2_pk_asm": (
        2,
        ["mov p2, p1", "mov p1, p0", "movxm m0, #1024", "padda [p1], m0"],
    ),
    # swiglu_asm(c, m2): row group m2's gate tiles at c + m2 * 4096 (+ 16384 for m1 = 1), up tiles 2048 B on,
    # its blocks pushed from c + m2 * 1152
    "swiglu_asm": (
        1,
        [
            "mova r1, #12",
            "lshl r2, r0, r1",
            "mova r1, #10",
            "lshl r3, r0, r1",
            "mova r1, #7",
            "lshl r4, r0, r1",
            "add r3, r3, r4",
            "mov p2, p0",
            "mov m0, r2",
            "padda [p0], m0",
            "mov m0, r3",
            "padda [p2], m0",
            "movxm m0, #16384",
            "mov p1, p0",
            "padda [p1], m0",
            "movxm m0, #2048",
            "mov p3, p0",
            "padda [p3], m0",
            "mov p4, p1",
            "padda [p4], m0",
        ],
    ),
    "fa2_mask_asm": (1, ["mov p1, p0"]),
    "fa2_maskw_asm": (1, ["mov p1, p0"]),
    "fa2_smax_asm": (
        6,
        [
            "mov p6, p5",
            "mov p5, p4",
            "mov p4, p3",
            "mov p3, p2",
            "mov p2, p1",
            "movxm m0, #256",
            "padda [p6], m0",
        ],
    ),
    "fa2_smp_asm": (
        6,
        [
            "mov p7, p5",
            "mov p6, p4",
            "mov p5, p3",
            "mov p4, p2",
            "mov p3, p2",
            "mov p2, p1",
            "mov p1, p0",
            "movxm m0, #512",
            "padda [p4], m0",
            "movxm m0, #4096",
            "padda [p1], m0",
        ],
    ),
}

ARGS["geglu_asm"] = ARGS["swiglu_asm"]  # the same arguments and pointers

OBJ_KEYS = {
    "fa2_smax_asm": "smax",
    "fa2_smp_asm": "smp",
    "fa2_resc_asm": "resc",
    "fa2_zero8k_asm": "zero",
    "fa2_merge_asm": "merge",
    "fa2_cput_asm": "cput",
    "fa2_cget_asm": "cget",
    "fa2_init_asm": "init",
    "fa2_mask_asm": "mask",
    "fa2_maskw_asm": "maskw",
    "swiglu_asm": "swiglu",
    "geglu_asm": "geglu",
    "fa2_pk_asm": "pk",
}


def asm_funcs(K, lines):
    return [
        ("fa2_smax_asm", 7, K["smax"][0], lines["smax"]),
        ("fa2_smp_asm", 8, K["smp"][0], lines["smp"]),
        ("fa2_resc_asm", 4, K["resc"][0], lines["resc"]),
        ("fa2_zero8k_asm", 1, K["zero"][0], lines["zero"]),
        ("fa2_merge_asm", 6, K["merge"][0], lines["merge"]),
        ("fa2_cput_asm", 1, K["cput"][0], lines["cput"]),
        ("fa2_cget_asm", 1, K["cget"][0], lines["cget"]),
        ("fa2_init_asm", 1, K["init"][0], lines["init"]),
        ("fa2_mask_asm", 2, K["mask"][0], lines["mask"]),
        ("fa2_maskw_asm", 2, K["maskw"][0], lines["maskw"]),
        ("swiglu_asm", 5, K["swiglu"][0], lines["swiglu"]),
        ("geglu_asm", 5, K["geglu"][0], lines["geglu"]),
        ("fa2_pk_asm", 3, K["pk"][0], lines["pk"]),
    ]


if __name__ == "__main__":
    main()

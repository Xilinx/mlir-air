# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""layers_b8_gen.py: the verify pass's cores (layers_b8.o) as generated AIE2P assembler functions, the Q4_K block
functions from q4k_gen.py among them.

The array cores:
  moe_scores(msg, sc, c)                   sc[0:8] = column c's scores (header words 16 + 8 c ..)
  moe_zero(acc, n), moe_clear(moe, n)      n float32 zeros
  moe_block(msg, w, acc, sp, cb, a, off)   q4k_tiles(msg + off + cb CHUNK, w, acc + 256 a, sp); moe_block_h and
                                           block_o the same
  moe_glu(acc, y)                          SiLU(gate) up as bf16, as bfp16 tiles at y + PAY
  moe_acc(moe, acc, sc, rg)                moe's row group rg += acc (bf16) times each token's score's two limbs
  moe_out(moe, y, rg)                      row group rg as bf16 at y + PAY
  mx_part(msg, xb, cnt, p)                 x part p of a message into xb; cnt[0] = the header's turns
  ab_zero(acc), ab_block(x, w, acc, sp, cb), ab_flush(acc, y)   the attention's Q4_K rounds

The feeder: fd_header, fd_copy, fd_scatter, fd_turns, fd_xpart2 (the messages to the array). The planner:
px_tiles (x as bfp16 tiles), lg_zero, lg_block (the router's logits), plan_make (each row's top 8 of 128 experts,
their softmax, the plan). The router: slot_set. The residual cores: res_in2, res_counts, res_add, res_xn (the
RMSNorm into the next phase's x). The front: fr_k (RMSNorm and RoPE of the new K rows), fr_v. The units: qk_raw,
qk_step (step 0: the q rows' RMSNorm and RoPE; step b: key block b - 1's scores and softmax step), pv_zero,
pv_step (step b: P V of value block b - 1), pv_fin2 (y over the denominators as o_proj's x).

usage: python3 layers_b8_gen.py [--sim] [--object DIR]
"""

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gpt_oss_20b"))

from air.generators.fa import itin, sm_gen  # noqa: E402
from air.generators.fa.sm_gen import (  # noqa: E402
    bf16_bytes,
    bfp16_decode,
    bytes_bf16,
    movxm,
    schedule,
    vbcst16,
    vconv_toacc,
    vconv_tox,
    vmac_yy,
    vmul_yy,
    vshuffle,
)

import attn_gen as A  # noqa: E402
import mx_gen as X  # noqa: E402
import plan_gen as P  # noqa: E402
import q41_gen as Q  # noqa: E402
import q4k_gen as K  # noqa: E402

KEY = "lb8"
CHUNK, HDR, PAY = (
    2304,
    256,
    32,
)  # a chunk of x tiles; a message's header; an egress payload's byte offset
XB, HMSG = 8 * CHUNK, HDR + 3 * CHUNK
CFG_BF, CFG_AF = "r17", "r19"  # 828: bf16 x bf16 into f32; 60: f32 add / sub
T16_LO, T16_HI = 52, 53  # vshuffle: 8 x 8 16-bit lanes transposed, first / second half


def k(r, v):
    return A.k(r, v)


def ld_w(w, p, imm=32):
    """32 bytes, p += imm"""
    return sm_gen.Op(
        "VLDA_dmw_lda_w_pstm_nrm_imm",
        f"vlda {w}, [{p}], #{imm}",
        [(p, "ptr")],
        [(w, "dst"), (p, "ptr_out")],
        ("ld32p", w, p, imm),
    )


def st_w(w, p, imm=32):
    return sm_gen.Op(
        "VST_dmw_sts_w_pstm_nrm_imm",
        f"vst {w}, [{p}], #{imm}",
        [(w, "src"), (p, "ptr")],
        [(p, "ptr_out")],
        ("st32p", w, p, imm),
    )


class Lb8Sim(K.Q4kSim):
    def put(self, reg, val):
        """a load fifo's position set to 0 starts a new stream, as the C++ streams' constructors do"""
        if reg in ("r24", "r25") and int(val) == 0:
            self.stream["lf0" if reg == "r24" else "lf1"] = b""
        super().put(reg, val)

    def call(self, f):
        """a jump or call to another of the object's functions (its derive, then its items), or __divsf3; a call
        leaves the caller-saved registers scrambled"""
        if f == DIVSF3:
            a = np.array([self.get("r1"), self.get("r2")], np.uint32).view(np.float32)
            r = int(np.array([a[0] / a[1]], np.float32).view(np.uint32)[0])
            self.scramble()
            self.put("r0", r)
            return
        while True:
            for line in ARGS[f][1]:
                K._derive(self, line)
            if not A.run_items(self, items_of(f)) or f not in TAIL:
                break
            f = TAIL[f]

    def scramble(self):
        rng = np.random.default_rng(7)
        keep = {"r%d" % i for i in range(8, 16)} | {"p6", "p7", "sp", "lr"}
        for a, v in list(self.R.items()):
            if a in keep or a.startswith(("cr", "l")):
                continue
            if isinstance(v, (int, np.integer)):
                self.R[a] = int(rng.integers(0, 1 << 31))
            else:
                self.R[a] = rng.integers(0, 256, np.size(v), dtype=np.uint8)

    def compute(self, op, v):
        kind = op.sem[0]
        d = lambda n: op.it["ops"][n]  # noqa: E731
        if kind == "bcst16":  # the register's low 16 bits
            lane = np.array([int(v["src"]) & 0xFFFF], np.uint16).view(np.uint8)
            return [(op.sem[1], np.tile(lane, 32), d("dst"))]
        if kind == "eb16":
            lane = np.asarray(v["s1"][:64], np.uint8).view(np.uint16)[op.sem[2]]
            return [(op.sem[1], np.full(32, lane, np.uint16).view(np.uint8), d("dst"))]
        if kind == "seleqz":
            return [
                (op.sem[1], int(v["s1"]) if int(v["s2"]) else int(v["s0"]), d("d0"))
            ]
        if kind == "ld32j":
            p = int(v["ptr"]) + int(v["dj"])
            return [(op.sem[1], self.mem[p : p + 32].copy(), d("dst"))]
        if kind == "ld32p":
            p = int(v["ptr"])
            return [
                (op.sem[1], self.mem[p : p + 32].copy(), d("dst")),
                (op.sem[2], p + op.sem[3], d("ptr_out")),
            ]
        if kind == "st32p":
            p = int(v["ptr"])
            self.mem[p : p + 32] = np.asarray(v["src"], np.uint8)[:32]
            return [(op.sem[2], p + op.sem[3], d("ptr_out"))]
        return super().compute(op, v)


def ptr_add(p, r, shift, t="r26", m="m0"):
    """p += r << shift"""
    return [k(t, shift), P.a2("lshl", t, r, t), P.movs(m, t), P.padd_m(p, m)]


def ptr_mul(p, r, n, t="r26", m="m0"):
    """p += r n"""
    return [movxm(t, n), P.a2("mul", t, r, t), P.movs(m, t), P.padd_m(p, m)]


# ---------------------------------------------------------------- the array cores


def scores_items():
    """moe_scores(msg, sc, c)"""
    ops = ptr_add("p0", "r0", 5) + [k("m1", 64), P.padd_m("p0", "m1")]
    return schedule(ops + [ld_w("wl0", "p0"), st_w("wl0", "p1")])


def zero_n_items(tag):
    """n (r0, a multiple of 256) float32 zeros from p0, 1 KB a trip"""
    ops = [
        k("r1", 0),
        P.vbcst32("x0", "r1"),
        k("r2", -8),
        P.a2("ashl", "r2", "r0", "r2"),
    ]
    ops += [
        sm_gen.movxm_lbl("ls", ".L%s_ls_%s" % (KEY, tag)),
        sm_gen.movxm_lbl("le", ".L%s_le_%s" % (KEY, tag)),
    ]
    ops += [A.lc_from("r2")]
    return [
        *schedule(ops),
        Q.Loop(schedule([sm_gen.vst_x("x0", "p0") for _ in range(16)]), tag),
    ]


def block_items(cb_only=False):
    """moe_block's arguments to q4k_tiles': xb = msg + off + cb CHUNK, acc += 1 KB a; ab_block: xb = x + cb CHUNK"""
    ops = ptr_mul("p0", "r0", CHUNK)
    if not cb_only:
        ops += [P.movs("m1", "r2"), P.padd_m("p0", "m1")] + ptr_add(
            "p2", "r1", 10, "r27", "m2"
        )
    return schedule(ops)


def glu_items():
    """moe_glu(acc, y): per row tile, u = bf16(acc[j]), g = bf16(acc[4 + j]); s = bf16(bf16(tanh(g / 2) + 1) / 2);
    h = bf16(bf16(g s) u), pushed as bfp16. p3 / p4 the up / gate tiles, p2 the stream at y + PAY
    """
    ops = [
        movxm(CFG_BF, 828),
        movxm(CFG_AF, 60, True),
        movxm("r0", 0x3F00),
        movxm("r1", 0x3F80),
    ]
    ops += [
        vbcst16("x0", "r0"),
        vbcst16("x1", "r0"),
        vbcst16("x10", "r1"),
        vbcst16("x11", "r1"),
    ]
    ops += [
        vconv_toacc("cml4", "x10"),
        vconv_toacc("cmh4", "x11"),
        k("r26", 0),
    ]  # dm4: 1.0
    ops += [
        P.mov_p("p3", "p0"),
        P.mov_p("p4", "p0"),
        k("m0", 1024),
        P.padd_m("p4", "m0"),
    ]
    ops += [P.mov_p("p2", "p1"), k("m1", PAY), P.padd_m("p2", "m1")]
    for j in range(4):
        ops += [sm_gen.vlda_bm(bm, "p3") for bm in Q.bm4("dm0")]
        ops += [vconv_tox("x2", "cml0"), vconv_tox("x3", "cmh0")]  # u
        ops += [sm_gen.vlda_bm(bm, "p4") for bm in Q.bm4("dm1")]
        ops += [vconv_tox("x4", "cml1"), vconv_tox("x5", "cmh1")]  # g
        ops += [vmul_yy("dm2", "y2", "y0", CFG_BF)]
        ops += [
            sm_gen.vtanh(w, bm)
            for w, bm in zip(("wl6", "wh6", "wl7", "wh7"), Q.bm4("dm2"))
        ]
        ops += [vconv_toacc("cml3", "x6"), vconv_toacc("cmh3", "x7")]
        ops += [P.vfadd("add", "dm3", "dm3", "dm4", CFG_AF)]
        ops += [vconv_tox("x6", "cml3"), vconv_tox("x7", "cmh3")]
        ops += [
            vmul_yy("dm3", "y3", "y0", CFG_BF),
            vconv_tox("x6", "cml3"),
            vconv_tox("x7", "cmh3"),
        ]  # s
        ops += [
            vmul_yy("dm2", "y2", "y3", CFG_BF),
            vconv_tox("x4", "cml2"),
            vconv_tox("x5", "cmh2"),
        ]  # g s
        ops += [
            vmul_yy("dm2", "y2", "y1", CFG_BF),
            vconv_tox("x8", "cml2"),
            vconv_tox("x9", "cmh2"),
        ]  # h
        ops += [
            vconv_toacc("cml1", "x8"),
            vconv_toacc("cmh1", "x9"),
            P.push_conv("dm1"),
            P.flush_conv(),
        ]
    return schedule(ops)


def acc_items():
    """moe_acc(moe, acc, sc, rg): sh / sl the scores' limbs, one per token row (rows8); per row tile
    moe += bf16(acc) sl, then + bf16(acc) sh. p0 = moe + 1 KB rg + 512 B"""
    ops = ptr_add("p0", "r0", 10) + [k("m1", 512), P.padd_m("p0", "m1")]
    ops += [
        movxm(CFG_BF, 828),
        movxm(CFG_AF, 60, True),
        k("r1", 0),
        k("r2", T16_LO),
        k("r3", T16_HI),
    ]
    ops += [sm_gen.vlda_bm("bmll0", "p2", 0), vconv_tox("x0", "cml0")]  # hi
    ops += [
        vconv_toacc("cml1", "x0"),
        P.vfadd("sub", "dm2", "dm0", "dm1", CFG_AF),
        vconv_tox("x1", "cml2"),
    ]
    ops += [A.vextbcst128_r("x6", "x0", "r1"), A.vextbcst128_r("x7", "x1", "r1")]
    ops += [
        vshuffle("x2", "x6", "x6", "r2"),
        vshuffle("x3", "x6", "x6", "r3"),
    ]  # y1: sh
    ops += [
        vshuffle("x4", "x7", "x7", "r2"),
        vshuffle("x5", "x7", "x7", "r3"),
    ]  # y2: sl
    for j in range(4):
        a, c = ("dm0", "dm1") if j % 2 == 0 else ("dm3", "dm4")
        y, xs = ("y3", ("x6", "x7")) if j % 2 == 0 else ("y4", ("x8", "x9"))
        ops += [sm_gen.vlda_bm(bm, "p1") for bm in Q.bm4(a)]
        ops += [vconv_tox(xs[0], "cml" + a[2:]), vconv_tox(xs[1], "cmh" + a[2:])]
        ops += [
            Q.ld_bm(bm, "p0", 256 * j - 512 + 64 * q) for q, bm in enumerate(Q.bm4(c))
        ]
        ops += [vmac_yy(c, c, y, "y2", CFG_BF), vmac_yy(c, c, y, "y1", CFG_BF)]
        ops += [
            Q.st_bm(bm, "p0", 256 * j - 512 + 64 * q) for q, bm in enumerate(Q.bm4(c))
        ]
    return schedule(ops)


def out_items():
    """moe_out(moe, y, rg): 256 floats as bf16 at y + PAY, 32 bytes a store"""
    ops = ptr_add("p0", "r0", 10) + [k("m1", PAY), P.padd_m("p1", "m1")]
    for i in range(8):
        dm = "dm%d" % (i % 4)
        ops += [sm_gen.vlda_bm(bm, "p0") for bm in Q.bm4(dm)[:2]]
        ops += [vconv_tox("x%d" % i, "cml" + dm[2:])]
        ops += [st_w("wl%d" % i, "p1"), st_w("wh%d" % i, "p1")]
    return schedule(ops)


def xcopy(src, dst, n):
    ops = []
    for i in range(n // 64):
        x = "x%d" % (i % 8)
        ops += [
            sm_gen.vlda_x(x, src) if i % 2 == 0 else sm_gen.vldb_x(x, src),
            sm_gen.vst_x(x, dst),
        ]
    return ops


def part_items():
    """mx_part(msg, xb, cnt, p): cnt[0] = msg word 0; chunks 3 p .. of x (2 for p = 2) from msg + HDR into xb"""
    ops = [A.lda_i("r1", "p0", 0), P.st_i("r1", "p2", 0)]
    ops += [
        k("r2", 2),
        P.a2("eq", "r3", "r0", "r2"),
        k("r4", 6),
        P.a2("mul", "r5", "r3", "r4"),
    ]
    ops += [k("r6", 18), P.a2("sub", "r7", "r6", "r5")]  # trips of 384 bytes
    ops += ptr_mul("p1", "r0", 3 * CHUNK) + [k("m1", HDR), P.padd_m("p0", "m1")]
    ops += [
        sm_gen.movxm_lbl("ls", ".L%s_ls_cp" % KEY),
        sm_gen.movxm_lbl("le", ".L%s_le_cp" % KEY),
    ]
    ops += [A.lc_from("r7")]
    body, late = Q.trim_loop(schedule(xcopy("p0", "p1", 384)))
    return [*schedule(ops), Q.Loop(body, "cp"), *[[]] * late]


def flush32_items():
    """ab_flush(acc, y): q4k_b8_flush at y + PAY, 32 bytes a store"""
    ops = [k("m1", PAY), P.padd_m("p1", "m1")]
    for op in K.flush_ops():
        if op.sem[0] == "st" and op.sem[1].startswith("x"):
            x = op.sem[1]
            ops += [st_w("wl" + x[1:], "p1"), st_w("wh" + x[1:], "p1")]
        else:
            ops.append(op)
    return schedule(ops)


# ---------------------------------------------------------------- the units' key blocks (qk_blk)

QB_EXP, QB_RAW, QB_VMAX, QB_FRAME = (
    -64,
    -768,
    -832,
    1024,
)  # qk_blk's stack: exp's constants (down), raw, vmax
QB_MODES = {  # vshuffle modes held in registers
    12: "r20",
    13: "r21",
    8: "r22",
    9: "r23",
    6: "r28",
    7: "r29",
    4: "r30",
    5: "r31",
    2: "r9",
    3: "r10",
    16: "r11",
    14: "r12",
    10: "r13",
}
CFG_BFP = "r18"  # 780; vmax / vmin write r16


def bsub_ops(d, a, b, t0="dm0", t1="dm1", t2="dm2"):
    """d = bf16(a - b), a and b 32 bf16 lanes: to f32, vsub.f, back"""
    return [
        vconv_toacc("cml" + t0[2:], a),
        vconv_toacc("cml" + t1[2:], b),
        P.vfadd("sub", t2, t0, t1, CFG_AF),
        vconv_tox(d, "cml" + t2[2:]),
    ]


def clamp_ops(x, lo, hi):
    return [sm_gen.vmax(x, x, lo), X.vmin_bf16(x, x, hi)]


def rowmax_ops(rs, lowest, out):
    """out lanes 0..7 = the 8 heads' max over their live keys; rs: 4 x of 2 heads x 16 keys, r17 the live keys'
    lane mask"""
    M = QB_MODES
    tops = []
    for i, r in enumerate(rs):
        m = "x%d" % (4 + i)
        ops = [A.vsel16(m, lowest, r, "r17")]
        for lo, hi in ((8, 9), (6, 7), (4, 5), (2, 3)):
            ops += [
                vshuffle("x8", m, m, M[lo]),
                vshuffle("x9", m, m, M[hi]),
                sm_gen.vmax(m, "x8", "x9"),
            ]
        tops.append(ops)
    ops = [o for t in tops for o in t]
    ops += [vshuffle("x8", "x4", "x5", M[16]), vshuffle("x9", "x6", "x7", M[16])]
    return ops + [vshuffle(out, "x8", "x9", M[14])]


def pvstep_items():
    """pv_step(s, vb, vf, y, b, pos, causal): block 0 of the V stream is a dummy; block b > 0 is pv_blk(b - 1)"""
    return [
        *schedule([k("r3", 0), P.a2("ge", "r3", "r3", "r0")]),
        *br("jnz r3", "ps_end"),
        "j #pv_blk",
        *schedule([P.addi("r0", "r0", -1)]),
        *[[]] * 4,
        *lab("ps_end"),
        [],
    ]


def qkstep_items():
    """qk_step(qs, kb, qb, kf, m, s, b, pos, causal): block 0 of the K stream is RW (qk_rope); block b > 0 is key
    block b - 1 (qk_blk)"""
    moves = [
        P.mov_p("p0", "p2"),
        P.mov_p("p2", "p3"),
        P.mov_p("p3", "p4"),
        P.mov_p("p4", "p5"),
    ]
    return [
        *schedule([k("r3", 0), P.a2("lt", "r4", "r3", "r0")]),
        *br("jz r4", "qs_rope"),
        *schedule(moves + [P.addi("r0", "r0", -1)]),
        "j #qk_blk",
        *[[]] * 5,
        *lab("qs_rope"),
    ]


def qkblk_entry_items():
    """qk_blk's entry: nothing to do when the block starts past every token's keys (base + 7 <= 0); else
    qk_blk_run, which saves registers"""
    ops = [
        k("r7", 4),
        P.a2("lshl", "r7", "r0", "r7"),
        P.a2("sub", "r3", "r1", "r7"),
        P.addi("r3", "r3", 8),
    ]
    ops += [k("r4", 1), P.a2("lt", "r5", "r3", "r4")]
    return [*schedule(ops), *br("jz r5", "qbe_go"), "ret lr", *[[]] * 5, *lab("qbe_go")]


def qkblk_items():
    """qk_blk(qb, kb, kf, m, s, block, pos, causal): key block `block` against the 8 tokens at pos + t (token t sees
    keys up to it; causal 0: up to pos + 7). The block's K tiles as bfp16 into kf, left and right key halves of a
    dim tile together; per live token its scores (q tiles from the lda fifo, K from the ldb fifo), then
    softmax_step: P and the corrections into s, the maxima into m. A token a trip of r4: p6 its q
    tiles, p3 / p4 its m / s rows"""
    M = QB_MODES
    offs, econst = A.exp_consts(QB_EXP)
    # r8 base, r15 causal, r1 block (exp's constants take r2..r5 and r0 its configuration)
    ops = [
        P.mov_p("r15", "r2"),
        k("r7", 4),
        P.a2("lshl", "r7", "r0", "r7"),
        P.a2("sub", "r8", "r1", "r7"),
        P.mov_p("r1", "r0"),
    ]
    ops += [
        P.addi("r8", "r8", 1),
        P.addi("r7", "r8", 7),
        k("r14", 1),
        P.a2("lt", "r6", "r7", "r14"),
    ]
    items = [*schedule(ops)]
    ops = [
        movxm(CFG_BFP, 780),
        movxm(CFG_AF, 60, True),
        k("r26", 0),
    ]
    ops += [movxm(A.CFG_BF, 828)]
    ops += [k(r, mode) for mode, r in M.items()] + econst + A.shift_ops("r7", "r14")
    ops += [P.mov_p("p5", "p2"), P.mov_p("p6", "p0")]
    for dd in range(16):
        for h in range(2):
            dm = "dm%d" % ((2 * dd + h) % 4)
            ops += [
                sm_gen.vlda_conv("cml" + dm[2:], "p1"),
                sm_gen.vlda_conv("cmh" + dm[2:], "p1"),
            ]
            ops += [P.push_conv(dm), P.flush_conv()]
    items += schedule(ops + [k("r4", 0)]) + lab("qb_tok")
    # the token's live keys: valid = base + (causal ? t : 7), their lane mask (both heads of an x)
    ops = [
        k("r7", 7),
        P.mov_p("r27", "r15"),
        P.sel("r7", "r4", "r7"),
        P.a2("add", "r7", "r8", "r7"),
    ]
    ops += [k("r14", 1), P.a2("lt", "r6", "r7", "r14")]
    items += schedule(ops) + br("jnz r6", "qb_next")
    ops = [
        k("r14", 16),
        P.a2("lt", "r27", "r7", "r14"),
        P.sel("r7", "r7", "r14"),
        k("r14", 1),
    ]
    ops += [
        P.a2("lshl", "r17", "r14", "r7"),
        P.a2("sub", "r17", "r17", "r14"),
        k("r14", 16),
    ]
    ops += [P.a2("lshl", "r14", "r17", "r14"), P.a2("or", "r17", "r17", "r14")]
    items += schedule(ops) + br("jnz r1", "qb_mset")
    items += schedule(
        [movxm("r14", LOWEST), vbcst16("x0", "r14"), st_w("wl0", "p3", 0)]
    ) + lab("qb_mset")
    # the scores: l (dm0) keys 0-7, r (dm1) keys 8-15
    ops = [
        P.mov_p("p0", "p6"),
        P.mov_p("p1", "p5"),
        k("r24", 0),
        k("r25", 0),
        Q.fill("a"),
        Q.fill("b"),
    ]
    for dd in range(16):
        a = "ex%d" % (dd % 2)
        # a pop loads 64 bytes at most, a tile is 72: a fill every 8 pops
        ops += [Q.fill("a")] * (dd % 8 == 0 and dd > 0) + [Q.fill("b")] * (
            dd % 4 == 0 and dd > 0
        )
        ops += [Q.pop(a, "a"), Q.pop("ex2", "b"), Q.pop("ex3", "b")]
        for acc, b in (("dm0", "ex2"), ("dm1", "ex3")):
            ops += [
                (
                    sm_gen.vmac_bfp(acc, acc, a, b, CFG_BFP)
                    if dd
                    else sm_gen.vmul_bfp(acc, a, b, CFG_BFP)
                )
            ]
    ops += [
        vconv_tox("x0", "cml0"),
        vconv_tox("x1", "cmh0"),
        vconv_tox("x2", "cml1"),
        vconv_tox("x3", "cmh1"),
    ]
    rs = ["x4", "x5", "x6", "x7"]
    ops += [vshuffle("x4", "x0", "x2", M[12]), vshuffle("x5", "x0", "x2", M[13])]
    ops += [vshuffle("x6", "x1", "x3", M[12]), vshuffle("x7", "x1", "x3", M[13])]
    ops += [Q.st_sp(x, QB_RAW + 64 * i) for i, x in enumerate(rs)]
    ops += [movxm("r14", LOWEST), vbcst16("x10", "r14")] + rowmax_ops(rs, "x10", "x0")
    # m: the max moves once a block passes it by STALE
    ops += [ld_w("wl1", "p3", 0), movxm("r14", STALE_BF), vbcst16("x2", "r14")]
    ops += bsub_ops("x3", "x0", "x1") + [
        sm_gen.vlt_bf16("r16", "x2", "x3"),
        A.vsel16("x4", "x1", "x0", "r16"),
    ]
    ops += [Q.st_sp("x4", QB_VMAX), A.st128("wl4", "p3", 0)]
    ops += bsub_ops("x0", "x1", "x4") + [
        movxm("r14", LO87),
        vbcst16("x6", "r14"),
        movxm("r14", HI88),
    ]
    ops += [vbcst16("x7", "r14")] + clamp_ops("x0", "x6", "x7")
    # cf = e^corr as f32, after P's 128 bf16
    ops += [movxm("r14", 0x3F80), vbcst16("x2", "r14"), vbcst16("x3", "r14")]
    ops += A.exp_ops(offs, "y0", "y1", "y2", "y3", "y4", "y5", "dm0", "dm1", M[2])
    ops += [vconv_toacc("cml2", "x8"), A.vmov_x("x0", "bmll2")]
    ops += [
        P.mov_p("p7", "p4"),
        movxm("m7", 256),
        P.padd_m("p7", "m7"),
        st_w("wl0", "p7", 0),
    ]
    items += schedule(ops)
    # P: raw - the head's max, clamped, e^, dead keys 0
    for j in range(2):
        ops = [Q.ld_sp("x11", QB_VMAX)]
        for i in range(2):
            pair = 2 * j + i
            ops += [Q.ld_sp("x10", QB_RAW + 64 * pair)]
            ops += [
                vextbcst16("x8", "x11", 2 * pair),
                vextbcst16("x9", "x11", 2 * pair + 1),
            ]
            ops += [vshuffle("x8", "x8", "x9", M[10])]
            ops += bsub_ops("x%d" % i, "x10", "x8")
        ops += [
            movxm("r14", LO87),
            vbcst16("x6", "r14"),
            movxm("r14", HI88),
            vbcst16("x7", "r14"),
        ]
        ops += clamp_ops("x0", "x6", "x7") + clamp_ops("x1", "x6", "x7")
        ops += [movxm("r14", 0x3F80), vbcst16("x2", "r14"), vbcst16("x3", "r14")]
        ops += A.exp_ops(offs, "y0", "y1", "y2", "y3", "y4", "y5", "dm0", "dm1", M[2])
        ops += [k("r14", 0), vbcst16("x10", "r14")]
        ops += [
            A.vsel16("x8", "x10", "x8", "r17"),
            A.vsel16("x9", "x10", "x9", "r17"),
        ]
        ops += [P.mov_p("p7", "p4"), movxm("m7", 128 * j), P.padd_m("p7", "m7")]
        ops += [sm_gen.vst_x("x8", "p7"), sm_gen.vst_x("x9", "p7")]
        items += schedule(ops)
    items += lab("qb_next")
    nxt = [
        P.addi("r4", "r4", 1),
        movxm("m0", 32),
        P.padd_m("p3", "m0"),
        movxm("m1", 320),
        P.padd_m("p4", "m1"),
    ]
    nxt += [
        movxm("m2", 16 * 72),
        P.padd_m("p6", "m2"),
        k("r14", 8),
        P.a2("lt", "r6", "r4", "r14"),
    ]
    return items + schedule(nxt) + br("jnz r6", "qb_tok")


def vextbcst16(d, s1, i):
    """d = 32 copies of s1's 16-bit lane i"""
    return sm_gen.Op(
        "VEXTBCST_16_vec_extract_broadcast_imm",
        f"vextbcst.16 {d}, {s1}, #{i}",
        [(s1, "s1")],
        [(d, "dst")],
        ("eb16", d, i),
    )


# ---------------------------------------------------------------- the units' value blocks (pv_blk)

PV_FRAME = 64
CFGV, CFGB, CFGA = "r29", "r30", "r31"  # 780, 828, 60
PV_MASKS = (("r17", "r18"), ("r19", "r16"))  # keys 0-3 / 4-7 of key half 0, 1


def pvblk_entry_items():
    """pv_blk's entry: nothing to do when the block starts past every token's keys; else pv_blk_run"""
    ops = [
        k("r7", 4),
        P.a2("lshl", "r7", "r0", "r7"),
        P.a2("sub", "r3", "r1", "r7"),
        P.addi("r3", "r3", 8),
    ]
    ops += [k("r4", 1), P.a2("lt", "r5", "r3", "r4")]
    return [*schedule(ops), *br("jz r5", "pve_go"), "ret lr", *[[]] * 5, *lab("pve_go")]


def vmask_ops(live, t):
    """PV_MASKS: the lane masks of key half 0 / 1 with `live` (r7) keys, lanes 8 k .. of rows k"""
    ops = []
    for h, regs in enumerate(PV_MASKS):
        for q, m in enumerate(regs):
            # n = clamp(live - 8 h - 4 q, 0, 4) keys of the 4 rows; mask = n == 4 ? -1 : (1 << 8 n) - 1
            ops += [
                P.addi(t, live, -(8 * h + 4 * q)),
                k("r1", 0),
                P.a2("lt", "r27", t, "r1"),
            ]
            ops += [
                P.sel(t, "r1", t),
                k("r1", 4),
                P.a2("lt", "r27", t, "r1"),
                P.sel(t, t, "r1"),
            ]
            ops += [
                P.a2("eq", "r2", t, "r1"),
                k("r1", 3),
                P.a2("lshl", "r3", t, "r1"),
                k("r1", 1),
            ]
            ops += [
                P.a2("lshl", "r3", "r1", "r3"),
                P.a2("sub", "r3", "r3", "r1"),
                k("r1", -1),
            ]
            ops += [P.mov_p("r27", "r2"), P.sel(m, "r1", "r3")]
    return ops


def vtiles_items(tag):
    """the V block's tiles [dim tile][key half] of [8 dims][8 keys], rows past the live keys zeroed (the masks
    vmask_ops set), as bfp16 into the stream at vf (p7); p6 the block"""
    ops = [
        P.mov_p("p2", "p7"),
        k("r26", 0),
        P.mov_p("p4", "p6"),
        P.mov_p("p5", "p6"),
        movxm("m4", 2048),
    ]
    ops += [P.padd_m("p5", "m4"), k("r1", 0), P.vbcst32("x10", "r1")]
    body = []
    for h, p in enumerate(("p4", "p5")):
        ma, mb = PV_MASKS[h]
        body += [sm_gen.vlda_x("x0", p), sm_gen.vlda_x("x1", p)]
        body += [A.vsel16("x0", "x10", "x0", ma), A.vsel16("x1", "x10", "x1", mb)]
        body += [vshuffle("x2", "x0", "x1", "r20"), vshuffle("x3", "x0", "x1", "r21")]
        dm = "dm%d" % h
        body += [vconv_toacc("cml" + dm[2:], "x2"), vconv_toacc("cmh" + dm[2:], "x3")]
        body += [P.push_conv(dm), P.flush_conv()]
    return [*schedule(ops), *zol(tag, 16, schedule(body))]


def pvblk_items():
    """pv_blk_run(s, vb, vf, y, block, pos, causal): y = y c + P V for each live token (pv_blk). The
    V tiles once when every token sees the whole block, else per token; P's key halves as bfp16 A operands (ex10,
    ex11); a rescale of the token's 17 y tiles when a head's correction is below 1; then per dim tile two MACs, V
    through the ldb fifo, and the denominators against ones. A token a trip of r4: p0 its s row, p3 its y
    """
    ops = [
        P.mov_p("r15", "r2"),
        k("r7", 4),
        P.a2("lshl", "r7", "r0", "r7"),
        P.a2("sub", "r8", "r1", "r7"),
    ]
    ops += [P.addi("r8", "r8", 1), P.mov_p("p6", "p1"), P.mov_p("p7", "p2")]
    ops += [movxm(CFGV, 780), movxm(CFGB, 828), movxm(CFGA, 60, True)]
    ops += [k("r20", 52), k("r21", 53), k("r22", 8), k("r23", 9), movxm("r28", K.EXP1)]
    # full: base >= 16, or not causal and base + 7 >= 16
    ops += [
        k("r1", 15),
        P.a2("lt", "r9", "r1", "r8"),
        P.addi("r2", "r8", 7),
        P.a2("lt", "r3", "r1", "r2"),
    ]
    ops += [
        k("r1", 1),
        P.a2("xor", "r5", "r15", "r1"),
        P.a2("and", "r3", "r3", "r5"),
        P.a2("or", "r9", "r9", "r3"),
    ]
    items = [*schedule(ops + [k("r4", 0)])]
    items += br("jz r9", "pv_tok")
    items += schedule([k("r7", 16)] + vmask_ops("r7", "r6")) + vtiles_items("vf")
    items += lab("pv_tok")
    ops = [
        k("r7", 7),
        P.mov_p("r27", "r15"),
        P.sel("r7", "r4", "r7"),
        P.a2("add", "r7", "r8", "r7"),
    ]
    ops += [k("r1", 1), P.a2("lt", "r6", "r7", "r1")]
    items += schedule(ops) + br("jnz r6", "pv_next") + br("jnz r9", "pv_vok")
    items += schedule(vmask_ops("r7", "r6")) + vtiles_items("vt") + lab("pv_vok")
    # moved: a correction below 1
    ops = [
        P.mov_p("p4", "p0"),
        movxm("m4", 256),
        P.padd_m("p4", "m4"),
        ld_w("wl6", "p4", 0),
    ]
    ops += [movxm("r1", 0x3F800000), P.vbcst32("x7", "r1"), P.vlt32("r16", "x6", "x7")]
    ops += [k("r1", 255), P.a2("and", "r5", "r16", "r1")]
    items += schedule(ops) + br("jz r5", "pv_nomove")
    # ch / cl along each head's row (rows8), the rescale of the 17 tiles
    ops = [
        sm_gen.vmov_bm("bmll2", "x6"),
        sm_gen.vmov_bm("bmlh2", "x6"),
        vconv_tox("x8", "cml2"),
    ]
    ops += [
        vconv_toacc("cml3", "x8"),
        P.vfadd("sub", "dm4", "dm2", "dm3", CFGA),
        vconv_tox("x9", "cml4"),
    ]
    ops += [
        k("r1", 0),
        A.vextbcst128_r("x10", "x8", "r1"),
        A.vextbcst128_r("x11", "x9", "r1"),
    ]
    ops += [
        vshuffle("x0", "x10", "x10", "r20"),
        vshuffle("x1", "x10", "x10", "r21"),
    ]  # y0: ch
    ops += [
        vshuffle("x2", "x11", "x11", "r20"),
        vshuffle("x3", "x11", "x11", "r21"),
    ]  # y1: cl
    ops += [
        movxm("r1", 0x3F80),
        vbcst16("x4", "r1"),
        vbcst16("x5", "r1"),
        P.mov_p("p4", "p3"),
        P.mov_p("p5", "p3"),
    ]
    body = [sm_gen.vlda_bm(bm, "p4") for bm in Q.bm4("dm0")]
    body += [
        vconv_tox("x6", "cml0"),
        vconv_tox("x7", "cmh0"),
        Q.vmsc_yy("dm0", "dm0", "y3", "y2", CFGB),
    ]
    body += [vconv_tox("x8", "cml0"), vconv_tox("x9", "cmh0")]
    body += [vmul_yy("dm1", "y3", "y0", CFGB), vmac_yy("dm1", "dm1", "y4", "y0", CFGB)]
    body += [vmac_yy("dm1", "dm1", "y3", "y1", CFGB)] + [
        sm_gen.vst_bm(bm, "p5") for bm in Q.bm4("dm1")
    ]
    items += schedule(ops) + zol("rs", 17, schedule(body)) + lab("pv_nomove")
    # P: keys 0-7 of each head (ex10), 8-15 (ex11)
    ops = [P.mov_p("p4", "p0")] + [sm_gen.vlda_x("x%d" % i, "p4") for i in range(4)]
    ops += [vshuffle("x4", "x0", "x1", "r22"), vshuffle("x5", "x2", "x3", "r22")]
    ops += [vshuffle("x6", "x0", "x1", "r23"), vshuffle("x7", "x2", "x3", "r23")]
    ops += [
        vconv_toacc("cml0", "x4"),
        vconv_toacc("cmh0", "x5"),
        sm_gen.vconv_bfp("ex10", "dm0"),
    ]
    ops += [
        vconv_toacc("cml1", "x6"),
        vconv_toacc("cmh1", "x7"),
        sm_gen.vconv_bfp("ex11", "dm1"),
    ]
    ops += [
        P.mov_p("p1", "p7"),
        k("r25", 0),
        Q.fill("b"),
        P.mov_p("p4", "p3"),
        P.mov_p("p5", "p3"),
    ]
    body = []
    for _ in range(4):
        body += [Q.pop("ex6", "b"), Q.pop("ex7", "b")]
        body += [sm_gen.vlda_bm(bm, "p4") for bm in Q.bm4("dm0")]
        body += [sm_gen.vmac_bfp("dm0", "dm0", "ex10", "ex6", CFGV)]
        body += [sm_gen.vmac_bfp("dm0", "dm0", "ex11", "ex7", CFGV)]
        body += [sm_gen.vst_bm(bm, "p5") for bm in Q.bm4("dm0")]
    # a pop loads 64 bytes at most, a tile is 72: a fill every 8 pops
    body += [Q.fill("b")]
    items += schedule(ops) + zol("pv", 4, schedule(body))
    # the denominators: tile 16 against ones
    ops = [k("r1", 1), Q.vbcst8("x8", "r1")] + Q.eset(8, "r28")
    ops += [sm_gen.vlda_bm(bm, "p4") for bm in Q.bm4("dm0")]
    ops += [
        sm_gen.vmac_bfp("dm0", "dm0", "ex10", "ex8", CFGV),
        sm_gen.vmac_bfp("dm0", "dm0", "ex11", "ex8", CFGV),
    ]
    ops += [sm_gen.vst_bm(bm, "p5") for bm in Q.bm4("dm0")]
    items += schedule(ops) + lab("pv_next")
    nxt = [
        P.addi("r4", "r4", 1),
        movxm("m0", 320),
        P.padd_m("p0", "m0"),
        movxm("m1", YT * 4),
        P.padd_m("p3", "m1"),
    ]
    nxt += [k("r1", 8), P.a2("lt", "r6", "r4", "r1")]
    return items + schedule(nxt) + br("jnz r6", "pv_tok")


# ---------------------------------------------------------------- the router's plan (plan_make)

PM_SCORES, PM_WORDS = 80, 80 + 8 * 64
# pl_plan's phases' stack arrays of 64 words, sharing space with those dead by then
PM_ARR = {
    "al": -256,
    "y": -256,
    "s": -256,
    "bl": -512,
    "d": -512,
    "e": -512,
    "yh": -768,
    "ex": -768,
    "inv2": -1280,
    "slot": -1280,
    "top": -1536,
}
PM_BASE = -1600  # a + 128 b
PM_FRAME = 1728


def pm_pick_ops(K):
    """one pick of a row: keys x0-x7 (experts 16 j ..), x10 INT_MIN. The max, its first lane (r25 / r26: the
    first vector's equality mask / index), cleared; the expert to top (p7), its logit to bl (p6)
    """
    ks = ["x%d" % j for j in range(8)]
    ms = ["r%d" % j for j in range(17, 25)]  # vsel: r16..r31
    bm, bj, low, t, idx, off = "r25", "r26", "r28", "r29", "r30", "r31"
    ops = [
        P.vmax32("x8", "x0", "x1"),
        P.vmax32("x9", "x2", "x3"),
        P.vmax32("x8", "x8", "x9"),
    ]
    ops += [
        P.vmax32("x9", "x4", "x5"),
        P.vmax32("x11", "x6", "x7"),
        P.vmax32("x9", "x9", "x11"),
    ]
    ops += [P.vmax32("x8", "x8", "x9")]
    for lo, hi in P.HALVES:
        ops += [vshuffle("x9", "x8", "x8", K(lo)), vshuffle("x11", "x8", "x8", K(hi))]
        ops += [P.vmax32("x8", "x9", "x11")]
    for j in range(8):
        tv = ("x9", "x11")[j % 2]
        ops += [P.v2("sub", tv, ks[j], "x8"), P.veqz32(ms[j], tv)]
    ops += [P.mov_p(bm, ms[7]), P.mov_p(bj, K(7))]
    for j in range(6, -1, -1):
        ops += [P.mov_p("r27", ms[j]), P.sel(bm, ms[j], bm), P.sel(bj, K(j), bj)]
    ops += [P.a2("sub", low, K(0), bm), P.a2("and", low, low, bm)]
    ops += [P.a1("clz", t, low), P.a2("sub", t, K(31), t)]
    ops += [P.a2("lshl", idx, bj, K(4)), P.a2("add", idx, idx, t)]
    for j in range(8):
        ops += [P.a2("eq", "r27", bj, K(j)), P.sel(ms[j], low, K(0))]
        ops += [P.vsel32(ks[j], ks[j], "x10", ms[j])]
    ops += [
        P.st_p(idx, "p7"),
        P.a2("lshl", off, idx, K(-3)),
        P.a2("lshl", off, off, K(8)),
    ]
    ops += [
        P.a2("and", t, idx, K(7)),
        P.a2("lshl", t, t, K(2)),
        P.a2("add", off, off, t),
    ]
    return ops + [P.movs("dj0", off), P.lda_j(off, "p4", "dj0"), P.st_p(off, "p6")]


def pm_row_ops():
    """a row's keys x0-x7: order-preserving ints of the logits, experts 16 j .. 16 j + 15 (tiles 2 j, 2 j + 1)"""
    ops = []
    for j in range(8):
        x = "x%d" % j
        ops += [
            P.ld_w_m("wl%d" % j, "p3", "m1"),
            P.ld_w_m("wh%d" % j, "p3", "m1" if j < 7 else "m2"),
        ]
        t = ("x8", "x9")[j % 2]
        ops += [P.vbneg(t, x), P.v2("bor", t, t, "x10"), P.vsel32(x, x, t, "r16")]
    return ops


def planmake_items():
    """plan_make(lg, plan, a, b): each row's top 8 of the 128 experts (ties to the lower expert), scored by a
    softmax over them; the experts in first-use order, the ids offset by a + 128 b, the last turn padded with the
    first expert. Rows in a branch loop, picks a zero-overhead loop over vector max / first-lane / clear; then
    plan_gen's per-pick phases on the stack arrays (PM_ARR) and the plan's header"""
    K = P.Pool(["r%d" % i for i in range(14)])
    for v in [*range(12), 31, -3]:
        K(v)
    ops = [
        k("r25", 7),
        P.a2("lshl", "r14", "r1", "r25"),
        P.a2("add", "r14", "r14", "r0"),
    ]
    ops += P.ptr_ops("p5", PM_BASE) + [P.st_i("r14", "p5", 0)]
    ops += [movxm("r25", 0, True), P.vbcst32("x0", "r25"), P.mov_p("p2", "p1")]
    ops += [sm_gen.vst_x("x0", "p2") for _ in range(PM_WORDS // 16)]
    ops += [movxm("r25", 256), P.mov_p("r15", "p0"), P.a2("add", "r15", "r15", "r25")]
    ops += [movxm("r25", -(2**31)), P.vbcst32("x10", "r25")]
    ops += [
        P.mov_p("p3", "p0"),
        P.mov_p("p4", "p0"),
        movxm("m1", 256),
        movxm("m2", 32 - 15 * 256),
    ]
    ops += P.ptr_ops("p6", PM_ARR["bl"]) + P.ptr_ops("p7", PM_ARR["top"])
    items = schedule(ops) + lab("pm_row") + schedule(K.setup() + pm_row_ops())
    items += zol("pmk", 8, schedule(pm_pick_ops(K)), True)
    ops = [
        movxm("m3", 32),
        P.padd_m("p4", "m3"),
        P.mov_p("r25", "p4"),
        P.a2("ne", "r25", "r25", "r15"),
    ]
    items += schedule(ops) + br("jnz r25", "pm_row")
    # al: each row's first logit, for its 8 picks
    ops = [Q.ld_sp("x%d" % i, PM_ARR["bl"] + 64 * i) for i in range(4)]
    ops += P.ptr_ops("p5", PM_ARR["al"], "m1")
    for r in range(8):
        ops += [P.vextbcst32("x4", "x%d" % (r // 2), 8 * (r % 2)), st_w("wl4", "p5")]
    items += schedule(ops)
    items += schedule(P.plan_b_ops(True, PM_ARR, 64))
    for tag, (setup, body), trips in (
        ("pmc", P.plan_c(arr=PM_ARR), 64),
        ("pme", P.plan_e(PM_ARR), 64),
        ("pmf", P.plan_f1(PM_ARR, 8), 8),
        ("pmg", P.plan_f2(PM_ARR), 64),
    ):
        pre = P.plan_b_ops(False, PM_ARR, 64) if tag == "pme" else []
        items += schedule(pre + setup) + zol(tag, trips, schedule(body), True)
    setup, body = P.plan_g(PM_ARR, 8, PM_SCORES)
    ops = [movxm("r2", -1, True), P.vbcst32("x0", "r2")] + P.ptr_ops(
        "p2", PM_ARR["slot"], "m1"
    )
    ops += [sm_gen.vst_x("x0", "p2") for _ in range(8)]
    items += schedule(ops) + schedule(setup) + zol("pmh", 8, schedule(body), True)
    items += schedule(pm_header_ops())
    return items


def pm_header_ops():
    """turns, the round slots 0-3, the slots' ids (base + ex[s], ex[0] past u); r26 = u"""
    ops = [
        P.addi("r2", "r26", 3),
        k("r3", -2),
        P.a2("lshl", "r2", "r2", "r3"),
        k("r3", 2),
    ]
    ops += [
        P.a2("lt", "r27", "r2", "r3"),
        P.sel("r2", "r3", "r2"),
        P.st_i("r2", "p1", 0),
    ]
    for c in range(4):
        ops += [k("r%d" % (4 + c), c), P.st_i("r%d" % (4 + c), "p1", 4 + 4 * c)]
    ops += P.ptr_ops("p5", PM_BASE) + [P.lda_p("r8", "p5")]
    ops += [Q.ld_sp("x%d" % i, PM_ARR["ex"] + 64 * i) for i in range(4)]
    ops += [P.vextbcst32("x4", "x0", 0), P.vbcst32("x5", "r8"), P.vbcst32("x8", "r26")]
    ops += [P.addi("r9", "r26", -32), P.vbcst32("x9", "r9"), P.sym("p2", ".Lpl_idx")]
    ops += [sm_gen.vlda_x("x6", "p2"), sm_gen.vlda_x("x7", "p2")]
    ops += [P.mov_p("p3", "p1"), movxm("m3", 32), P.padd_m("p3", "m3")]
    for q in range(4):
        x, m = "x%d" % q, "r%d" % (17 + q)
        ops += [P.vlt32(m, "x%d" % (6 + q % 2), "x8" if q < 2 else "x9")]
        ops += [P.vsel32(x, "x4", x, m), P.v2("add", x, x, "x5")]
        ops += [st_w("wl%d" % q, "p3"), st_w("wh%d" % q, "p3")]
    return ops


# ---------------------------------------------------------------- the residual's RMSNorm (res_xn)

RX_FRAME = 128
RX_SL = -64  # sl's 32 lanes on the stack


def resxn_items():
    """res_xn(h, wn, xs, q, ph): xs = dim tiles 64 q .. of h's RMSNorm (4 tokens), weights wn's phase ph, in bf16.
    The sum of squares over h's limbs, tile after tile (dm1); the per-token lane sums in order, as transposed
    lanes (dm0 lanes 0-3); invsqrt's limbs sh, sl as rows; then two tiles a trip: x's limbs times g = s w's limbs
    """
    ops = [movxm(CFG_BF, 828), movxm(CFG_AF, 60, True), movxm("r2", 0x3F80)]
    ops += [
        vbcst16("x4", "r2"),
        vbcst16("x5", "r2"),
        A.vclr("dm1"),
        P.mov_p("p4", "p0"),
    ]
    ops += [P.mov_p("r14", "r0"), P.mov_p("r15", "r1")]
    body = []
    for dm, h, lo in (("dm0", "y0", "y1"), ("dm2", "y3", "y4")):
        i = dm[2:]
        body += [sm_gen.vlda_bm("bmll" + i, "p4"), sm_gen.vlda_bm("bmlh" + i, "p4")]
        xh, xl = "x%d" % (2 * int(h[1:])), "x%d" % (2 * int(lo[1:]))
        body += [vconv_tox(xh, "cml" + i), Q.vmsc_yy(dm, dm, h, "y2", CFG_BF)]
        body += [vconv_tox(xl, "cml" + i), vmac_yy("dm1", "dm1", h, h, CFG_BF)]
        body += [
            vmac_yy("dm1", "dm1", h, lo, CFG_BF),
            vmac_yy("dm1", "dm1", h, lo, CFG_BF),
        ]
    items = schedule(ops) + zol("rq", 128, schedule(body))
    # lane 4 i + t of x2 : x3 is token t's sum lane i; lanes 4 i .. shifted down, added in order
    ops = [A.vmov_x("x0", "bmll1"), A.vmov_x("x1", "bmlh1"), k("r2", 32), k("r3", 33)]
    ops += [
        vshuffle("x2", "x0", "x1", "r2"),
        vshuffle("x3", "x0", "x1", "r3"),
        A.vclr("dm0"),
    ]
    for i in range(8):
        a, sh = ("x2", 16 * i) if i < 4 else ("x3", 16 * (i - 4))
        ops += [
            k("r4", sh),
            P.vshift("x6", a, "x3", "r4"),
            sm_gen.vmov_bm("bmll3", "x6"),
        ]
        ops += [P.vfadd("add", "dm0", "dm0", "dm3", CFG_AF)]
    ops += [movxm("r24", EPS), P.vbcst32("x0", "r24")]
    ops += [sm_gen.vmov_bm(bm, "x0") for bm in Q.bm4("dm4")] + [movxm("r25", 11 << 23)]
    rh, rl = ("r8", "r9", "r10", "r11"), ("r12", "r13", "r4", "r5")
    ops += scale4_ops(list(zip(rh, rl)), [("bmll0", t) for t in range(4)])
    # y0: sh, x2: sl, rows 0-3 twice; y2: ones
    ops += [movxm("r16", 0xFF00), movxm("r18", 0xFF0000), movxm("r20", 0xFF000000)]
    for xd, t, rr in (("x0", "x1", rh), ("x2", "x3", rl)):
        ops += [vbcst16(xd, rr[0])]
        for r, m in zip(rr[1:], ("r16", "r18", "r20")):
            ops += [vbcst16(t, r), A.vsel16(xd, xd, t, m)]
    ops += [k("r21", 0), P.vshift("x1", "x0", "x0", "r21"), Q.st_sp("x2", RX_SL)]
    ops += [movxm("r7", 0x3F80), vbcst16("x4", "r7"), vbcst16("x5", "r7")]
    ops += [k("r1", 13), P.a2("lshl", "r1", "r14", "r1"), P.movs("m0", "r1")]
    ops += [
        P.mov_p("p4", "p0"),
        P.padd_m("p4", "m0"),
        k("r1", 12),
        P.a2("lshl", "r1", "r15", "r1"),
    ]
    ops += [k("r3", 10), P.a2("lshl", "r3", "r14", "r3"), P.a2("add", "r1", "r1", "r3")]
    ops += [
        P.movs("m1", "r1"),
        P.mov_p("p5", "p1"),
        P.padd_m("p5", "m1"),
        k("r22", 0),
        k("r23", 1),
    ]
    # a trip: g (dm1) = sh w + sl w, gh y5, gl y4; x (dm2): xh y3, xl y1; out = xh gh + xl gh + xh gl
    b = [
        ld_w("wl10", "p5"),
        A.vextbcst128_r("x8", "x10", "r22"),
        A.vextbcst128_r("x9", "x10", "r23"),
    ]
    b += [Q.ld_sp("x2", RX_SL), Q.ld_sp("x3", RX_SL)]
    b += [vmul_yy("dm1", "y0", "y4", CFG_BF), vmac_yy("dm1", "dm1", "y1", "y4", CFG_BF)]
    b += [vconv_tox("x10", "cml1"), vconv_tox("x11", "cmh1")]
    b += [
        Q.vmsc_yy("dm1", "dm1", "y5", "y2", CFG_BF),
        vconv_tox("x8", "cml1"),
        vconv_tox("x9", "cmh1"),
    ]
    b += [sm_gen.vlda_bm(bm, "p4") for bm in Q.bm4("dm2")]
    b += [
        vconv_tox("x6", "cml2"),
        vconv_tox("x7", "cmh2"),
        Q.vmsc_yy("dm2", "dm2", "y3", "y2", CFG_BF),
    ]
    b += [vconv_tox("x2", "cml2"), vconv_tox("x3", "cmh2")]
    b += [vmul_yy("dm3", "y3", "y5", CFG_BF), vmac_yy("dm3", "dm3", "y1", "y5", CFG_BF)]
    b += [
        vmac_yy("dm3", "dm3", "y3", "y4", CFG_BF),
        vconv_tox("x10", "cml3"),
        vconv_tox("x11", "cmh3"),
    ]
    b += [sm_gen.vst_x("x10", "p2"), sm_gen.vst_x("x11", "p2")]
    return items + schedule(ops) + zol("rx", 32, schedule(b))


# ---------------------------------------------------------------- RMSNorm per head, then RoPE (norm_rope)

EPS = 0x358637BD  # 1e-6
TREE = (
    "r20",
    "r21",
    "r22",
    "r23",
)  # vshuffle 11, 9, 7, 5: lanes 8.., 4.., 2.., 1.. down


def norm_consts():
    """the norms' constants: the configurations, the tree's shuffles, eps in every lane of dm4"""
    ops = [movxm(CFG_BF, 828), movxm(CFG_AF, 60, True)]
    ops += [k(r, m) for r, m in zip(TREE, (11, 9, 7, 5))]
    ops += [movxm("r24", EPS), P.vbcst32("x0", "r24")] + [
        sm_gen.vmov_bm(bm, "x0") for bm in Q.bm4("dm4")
    ]
    return ops + [movxm("r25", 7 << 23), movxm("r0", 0x3F80)]


def squares4_ops(chunk, djs):
    """dm0 = each of 4 heads' 16-lane sum of squares, chunk after chunk (lanes 16 h ..): chunk(k) points p5 at the
    first head's chunk k, djs the heads' offsets from it"""
    ops = [A.vclr("dm0")]
    for kk in range(8):
        ops += chunk(kk)
        for h in range(4):
            ops += [
                vld_wj(("wl%d" if h % 2 == 0 else "wh%d") % (8 + h // 2), "p5", djs[h])
            ]
        ops += [vmac_yy("dm0", "dm0", "y4", "y4", CFG_BF)]
    # the reduce_add tree in each head's 16 lanes: lane 0 the sum
    for mode in TREE:
        for q, bm in enumerate(Q.bm4("dm0")):
            x = "x%d" % q
            ops += [
                A.vmov_x(x, bm),
                vshuffle(x, x, x, mode),
                sm_gen.vmov_bm(Q.bm4("dm1")[q], x),
            ]
        ops += [P.vfadd("add", "dm0", "dm0", "dm1", CFG_AF)]
    return ops


def scale4_ops(regs, src=None):
    """for each head q: d = invsqrt(sum / n + eps), the sum / n (r25: log2 n << 23) by the exponent (a smaller sum
    vanishes against eps either way), + eps as the device's fp32 add; its bf16 limbs dh, dl (low 16 bits) into
    regs[q]. src: each sum's (bm, lane), default lane 0 of dm0's quarters
    """
    ops = []
    for q, (bm, lane) in enumerate(src or [(bm, 0) for bm in Q.bm4("dm0")]):
        rh, rl = regs[q]
        x = "x%d" % (4 + q)
        ops += [A.vmov_x(x, bm), A.vextract32("r1", x, lane)]
        ops += [
            P.a2("sub", "r2", "r1", "r25"),
            k("r3", 0),
            P.a2("lt", "r27", "r2", "r3"),
        ]
        ops += [
            P.sel("r2", "r3", "r2"),
            P.vbcst32(x, "r2"),
            sm_gen.vmov_bm("bmll1", x),
        ]
        ops += [
            P.vfadd("add", "dm2", "dm1", "dm4", CFG_AF),
            A.vmov_x(x, "bmll2"),
            A.vextract32("r2", x),
        ]
        ops += [A.invsqrt_op("r7", "r2"), P.vbcst32(x, "r7")]
        ops += [
            sm_gen.vmov_bm("bmll1", x),
            sm_gen.vmov_bm("bmlh1", x),
            vconv_tox(x, "cml1"),
        ]
        ops += [
            A.vextract32(rh, x),
            vconv_toacc("cml2", x),
            P.vfadd("sub", "dm3", "dm1", "dm2", CFG_AF),
        ]
        ops += [vconv_tox(x, "cml3"), A.vextract32(rl, x)]
    return ops


def head_ops(xload, wload, csload, out, dh, dl):
    """one head: n = bf16(limbs(x w) times d's limbs), then RoPE against the token's cos / sin, into out (128
    bf16). xload / wload / csload: the loads of x into y0, y1, the weights into y2, y3, cos / sin into y0 / y1
    """
    ops = xload + wload
    ops += [vmul_yy("dm0", "y0", "y2", CFG_BF), vmul_yy("dm1", "y1", "y3", CFG_BF)]
    ops += [
        vbcst16("x8", dh),
        vbcst16("x9", dh),
        vbcst16("x10", dl),
        vbcst16("x11", dl),
    ]
    ops += [vbcst16("x4", "r0"), vbcst16("x5", "r0")]  # y2: ones
    for src, dst, n in (("dm0", "dm2", ("x6", "x7")), ("dm1", "dm3", ("x4", "x5"))):
        i = src[2:]
        ops += [vconv_tox("x0", "cml" + i), vconv_tox("x1", "cmh" + i)]
        ops += [Q.vmsc_yy(src, src, "y0", "y2", CFG_BF)]
        ops += [vconv_tox("x2", "cml" + i), vconv_tox("x3", "cmh" + i)]
        ops += [vmul_yy(dst, "y0", "y4", CFG_BF), vmac_yy(dst, dst, "y1", "y4", CFG_BF)]
        ops += [vmac_yy(dst, dst, "y0", "y5", CFG_BF)]
        ops += [vconv_tox(n[0], "cml" + dst[2:]), vconv_tox(n[1], "cmh" + dst[2:])]
    # y3: n's first half, y2: its second
    ops += csload
    ops += [
        vmul_yy("dm0", "y3", "y0", CFG_BF),
        Q.vmsc_yy("dm0", "dm0", "y2", "y1", CFG_BF),
    ]
    ops += [
        vmul_yy("dm1", "y3", "y1", CFG_BF),
        vmac_yy("dm1", "dm1", "y2", "y0", CFG_BF),
    ]
    ops += [
        vconv_tox("x8", "cml0"),
        vconv_tox("x9", "cmh0"),
        vconv_tox("x10", "cml1"),
        vconv_tox("x11", "cmh1"),
    ]
    return ops + out(("x8", "x9", "x10", "x11"))


NT_TAB = -64  # the stack's table of a token's heads' dh, dl (low 16 bits)
NT_FRAME = 128  # the table at the frame's top, the saved registers below


def zol(tag, trips, body, compact=False):
    """a zero-overhead loop of trips (a count) over the bundle list body; compact: its bundles' own sizes"""
    ops = [
        sm_gen.movxm_lbl("ls", ".L%s_ls_%s" % (KEY, tag)),
        sm_gen.movxm_lbl("le", ".L%s_le_%s" % (KEY, tag)),
    ]
    return [*schedule(ops + [movxm("lc", trips)]), Q.Loop(body, tag, compact)]


def table_ops():
    """p7 = the table"""
    return [P.mov_p("p7", "sp"), movxm("m7", NT_TAB), P.padd_m("p7", "m7")]


def group_body(chunk, djs):
    """4 heads' d: squares, the tree, the scale; their dh, dl into the table at [p7] (post-increment)"""
    regs = [("r%d" % (8 + q), "r%d" % (12 + q)) for q in range(4)]
    ops = squares4_ops(chunk, djs) + scale4_ops(regs)
    return ops + [P.st_p(r, "p7") for pair in regs for r in pair]


def head_body(xload, wload, out):
    """one head of a token: its dh, dl from the table at [p7] (post-increment); cos / sin at p4 / p4 + 1 KB"""
    ops = [P.lda_p("r8", "p7"), P.lda_p("r12", "p7")]
    cl = [P.mov_p("p5", "p4"), sm_gen.vlda_x("x0", "p5"), sm_gen.vlda_x("x1", "p5")]
    cl += [P.mov_p("p5", "p4"), movxm("m3", 1024), P.padd_m("p5", "m3")]
    cl += [sm_gen.vlda_x("x2", "p5"), sm_gen.vlda_x("x3", "p5")]
    return ops + head_ops(xload, wload, cl, out, "r8", "r12")


def qkrope_items():
    """qk_rope(qs, rw, qb, kf): each token's 8 q heads: RMSNorm (q_norm's weights), RoPE, times bf16(1 / sqrt(128)),
    to kf (2 KB, the K tiles' scratch); then its 16 dim tiles [8 heads][8 dims], 128-bit pieces transposed four
    heads at a time, as bfp16 into the stream at qb. A token a trip of r28: p0 its q rows, p4 its cos (sin 1 KB on);
    its loops: the head groups' d (p6), the heads (p6 their rows, p3 walks kf), the tiles (p6 their dims)
    """
    ops = norm_consts() + [
        movxm("r24", 0x3DB5),
        k("r4", 12),
        k("r5", 13),
        k("r6", 10),
        k("r26", 0),
    ]
    ops += [
        P.mov_p("p4", "p1"),
        movxm("m0", 2048),
        P.padd_m("p1", "m0"),
        k("r28", 0),
    ]  # q_norm
    ops += [movxm("dj%d" % h, 256 * h) for h in range(4)] + [
        movxm("dj%d" % (4 + i), 64 * i) for i in range(4)
    ]
    items = [*schedule(ops), *lab("qr_tok")]

    def chunk(kk):
        return [P.mov_p("p5", "p6"), movxm("m3", 32 * kk), P.padd_m("p5", "m3")]

    body = group_body(chunk, ["dj0", "dj1", "dj2", "dj3"]) + [
        movxm("m4", 1024),
        P.padd_m("p6", "m4"),
    ]
    items += schedule([P.mov_p("p6", "p0")] + table_ops()) + zol(
        "qg", 2, schedule(body)
    )
    xl = [
        A.vlda_xj(x, "p6", "dj%d" % (4 + i))
        for i, x in enumerate(("x0", "x1", "x2", "x3"))
    ]
    wl = [
        A.vlda_xj(x, "p1", "dj%d" % (4 + i))
        for i, x in enumerate(("x4", "x5", "x6", "x7"))
    ]

    def out(xs):
        o = [vbcst16("x0", "r24"), vbcst16("x1", "r24")]
        o += [vmul_yy("dm0", "y4", "y0", CFG_BF), vmul_yy("dm1", "y5", "y0", CFG_BF)]
        o += [vconv_tox("x8", "cml0"), vconv_tox("x9", "cmh0")]
        o += [vconv_tox("x10", "cml1"), vconv_tox("x11", "cmh1")]
        return o + [sm_gen.vst_x(x, "p3") for x in xs]

    body = head_body(xl, wl, out) + [movxm("m4", 256), P.padd_m("p6", "m4")]
    items += schedule([P.mov_p("p6", "p0")] + table_ops()) + zol(
        "qh", 8, schedule(body)
    )
    # the tiles read what the heads stored: loops of their own
    tile = [P.mov_p("p5", "p6")] + [
        sm_gen.vlda_x("x%d" % h, "p5", 256) for h in range(8)
    ]
    for ins in (("x0", "x1", "x2", "x3"), ("x4", "x5", "x6", "x7")):
        a, b_, c, d = ins
        tile += [vshuffle("x8", a, b_, "r4"), vshuffle("x9", a, b_, "r5")]
        tile += [vshuffle("x10", c, d, "r4"), vshuffle("x11", c, d, "r5")]
        tile += [vshuffle(a, "x8", "x10", "r6"), vshuffle(b_, "x8", "x10", TREE[0])]
        tile += [vshuffle(c, "x9", "x11", "r6"), vshuffle(d, "x9", "x11", TREE[0])]
    for j in range(4):
        dm = "dm%d" % (j % 2)
        tile += [
            vconv_toacc("cml" + dm[2:], "x%d" % j),
            vconv_toacc("cmh" + dm[2:], "x%d" % (4 + j)),
        ]
        tile += [P.push_conv(dm), P.flush_conv()]
    tile += [movxm("m4", 64), P.padd_m("p6", "m4")]
    items += schedule(
        [movxm("m5", -2048), P.padd_m("p3", "m5"), P.mov_p("p6", "p3")]
    ) + zol("qt", 4, schedule(tile))
    nxt = [
        movxm("m0", 2048),
        P.padd_m("p0", "m0"),
        movxm("m1", 128),
        P.padd_m("p4", "m1"),
    ]
    nxt += [P.addi("r28", "r28", 1), k("r1", 8), P.a2("lt", "r1", "r28", "r1")]
    return items + schedule(nxt) + br("jnz r1", "qr_tok")


def frk_items():
    """fr_k(rnd, rw, kv): each token's 4 K heads (round column c, dims 32 r .. from core r): RMSNorm (k_norm's
    weights), RoPE, into kv [token][512]. A token a trip of r28: p0 the round at the token, p4 its cos (sin 1 KB
    on); the heads' loop: p6 their pieces (512 bytes apart, dj4..dj7), p2 walks kv. p1 the weights
    """
    ops = norm_consts() + [
        P.mov_p("p4", "p1"),
        movxm("m0", 2304),
        P.padd_m("p1", "m0"),
        k("r28", 0),
    ]
    ops += [movxm("dj%d" % h, 2048 * h) for h in range(4)] + [
        movxm("dj%d" % (4 + i), 512 * i) for i in range(4)
    ]
    items = [*schedule(ops), *lab("fk_tok")]

    def chunk(kk):
        return [
            P.mov_p("p5", "p0"),
            movxm("m3", 512 * (kk // 2) + 32 * (kk % 2)),
            P.padd_m("p5", "m3"),
        ]

    items += schedule(table_ops() + group_body(chunk, ["dj0", "dj1", "dj2", "dj3"]))
    xl = [
        A.vlda_xj(x, "p6", "dj%d" % (4 + i))
        for i, x in enumerate(("x0", "x1", "x2", "x3"))
    ]
    wl = [P.mov_p("p5", "p1")] + [
        sm_gen.vlda_x(x, "p5") for x in ("x4", "x5", "x6", "x7")
    ]

    def out(xs):
        return [sm_gen.vst_x(x, "p2") for x in xs]

    body = head_body(xl, wl, out) + [movxm("m4", 2048), P.padd_m("p6", "m4")]
    items += schedule([P.mov_p("p6", "p0")] + table_ops()) + zol(
        "fh", 4, schedule(body)
    )
    nxt = [
        movxm("m0", 64),
        P.padd_m("p0", "m0"),
        movxm("m1", 128),
        P.padd_m("p4", "m1"),
    ]
    nxt += [P.addi("r28", "r28", 1), k("r1", 8), P.a2("lt", "r1", "r28", "r1")]
    return items + schedule(nxt) + br("jnz r1", "fk_tok")


# ---------------------------------------------------------------- the front and the units

YT = 17 * 64  # a token's y, float32: 16 dim tiles, then the denominators


for _k, _v in {
    "VEXTBCST_16_vec_extract_broadcast_imm": (
        "II_VEXTBCST_16_vec_extract_broadcast_imm",
        "mv",
        {"dst": 2, "s1": 1, "idx": 1},
        {"dst": "MV_Bypass", "s1": "MV_Bypass", "idx": "NoBypass"},
        [],
        None,
    ),
    "VLDA_dmw_lda_w_idx": (
        "II_VLDA_dmw_lda_w_idx",
        "lda",
        {"dst": 7, "ptr": 1, "dj": 1},
        {},
        [("AGUA__AGI_I", 0), ("DM_ADA", 1), ("QEY_WA_L0_PORT", 6)],
        5,
    ),
}.items():
    itin.TABLE.setdefault(_k, _v)


def vld_wj(w, p, dj):
    """32 bytes at p + dj"""
    return sm_gen.Op(
        "VLDA_dmw_lda_w_idx",
        f"vlda {w}, [{p}, {dj}]",
        [(p, "ptr"), (dj, "dj")],
        [(w, "dst")],
        ("ld32j", w),
    )


DIVSF3 = "__divsf3"  # compiler-rt's float division, as the C++ calls it: r1 / r2 -> r0
# pv_fin2's stack: the reciprocals [t][h], then ih and il as [h][t]; the saved registers below (a scalar store reaches
# 2 KB down)
FIN_RECIP, FIN_T = -512, -256
FIN_FRAME = 512 + 64


def fin2_items():
    """pv_fin2(y, ot): both halves of pv_fin. ih / il the limbs of 1 / each token's head denominators (the C++'s
    __divsf3, once each); per head h and dim tile d, g = the 8 tokens' 8 dims, n = hi ih + lo ih + hi il as bfp16 at
    ot, head after head. Across the calls: r8 / r9 ot / y, r10 the division's index i = 8 t + h, p6 the
    denominators, p7 the reciprocals; the heads' loop counts in r10 too"""
    items = [
        *schedule(
            [
                P.mov_p("r8", "p1"),
                P.mov_p("r9", "p0"),
                P.mov_p("p6", "p0"),
                movxm("m0", 16 * 64 * 4),
                P.padd_m("p6", "m0"),
                P.mov_p("p7", "sp"),
                movxm("m1", FIN_RECIP),
                P.padd_m("p7", "m1"),
                k("r10", 0),
            ]
        ),
        *lab("fi_div"),
    ]
    # denominator i at p6 + (i >> 3) YT 4 + (i & 7) 32
    ops = [
        k("r3", -3),
        P.a2("ashl", "r4", "r10", "r3"),
        movxm("r5", YT * 4),
        P.a2("mul", "r4", "r4", "r5"),
    ]
    ops += [
        k("r6", 7),
        P.a2("and", "r7", "r10", "r6"),
        k("r16", 5),
        P.a2("lshl", "r7", "r7", "r16"),
    ]
    ops += [
        P.a2("add", "r4", "r4", "r7"),
        P.movs("dj0", "r4"),
        P.lda_j("r2", "p6", "dj0"),
    ]
    items += schedule(ops + [movxm("r1", 0x3F800000)]) + call(DIVSF3)
    items += schedule(
        [
            P.st_p("r0", "p7"),
            P.addi("r10", "r10", 1),
            k("r1", 64),
            P.a2("lt", "r1", "r10", "r1"),
        ]
    )
    items += br("jnz r1", "fi_div")
    # the limbs, [t][h]; as [h][t] to the stack
    ops = [movxm(CFG_AF, 60, True), k("r1", T16_LO), k("r2", T16_HI)]
    ops += [P.ld_bm_sp(bm, FIN_RECIP + 64 * q) for q, bm in enumerate(Q.bm4("dm0"))]
    ops += [vconv_tox("x0", "cml0"), vconv_tox("x1", "cmh0")]
    ops += [
        vconv_toacc("cml1", "x0"),
        vconv_toacc("cmh1", "x1"),
        P.vfadd("sub", "dm2", "dm0", "dm1", CFG_AF),
    ]
    ops += [vconv_tox("x2", "cml2"), vconv_tox("x3", "cmh2")]
    ops += [
        vshuffle("x4", "x0", "x1", "r1"),
        vshuffle("x5", "x0", "x1", "r2"),
    ]  # ih [h][t]
    ops += [vshuffle("x6", "x2", "x3", "r1"), vshuffle("x7", "x2", "x3", "r2")]  # il
    ops += [Q.st_sp(x, FIN_T + 64 * i) for i, x in enumerate(("x4", "x5", "x6", "x7"))]
    ops += [
        movxm(CFG_BF, 828),
        movxm("r0", 0x3F80),
        k("r26", 0),
        P.mov_p("p2", "r8"),
        k("r10", 0),
    ]
    ops += [movxm("dj%d" % t, t * YT * 4) for t in range(8)]
    items += schedule(ops) + lab("fi_head")
    # head r10: its row of ih / il along the dims (rows8), y2 = vh, y3 = vl; p3 = y + 32 h
    ops = [k("r1", T16_LO), k("r2", T16_HI), k("r3", 3), P.a2("and", "r4", "r10", "r3")]
    ops += [
        k("r5", -2),
        P.a2("ashl", "r6", "r10", "r5"),
        k("r7", 6),
        P.a2("lshl", "r6", "r6", "r7"),
    ]
    ops += [P.movs("m0", "r6"), P.mov_p("p4", "sp"), P.padd_m("p4", "m0")]
    ops += [
        movxm("m1", FIN_T),
        P.padd_m("p4", "m1"),
    ]  # ih's piece of heads 4 (h / 4) ..
    for at, ys in ((0, ("x4", "x5")), (128, ("x6", "x7"))):
        ops += [
            P.mov_p("p5", "p4"),
            movxm("m1", at),
            P.padd_m("p5", "m1"),
            sm_gen.vlda_x("x0", "p5", 0),
        ]
        ops += [A.vextbcst128_r("x8", "x0", "r4")]
        ops += [vshuffle(ys[0], "x8", "x8", "r1"), vshuffle(ys[1], "x8", "x8", "r2")]
    ops += [
        k("r24", 5),
        P.a2("lshl", "r25", "r10", "r24"),
        P.movs("m2", "r25"),
        P.mov_p("p3", "r9"),
    ]
    ops += [P.padd_m("p3", "m2"), movxm("m3", 256)]
    ops += [
        sm_gen.movxm_lbl("ls", ".L%s_ls_fi" % KEY),
        sm_gen.movxm_lbl("le", ".L%s_le_fi" % KEY),
    ]
    ops += [movxm("lc", 8)]
    trip = []
    for d in range(2):
        a, n = "dm%d" % d, "dm%d" % (2 + d)
        for t in range(8):
            trip += [
                vld_wj(("wl%d" if t % 2 == 0 else "wh%d") % (t // 2), "p3", "dj%d" % t)
            ]
        trip += [P.padd_m("p3", "m3")]
        trip += [sm_gen.vmov_bm(bm, "x%d" % i) for i, bm in enumerate(Q.bm4(a))]
        trip += [vbcst16("x0", "r0"), vbcst16("x1", "r0")]  # y0: ones
        trip += [vconv_tox("x8", "cml" + a[2:]), vconv_tox("x9", "cmh" + a[2:])]
        trip += [Q.vmsc_yy(a, a, "y4", "y0", CFG_BF)]
        trip += [vconv_tox("x10", "cml" + a[2:]), vconv_tox("x11", "cmh" + a[2:])]
        trip += [vmul_yy(n, "y4", "y2", CFG_BF), vmac_yy(n, n, "y5", "y2", CFG_BF)]
        trip += [vmac_yy(n, n, "y4", "y3", CFG_BF), P.push_conv(n), P.flush_conv()]
    body, late = Q.trim_loop(schedule(trip))
    items += [*schedule(ops), Q.Loop(body, "fi"), *[[]] * late]
    items += schedule(
        [P.addi("r10", "r10", 1), k("r1", 8), P.a2("lt", "r1", "r10", "r1")]
    )
    items += br("jnz r1", "fi_head")
    return items


def call(f):
    """jl f from a 16-byte boundary, its delay slots 16-byte bundles: the return address is aligned too"""
    nop16 = sm_gen.full_text([])
    return [".p2align 4", "nopa ; nopb ; nops ; jl #%s ; nopv" % f] + [nop16] * 5


def gather_items(dst_t, dst_base):
    """token t's head c, dims 32 r ..: round piece (4 c + r, t), 64 bytes, to dst + dst_t t + 256 c + 64 r (+ dst_base);
    per (c, r) the 8 tokens, p2 / p3 walking the source / destination"""
    ops = [movxm("m1", dst_t)]
    for c in range(4):
        for r in range(4):
            ops += [
                P.mov_p("p2", "p0"),
                movxm("m2", 512 * (4 * c + r)),
                P.padd_m("p2", "m2"),
            ]
            ops += [
                P.mov_p("p3", "p1"),
                movxm("m3", dst_base + 256 * c + 64 * r),
                P.padd_m("p3", "m3"),
            ]
            for t in range(8):
                x = "x%d" % ((4 * c + r + t) % 8)
                ld = sm_gen.vlda_x(x, "p2") if t % 2 == 0 else sm_gen.vldb_x(x, "p2")
                ops += [ld, sm_gen.vst_x(x, "p3", 0), P.padd_m("p3", "m1")]
    return ops


def qkraw_items():
    """qk_raw(rnd, qs, h): a q round's heads into qs [token][8 heads][128], heads 4 h .."""
    return schedule(ptr_add("p1", "r0", 10) + gather_items(2048, 0))


def zero_words_items(tag, n):
    """n bytes (a multiple of 1 KB) of zeros from p0, 1 KB a trip"""
    ops = [k("r1", 0), P.vbcst32("x0", "r1")]
    ops += [
        sm_gen.movxm_lbl("ls", ".L%s_ls_%s" % (KEY, tag)),
        sm_gen.movxm_lbl("le", ".L%s_le_%s" % (KEY, tag)),
    ]
    ops += [movxm("lc", n // 1024)]
    rest = [sm_gen.vst_x("x0", "p0") for _ in range(n % 1024 // 64)]
    return [
        *schedule(ops),
        Q.Loop(schedule([sm_gen.vst_x("x0", "p0") for _ in range(16)]), tag),
    ] + (schedule(rest) if rest else [])


# ---------------------------------------------------------------- the residual cores

HSTG = 32  # h's stages (256 float32 each) in a layer's way in; the norms' weights after them


def resin_items():
    """res_in2(stg, h, wn, k, ph, lay): stage k (1 KB) into h's stage k on the dispatch's first layer, else (k past
    h) into the norms' weights at stage k - HSTG"""
    ops = [
        k("r3", HSTG),
        P.a2("lt", "r4", "r0", "r3"),
        k("r5", 0),
        P.a2("eq", "r6", "r2", "r5"),
    ]
    ops += [
        k("r16", 1),
        P.a2("xor", "r7", "r4", "r16"),
        P.a2("or", "r6", "r6", "r7"),
    ]  # copy or not
    # the stage's offset in the branch's delay slots: pointers only, dead on the way out
    at = [
        P.a2("sub", "r17", "r0", "r3"),
        P.mov_p("r27", "r4"),
        P.sel("r18", "r0", "r17"),
    ]
    at += [k("r19", 10), P.a2("lshl", "r18", "r18", "r19"), P.movs("m0", "r18")]
    at = schedule(at + [P.padd_m("p1", "m0"), P.padd_m("p2", "m0")])
    copy = []
    for i in range(16):
        x = "x%d" % (i % 8)
        copy += [
            sm_gen.vlda_x(x, "p0") if i % 2 == 0 else sm_gen.vldb_x(x, "p0"),
            sm_gen.vst_x(x, "p3"),
        ]
    return [
        *schedule(ops),
        br("jz r6", "ri_end")[0],
        *at,
        *[[]] * max(0, 5 - len(at)),
        *br("jz r4", "ri_w"),
        *schedule([P.mov_p("p3", "p1")] + copy),
        "ret lr",
        *[[]] * 5,
        *lab("ri_w"),
        *schedule([P.mov_p("p3", "p2")] + copy),
        *lab("ri_end"),
    ]


def sel_eqz(d, x, y):
    """d = r27 == 0 ? x : y"""
    return sm_gen.Op(
        "SEL_EQZ",
        f"sel.eqz {d}, {x}, {y}, r27",
        [(x, "s0"), (y, "s1"), ("r27", "s2")],
        [(d, "d0")],
        ("seleqz", d),
    )


def counts_items():
    """res_counts(n, ph): stages in, rounds, x pieces out: (HSTG + 8, 0, 4), (0, 4, 4), (0, 16, 0)"""
    ops = [k("r1", 1), P.a2("eq", "r27", "r0", "r1"), k("r2", 16), k("r3", 4)]
    ops += [
        P.sel("r4", "r3", "r2"),
        P.mov_p("r27", "r0"),
        k("r5", HSTG + 8),
        k("r6", 0),
    ]
    ops += [sel_eqz("r7", "r5", "r6"), sel_eqz("r16", "r6", "r4")]
    ops += [
        k("r17", 2),
        P.a2("ne", "r18", "r0", "r17"),
        P.a2("lshl", "r19", "r18", "r17"),
    ]
    ops += [P.st_i("r7", "p0", 0), P.st_i("r16", "p0", 4), P.st_i("r19", "p0", 8)]
    return schedule(ops)


def round_items(moe):
    """res_moe(rnd, h, rg, c): h's dim tiles 16 rg + u += the round's columns' pieces of c's 4 tokens, u = 0..15;
    res_o(rnd, h, j, c): tiles 64 j + u += column u / 16's, u = 0..63. A tile's pieces, 64 bytes of bf16, are 128
    bytes apart along u (and 2 KB apart by column). Two tiles an add; p1 / p6 h's loads / stores, p2..p5 the
    columns"""
    ops = [movxm(CFG_AF, 60, True), k("r4", 6), P.a2("lshl", "r5", "r1", "r4")]
    ops += [P.movs("m0", "r5"), P.padd_m("p0", "m0")]
    ops += ptr_add("p1", "r0", 11 if moe else 13, "r26", "m1") + [P.mov_p("p6", "p1")]
    cols = ["p2", "p3", "p4", "p5"][: 4 if moe else 1]
    for i, pc in enumerate(cols):
        ops += [P.mov_p(pc, "p0")] + (
            [movxm("m%d" % (2 + i), 2048 * i), P.padd_m(pc, "m%d" % (2 + i))]
            if i
            else []
        )
    pairs = 8 if moe else 32
    for u in range(pairs):
        h, t = ("dm0", "dm1") if u % 2 == 0 else ("dm2", "dm3")
        ops += [sm_gen.vlda_bm(bm, "p1") for bm in Q.bm4(h)]
        for pc in cols:
            ops += [
                sm_gen.vlda_conv("cml" + t[2:], pc, 128),
                sm_gen.vlda_conv("cmh" + t[2:], pc, 128),
            ]
            ops += [P.vfadd("add", h, h, t, CFG_AF)]
        ops += [sm_gen.vst_bm(bm, "p6") for bm in Q.bm4(h)]
    return schedule(ops)


def resadd_items():
    """res_add(rnd, h, k, c, ph): res_moe on phase 2, else res_o"""
    return [
        *schedule([k("r3", 2), P.a2("eq", "r4", "r2", "r3")]),
        *br("jz r4", "ra_o"),
        "j #res_moe",
        *[[]] * 5,
        *lab("ra_o"),
    ]


# ---------------------------------------------------------------- the feeder, the planner and the router

PLAN_B = (80 + 8 * 64) * 4  # a message to the feeder: the plan, then x as bfp16 tiles
LG_FRAME = 2048  # lg_block's x broadcasts on the stack


def header_items():
    """fd_header(hm, plan, t): turn t's 32 scores (plan words 80 + 32 t ..) into each H message's header words
    16 .."""
    ops = ptr_add("p1", "r0", 7) + [k("m1", 320), P.padd_m("p1", "m1")]
    ops += [
        sm_gen.vlda_x("x0", "p1"),
        sm_gen.vlda_x("x1", "p1"),
        k("m2", 64),
        P.padd_m("p0", "m2"),
    ]
    ops += [k("m3", HMSG - 128)]
    for m in range(4):
        ops += [sm_gen.vst_x("x0", "p0"), sm_gen.vst_x("x1", "p0")] + [
            P.padd_m("p0", "m3")
        ] * (m < 3)
    return schedule(ops)


def copy16_items():
    """fd_copy(src, dst, n): n bytes (a multiple of 16, 16-byte aligned): 64 a trip, then 16 a trip"""
    ops = [
        k("r1", -6),
        P.a2("ashl", "r2", "r0", "r1"),
        k("r3", -4),
        P.a2("ashl", "r4", "r0", "r3"),
    ]
    ops += [k("r5", 3), P.a2("and", "r4", "r4", "r5"), k("m0", 64), k("m1", 16)]
    loops = []
    for tag, trips, per in (("c64", "r2", 4), ("c16", "r4", 1)):
        setup = [
            sm_gen.movxm_lbl("ls", ".L%s_ls_%s" % (KEY, tag)),
            sm_gen.movxm_lbl("le", ".L%s_le_%s" % (KEY, tag)),
        ]
        trip = [A.ld128("wl%d" % i, "p0", 16 * i, "ab"[i % 2]) for i in range(per)]
        trip += [P.padd_m("p0", "m0" if per == 4 else "m1")]
        trip += [A.st128("wl%d" % i, "p1", 16 * i) for i in range(per)]
        trip += [P.padd_m("p1", "m0" if per == 4 else "m1")]
        body, late = Q.trim_loop(schedule(trip))
        loops += [
            *br("jz %s" % trips, "%s_end" % tag),
            *schedule(setup + [A.lc_from(trips)]),
            Q.Loop(body, tag),
            *[[]] * late,
            *lab("%s_end" % tag),
        ]
    return [*schedule(ops), *loops]


def br(cond, lbl):
    return ["%s, #.L%s_%s" % (cond, KEY, lbl)] + ["nop"] * 5


def lab(lbl):
    return [".p2align 4", ".L%s_%s:" % (KEY, lbl)]


def scatter_items():
    """fd_scatter(rnd, hm, s): egress round s's [column][core][288 bytes] to column c's H message, chunk s / 2, tile
    16 (s % 2) + 4 r: each column's four pieces land together, 32 bytes a store. p2 the destination
    """
    ops = [
        k("r1", -1),
        P.a2("ashl", "r2", "r0", "r1"),
        k("r3", 1),
        P.a2("and", "r4", "r0", "r3"),
    ]
    ops += [
        movxm("r5", CHUNK),
        P.a2("mul", "r6", "r2", "r5"),
        movxm("r7", 16 * 72),
        P.a2("mul", "r16", "r4", "r7"),
    ]
    ops += [
        P.a2("add", "r6", "r6", "r16"),
        movxm("r17", HDR),
        P.a2("add", "r6", "r6", "r17"),
    ]
    ops += [P.movs("m0", "r6"), P.mov_p("p2", "p1"), P.padd_m("p2", "m0")]
    ops += [k("m1", 512 - 288), movxm("m2", HMSG - 4 * 288)]
    for c in range(4):
        for r in range(4):
            for i in range(9):
                w = ("wl%d" if i % 2 == 0 else "wh%d") % (i % 8 // 2)
                ops += [ld_w(w, "p0"), st_w(w, "p2")]
            ops += [P.padd_m("p0", "m1")]
        ops += [P.padd_m("p2", "m2")] * (c < 3)
    return schedule(ops)


def xpart_items():
    """fd_xpart(hm, xt, plan, p): x chunks 3 p .. (2 for p = 2) of xt into each H message after its header, word 0
    of which is the plan's turns. One load, four stores a 64 bytes; p3..p6 the messages
    """
    ops = [
        A.lda_i("r1", "p2", 0),
        k("r2", 2),
        P.a2("eq", "r3", "r0", "r2"),
        k("r4", 18),
    ]
    ops += [
        P.a2("mul", "r5", "r3", "r4"),
        movxm("r6", 54),
        P.a2("sub", "r7", "r6", "r5"),
    ]
    ops += ptr_mul("p1", "r0", 3 * CHUNK)
    for m in range(4):
        p = "p%d" % (3 + m)
        ops += [P.mov_p(p, "p0"), movxm("m%d" % m, m * HMSG), P.padd_m(p, "m%d" % m)]
        ops += [P.st_i("r1", p, 0), k("m%d" % m, HDR), P.padd_m(p, "m%d" % m)]
    ops += [
        sm_gen.movxm_lbl("ls", ".L%s_ls_xp" % KEY),
        sm_gen.movxm_lbl("le", ".L%s_le_xp" % KEY),
    ]
    ops += [A.lc_from("r7")]
    trip = []
    for i in range(2):
        x = "x%d" % i
        trip += [sm_gen.vlda_x(x, "p1") if i == 0 else sm_gen.vldb_x(x, "p1")]
        trip += [sm_gen.vst_x(x, "p%d" % (3 + m)) for m in range(4)]
    body, late = Q.trim_loop(schedule(trip))
    return [*schedule(ops), Q.Loop(body, "xp"), *[[]] * late]


def xpart2_items():
    """fd_xpart2(hm, px, p): fd_xpart(hm, px + PLAN_B, px, p)"""
    return schedule([P.mov_p("p2", "p1"), movxm("m0", PLAN_B), P.padd_m("p1", "m0")])


def x2tiles_items(plan=False):
    """x2_tiles(x, xt, q): 64 tiles of x widened and pushed out as bfp16 at xt + 64 q tiles; px_tiles the same after
    a message's plan"""
    ops = [k("r26", 0), P.mov_p("p2", "p1")] + ptr_mul("p2", "r0", 64 * 72, "r1")
    if plan:
        ops += [movxm("m1", PLAN_B), P.padd_m("p2", "m1")]
    for c in range(64):
        dm = "dm%d" % (c % 4)
        ops += [
            sm_gen.vlda_conv("cml" + dm[2:], "p0"),
            sm_gen.vlda_conv("cmh" + dm[2:], "p0"),
        ]
        ops += [P.push_conv(dm), P.flush_conv()]
    return schedule(ops)


def lgblock_items():
    """lg_block(x, w, lg, cb): lg[g] += x's column tiles 2 cb, 2 cb + 1 times the block's g rows, as the C++ mmul's
    bf16 products: per column k, x's column broadcast along the experts (vextbcstshfl) times the block's row
    broadcast along the rows (vextbcst), k after k. x's 16 broadcasts to the stack first; then two expert tiles a
    pass, rows 0-3 / 4-7 of each in dm1..dm4; p1 / p4 the block's rows for column tile 2 cb / 2 cb + 1
    """
    ops = ptr_add("p0", "r0", 8) + [
        P.mov_p("p4", "p1"),
        movxm("m1", 2048),
        P.padd_m("p4", "m1"),
    ]
    ops += [movxm(P.CFG_X, 60, True), movxm(P.T4X8, 29, True), movxm(P.BSHF, 28, True)]
    ops += [movxm(r, i, True) for i, r in enumerate(P.KIDX)]
    for ct in range(2):
        ops += [sm_gen.vlda_x("x0", "p0"), sm_gen.vlda_x("x1", "p0")]
        ops += [vshuffle("x0", "x0", "x0", P.T4X8), vshuffle("x1", "x1", "x1", P.T4X8)]
        for kk in range(8):
            at = -LG_FRAME + (ct * 8 + kk) * 128
            ops += [
                P.vextbcstshfl64("x6", "x0", P.KIDX[kk]),
                P.vextbcstshfl64("x7", "x1", P.KIDX[kk]),
            ]
            ops += [Q.st_sp("x6", at), Q.st_sp("x7", at + 64)]
    items = [*schedule(ops)]
    accs = [
        ("dm1", 0),
        ("dm2", 128),
        ("dm3", 256),
        ("dm4", 384),
    ]  # (accumulator, byte offset in the pair)
    # a pass a trip
    ops = [
        Q.ld_bm(bm, "p2", at + 64 * q)
        for dm, at in accs
        for q, bm in enumerate(Q.bm4(dm)[:2])
    ]
    for ct, pw in enumerate(("p1", "p4")):
        ops += [sm_gen.vlda_x(x, pw) for x in ("x2", "x3", "x4", "x5")]
        for kk in range(8):
            at = -LG_FRAME + (ct * 8 + kk) * 128
            ops += [Q.ld_sp("x6", at), Q.ld_sp("x7", at + 64)]
            ops += [P.vextbcst128("x8", "x2" if kk < 4 else "x3", kk % 4)]
            ops += [P.vextbcst128("x9", "x4" if kk < 4 else "x5", kk % 4)]
            for dm, a, b in (
                ("dm1", "x6", "x8"),
                ("dm2", "x7", "x8"),
                ("dm3", "x6", "x9"),
                ("dm4", "x7", "x9"),
            ):
                ops += [P.vmac_xx(dm, dm, a, b)]
    ops += [
        Q.st_bm(bm, "p2", at + 64 * q)
        for dm, at in accs
        for q, bm in enumerate(Q.bm4(dm)[:2])
    ]
    body = schedule(ops + [k("m2", 512), P.padd_m("p2", "m2")])
    return items + zol("lgb", 8, body)


def lgzero_items():
    """lg_zero(lg): 4 KB of zeros"""
    return schedule(
        [k("r1", 0), P.vbcst32("x0", "r1")]
        + [sm_gen.vst_x("x0", "p0") for _ in range(64)]
    )


ARGS = {
    "moe_scores": (2, [], 0),
    "moe_zero": (1, [], 0),
    "moe_clear": (1, [], 0),
    "moe_block": (4, [], 0),
    "moe_block_h": (4, [], 0),
    "block_o": (4, [], 0),
    "moe_glu": (2, [], 0),
    "moe_acc": (3, [], 0),
    "moe_out": (2, [], 0),
    "mx_part": (3, [], 0),
    "ab_zero": (1, [], 0),
    "ab_block": (4, [], 0),
    "ab_flush": (2, [], 0),
}
ARGS.update(
    {
        "fd_header": (2, [], 0),
        "fd_copy": (2, [], 0),
        "fd_scatter": (2, [], 0),
        "fd_turns": (2, [], 0),
        "fd_xpart": (3, [], 0),
        "fd_xpart2": (2, [], 0),
        "x2_tiles": (2, [], 0),
        "px_tiles": (2, [], 0),
        "lg_zero": (1, [], 0),
        "lg_block": (3, [], LG_FRAME + 64),
        "slot_set": (1, [], 0),
        "res_in2": (3, [], 0),
        "res_counts": (1, [], 0),
        "res_moe": (2, [], 0),
        "res_o": (2, [], 0),
        "res_add": (2, [], 0),
        "qk_raw": (2, [], 0),
        "fr_v": (2, [], 0),
        "pv_zero": (1, [], 0),
        "pv_fin2": (2, [], FIN_FRAME),
        "fr_k": (3, [], NT_FRAME),
        "qk_rope": (4, [], NT_FRAME),
        "qk_step": (4, [], 0),
        "qk_blk": (5, [], 0),
        "pv_blk": (4, [], 0),
        "res_xn": (3, [], RX_FRAME),
        "plan_make": (2, [], PM_FRAME),
        "pv_blk_run": (4, [], PV_FRAME),
        "pv_step": (4, [], 0),
        "qk_blk_run": (5, ["mov crupsmode, #0", "mov crsrsmode, #0"], QB_FRAME),
    }
)
ARGS.update({f: K.ARGS[f] for f in ("q4k_tiles",)})
FUNCS = tuple(ARGS)
TAIL = {f: "q4k_tiles" for f in ("moe_block", "moe_block_h", "block_o", "ab_block")}
TAIL["fd_xpart2"] = "fd_xpart"
TAIL["res_add"] = "res_o"
TAIL["qk_step"] = "qk_rope"
TAIL["qk_blk"] = "qk_blk_run"
TAIL["pv_blk"] = "pv_blk_run"
NO_RND = (
    "plan_make",
    "pv_blk",
    "pv_step",
    "qk_blk",
    "qk_step",
    "moe_scores",
    "moe_block",
    "moe_block_h",
    "block_o",
    "moe_acc",
    "mx_part",
    "ab_block",
    "q4k_tiles",
    "fd_header",
    "fd_copy",
    "fd_scatter",
    "fd_turns",
    "fd_xpart",
    "fd_xpart2",
    "lg_zero",
    "lg_block",
    "slot_set",
    "res_in2",
    "res_counts",
    "res_moe",
    "res_o",
    "res_add",
    "qk_raw",
    "fr_v",
    "pv_zero",
)


def items_of(f):
    return {
        "moe_scores": scores_items,
        "moe_zero": lambda: zero_n_items("mz"),
        "moe_clear": lambda: zero_n_items("mc"),
        "moe_block": block_items,
        "moe_block_h": block_items,
        "block_o": block_items,
        "moe_glu": glu_items,
        "moe_acc": acc_items,
        "moe_out": out_items,
        "mx_part": part_items,
        "ab_zero": lambda: schedule(K.zero_ops()),
        "ab_block": lambda: block_items(True),
        "ab_flush": flush32_items,
        "fd_header": header_items,
        "fd_copy": copy16_items,
        "fd_scatter": scatter_items,
        "fd_turns": lambda: schedule([A.lda_i("r1", "p0", 0), P.st_i("r1", "p1", 0)]),
        "fd_xpart": xpart_items,
        "fd_xpart2": xpart2_items,
        "x2_tiles": x2tiles_items,
        "px_tiles": lambda: x2tiles_items(True),
        "lg_zero": lgzero_items,
        "lg_block": lgblock_items,
        "slot_set": lambda: [[], [], [], *schedule([P.st_i("r0", "p0", 0)])],
        "res_in2": resin_items,
        "res_counts": counts_items,
        "res_moe": lambda: round_items(True),
        "res_o": lambda: round_items(False),
        "res_add": resadd_items,
        "qk_raw": qkraw_items,
        "fr_v": lambda: schedule(gather_items(1024, 8192)),
        "pv_zero": lambda: zero_words_items("pz", 8 * YT * 4),
        "pv_fin2": fin2_items,
        "fr_k": frk_items,
        "qk_rope": qkrope_items,
        "qk_blk": qkblk_entry_items,
        "pv_blk": pvblk_entry_items,
        "res_xn": resxn_items,
        "plan_make": planmake_items,
        "pv_blk_run": pvblk_items,
        "pv_step": pvstep_items,
        "qk_blk_run": qkblk_items,
        "qk_step": qkstep_items,
        "q4k_tiles": K.tiles_items,
    }[f]()


def emit(grow, probe, names=FUNCS):
    return "".join(
        Q.function(
            f,
            items_of(f),
            args=ARGS,
            key=KEY if f != "q4k_tiles" else K.KEY,
            rnd=f not in NO_RND,
            tail=TAIL.get(f),
            grow=grow.get(f, set()),
            probe=probe,
        )
        for f in names
    ) + (P.RODATA if "plan_make" in names else "")


def kernel_object(directory, name="layers_b8", funcs=FUNCS):
    """Writes directory/<name>.o (needs Peano) and returns its path."""
    return Q.assemble(directory, name, lambda grow, probe: emit(grow, probe, funcs))


# ---------------------------------------------------------------- models and simulator checks

BUFS = {
    "hm": 4 * HMSG,
    "plan": PLAN_B + XB,
    "pl": 64,
    "xt": XB,
    "rnd": 16 * 512,
    "x": 64 * 128,
    "wr": 4096,
    "lg": 4096,
    "tk": 320,
    "stg": 1024,
    "hres": 256 * 32 * 4,
    "wn": 2 * 2048 * 2,
    "qs": 8 * 1024 * 2,
    "kv": 2 * 8 * 512 * 2,
    "yu": 8 * YT * 4,
    "ot": 8 * 16 * 72,
    "rw": 4096,
    "qb": 8 * 16 * 72,
    "kf": 2304,
    "kbk": 4096,
    "vf": 2304,
    "xsn": 4096,
    "mrow": 8 * 32,
    "srow": 8 * 320,
    "msg": HMSG,
    "xb": XB,
    "w": K.BB,
    "acc": 2048,
    "sp": 4096,
    "moe": 16 * 1024,
    "y": 32 + 512,
    "sc": 64,
    "cnt": 64,
}
USE = {
    "moe_scores": "msg sc",
    "moe_zero": "acc",
    "moe_clear": "moe",
    "moe_block": "msg w acc sp",
    "moe_block_h": "msg w acc sp",
    "block_o": "xb w moe sp",
    "moe_glu": "acc y",
    "moe_acc": "moe acc sc",
    "moe_out": "moe y",
    "mx_part": "msg xb cnt",
    "ab_zero": "acc",
    "ab_block": "xb w acc sp",
    "ab_flush": "acc y",
    "fd_header": "hm plan",
    "fd_copy": "plan tk",
    "fd_scatter": "rnd hm",
    "fd_turns": "plan cnt",
    "fd_xpart": "hm xt pl",
    "fd_xpart2": "hm plan",
    "x2_tiles": "x xt",
    "px_tiles": "x plan",
    "lg_zero": "lg",
    "lg_block": "x wr lg",
    "slot_set": "cnt",
    "res_in2": "stg hres wn",
    "res_counts": "cnt",
    "res_moe": "rnd hres",
    "res_o": "rnd hres",
    "res_add": "rnd hres",
    "qk_raw": "rnd qs",
    "fr_v": "rnd kv",
    "pv_zero": "yu",
    "pv_fin2": "yu ot",
    "fr_k": "rnd rw kv",
    "qk_step": "qs kbk qb kf mrow srow",
    "qk_blk": "qb kbk kf mrow srow",
    "pv_blk": "srow kbk vf yu",
    "res_xn": "hres wn xsn",
    "plan_make": "lg plan",
    "pv_step": "srow kbk vf yu",
}


def f32(b):
    return b.view(np.float32)


def glu_model(acc):
    """acc [512] f32 -> 4 tiles of 72 bytes"""
    u = A.bf(acc[:256])
    g = A.bf(acc[256:])
    half = np.float32(0.5)
    t = A.bf(np.tanh((g * half).astype(np.float64)).astype(np.float32))
    t = A.bf(Q.hw_add(t, np.float32(1)))
    s = A.bf(t * half)
    h = A.bf(A.bf(g * s) * u)
    out = []
    for j in range(4):
        e, m = sm_gen.bfp16_blocks(h[64 * j : 64 * j + 64])
        out.append(A.tile_bytes(e, m))
    return np.concatenate(out)


def acc_model(moe, acc, sc, rg):
    sh = A.bf(sc[:8])
    sl = A.bf(Q.hw_add(sc[:8], -sh))
    sh, sl = np.repeat(sh, 8), np.repeat(sl, 8)
    m = moe[256 * rg : 256 * rg + 256].reshape(4, 64)
    for j in range(4):
        v = A.bf(acc[64 * j : 64 * j + 64])
        m[j] = A.hw_mac(A.hw_mac(m[j], v, sl), v, sh)


LOWEST, STALE_BF, LO87, HI88 = (
    0xFF7F,
    0x4100,
    0xC2AE,
    0x42B0,
)  # bf16: -0x1.FEp127, 8, -87, 88


def bfc(bits):
    return bytes_bf16(np.array([bits], np.uint16).view(np.uint8))[0]


def bf_sub(a, b):
    """bf16 a - b as the core does it: both to f32, vsub.f, back to bf16"""
    return A.bf(Q.hw_add(np.asarray(a, np.float32), -np.asarray(b, np.float32)))


def softmax_model(raw, m, valid):
    """softmax_step: raw [8 heads][16 keys] (bf16 values), m [8] -> (P [128], cf [8], m [8])"""
    valid = min(valid, 16)
    live = np.arange(16) < valid
    masked = np.where(live[None, :], raw, bfc(LOWEST))
    rowmax = masked.max(axis=1)
    grow = bf_sub(rowmax, m)
    vmax = np.where(grow > bfc(STALE_BF), rowmax, m)
    corr = np.clip(bf_sub(m, vmax), bfc(LO87), bfc(HI88))
    cf = A.exp_bf16(corr).astype(np.float32)
    d = np.clip(bf_sub(raw, vmax[:, None]).reshape(8, 16), bfc(LO87), bfc(HI88))
    p = np.where(live[None, :], A.exp_bf16(d.reshape(-1)).reshape(8, 16), 0).astype(
        np.float32
    )
    return p.reshape(-1), cf, vmax


def qkblk_model(qb, kb, m, s, block, pos, causal):
    """qk_blk on bytes: qb (tokens' q tiles), kb (K block bf16 [16 dim tiles][16 keys][8]), m / s (changed)"""
    base = pos + 1 - block * 16
    if base + 7 <= 0:
        return
    kv = bytes_bf16(kb).reshape(16, 16, 8)  # [dim tile][key][dim]
    ktiles = []
    for h in range(2):
        for d in range(16):
            e, mm = sm_gen.bfp16_blocks(kv[d, 8 * h : 8 * h + 8].reshape(-1))
            ktiles.append((bfp16_decode(e, mm).reshape(8, 8), e))
    mv = m.view(np.uint16)
    for t in range(8):
        valid = base + (t if causal else 7)
        if valid <= 0:
            continue
        if block == 0:
            mv[16 * t : 16 * t + 16] = LOWEST
        acc = [np.zeros((8, 8), np.float32), np.zeros((8, 8), np.float32)]
        for d in range(16):
            b = qb[(16 * t + d) * 72 :][:72].reshape(8, 9)
            a = bfp16_decode(b[:, 0], b[:, 1:].reshape(-1).view(np.int8)).reshape(8, 8)
            for h in range(2):
                kt, ke = ktiles[16 * h + d]
                acc[h] = A.mma(
                    acc[h] if d else np.zeros((8, 8), np.float32), a, kt, b[:, 0], ke
                )
        raw = np.concatenate(
            [A.bf(acc[0]).reshape(8, 8), A.bf(acc[1]).reshape(8, 8)], axis=1
        )
        mold = bytes_bf16(m[32 * t : 32 * t + 16])
        p, cf, vmax = softmax_model(raw, mold, valid)
        s[320 * t : 320 * t + 256] = bf16_bytes(p)
        s[320 * t + 256 : 320 * t + 288] = cf.view(np.uint8)
        m[32 * t : 32 * t + 16] = bf16_bytes(vmax)


def v_tiles_model(vb, valid):
    """v_tiles: [half][dim tile] bfp16 tiles of [8 dims][8 keys], keys from `valid` on zeroed"""
    v = bytes_bf16(vb).reshape(2, 16, 8, 8)  # [half][dim tile][key][dim]
    tiles = []
    for h in range(2):
        live = valid - 8 * h
        for d in range(16):
            blk = v[h, d].copy()
            blk[max(live, 0) :] = 0
            e, m = sm_gen.bfp16_blocks(blk.T.reshape(-1))
            tiles.append((bfp16_decode(e, m).reshape(8, 8), e))
    return tiles


def pvblk_model(s, vb, y, block, pos, causal):
    """pv_blk on bytes: s (P and the corrections per token), vb (V block), y (changed)"""
    base = pos + 1 - block * 16
    if base + 7 <= 0:
        return
    full = base >= 16 or (not causal and base + 7 >= 16)
    e133 = np.full(8, 133)
    ones = np.ones((8, 8))
    one = np.float32(1)
    yv = f32(y).reshape(8, 17, 64)
    vt = v_tiles_model(vb, 16) if full else None
    for t in range(8):
        valid = base + (t if causal else 7)
        if valid <= 0:
            continue
        if not full:
            vt = v_tiles_model(vb, valid)
        p = bytes_bf16(s[320 * t : 320 * t + 256]).reshape(8, 2, 8)
        a = []
        for h in range(2):
            e, m = sm_gen.bfp16_blocks(p[:, h].reshape(-1))
            a.append((bfp16_decode(e, m).reshape(8, 8), e))
        cf = s[320 * t + 256 : 320 * t + 288].view(np.float32)
        if (cf.view(np.int32) < 0x3F800000).any():
            ch = A.bf(cf)
            cl = A.bf(Q.hw_add(cf, -ch))
            ch, cl = np.repeat(ch, 8), np.repeat(cl, 8)
            for d in range(17):
                g = yv[t, d]
                hi = A.bf(g)
                lo = A.bf(A.hw_mac(g, hi, one, -1.0))
                yv[t, d] = A.hw_mac(A.hw_mac(A.hw_mul(hi, ch), lo, ch), hi, cl)
        for d in range(17):
            acc = yv[t, d].reshape(8, 8)
            for h in range(2):
                bt, be = vt[16 * h + d] if d < 16 else (ones, e133)
                acc = A.mma(acc, a[h][0], bt, a[h][1], be)
            yv[t, d] = acc.reshape(-1)


def planmake_model(lg, a, b):
    """plan_make on bytes -> the plan's first PM_WORDS words"""
    lgv = f32(lg)
    pi = np.zeros(PM_WORDS, np.int32)
    slot, ex, u = [-1] * 128, [0] * 64, 0
    for r in range(8):
        vals = np.array(
            [lgv[(e >> 3) * 64 + r * 8 + (e & 7)] for e in range(128)], np.float32
        )
        v = vals.view(np.int32).astype(np.int64)
        key = list(np.where(v < 0, v ^ 0x7FFFFFFF, v))
        top = []
        for _ in range(8):
            bi = int(np.argmax(key))
            top.append(bi)
            key[bi] = -(2**31)
        es = []
        for t in top:
            d = Q.hw_add(vals[top[0]], -vals[t]).view(np.uint32)
            y = P.model_fmul(np.array([d]), np.array([P.LOG2E], np.uint32))[0]
            z = 0 if y == 0 else int(y) + (16 << 23)
            if z > 0x49F00000:
                q = 30 << 16
            else:
                yh = Q.hw_add(np.array([z], np.uint32).view(np.float32), 0.5)
                q = int(P.model_f2i(yh.view(np.uint32))[0])
            n, j, fr = q >> 16, (q >> 8) & 255, q & 255
            lo, hi = P.EXP2_Q27[j], P.EXP2_Q27[j + 1]
            es.append((lo + (((hi - lo) * fr) >> 8)) >> n)
        inv = P.model_fdiv1(P.model_i2f(np.array([sum(es)], np.int64)))
        for i, t in enumerate(top):
            if slot[t] < 0:
                slot[t], ex[u] = u, t
                u += 1
            sc = P.model_fmul(P.model_i2f(np.array([es[i]], np.int64)), inv)[0]
            pi[PM_SCORES + 8 * slot[t] + r] = np.uint32(sc).view(np.int32)
    pi[0] = max(2, (u + 3) // 4)
    pi[1:5] = range(4)
    for s_ in range(64):
        pi[8 + s_] = a + 128 * b + ex[s_ if s_ < u else 0]
    return pi.view(np.uint8)


def resxn_model(h, wn, q, ph):
    """res_xn on bytes -> xs (64 tiles of [4 tokens][8] bf16)"""
    f = np.float32
    hv, one = f32(h).reshape(256, 32), f(1)
    s = np.zeros(32, f)
    for i in range(256):
        hi = A.bf(hv[i])
        lo = A.bf(A.hw_mac(hv[i], hi, one, -1.0))
        s = A.hw_mac(A.hw_mac(A.hw_mac(s, hi, hi), hi, lo), hi, lo)
    m = np.zeros(4, f)
    for i in range(8):
        m = Q.hw_add(m, s.reshape(4, 8)[:, i])
    xe = Q.hw_add((m * f(2.0**-11)).astype(f), np.full(4, EPS, np.uint32).view(f))
    d = A.invsqrt_model(xe)
    dh = A.bf(d)
    dl = A.bf(Q.hw_add(d, -dh))
    sh, sl = np.repeat(dh, 8), np.repeat(dl, 8)
    w = bytes_bf16(wn[4096 * ph : 4096 * ph + 4096]).reshape(256, 8)
    out = []
    for kk in range(64):
        i = 64 * q + kk
        wi = np.tile(w[i], 4)
        g = A.hw_mac(A.hw_mul(sh, wi), sl, wi)
        gh = A.bf(g)
        gl = A.bf(A.hw_mac(g, gh, one, -1.0))
        xh = A.bf(hv[i])
        xl = A.bf(A.hw_mac(hv[i], xh, one, -1.0))
        out.append(A.bf(A.hw_mac(A.hw_mac(A.hw_mul(xh, gh), xl, gh), xh, gl)))
    return bf16_bytes(np.concatenate(out))


def norm_rope_model(x, w, cs, sn):
    """x, w [128], cs, sn [64] (bf16 values) -> y [128]: norm_rope with the device's rounding"""
    f = np.float32
    ss = np.zeros(16, f)
    for kk in range(8):
        ss = A.hw_mac(ss, x[16 * kk : 16 * kk + 16], x[16 * kk : 16 * kk + 16])
    for n in (8, 4, 2, 1):
        ss = Q.hw_add(ss[:n], ss[n : 2 * n])
    m = (np.float32(ss[0]) * np.float32(2.0**-7)).astype(f)
    xe = Q.hw_add(np.array([m], f), np.array([EPS], np.uint32).view(f))
    d = A.invsqrt_model(xe)
    dh = A.bf(d)
    dl = A.bf(Q.hw_add(d, -dh))
    wx = A.hw_mul(x, w)
    hi = A.bf(wx)
    lo = A.bf(A.hw_mac(wx, hi, f(1), -1.0))
    o = A.hw_mac(A.hw_mac(A.hw_mul(hi, dh), lo, dh), hi, dl)
    nn = A.bf(o)
    a, bb = nn[:64], nn[64:]
    lo2 = A.hw_mac(A.hw_mul(a, cs), bb, sn, -1.0)
    hi2 = A.hw_mac(A.hw_mul(a, sn), bb, cs)
    return np.concatenate([A.bf(lo2), A.bf(hi2)])


def tiles64_model(x):
    """64 bf16 tiles [64][64] -> 64 bfp16 tiles of 72 bytes"""
    return np.concatenate(
        [K.x_tiles_model(h) for h in np.asarray(x, np.uint16).reshape(2, 2048)]
    )


def xpart_model(hm, xt, plan, p):
    n = 2 if p == 2 else 3
    for m in range(4):
        d = hm[m * HMSG :]
        d[:4] = plan[:4]
        d[HDR : HDR + n * CHUNK] = xt[p * 3 * CHUNK : (p * 3 + n) * CHUNK]


def lgblock_model(x, w, lg, cb):
    xv = bytes_bf16(x[cb * 256 : cb * 256 + 256]).reshape(2, 8, 8)
    wv = bytes_bf16(w).reshape(2, 16, 8, 8)
    lg = lg.reshape(16, 8, 8)
    for g in range(16):
        acc = lg[g]
        for ct in range(2):
            for kk in range(8):
                a = np.repeat(xv[ct][:, kk][:, None], 8, axis=1)
                b = np.repeat(wv[ct, g, kk][None, :], 8, axis=0)
                acc = A.hw_mac(acc, a, b)
        lg[g] = acc


def model(f, b, sc=()):
    """f on the buffers b (name -> uint8 arrays, changed in place), scalars sc"""
    if f == "fd_header":
        t = sc[0]
        for m in range(4):
            b["hm"][m * HMSG + 64 : m * HMSG + 192] = b["plan"][
                320 + 128 * t : 448 + 128 * t
            ]
    elif f == "fd_copy":
        b["tk"][: sc[0]] = b["plan"][: sc[0]]
    elif f == "fd_scatter":
        s_ = sc[0]
        for c in range(4):
            for r in range(4):
                d = c * HMSG + HDR + (s_ // 2) * CHUNK + ((s_ % 2) * 16 + r * 4) * 72
                b["hm"][d : d + 288] = b["rnd"][(c * 4 + r) * 512 :][:288]
    elif f == "fd_turns":
        b["cnt"][:4] = b["plan"][:4]
    elif f == "fd_xpart":
        xpart_model(b["hm"], b["xt"], b["pl"], sc[0])
    elif f == "fd_xpart2":
        xpart_model(b["hm"], b["plan"][PLAN_B:], b["plan"], sc[0])
    elif f in ("x2_tiles", "px_tiles"):
        at = (PLAN_B if f == "px_tiles" else 0) + sc[0] * 64 * 72
        b["xt" if f == "x2_tiles" else "plan"][at : at + 64 * 72] = tiles64_model(
            b["x"].view(np.uint16)
        )
    elif f == "lg_zero":
        b["lg"][:] = 0
    elif f == "lg_block":
        lgblock_model(b["x"], b["wr"], f32(b["lg"]), sc[0])
    elif f == "res_in2":
        kk, ph, lay = sc
        if kk < HSTG:
            if lay == 0:
                b["hres"][kk * 1024 : kk * 1024 + 1024] = b["stg"]
        else:
            b["wn"][(kk - HSTG) * 1024 : (kk - HSTG + 1) * 1024] = b["stg"]
    elif f == "res_counts":
        ph = sc[0]
        n = b["cnt"].view(np.int32)
        n[0] = HSTG + 8 if ph == 0 else 0
        n[1] = 0 if ph == 0 else (4 if ph == 1 else 16)
        n[2] = 0 if ph == 2 else 4
    elif f in ("res_moe", "res_o", "res_add"):
        moe = f == "res_moe" or (f == "res_add" and sc[2] == 2)
        kk, c = sc[0], sc[1]
        h = f32(b["hres"]).reshape(256, 32)
        rnd = bytes_bf16(b["rnd"])
        for u in range(16 if moe else 64):
            a = h[(16 if moe else 64) * kk + u]
            for col in range(4 if moe else 1):
                at = (col * 2048 + 128 * u + 64 * c) // 2
                a = Q.hw_add(a, rnd[at : at + 32])
            h[(16 if moe else 64) * kk + u] = a
    elif f in ("qk_raw", "fr_v"):
        dst = b["qs" if f == "qk_raw" else "kv"]
        for t in range(8):
            for c in range(4):
                for r in range(4):
                    if f == "qk_raw":
                        at = 2048 * t + 256 * (4 * sc[0] + c) + 64 * r
                    else:
                        at = 8192 + 1024 * t + 256 * c + 64 * r
                    dst[at : at + 64] = b["rnd"][512 * (4 * c + r) + 64 * t :][:64]
    elif f == "pv_fin2":
        y = f32(b["yu"]).reshape(8, YT)
        v = (np.float32(1) / y[:, 1024 : 1024 + 64 : 8]).astype(np.float32)  # [t][h]
        ih = A.bf(v).reshape(8, 8)
        il = A.bf(Q.hw_add(v, -ih)).reshape(8, 8)
        out = []
        for h in range(8):
            vh, vl = np.repeat(ih[:, h], 8), np.repeat(il[:, h], 8)
            for d in range(16):
                g = y[:, d * 64 + h * 8 : d * 64 + h * 8 + 8].reshape(-1)
                hi = A.bf(g)
                lo = A.bf(A.hw_mac(g, hi, np.float32(1), -1.0))
                n = A.hw_mac(A.hw_mac(A.hw_mul(hi, vh), lo, vh), hi, vl)
                e, m = sm_gen.bfp16_blocks(n)
                out.append(A.tile_bytes(e, m))
        b["ot"][:] = np.concatenate(out)
    elif f == "qk_step" and sc[0] > 0:
        qkblk_model(b["qb"], b["kbk"], b["mrow"], b["srow"], sc[0] - 1, *sc[1:])
    elif f == "qk_step":
        rw = bytes_bf16(b["kbk"])
        qs = bytes_bf16(b["qs"]).reshape(8, 8, 128)
        scale = bytes_bf16(np.array([0x3DB5], np.uint16).view(np.uint8))[0]
        out = []
        for t in range(8):
            y = np.stack(
                [
                    A.bf(
                        A.hw_mul(
                            norm_rope_model(
                                qs[t, h],
                                rw[1024:1152],
                                rw[64 * t : 64 * t + 64],
                                rw[512 + 64 * t : 576 + 64 * t],
                            ),
                            scale,
                        )
                    )
                    for h in range(8)
                ]
            )
            for d in range(16):
                tile = y[:, 8 * d : 8 * d + 8].reshape(-1)
                e, m = sm_gen.bfp16_blocks(tile)
                out.append(A.tile_bytes(e, m))
        b["qb"][:] = np.concatenate(out)
    elif f == "plan_make":
        b["plan"][: 4 * PM_WORDS] = planmake_model(b["lg"], *sc)
    elif f == "res_xn":
        b["xsn"][:] = resxn_model(b["hres"], b["wn"], *sc)
    elif f in ("pv_blk", "pv_step"):
        blk = sc[0] - (f == "pv_step")
        if f == "pv_blk" or sc[0] > 0:
            pvblk_model(b["srow"], b["kbk"], b["yu"], blk, *sc[1:])
    elif f == "qk_blk":
        qkblk_model(b["qb"], b["kbk"], b["mrow"], b["srow"], *sc)
    elif f == "fr_k":
        rw = bytes_bf16(b["rw"])
        rnd = bytes_bf16(b["rnd"])
        kv = b["kv"]
        for t in range(8):
            for c in range(4):
                x = np.concatenate(
                    [rnd[(512 * (4 * c + r) + 64 * t) // 2 :][:32] for r in range(4)]
                )
                y = norm_rope_model(
                    x,
                    rw[1152:1280],
                    rw[64 * t : 64 * t + 64],
                    rw[512 + 64 * t : 576 + 64 * t],
                )
                kv[1024 * t + 256 * c : 1024 * t + 256 * c + 256] = bf16_bytes(y)
    elif f == "pv_zero":
        b["yu"][:] = 0
    elif f == "slot_set":
        b["cnt"].view(np.int32)[0] = sc[0]
    elif f == "moe_scores":

        f32(b["sc"])[:8] = f32(b["msg"])[16 + 8 * sc[0] : 24 + 8 * sc[0]]
    elif f in ("moe_zero", "moe_clear"):
        f32(b["acc" if f == "moe_zero" else "moe"])[: sc[0]] = 0
    elif f in ("moe_block", "moe_block_h", "block_o", "ab_block"):
        src = "xb" if f in ("block_o", "ab_block") else "msg"
        dst = "moe" if f == "block_o" else "acc"
        cb, a, off = (tuple(sc) + (0, 0))[:3]
        at = off + cb * CHUNK
        acc = f32(b[dst])[256 * a : 256 * a + 256]
        acc[:] = K.tiles_model(b[src][at : at + K.XB], b["w"], acc)
    elif f == "moe_glu":
        b["y"][PAY : PAY + 4 * 72] = glu_model(f32(b["acc"])[:512])
    elif f == "moe_acc":
        acc_model(f32(b["moe"]), f32(b["acc"]), f32(b["sc"]), sc[0])
    elif f == "moe_out":
        b["y"][PAY : PAY + 512] = bf16_bytes(
            f32(b["moe"])[256 * sc[0] : 256 * sc[0] + 256]
        )
    elif f == "mx_part":
        p = sc[0]
        n = 2 if p == 2 else 3
        b["cnt"].view(np.int32)[0] = b["msg"].view(np.int32)[0]
        b["xb"][p * 3 * CHUNK : (p * 3 + n) * CHUNK] = b["msg"][HDR : HDR + n * CHUNK]
    elif f == "ab_zero":
        f32(b["acc"])[:256] = 0
    elif f == "ab_flush":
        b["y"][PAY : PAY + 512] = K.flush_model(f32(b["acc"])[:256])


def inputs(rng, f):
    b = {n: rng.integers(0, 256, m, dtype=np.uint8) for n, m in BUFS.items()}
    b["x"][:] = bf16_bytes(rng.standard_normal(4096))
    b["wr"][:] = bf16_bytes(rng.standard_normal(2048) * 0.05)
    f32(b["lg"])[:] = rng.standard_normal(1024)
    if (
        f == "plan_make"
    ):  # rows [tile][row][8]: ties, a wide spread, all equal, all negative
        lr = f32(b["lg"]).reshape(16, 8, 8)
        lr[:, 2:4] = np.round(lr[:, 2:4] * 2) / 2
        lr[:, 4] *= 40
        lr[:, 5] = 1.5
        lr[:, 6] = -np.abs(lr[:, 6]) - 1
    f32(b["hres"])[:] = rng.standard_normal(8192) * 4
    b["wn"][:] = bf16_bytes(rng.standard_normal(4096) * 0.5 + 1)
    b["rw"][:] = bf16_bytes(rng.standard_normal(2048) * 0.5)
    b["qs"][:] = bf16_bytes(rng.standard_normal(8192) * 2)
    b["kbk"][:] = bf16_bytes(rng.standard_normal(2048))
    b["qb"][:] = np.concatenate(
        [
            K.x_tiles_model(bf16_bytes(rng.standard_normal(2048)).view(np.uint16))
            for _ in range(4)
        ]
    )
    sr = b["srow"].reshape(8, 320)
    sr[:, :256] = bf16_bytes(rng.uniform(0, 1, 1024)).reshape(8, 256)
    sr[:, 256:288] = (
        np.where(rng.uniform(0, 1, (8, 8)) < 0.7, 1.0, rng.uniform(0.01, 1, (8, 8)))
        .astype(np.float32)
        .view(np.uint8)
    )
    mr = b["mrow"].view(np.uint16).reshape(8, 16)
    mr[:] = bf16_bytes(rng.standard_normal(128) * 4).view(np.uint16).reshape(8, 16)
    yu = f32(b["yu"]).reshape(8, YT)
    yu[:] = rng.standard_normal((8, YT)) * 2
    yu[:, 1024:1088] = rng.uniform(0.5, 30, (8, 64))
    b["rnd"][:] = bf16_bytes(rng.standard_normal(4096))
    f32(b["acc"])[:] = rng.standard_normal(512) * 3
    f32(b["moe"])[:] = rng.standard_normal(4096)
    f32(b["sc"])[:] = rng.uniform(0.01, 0.5, 16)
    f32(b["msg"])[16:48] = rng.uniform(0.01, 0.5, 32)
    b["w"][K.S_AT : K.BB] = bf16_bytes(rng.standard_normal(64) * 0.01)
    tiles = np.concatenate(
        [
            K.x_tiles_model(bf16_bytes(rng.standard_normal(2048)).view(np.uint16))
            for _ in range(8)
        ]
    )
    b["xb"][:] = tiles
    b["msg"][HDR:] = tiles[: 3 * CHUNK]
    return b


CASES = [  # (function, scalars)
    ("moe_scores", (0,)),
    ("moe_scores", (3,)),
    ("moe_zero", (512,)),
    ("moe_zero", (256,)),
    ("moe_clear", (4096,)),
    ("moe_block", (1, 1, HDR)),
    ("moe_block_h", (2, 0, HDR)),
    ("block_o", (5, 3, 0)),
    ("ab_block", (7,)),
    ("moe_glu", ()),
    ("moe_acc", (0,)),
    ("moe_acc", (9,)),
    ("moe_out", (3,)),
    ("mx_part", (0,)),
    ("mx_part", (2,)),
    ("ab_zero", ()),
    ("ab_flush", ()),
    ("fd_header", (0,)),
    ("fd_header", (5,)),
    ("fd_copy", (320,)),
    ("fd_scatter", (0,)),
    ("fd_scatter", (5,)),
    ("fd_turns", ()),
    ("fd_xpart", (0,)),
    ("fd_xpart", (2,)),
    ("fd_xpart2", (1,)),
    ("fd_xpart2", (2,)),
    ("x2_tiles", (0,)),
    ("x2_tiles", (3,)),
    ("px_tiles", (2,)),
    ("lg_zero", ()),
    ("lg_block", (0,)),
    ("lg_block", (31,)),
    ("slot_set", (7,)),
    ("res_in2", (3, 0, 0)),
    ("res_in2", (3, 0, 1)),
    ("res_in2", (33, 0, 1)),
    ("res_in2", (39, 0, 0)),
    ("res_counts", (0,)),
    ("res_counts", (1,)),
    ("res_counts", (2,)),
    ("res_moe", (3, 1)),
    ("res_moe", (15, 0)),
    ("res_o", (0, 1)),
    ("res_o", (3, 0)),
    ("res_add", (2, 1, 2)),
    ("res_add", (1, 0, 1)),
    ("qk_raw", (0,)),
    ("qk_raw", (1,)),
    ("fr_v", ()),
    ("pv_zero", ()),
    ("pv_fin2", ()),
    ("fr_k", ()),
    ("qk_step", (0, 100, 1)),
    ("qk_step", (3, 60, 1)),
    ("qk_step", (2, 40, 0)),
    ("qk_step", (7, 30, 1)),
    ("qk_blk", (0, 5, 1)),
    ("qk_blk", (3, 60, 1)),
    ("qk_blk", (2, 40, 1)),
    ("qk_blk", (1, 20, 0)),
    ("qk_blk", (5, 30, 1)),
    ("pv_blk", (0, 5, 1)),
    ("pv_blk", (3, 60, 1)),
    ("pv_blk", (2, 40, 1)),
    ("pv_blk", (1, 20, 0)),
    ("pv_blk", (0, 20, 1)),
    ("pv_blk", (5, 30, 1)),
    ("pv_step", (0, 30, 1)),
    ("plan_make", (0, 0)),
    ("plan_make", (64, 3)),
    ("res_xn", (0, 0)),
    ("res_xn", (3, 1)),
    ("res_xn", (1, 1)),
    ("pv_step", (3, 40, 1)),
]


def place(names):
    """each buffer at the next 1 KB past the last"""
    at, a = {}, 0x1000
    for n in names:
        at[n] = a
        a = (a + BUFS[n] + 1023) // 1024 * 1024
    return at


def sim(f, b, sc=()):
    mem = np.zeros(1 << 17, np.uint8)
    AT = place(USE[f].split())
    for n, a in AT.items():
        mem[a : a + BUFS[n]] = b[n]
    tab = P.SIM_SYM[".Lpl_exp2"]
    assert all(a + BUFS[n] <= tab for n, a in AT.items())
    mem[tab:][: 4 * 257] = np.array(P.EXP2_Q27, np.uint32).view(np.uint8)
    mem[P.SIM_SYM[".Lpl_idx"] :][:128] = np.arange(32, dtype=np.uint32).view(np.uint8)
    regs = {"p%d" % i: AT[n] for i, n in enumerate(USE[f].split())}
    regs.update({"r%d" % i: int(v) for i, v in enumerate(sc)})
    s = Lb8Sim(mem, dict(regs, sp=0x1FE00))
    g = f
    while True:
        for line in ARGS[g][1]:
            K._derive(s, line)
        if not A.run_items(s, items_of(g)) or g not in TAIL:
            break
        g = TAIL[g]
    return {n: mem[a : a + BUFS[n]].copy() for n, a in AT.items()}


def sim_all(seed=0):
    bad = []
    rng = np.random.default_rng(seed)
    for f, sc in CASES:
        b = inputs(rng, f)
        want = {n: v.copy() for n, v in b.items()}
        model(f, want, sc)
        got = sim(f, b, sc)
        diff = [
            n
            for n in got
            if n not in ("sp", "kf", "vf") and not np.array_equal(got[n], want[n])
        ]
        if diff:
            bad.append((f, sc, diff))
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--object", default=None, help="write DIR/layers_b8.o")
    a = ap.parse_args()
    if a.sim:
        bad = sim_all()
        print("sim", "OK" if not bad else bad)
        if bad:
            sys.exit(1)
    if a.object:
        print(kernel_object(a.object))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""G2 generator (SPEC2): bf16 A x bf16 B, converted in the kernel to bfp16ebs8 exactly as aie_api's
AIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16 does (bf16 -> fp32 in an accumulator, vconv.bfp16ebs8.fp32 with crRnd =
conv_even), fp32 accumulation, drop-in symbols for mlir-air.

Cases (all layouts are mlir-air's blocked layouts, 8x8 blocks row-major):
  mm    : case 1, bf16_in_fp32_out/mm_aie2p.cc: A [K/8][M/8] blocks [m0][k0], B [N/8][Kpad/8] blocks [k0][n0],
          C f32 [N/8][M/8], accumulate.  op_has_no_registered_library_name<SUFFIX>(bf16 *a, bf16 *b, float *c)
  fa_ab : case 2, flash attention matmul_a_b_bf16: A as above, B [K/8][N/8] blocks [n0][k0] (no transpose needed),
          C bf16 [N/8][M/8], accumulate.  matmul_a_b_bf16(bf16 *a, bf16 *b, bf16 *c)
  fa_gb : flash attention matmul_g_b_bf16: B as in mm, C bf16.  matmul_g_b_bf16(...)
B blocks [k0][n0] are transposed with two vshuffle (modes 52, 53 on the two 64 B halves) before conversion, as the
reference does; the block's two halves then become the low/high fp32 halves of the staging accumulator.

Schedule: 2x2 blocks of 8x8 C tiles (one accumulator dm0..dm3 per tile), staging accumulator dm4 for every
conversion. If 2*k/8 <= 8 the converted B tiles of a column pair stay resident in ex0..ex7 while all row pairs of that
column are computed (B converted once per call); A tiles are converted per block (m1=0 via vlda.conv, m1=1 via vldb +
vconv.fp32.bf16 to balance the two load units). Otherwise both are converted per block. All blocks of a column form one
list-scheduled segment (ASAP with operand cycles and functional-unit stages from amd/AIE2PGenSchedule.td), C pointer
pairs alternate between blocks; a jnz loop runs over column pairs. Simulated by sim3.py before emission (--sim).
"""

import argparse
import re
import sys

sys.path.insert(0, __import__("os").path.dirname(__file__))
from g2_helpers import f32acc_helpers_ll, helpers_ll  # noqa: E402


def fmt(bd):
    """one bundle: the slot texts in the assembler's slot order"""
    order = ("lda", "ldb", "st", "alu", "mv", "lng", "vec")
    parts = [bd[s] for s in order if s in bd]
    return "; ".join(parts) if parts else "nop"


# functional-unit stages (RULES.md R23)
RES = {
    "conv_ld": [
        ("AGI", 0),
        ("DMADA", 1),
        ("DMWM", 6),
    ],  # vlda.conv.fp32.bf16 / vlda bm  (8535, 8721)
    "vldb_x": [("QEYWB", 6)],  # vldb x (II_VLDB_dmx_ldb_x_idx_imm)
    "cvt_mv": [("DMWM", 1)],  # vconv.fp32.bf16 x->cm (II_VCONV_fp32_bf16_mv_ups_xbf)
    "shuf": [("LRM", 0)],  # vshuffle x (II_VSHUFFLE_vec_shuffle_x)
    "cvt_bfp": [
        ("CRRND", 1),
        ("QEYWA", 3),
    ],  # vconv.bfp16ebs8.fp32 (II_VCONV_bfp16ebs8_fp32)
    "st_conv": [("CRRND", 0), ("DMXWRS", 1), ("DMADS", 1)],  # vst.conv.bf16.fp32 (9690)
    "st_bm": [("DMXWRS", 1), ("DMADS", 1)],  # vst bm (9903)
    "padda": [("AGI", 0)],
}


class Cfg2:
    def __init__(
        self, m, k, n, case="mm", kpad=None, suffix="", name=None, half=None, ctype=None
    ):
        assert (
            m % 16 == 0 and n % 16 == 0 and k % 8 == 0
        ), "m, n multiples of 16, k of 8"
        self.m, self.k, self.n, self.case = m, k, n, case
        self.M8, self.K8, self.N8 = m // 8, k // 8, n // 8
        self.Kp8 = (kpad or k) // 8
        self.ctype = ctype or ("f32" if case == "mm" else "bf16")
        assert ctype is None or case in (
            "qkvb",
            "qkvq",
        ), "--ctype only for the gemm_stripe cases qkvb / qkvq"
        self.esz = 4 if self.ctype == "f32" else 2
        self.b_shuffled = case in ("mm", "fa_gb")
        self.resident = 2 * self.K8 <= 8
        self.suffix = suffix
        self.name = (
            name
            or {
                "mm": "op_has_no_registered_library_name" + suffix,
                "fa_ab": "matmul_a_b_bf16",
                "fa_gb": "matmul_g_b_bf16",
                "qkv": "gemm_stripe",
                "qkvb": "gemm_stripe",
                "qkvq": "gemm_stripe",
            }[case]
        )
        # case qkvb (S2b): qkv with B already bfp16 (72 B blocks, same [n2][k1][n1][n0][k0] order): only A is
        # converted; A of a row pair stays resident in ex0..ex7 while B streams through the lf1 fifo
        # case qkvq (F32): A also bfp16 ([m2][k1][m1][m0][k0], 72 B blocks); A streams through lf0 per block
        self.bq = case in ("qkvb", "qkvq")
        self.aq = case == "qkvq"
        if self.aq:
            self.resident = False
        elif self.bq:
            assert (
                self.K8 <= 8
            ), "qkvb: A rows resident need k <= 64 (row1 strategy), k <= 32 for row pairs"
            assert (
                9 * self.K8 * (self.N8 // 2)
            ) % 4 == 0, "qkvb: B stream (144 B per k step and column pair) must end 64 B aligned"
        # case qkv: our 32-core GEMM's gemm_stripe ABI, SPEC.md section 1 layouts with bf16 8x8 blocks (128 B):
        # A strip [m2][k1][m1][8][8], B [n2][k1][n1][8][8] ([n0][k0] blocks), C halves c0 / c0 + half elements
        self.half = half
        self.fl = "acc"  # F32c (qkvq f32): 'first' = overwrite (C = A B), 'last' = accumulate + bf16 in place
        self.cmode = "acc"
        self.ptr = "restore"


class Lay2:
    def __init__(self, cfg, abase, bbase, cbase):
        self.cfg, self.K8, self.b_shuffled = cfg, cfg.K8, cfg.b_shuffled
        self.mode = {"acc": "acc", "first": "over", "last": "last"}[
            getattr(cfg, "fl", "acc")
        ]
        self.ab, self.bb, self.cb = abase, bbase, cbase
        self.opnd_chunks = {}
        self.bq_tiles = {}
        for mt in range(cfg.M8):
            for kt in range(cfg.K8):
                if cfg.case == "qkvq":
                    self.bq_tiles[abase + self.a_off(mt, kt)] = ("A", mt, kt)
                    continue
                for h in range(2):
                    self.opnd_chunks[abase + self.a_off(mt, kt) + 64 * h] = (
                        "Abf",
                        mt,
                        kt,
                        h,
                    )
        for nt in range(cfg.N8):
            for kt in range(cfg.K8):
                if cfg.case in ("qkvb", "qkvq"):
                    self.bq_tiles[bbase + self.b_off(nt, kt)] = ("B", nt, kt)
                    continue
                for h in range(2):
                    self.opnd_chunks[bbase + self.b_off(nt, kt) + 64 * h] = (
                        "Bbf",
                        nt,
                        kt,
                        h,
                    )
        self.c_chunks = {}
        for mt in range(cfg.M8):
            for nt in range(cfg.N8):
                base = cbase + self.c_off(mt, nt) * cfg.esz
                for i in range(cfg.esz):
                    qs = (2 * i, 2 * i + 1) if cfg.esz == 2 else (i,)
                    self.c_chunks[base + 64 * i] = ((mt, nt), qs)

    def a_off(self, mt, kt):
        if self.cfg.case == "qkvq":
            return ((mt // 2 * self.cfg.K8 + kt) * 2 + mt % 2) * 72
        if self.cfg.case in ("qkv", "qkvb"):
            return ((mt // 2 * self.cfg.K8 + kt) * 2 + mt % 2) * 128
        return (kt * self.cfg.M8 + mt) * 128

    def b_off(self, nt, kt):
        c = self.cfg
        if c.case == "qkv":
            return ((nt // 2 * c.K8 + kt) * 2 + nt % 2) * 128
        if c.case in ("qkvb", "qkvq"):
            return ((nt // 2 * c.K8 + kt) * 2 + nt % 2) * 72
        return (nt * c.Kp8 + kt) * 128 if c.b_shuffled else (kt * c.N8 + nt) * 128

    def c_off(self, mt, nt):
        c = self.cfg
        if c.case in ("qkv", "qkvb", "qkvq"):
            return (
                (mt % 2) * c.half
                + ((mt // 2) * (c.N8 // 2) + nt // 2) * 128
                + (nt % 2) * 64
            )
        return (nt * self.cfg.M8 + mt) * 64

    def a_tile(self, addr):
        return self.bq_tiles.get(addr) if self.cfg.case == "qkvq" else None

    def b_tile(self, addr):
        return self.bq_tiles.get(addr)


def canon(r):
    m = re.match(r"e?x(\d+)$", r)
    return "v" + m.group(1) if m else r


class Seg:
    """list scheduler: program order, RAW/WAR/WAW with operand cycles, slots, functional-unit stages."""

    def __init__(self):
        self.ops = []

    def add(self, slots, text, reads=(), writes=(), res=()):
        self.ops.append(
            dict(
                slots=slots,
                text=text,
                reads=[(canon(r), o) for r, o in reads],
                writes=[(canon(r), o) for r, o in writes],
                res=list(res),
            )
        )

    def schedule(self, loop=None):
        """DAG list scheduling: dependences from program order (RAW / WAR / WAW with operand cycles), ops placed in
        order of decreasing height (longest latency path to the end), each at its earliest feasible cycle (slots and
        functional-unit stages free)."""
        ops = self.ops
        n = len(ops)
        preds = [[] for _ in range(n)]
        succs = [[] for _ in range(n)]
        lastw, readers = {}, {}
        for i, op in enumerate(ops):
            for r, ro in op["reads"]:
                if r in lastw:
                    j, wo = lastw[r]
                    preds[i].append((j, wo - ro))
            for r, wo in op["writes"]:
                for j, ro in readers.get(r, []):
                    preds[i].append((j, ro - wo + 1 + 2 * slack(r)))
                if r in lastw:
                    j, wo2 = lastw[r]
                    preds[i].append((j, wo2 - wo + 1 + 2 * slack(r)))
            for r, ro in op["reads"]:
                readers.setdefault(r, []).append((i, ro))
            for r, wo in op["writes"]:
                lastw[r] = (i, wo)
                readers[r] = []
        for i in range(n):
            for j, lat in preds[i]:
                succs[j].append((i, lat))
        # a store's memory write completes ~5 cycles after issue; a kernel's final segment need not wait for it (the
        # next access to C is in the next call, after ret / call / setup: > 10 cycles) -> notail
        sw = 1 if getattr(self, "notail", False) else 5
        own = [
            max(
                [
                    wo
                    for _, wo in op["writes"]
                    if not op["text"].startswith("vst") or not str(_).startswith("mem")
                ]
                + [sw if op["text"].startswith("vst") else 1]
            )
            for op in ops
        ]
        height = [0] * n
        for i in range(n - 1, -1, -1):
            height[i] = max([own[i]] + [max(lat, 0) + height[k] for k, lat in succs[i]])
        npred = [len(set(j for j, _ in preds[i])) for i in range(n)]
        import heapq

        height = [
            h + op.get("bias", 0) for h, op in zip(height, ops)
        ]  # priority tweaks (stagger)
        ready = [(-height[i], i) for i in range(n) if npred[i] == 0]
        heapq.heapify(ready)
        times = [None] * n
        used, rused = {}, set()
        done_preds = [set() for _ in range(n)]
        while ready:
            _, i = heapq.heappop(ready)
            op = ops[i]
            t = max([0] + [times[j] + lat for j, lat in preds[i]])
            while True:
                sl = [s for s in op["slots"] if self._free(used, t, s)]
                if sl and all((t + st, rn) not in rused for rn, st in op["res"]):
                    break
                t += 1
            self._take(used, t, sl[0], op["text"])
            for rn, st in op["res"]:
                rused.add((t + st, rn))
            times[i] = t
            for k, _ in succs[i]:
                if i not in done_preds[k]:
                    done_preds[k].add(i)
                    if len(done_preds[k]) == npred[k]:
                        heapq.heappush(ready, (-height[k], k))
        end = max(times[i] + own[i] for i in range(n)) if n else 0
        L = end
        if loop:
            cnt, lab = loop
            while True:
                L = max(L, 7)
                jt = L - 6
                dts = [t for t in range(0, jt) if self._free(used, t, "alu")]
                if self._free(used, jt, "lng") and dts:
                    break
                L += 1
            self._take(used, max(dts), "alu", "add %s, %s, #-1" % (cnt, cnt))
            self._take(used, jt, "lng", "jnz %s, #%s" % (cnt, lab))
        bundles = [dict() for _ in range(L)]
        for (t, s), x in used.items():
            if x != "LNG":
                bundles[t][s] = x
        return bundles

    @staticmethod
    def _free(used, t, s):
        if s == "lng":
            return (t, "alu") not in used and (t, "mv") not in used
        return (t, s) not in used

    @staticmethod
    def _take(used, t, s, x):
        if s == "lng":
            used[(t, "alu")] = "LNG"
            used[(t, "mv")] = "LNG"
            used[(t, "lng")] = x
        else:
            used[(t, s)] = x


LVLDB = 7  # vldb x result latency for x consumers (RULES R25)
LSHUF = 1  # vshuffle -> MV_Bypass consumer: forwarded at +1 (RULES R25)
SHRD = 0  # shuffle operand read offset (experiment)
VCRD = 0  # vconv.bfp16 source read offset (experiment)
SLACK = 0  # extra WAR/WAW margin (cycles) on both sides
SLACK_RE = ".*"


def slack(r):
    return SLACK if re.match(SLACK_RE + "$", r) else 0


LCVT = 2  # vconv.fp32.bf16 x->cm result latency (RULES R25)
Q4 = [("q4_%d" % q, 7) for q in range(4)]


class Gen2:
    CSETS = (("p2", "p3"), ("p4", "p5"))
    PTRS = ("p0", "p1", "p6", "p2", "p3", "p4", "p5", "p7")

    def __init__(self, cfg, cols=0, strat=None):
        self.cfg = cfg
        self.cols = cols
        self.strat = strat or default_strats(cfg)[0]
        self.xrot = 0
        self.lay = Lay2(cfg, 0, 0, 0)
        self.ptr = {p: 0 for p in self.PTRS}
        self.mregs = {}
        self.lines = []
        self.nlab = 0
        self.a_rot = 0

    def mreg(self, d):
        if d not in self.mregs:
            assert len(self.mregs) < 8, "out of modifier registers"
            self.mregs[d] = "m%d" % len(self.mregs)
        return self.mregs[d]

    def move(self, seg, p, target):
        d = target - self.ptr[p]
        if d:
            if (
                -512 <= d < 512 and d % 32 == 0
            ):  # paddb immediate range (probe work/probe/p7.s)
                seg.add(("ldb",), "paddb [%s], #%d" % (p, d), [(p, 0)], [(p, 1)])
            else:
                mr = self.mreg(d)
                seg.add(
                    ("ldb", "st"),
                    "padd? [%s], %s" % (p, mr),
                    [(p, 0), (mr, 0)],
                    [(p, 1)],
                )
            self.ptr[p] = target

    # ---------------- register plan
    def exA(self, m1, kt):
        if self.cfg.resident or self.strat.get(
            "row1"
        ):  # rotate over ex8..ex10 (x11 stages the vldb path); set per block in add_block
            return self.a_ex[(kt, m1)]
        if self.strat.get("ex") == "single":
            return "ex%d" % m1
        return "ex%d" % (
            4 * (kt % 2) + m1
        )  # 'double' and 'bsingle' (A double-buffered, ex0/1/4/5)

    def exB(self, n1, kt):
        if self.cfg.resident:
            return "ex%d" % (n1 * self.cfg.K8 + kt)
        if self.strat.get("ex") in ("single", "bsingle"):
            return "ex%d" % (2 + n1)
        return "ex%d" % (4 * (kt % 2) + 2 + n1)

    def conv_vmul(self, seg, p, off, ex, transpose):
        """bf16 block -> fp32 in dm4 with one vmul.f by a broadcast 1.0 (y5 = x10:x11, cfg r18 = 60), as aie_api's
        emulation does for B; the accumulator file is written by the vector unit, not the DM_WM load port (RULES R28).
        transpose: the two halves are shuffled (modes 52/53) into y3 = x6:x7 first."""
        seg.add(
            ("ldb",),
            "vldb x8, [%s, #%d]" % (p, off),
            [(p, 0)],
            [("x8", LVLDB)],
            RES["vldb_x"],
        )
        seg.add(
            ("ldb",),
            "vldb x9, [%s, #%d]" % (p, off + 64),
            [(p, 0)],
            [("x9", LVLDB)],
            RES["vldb_x"],
        )
        if transpose:
            seg.add(
                ("mv",),
                "vshuffle x6, x8, x9, r15",
                [("x8", 0), ("x9", 0), ("r15", 0)],
                [("x6", 1)],
                RES["shuf"],
            )
            seg.add(
                ("mv",),
                "vshuffle x7, x8, x9, r16",
                [("x8", 0), ("x9", 0), ("r16", 0)],
                [("x7", 1)],
                RES["shuf"],
            )
            y = [("x6", -1), ("x7", -1), ("x6", 0), ("x7", 0)]
            yn = "y3"
        else:
            y = [("x8", 0), ("x9", 0)]
            yn = "y4"
        seg.add(
            ("vec",),
            "vmul.f dm4, %s, y5, r18" % yn,
            y + [("x10", 0), ("x11", 0), ("r18", 0)],
            [("q4_%d" % q, 6) for q in range(4)],
        )
        seg.add(
            ("st",),
            "vconv.bfp16ebs8.fp32 %s, dm4" % ex,
            [("q4_%d" % q, VCRD) for q in range(4)] + [("crrnd", 0)],
            [(ex, 4)],
            RES["cvt_bfp"],
        )

    # ---------------- conversions (staging dm4)
    def ld(self, seg, slot, mnem, dst, p, off, writes, res, post=None):
        """one 64 B load at p+off; post = pointer increment after the access (then off must be 0)"""
        if post is None:
            seg.add(
                (slot,), "%s %s, [%s, #%d]" % (mnem, dst, p, off), [(p, 0)], writes, res
            )
            return
        assert off == 0
        if -512 <= post <= 448 and post % 64 == 0:
            seg.add(
                (slot,),
                "%s %s, [%s], #%d" % (mnem, dst, p, post),
                [(p, 0)],
                writes + [(p, 1)],
                res,
            )
        else:
            mr = self.mreg(post)
            seg.add(
                (slot,),
                "%s %s, [%s], %s" % (mnem, dst, p, mr),
                [(p, 0), (mr, 0)],
                writes + [(p, 1)],
                res,
            )

    def vconv_bfp(self, seg, ex):
        seg.add(
            ("st",),
            "vconv.bfp16ebs8.fp32 %s, dm4" % ex,
            [("q4_%d" % q, VCRD) for q in range(4)] + [("crrnd", 0)],
            [(ex, 4)],
            RES["cvt_bfp"],
        )

    def conv_direct(self, seg, p, off, ex, via_x=None, split=None, post=None):
        """bf16 [r][k] block at p+off -> bfp16 ex (no transpose). via_x: x regs to load both halves through the B
        load unit; split: x reg for the high half (low half by vlda.conv). The low half is loaded last (it may carry
        the pointer post-increment)."""
        if split is not None:
            if post is None:  # G2 order: low half first
                self.ld(
                    seg,
                    "lda",
                    "vlda.conv.fp32.bf16",
                    "cml4",
                    p,
                    off,
                    Q4[:2],
                    RES["conv_ld"],
                )
            self.ld(
                seg, "ldb", "vldb", split, p, off + 64, [(split, LVLDB)], RES["vldb_x"]
            )
            seg.add(
                ("mv",),
                "vconv.fp32.bf16 cmh4, %s" % split,
                [(split, 0)],
                [("q4_2", LCVT), ("q4_3", LCVT)],
                RES["cvt_mv"],
            )
            if post is not None:
                self.ld(
                    seg,
                    "lda",
                    "vlda.conv.fp32.bf16",
                    "cml4",
                    p,
                    off,
                    Q4[:2],
                    RES["conv_ld"],
                    post,
                )
        elif via_x is None:
            if post is None:
                self.ld(
                    seg,
                    "lda",
                    "vlda.conv.fp32.bf16",
                    "cml4",
                    p,
                    off,
                    Q4[:2],
                    RES["conv_ld"],
                )
            self.ld(
                seg,
                "lda",
                "vlda.conv.fp32.bf16",
                "cmh4",
                p,
                off + 64,
                Q4[2:],
                RES["conv_ld"],
            )
            if post is not None:
                self.ld(
                    seg,
                    "lda",
                    "vlda.conv.fp32.bf16",
                    "cml4",
                    p,
                    off,
                    Q4[:2],
                    RES["conv_ld"],
                    post,
                )
        else:
            xa, xb = via_x
            lo = lambda: (
                self.ld(
                    seg, "ldb", "vldb", xa, p, off, [(xa, LVLDB)], RES["vldb_x"], post
                ),
                seg.add(
                    ("mv",),
                    "vconv.fp32.bf16 cml4, %s" % xa,
                    [(xa, 0)],
                    [("q4_0", LCVT), ("q4_1", LCVT)],
                    RES["cvt_mv"],
                ),
            )
            if post is None:
                lo()
            self.ld(seg, "ldb", "vldb", xb, p, off + 64, [(xb, LVLDB)], RES["vldb_x"])
            seg.add(
                ("mv",),
                "vconv.fp32.bf16 cmh4, %s" % xb,
                [(xb, 0)],
                [("q4_2", LCVT), ("q4_3", LCVT)],
                RES["cvt_mv"],
            )
            if post is not None:
                lo()
        self.vconv_bfp(seg, ex)

    def conv_vmul(self, seg, p, off, ex, transpose, post=None):
        """bf16 block -> fp32 in dm4 with one vmul.f by a broadcast 1.0 (y5 = x10:x11, cfg r18 = 60), as aie_api's
        emulation does for B; the accumulator file is written by the vector unit, not the DM_WM load port (RULES R28).
        transpose: the two halves are shuffled (modes 52/53) into y3 = x6:x7 first."""
        if post is None:
            self.ld(seg, "ldb", "vldb", "x8", p, off, [("x8", LVLDB)], RES["vldb_x"])
        self.ld(seg, "ldb", "vldb", "x9", p, off + 64, [("x9", LVLDB)], RES["vldb_x"])
        if post is not None:
            self.ld(
                seg, "ldb", "vldb", "x8", p, off, [("x8", LVLDB)], RES["vldb_x"], post
            )
        if transpose:
            seg.add(
                ("mv",),
                "vshuffle x6, x8, x9, r15",
                [("x8", 0), ("x9", 0), ("r15", 0)],
                [("x6", 1)],
                RES["shuf"],
            )
            seg.add(
                ("mv",),
                "vshuffle x7, x8, x9, r16",
                [("x8", 0), ("x9", 0), ("r16", 0)],
                [("x7", 1)],
                RES["shuf"],
            )
            y = [("x6", -1), ("x7", -1), ("x6", 0), ("x7", 0)]
            yn = "y3"
        else:
            y = [("x8", 0), ("x9", 0)]
            yn = "y4"
        seg.add(
            ("vec",),
            "vmul.f dm4, %s, y5, r18" % yn,
            y + [("x10", 0), ("x11", 0), ("r18", 0)],
            [("q4_%d" % q, 6) for q in range(4)],
        )
        self.vconv_bfp(seg, ex)

    def conv_transposed(self, seg, p, off, ex, post=None):
        """bf16 [k][n] block -> transposed (two vshuffle, modes 52/53) -> bfp16 ex."""
        if post is None:
            self.ld(seg, "ldb", "vldb", "x8", p, off, [("x8", LVLDB)], RES["vldb_x"])
        self.ld(seg, "ldb", "vldb", "x9", p, off + 64, [("x9", LVLDB)], RES["vldb_x"])
        if post is not None:
            self.ld(
                seg, "ldb", "vldb", "x8", p, off, [("x8", LVLDB)], RES["vldb_x"], post
            )
        seg.add(
            ("mv",),
            "vshuffle x10, x8, x9, r15",
            [("x8", SHRD), ("x9", SHRD), ("r15", 0)],
            [("x10", LSHUF)],
            RES["shuf"],
        )
        seg.add(
            ("mv",),
            "vshuffle x11, x8, x9, r16",
            [("x8", SHRD), ("x9", SHRD), ("r16", 0)],
            [("x11", LSHUF)],
            RES["shuf"],
        )
        seg.add(
            ("mv",),
            "vconv.fp32.bf16 cml4, x10",
            [("x10", 0)],
            [("q4_0", LCVT), ("q4_1", LCVT)],
            RES["cvt_mv"],
        )
        seg.add(
            ("mv",),
            "vconv.fp32.bf16 cmh4, x11",
            [("x11", 0)],
            [("q4_2", LCVT), ("q4_3", LCVT)],
            RES["cvt_mv"],
        )
        self.vconv_bfp(seg, ex)

    def stage_x(self):
        """next staging x register for split conversions (strategy dependent)"""
        xs = self.strat["xstage"]
        self.xrot += 1
        return xs[self.xrot % len(xs)]

    def conv_A(self, seg, m1, kt, post=None):
        st = self.strat["a"]
        off = 128 * m1
        if st == "split":
            self.conv_direct(
                seg, "p0", off, self.exA(m1, kt), split=self.stage_x(), post=post
            )
        elif st == "lda2":
            self.conv_direct(seg, "p0", off, self.exA(m1, kt), post=post)
        else:  # 'mix': m1=0 by two vlda.conv, m1=1 through x staging on the B unit
            self.conv_direct(
                seg,
                "p0",
                off,
                self.exA(m1, kt),
                via_x=None if m1 == 0 else (self.strat["xstage"][-1],) * 2,
            )

    def conv_B(self, seg, n1, kt, pb, off, post=None):
        if self.strat["b"] == "vmul":
            self.conv_vmul(seg, pb, off, self.exB(n1, kt), self.cfg.b_shuffled, post)
        elif self.cfg.b_shuffled:
            self.conv_transposed(seg, pb, off, self.exB(n1, kt), post)
        elif self.strat["b"] == "split":
            self.conv_direct(
                seg, pb, off, self.exB(n1, kt), split=self.stage_x(), post=post
            )
        else:
            self.conv_direct(
                seg, pb, off, self.exB(n1, kt), via_x=("x8", "x9"), post=post
            )

    # ---------------- addresses
    def need(self, rp, cp, cset):
        lay = self.lay
        if self.cfg.case in (
            "qkv",
            "qkvb",
            "qkvq",
        ):  # C pointer pair by m1 (the halves), n1 by immediate
            c1 = lay.c_off(2 * rp + 1, 2 * cp)
        else:  # C pointer pair by n1, m1 by immediate
            c1 = lay.c_off(2 * rp, 2 * cp + 1)
        n = {
            "p0": lay.a_off(2 * rp, 0),
            "p1": lay.b_off(2 * cp, 0),
            "p6": lay.b_off(2 * cp + 1, 0),
            cset[0]: lay.c_off(2 * rp, 2 * cp) * self.cfg.esz,
            cset[1]: c1 * self.cfg.esz,
        }
        return n

    def bstep(self):
        """byte offset between B blocks kt and kt+1 of one n tile"""
        c = self.cfg
        if c.case == "qkv":
            return 256
        return 128 if c.b_shuffled else c.N8 * 128

    def add_block(self, seg, rp, cp, cset, convert_b):
        cfg = self.cfg
        want = self.need(rp, cp, cset)
        for p in ("p1", "p6") if convert_b else ():
            self.move(seg, p, want[p])
        for p in ("p0",) + cset:
            self.move(seg, p, want[p])
        bs, astep = self.bstep(), (256 if cfg.case == "qkv" else cfg.M8 * 128)
        # resident B: convert the whole column pair now (offsets kt*bstep from p1/p6 must fit the immediates)
        if cfg.resident and convert_b:
            for kt in range(cfg.K8):
                for n1, pb in ((0, "p1"), (1, "p6")):
                    self.conv_B(seg, n1, kt, pb, 0)
                self.move(seg, "p1", self.ptr["p1"] + bs)
                self.move(seg, "p6", self.ptr["p6"] + bs)
        chains = [(m1, n1) for n1 in range(2) for m1 in range(2)]
        if cfg.resident:
            self.a_ex = {}
            for kt in range(cfg.K8):
                for m1 in range(2):
                    self.a_ex[(kt, m1)] = "ex%d" % (8 + self.a_rot % 3)
                    self.a_rot += 1
        tb = 64 * cfg.esz
        P0, P1 = cset
        if cfg.esz == 4:
            parts = [("bmll", (0,)), ("bmlh", (1,)), ("bmhl", (2,)), ("bmhh", (3,))]
        else:
            parts = [("cml", (0, 1)), ("cmh", (2, 3))]
        if cfg.case == "qkv":
            caddr = lambda m1, n1: ((P0 if m1 == 0 else P1), n1 * tb)
        else:
            caddr = lambda m1, n1: ((P0 if n1 == 0 else P1), m1 * tb)
        for c, (m1, n1) in enumerate(chains):
            p, off = caddr(m1, n1)
            for i, (pn, qs) in enumerate(parts):
                mnem = "vlda" if cfg.esz == 4 else "vlda.conv.fp32.bf16"
                seg.add(
                    ("lda",),
                    "%s %s%d, [%s, #%d]" % (mnem, pn, c, p, off + 64 * i),
                    [(p, 0)],
                    [("q%d_%d" % (c, q), 7) for q in qs],
                    RES["conv_ld"],
                )
        for kt in range(cfg.K8):
            pm = (
                self.strat.get("pm") and cfg.strat_mode_ok
                if hasattr(cfg, "strat_mode_ok")
                else self.strat.get("pm")
            )
            if not cfg.resident:
                for n1, pb in ((0, "p1"), (1, "p6")):
                    self.conv_B(seg, n1, kt, pb, 0, post=bs if pm else None)
                    if pm:
                        self.ptr[pb] += bs
            if (
                pm
            ):  # m1 = 1 first; the m1 = 0 low half (offset 0) carries the post-increment
                self.conv_A(seg, 1, kt)
                self.conv_A(seg, 0, kt, post=astep)
                self.ptr["p0"] += astep
            else:
                self.conv_A(seg, 0, kt)
                self.conv_A(seg, 1, kt)
            for c, (m1, n1) in enumerate(chains):
                ea, eb = self.exA(m1, kt), self.exB(n1, kt)
                seg.add(
                    ("vec",),
                    "vmac.f dm%d, dm%d, %s, %s, r11" % (c, c, ea, eb),
                    [(ea, 0), (eb, 0), ("r11", 0)]
                    + [("q%d_%d" % (c, q), 3) for q in range(4)],
                    [("q%d_%d" % (c, q), 6) for q in range(4)],
                )
            # advance A (and per-block B) to the next k block
            if not pm:
                self.move(seg, "p0", self.ptr["p0"] + astep)
                if not cfg.resident:
                    self.move(seg, "p1", self.ptr["p1"] + bs)
                    self.move(seg, "p6", self.ptr["p6"] + bs)
        for c, (m1, n1) in enumerate(chains):
            p, off = caddr(m1, n1)
            for i, (pn, qs) in enumerate(parts):
                mnem = "vst" if cfg.esz == 4 else "vst.conv.bf16.fp32"
                seg.add(
                    ("st",),
                    "%s %s%d, [%s, #%d]" % (mnem, pn, c, p, off + 64 * i),
                    [(p, 0)]
                    + [("q%d_%d" % (c, q), 0) for q in qs]
                    + ([("crrnd", 0)] if cfg.esz == 2 else []),
                    [],
                    RES["st_bm"] if cfg.esz == 4 else RES["st_conv"],
                )

    def column(self, cps, loop=None, nxt=None):
        """all row pairs of the column pairs cps in one segment"""
        cfg = self.cfg
        seg = Seg()
        R = cfg.M8 // 2
        u = 0
        for cp in cps:
            for rp in range(R):
                self.add_block(
                    seg,
                    rp,
                    cp,
                    self.CSETS[u % 2],
                    convert_b=(rp == 0 or not cfg.resident),
                )
                u += 1
        if nxt is not None:
            tgt = self.need(0, nxt, self.CSETS[0])
            tgt.update(
                {
                    k: v
                    for k, v in self.need(1, nxt, self.CSETS[1]).items()
                    if k in self.CSETS[1]
                }
            )
            for p in self.PTRS:
                if p in tgt:
                    self.move(seg, p, tgt[p])
        return seg.schedule(loop)

    def emit(self, bundles):
        for bd in bundles:
            for s in list(bd):
                if bd[s].startswith(("fill", "pop")):
                    bd[s] = ("vlda." if s == "lda" else "vldb.") + bd[s]
                elif bd[s].startswith("padd?"):
                    bd[s] = {"lda": "padda", "ldb": "paddb", "st": "padds"}[s] + bd[s][
                        5:
                    ]
                elif bd[s].startswith("mova ") and s != "lda":
                    bd[s] = {"alu": "movx ", "mv": "mov "}[s] + bd[s][5:]
            self.lines.append(fmt(bd))

    def generate(self):
        if self.cfg.bq:
            return self.generate_ar()
        cfg = self.cfg
        setup = Seg()
        setup.add(("lda", "alu", "mv"), "mova r11, #780", [], [("r11", 1)])
        setup.add(("lda", "alu", "mv"), "mova r15, #52", [], [("r15", 1)])
        setup.add(("lda", "alu", "mv"), "mova r16, #53", [], [("r16", 1)])
        if (
            self.strat["b"] == "vmul"
        ):  # y5 = broadcast bf16 1.0 (0x3F80), vmul config 60 (reference: vbcst.16 / cfg 60)
            setup.add(("lng",), "movxm r17, #16256", [], [("r17", 1)])
            setup.add(("lda", "alu", "mv"), "mova r18, #60", [], [("r18", 1)])
            setup.add(("mv",), "vbcst.16 x10, r17", [("r17", 0)], [("x10", 2)])
            setup.add(("mv",), "vmov x11, x10", [("x10", 0)], [("x11", 2)])
        setup.add(("mv",), "mov r12, p0", [("p0", 0)], [("r12", 1)])
        setup.add(("mv",), "mov r13, p1", [("p1", 0)], [("r13", 1)])
        setup.add(("mv",), "mov r14, p2", [("p2", 0)], [("r14", 1)])
        for p, src in (("p6", "p1"), ("p3", "p2"), ("p4", "p2"), ("p5", "p2")):
            setup.add(("st",), "movs %s, %s" % (p, src), [(src, 0)], [(p, 1)])
        self.lines_setup_at = 0
        self.emit(setup.schedule())
        # first column start
        first = Seg()
        tgt = self.need(0, 0, self.CSETS[0])
        tgt.update(
            {
                k: v
                for k, v in self.need(1, 0, self.CSETS[1]).items()
                if k in self.CSETS[1]
            }
        )
        for p in self.PTRS:
            if p in tgt:
                self.move(first, p, tgt[p])
        self.emit(first.schedule())
        C = cfg.N8 // 2
        R = cfg.M8 // 2
        CU = self.cols or max(1, min(C, 8 // R))
        while C % CU or (C // CU > 1 and (CU * R) % 2):
            CU -= 1
        if C // CU >= 2:
            self.emit(Seg().schedule() if False else [])
            cnt = Seg()
            cnt.add(("alu", "mv", "lda"), "mova r8, #%d" % (C // CU), [], [("r8", 1)])
            self.emit(cnt.schedule())
            self.nlab += 1
            lab = ".Lh%d_UID" % self.nlab
            self.lines += [".p2align 4", lab + ":"]
            start = dict(self.ptr)
            body = self.column(list(range(CU)), loop=("r8", lab), nxt=CU)
            delta = {p: self.ptr[p] - start[p] for p in self.PTRS}
            for i in range(2, C // CU + 1):
                tgt = self.need(0, i * CU, self.CSETS[0])
                tgt.update(
                    {
                        k: v
                        for k, v in self.need(1, i * CU, self.CSETS[1]).items()
                        if k in self.CSETS[1]
                    }
                )
                for p in tgt:
                    assert tgt[p] == start[p] + i * delta[p], ("non-uniform columns", p)
            self.emit(body)
        else:
            self.emit(self.column(list(range(C))))
        end = Seg()
        for p, r in (("p0", "r12"), ("p1", "r13"), ("p2", "r14")):
            end.add(("st",), "movs %s, %s" % (p, r), [(r, 0)], [(p, 1)])
        self.emit(end.schedule())
        consts = Seg()
        for d, r in self.mregs.items():
            consts.add(("lng",), "movxm %s, #%d" % (r, d), [], [(r, 1)])
        self.lines[0:0] = [fmt(b) for b in consts.schedule()]
        self.lines.append(".p2align 4")
        return self.lines

    # ---------------- case qkvb: A resident per row pair, bfp16 B streamed (lf1 fifo)
    def bstream(self, seg, ex, A=False):
        """one 72 B bfp16 tile from the lf1 (B) / lf0 (A) stream into ex (fill first if the fifo holds < 8 B)"""
        p, lf, pos, lv = (
            ("p0", "lf0", "r24", "alevel") if A else ("p1", "lf1", "r25", "level")
        )
        rd, wr = [(p, 0), (lf, 6), (pos, 0)], [(p, 1), (lf, 7), (pos, 1)]
        sl = tuple(self.strat.get("popslots", ("ldb", "lda")))
        if getattr(self, lv) + 64 < 72:
            seg.add(sl, "fill.512 [%s, %s, %s]" % (p, lf, pos), rd, wr)
            setattr(self, lv, getattr(self, lv) + 64)
            self.ptr[p] += 64
        seg.add(sl, "pop.576 %s, [%s, %s, %s]" % (ex, p, lf, pos), rd, wr + [(ex, 8)])
        setattr(self, lv, getattr(self, lv) - 8)
        self.ptr[p] += 64

    def block_ar(self, seg, rp, cp, cset):
        cfg = self.cfg
        want = self.need(rp, cp, cset)
        for p in cset:
            self.move(seg, p, want[p])
        P0, P1 = cset
        f32 = cfg.esz == 4
        caddr = lambda m1, n1: ((P0 if m1 == 0 else P1), n1 * 64 * cfg.esz)
        chains = [(m1, n1) for n1 in range(2) for m1 in range(2)]
        parts = (
            [("bmll", (0,)), ("bmlh", (1,)), ("bmhl", (2,)), ("bmhh", (3,))]
            if f32
            else [("cml", (0, 1)), ("cmh", (2, 3))]
        )
        acc = [(self.arot + c) % 5 if self.rot else c for c in range(4)]
        self.arot += 4
        if (
            cfg.aq
        ):  # restart the A stream at this row pair (the fifo is empty: 144*K8 B per row pair)
            self.move(seg, "p0", self.lay.a_off(2 * rp, 0))
            assert self.alevel == 0
            seg.add(("alu",), "movx r24, #0", [], [("r24", 1), ("lf0", 1)])
        fl = cfg.fl
        X0 = (
            self.lay.c_off(2 * rp, 2 * cp) * cfg.esz
        )  # f32 byte offset of the block's (m1 0, n1 0) tile
        X1 = self.lay.c_off(2 * rp + 1, 2 * cp) * cfg.esz
        xof = lambda m1, n1, i: (X0 if m1 == 0 else X1) + n1 * 64 * cfg.esz + 64 * i
        for c, m1, n1, i in (
            self.qorder(chains, "lo", len(parts)) if fl != "first" else ()
        ):
            p, off = caddr(m1, n1)
            pn, qs = parts[i]
            if True:
                seg.add(
                    ("lda",),
                    "%s %s%d, [%s, #%d]"
                    % (
                        "vlda" if f32 else "vlda.conv.fp32.bf16",
                        pn,
                        acc[c],
                        p,
                        off + 64 * i,
                    ),
                    [(p, 0)],
                    [("q%d_%d" % (acc[c], q), 7) for q in qs],
                    RES["conv_ld"] + self.cbank(m1),
                )
                seg.ops[-1]["reads"].append(
                    ("mem%d" % xof(m1, n1, i), 0)
                )  # memory token (bf16 stores clobber)
        for kt in range(cfg.K8):
            if cfg.aq:
                ea_ = []
                for m1 in range(2):
                    ea_.append(self.aex[self.arot2 % len(self.aex)])
                    self.arot2 += 1
                    self.bstream(seg, ea_[-1], A=True)
            eb = []
            for n1 in range(2):
                eb.append(self.bex[self.brot % len(self.bex)])
                self.brot += 1
                self.bstream(seg, eb[-1])
            for c, (m1, n1) in self.corder(chains, "vo"):
                ea = ea_[m1] if cfg.aq else self.exA(m1, kt)
                a = acc[c]
                if fl == "first" and kt == 0:  # overwrite: the chain starts from A x B
                    seg.add(
                        ("vec",),
                        "vmul.f dm%d, %s, %s, r11" % (a, ea, eb[n1]),
                        [(ea, 0), (eb[n1], 0), ("r11", 0)],
                        [("q%d_%d" % (a, q), 6) for q in range(4)],
                    )
                    continue
                seg.add(
                    ("vec",),
                    "vmac.f dm%d, dm%d, %s, %s, r11" % (a, a, ea, eb[n1]),
                    [(ea, 0), (eb[n1], 0), ("r11", 0)]
                    + [("q%d_%d" % (a, q), 3) for q in range(4)],
                    [("q%d_%d" % (a, q), 6) for q in range(4)],
                )
                if getattr(self, "last_block", False) and self.strat.get("stagger"):
                    # last block of the call: chains finish one after another so their stores overlap the rest
                    seg.ops[-1]["bias"] = (3 - c) * self.strat["stagger"]
        for c, m1, n1, i in self.qorder(chains, "so", len(parts)):
            p, off = caddr(m1, n1)
            pn, qs = parts[i]
            if (
                fl == "last" and m1 == 0
            ):  # bf16 in place: f32 byte X -> bf16 byte X / 2 (through p6)
                Y = xof(0, n1, i) // 2
                self.move(seg, "p6", X0 // 2)
                f = (
                    Y - Y % 64
                )  # f32 chunk these 32 bytes overwrite: its load must come first
                seg.add(
                    ("st",),
                    "vst.conv.bf16.fp32 %s%d, [p6, #%d]" % (pn, acc[c], Y - X0 // 2),
                    [("p6", 0), ("crrnd", 0)]
                    + [("q%d_%d" % (acc[c], q), 0) for q in qs],
                    [("mem%d" % f, 0)],
                    RES["st_conv"] + self.cbank(0),
                )
                continue
            if True:
                if f32:
                    seg.add(
                        ("st",),
                        "vst %s%d, [%s, #%d]" % (pn, acc[c], p, off + 64 * i),
                        [(p, 0)] + [("q%d_%d" % (acc[c], q), 0) for q in qs],
                        [("mem%d" % xof(m1, n1, i), 1)],
                        RES["st_bm"] + self.cbank(m1),
                    )
                else:
                    seg.add(
                        ("st",),
                        "vst.conv.bf16.fp32 %s%d, [%s, #%d]"
                        % (pn, acc[c], p, off + 64 * i),
                        [(p, 0)]
                        + [("q%d_%d" % (acc[c], q), 0) for q in qs]
                        + [("crrnd", 0)],
                        [],
                        RES["st_conv"] + self.cbank(m1),
                    )

    def qorder(self, chains, key, nq):
        """C quarter accesses (c, m1, n1, quarter): chain by chain, or 'qi': the two m1 halves alternate quarter by
        quarter (per n1 pair), so loads and stores running side by side can sit in different banks
        """
        if self.strat.get(key) in (
            "qi",
            "qi1",
        ):  # qi1: the m1 = 1 half first in every quarter pair
            r = [
                (c, m1, n1, i)
                for n1_ in range(2)
                for i in range(nq)
                for c, (m1, n1) in enumerate(chains)
                if n1 == n1_
            ]
            if self.strat.get(key) == "qi1":
                r = [x for k in range(0, len(r), 2) for x in (r[k + 1], r[k])]
            return r
        return [
            (c, m1, n1, i)
            for c, (m1, n1) in self.corder(chains, key)
            for i in range(nq)
        ]

    def corder(self, chains, key):
        """(c, (m1, n1)) in the order the strategy asks: 'c' chain order, 'h0' / 'h1' m1 = 0 / 1 chains first"""
        o = self.strat.get(key, "c")
        idx = list(enumerate(chains))
        if o == "c":
            return idx
        first = 0 if o == "h0" else 1
        return [x for x in idx if x[1][0] == first] + [
            x for x in idx if x[1][0] != first
        ]

    def cbank(self, m1):
        """cbank strategy: a C load and a C store of the same m1 half (one L1 bank in the GEMM's layout) never
        share a cycle (both access memory one cycle after issue, RES conv_ld DMADA / st_bm DMADS)
        """
        return [("CBANK%d" % m1, 1)] if self.strat.get("cbank") else []

    def block_r1(self, seg, mt, cp, P):
        """row1: one 8-row A tile (resident in ex0..ex(K8-1)) x one column pair, chains n1 = 0, 1"""
        cfg = self.cfg
        f32 = cfg.esz == 4
        self.move(seg, P, self.lay.c_off(mt, 2 * cp) * cfg.esz)
        parts = (
            [("bmll", (0,)), ("bmlh", (1,)), ("bmhl", (2,)), ("bmhh", (3,))]
            if f32
            else [("cml", (0, 1)), ("cmh", (2, 3))]
        )
        acc = [(self.arot + c) % 5 for c in range(2)]
        self.arot += 2
        for n1 in range(2):
            for i, (pn, qs) in enumerate(parts):
                seg.add(
                    ("lda",),
                    "%s %s%d, [%s, #%d]"
                    % (
                        "vlda" if f32 else "vlda.conv.fp32.bf16",
                        pn,
                        acc[n1],
                        P,
                        n1 * 64 * cfg.esz + 64 * i,
                    ),
                    [(P, 0)],
                    [("q%d_%d" % (acc[n1], q), 7) for q in qs],
                    RES["conv_ld"],
                )
        for kt in range(cfg.K8):
            eb = []
            for n1 in range(2):
                eb.append(self.bex[self.brot % len(self.bex)])
                self.brot += 1
                self.bstream(seg, eb[-1])
            ea = "ex%d" % kt
            for n1 in range(2):
                a = acc[n1]
                seg.add(
                    ("vec",),
                    "vmac.f dm%d, dm%d, %s, %s, r11" % (a, a, ea, eb[n1]),
                    [(ea, 0), (eb[n1], 0), ("r11", 0)]
                    + [("q%d_%d" % (a, q), 3) for q in range(4)],
                    [("q%d_%d" % (a, q), 6) for q in range(4)],
                )
        for n1 in range(2):
            for i, (pn, qs) in enumerate(parts):
                off = n1 * 64 * cfg.esz + 64 * i
                if f32:
                    seg.add(
                        ("st",),
                        "vst %s%d, [%s, #%d]" % (pn, acc[n1], P, off),
                        [(P, 0)] + [("q%d_%d" % (acc[n1], q), 0) for q in qs],
                        [],
                        RES["st_bm"],
                    )
                else:
                    seg.add(
                        ("st",),
                        "vst.conv.bf16.fp32 %s%d, [%s, #%d]" % (pn, acc[n1], P, off),
                        [(P, 0)]
                        + [("q%d_%d" % (acc[n1], q), 0) for q in qs]
                        + [("crrnd", 0)],
                        [],
                        RES["st_conv"],
                    )

    def rows_r1(self, seg):
        cfg = self.cfg
        u = 0
        for mt in range(cfg.M8):
            self.move(seg, "p1", 0)
            assert self.level == 0
            seg.add(("mv",), "mov r25, #0", [], [("r25", 1), ("lf1", 1)])
            self.move(seg, "p0", self.lay.a_off(mt, 0))
            self.a_ex = {(kt, 0): "ex%d" % kt for kt in range(cfg.K8)}
            i0 = len(seg.ops)
            for kt in range(cfg.K8):
                self.conv_A(seg, 0, kt)  # offset 0 from p0 (p0 already at the m1 tile)
                self.move(seg, "p0", self.ptr["p0"] + 256)
            d = (self.arot + (4 if self.arot == 0 else 0)) % 5
            for op in seg.ops[i0:]:
                op["text"] = re.sub(r"\b(cml|cmh|dm)4\b", r"\g<1>%d" % d, op["text"])
                for k in ("reads", "writes"):
                    op[k] = [(re.sub(r"^q4_", "q%d_" % d, r), o) for r, o in op[k]]
            for cp in range(cfg.N8 // 2):
                self.block_r1(seg, mt, cp, (("p2", "p3"), ("p4", "p5"))[mt % 2][cp % 2])
        for p, r in (("p0", "r12"), ("p1", "r13"), ("p2", "r14")):
            seg.add(("st",), "movs %s, %s" % (p, r), [(r, 0)], [(p, 1)])
        self.restored = True
        self.fold(seg)
        return seg.schedule()

    def rows(self, rps, loop=None, nxt=None, seg=None):
        cfg = self.cfg
        seg = seg or Seg()
        if self.strat.get("row1"):
            return self.rows_r1(seg)
        u = 0
        for rp in rps:
            self.move(seg, "p1", 0)
            assert self.level == 0
            seg.add(("mv",), "mov r25, #0", [], [("r25", 1), ("lf1", 1)])
            if cfg.aq:
                for cp in range(cfg.N8 // 2):
                    self.last_block = (
                        rp == rps[-1]
                        and cp == cfg.N8 // 2 - 1
                        and nxt is None
                        and loop is None
                    )
                    self.block_ar(seg, rp, cp, self.CSETS[u % 2])
                    u += 1
                self.last_block = False
                continue
            self.move(seg, "p0", self.lay.a_off(2 * rp, 0))
            i0 = len(seg.ops)
            for kt in range(cfg.K8):
                self.conv_A(seg, 0, kt)
                self.conv_A(seg, 1, kt)
                self.move(seg, "p0", self.ptr["p0"] + 256)
            if (
                self.rot
            ):  # stage through the accumulator the next block's first chain will use (free soonest)
                d = (
                    self.arot + (4 if self.arot == 0 or self.strat.get("stg4") else 0)
                ) % 5
                for op in seg.ops[i0:]:
                    op["text"] = re.sub(
                        r"\b(cml|cmh|dm)4\b", r"\g<1>%d" % d, op["text"]
                    )
                    for k in ("reads", "writes"):
                        op[k] = [(re.sub(r"^q4_", "q%d_" % d, r), o) for r, o in op[k]]
            for cp in range(cfg.N8 // 2):
                self.block_ar(seg, rp, cp, self.CSETS[u % 2])
                u += 1
        if nxt is not None:
            for p, v in self.ar_targets(nxt).items():
                self.move(seg, p, v)
        elif loop is None:
            if cfg.fl == "last":
                self.post_h1(seg)
            for p, r in (("p0", "r12"), ("p1", "r13"), ("p2", "r14")):
                seg.add(("st",), "movs %s, %s" % (p, r), [(r, 0)], [(p, 1)])
            self.restored = True
        if loop is None:
            self.fold(seg)
        return seg.schedule(loop)

    def post_h1(self, seg):
        """last: the m1 = 1 half (f32, stored by the blocks) -> bf16 at half its byte offset, which lands in the
        upper half of the m1 = 0 f32 region (all its loads are done by then: memory tokens order it); quarters staged
        through the accumulators in rotation, p7 reads with post-increment, p6 writes"""
        cfg = self.cfg
        hb = cfg.half * cfg.esz  # byte offset of the m1 = 1 half
        self.move(seg, "p7", hb)
        self.move(seg, "p6", hb // 2)
        qn = ("bmll", "bmlh", "bmhl", "bmhh")
        for j in range(hb // 64):
            X = hb + 64 * j
            d, q = (self.arot + j // 4) % 5, j % 4
            Y = X // 2
            seg.add(
                ("lda",),
                "vlda %s%d, [p7], #64" % (qn[q], d),
                [("p7", 0), ("mem%d" % X, 0)],
                [("q%d_%d" % (d, q), 7), ("p7", 1)],
                RES["conv_ld"] + self.cbank(1),
            )
            seg.add(
                ("st",),
                "vst.conv.bf16.fp32 %s%d, [p6], #32" % (qn[q], d),
                [("p6", 0), ("crrnd", 0), ("q%d_%d" % (d, q), 0)],
                [("p6", 1), ("mem%d" % (Y - Y % 64), 0)],
                RES["st_conv"] + self.cbank(0),
            )
        self.ptr["p7"] += hb
        self.ptr["p6"] += hb // 2

    def post_h1_loop(self):
        """h1 f32 -> bf16 (as post_h1) in a loop: 8 quarters (dm0, dm1) per 8-bundle pass, each pass storing the
        quarters the previous pass loaded (vlda lands at +7; RULES R40), jnz at bundle 2 (5 delay slots)
        """
        cfg = self.cfg
        hb = cfg.half * cfg.esz
        G = hb // 64 // 8
        assert hb % (64 * 8) == 0 and G >= 2
        Q = ["%s%d" % (q, d) for d in (0, 1) for q in ("bmll", "bmlh", "bmhl", "bmhh")]
        ld = lambda q: "vlda %s, [p7], #64" % q
        st = lambda q: "vst.conv.bf16.fp32 %s, [p6], #32" % q
        L = [ld(Q[0]) + "; movx r9, #%d" % (G - 1)] + [ld(q) for q in Q[1:]]
        self.nlab += 1
        lab = ".Lp%d_UID" % self.nlab
        L += [".p2align 4", lab + ":"]
        body = ["%s; %s" % (ld(q), st(q)) for q in Q]
        body[0] += "; add r9, r9, #-1"
        body[2] += "; jnz r9, #%s" % lab
        L += body + [st(q) for q in Q]
        self.lines += L
        self.ptr["p7"] += hb
        self.ptr["p6"] += hb // 2

    def fold(self, seg):
        """unrolled kernel = one segment: the modifier constants are list-scheduled with everything else"""
        if getattr(self, "single", False):
            seg.ops[0:0] = [
                dict(
                    slots=("lng",),
                    text="movxm %s, #%d" % (r, d),
                    reads=[],
                    writes=[(canon(r), 1)],
                    res=[],
                )
                for d, r in self.mregs.items()
            ]
            self.mregs_folded = True
            seg.notail = self.strat.get("notail", True)

    def ar_targets(self, rp):
        tgt = {"p0": self.lay.a_off(2 * rp, 0), "p1": 0}
        if self.cfg.fl == "last":
            tgt["p6"] = self.lay.c_off(2 * rp, 0) * self.cfg.esz // 2
        tgt.update(
            {
                k: v
                for k, v in self.need(rp, 0, self.CSETS[0]).items()
                if k in self.CSETS[0]
            }
        )
        if self.cfg.N8 // 2 >= 2:
            tgt.update(
                {
                    k: v
                    for k, v in self.need(rp, 1, self.CSETS[1]).items()
                    if k in self.CSETS[1]
                }
            )
        return tgt

    def generate_ar(self):
        cfg = self.cfg
        R = cfg.M8 // 2
        self.a_ex = {
            (kt, m1): "ex%d" % (2 * kt + m1) for kt in range(cfg.K8) for m1 in range(2)
        }
        self.bex = ["ex%d" % (8 + i) for i in range(self.strat.get("bex", 4))]
        if cfg.aq:  # both streamed: A in ex0.., B in ..ex11
            na = self.strat.get("aex", 6)
            self.aex = ["ex%d" % i for i in range(na)]
            self.bex = ["ex%d" % i for i in range(na, 12)]
        self.brot, self.level, self.arot, self.arot2, self.alevel = 0, 0, 0, 0, 0
        self.rot = self.strat.get("rot", False)
        RU = R if self.strat.get("row1") else (self.cols or 1)
        if self.strat.get(
            "loop"
        ):  # F32c: a jnz loop over row pairs (program memory); the dm rotation restarts per
            RU = self.strat[
                "loop"
            ]  # body (the body drains, so any per-body mapping is correct)
        while R % RU or (
            self.rot
            and RU < R
            and (RU * cfg.N8 // 2) % 5
            and not self.strat.get("loop")
        ):
            RU += 1
        self.single = R // RU < 2 and not self.strat.get("nofold")
        setup = Seg()
        setup.add(("lda", "alu", "mv"), "mova r11, #780", [], [("r11", 1)])
        setup.add(("mv",), "mov r12, p0", [("p0", 0)], [("r12", 1)])
        setup.add(("mv",), "mov r13, p1", [("p1", 0)], [("r13", 1)])
        setup.add(("mv",), "mov r14, p2", [("p2", 0)], [("r14", 1)])
        for p in ("p3", "p4", "p5") + (("p6", "p7") if cfg.fl == "last" else ()):
            setup.add(("st",), "movs %s, p2" % p, [("p2", 0)], [(p, 1)])
            self.ptr[p] = 0
        if (
            self.single
        ):  # setup, pointer moves and the whole body in one list-scheduled segment
            for p, v in self.ar_targets(0).items():
                self.move(setup, p, v)
            self.emit(self.rows(list(range(R)), seg=setup))
        else:
            self.emit(setup.schedule())
            first = Seg()
            for p, v in self.ar_targets(0).items():
                self.move(first, p, v)
            self.emit(first.schedule())
        if self.single:
            pass
        elif R // RU >= 2:
            cnt = Seg()
            cnt.add(("alu", "mv", "lda"), "mova r8, #%d" % (R // RU), [], [("r8", 1)])
            self.emit(cnt.schedule())
            self.nlab += 1
            lab = ".Lh%d_UID" % self.nlab
            self.lines += [".p2align 4", lab + ":"]
            start = dict(self.ptr)
            self.arot = 0
            body = self.rows(list(range(RU)), loop=("r8", lab), nxt=RU)
            delta = {p: self.ptr[p] - start[p] for p in self.PTRS}
            for i in range(2, R // RU + 1):
                tgt = self.ar_targets(i * RU)
                for p in tgt:
                    assert tgt[p] == start[p] + i * delta[p], ("non-uniform rows", p)
            for (
                p
            ) in (
                self.PTRS
            ):  # the pointers after the last iteration (code after the loop sees these)
                self.ptr[p] = start[p] + (R // RU) * delta[p]
            self.emit(body)
        else:
            self.emit(self.rows(list(range(R))))
        if not getattr(self, "restored", False):
            end = Seg()
            if (
                cfg.fl == "last"
            ):  # looped kernel: the h1 pass as a compact software-pipelined loop
                pre = Seg()
                self.move(pre, "p7", cfg.half * cfg.esz)
                self.move(pre, "p6", cfg.half * cfg.esz // 2)
                self.emit(pre.schedule())
                self.post_h1_loop()
            for p, r in (("p0", "r12"), ("p1", "r13"), ("p2", "r14")):
                end.add(("st",), "movs %s, %s" % (p, r), [(r, 0)], [(p, 1)])
            self.emit(end.schedule())
        if not getattr(self, "mregs_folded", False):
            consts = Seg()
            for d, r in self.mregs.items():
                consts.add(("lng",), "movxm %s, #%d" % (r, d), [], [(r, 1)])
            self.lines[0:0] = [fmt(b) for b in consts.schedule()]
        self.lines.append(".p2align 4")
        return self.lines


def default_strats(cfg):
    """conversion strategies tried by --strat auto (first = G2 behaviour)"""
    if cfg.aq:
        # BANK (measured): a C load and a C store to the same L1 bank in one bundle cost one stall cycle on hardware;
        # the simulator does not model it, so only bank-safe schedules are offered (cbank), stores alternate halves
        return [
            dict(aex=6, rot=True, cbank=True, so="qi", stagger=4),
            dict(aex=6, rot=True, cbank=True, so="qi"),
            dict(aex=6, rot=True, cbank=True),
        ]
    if (
        cfg.bq
    ):  # A conversions: two vlda.conv, or the high half through x11 (then B double-buffers in ex8, ex9)
        if (
            cfg.K8 > 4
        ):  # one 8-row A tile resident (K8 ex), 1 x 2 blocks (F32: sim 66% at 32x64x128, not used)
            return [dict(a="lda2", bex=4, rot=True, row1=True)]
        if (
            cfg.esz == 4
        ):  # f32 C: the A unit carries 16 C loads per block; keep the B stream on the B unit
            return [
                dict(a="lda2", bex=4, rot=True, popslots=("ldb",)),
                dict(a="lda2", bex=4, rot=True),
                dict(a="mix", xstage=["x11"], bex=2, rot=True, popslots=("ldb",)),
            ]
        return [dict(a="lda2", bex=4, rot=r) for r in (True, False)] + [
            dict(a="lda2", bex=4, rot=True, stg4=True),
            dict(a="lda2", bex=2, rot=True),
            dict(a="mix", xstage=["x11"], bex=2, rot=True),
            dict(a="split", xstage=["x10", "x11"], bex=2, rot=True),
        ]
    if cfg.resident:
        return [
            dict(a="mix", b="via", xstage=["x11"]),
            dict(a="split", b="via", xstage=["x11"]),
            dict(a="lda2", b="via", xstage=["x11"]),
        ]
    if not cfg.b_shuffled:
        return [
            dict(a="lda2", b="via", xstage=["x10", "x11"]),
            dict(a="lda2", b="vmul", xstage=["x11"]),
            dict(a="lda2", b="vmul", xstage=["x11"], ex="single"),
            dict(a="lda2", b="vmul", xstage=["x11"], ex="bsingle"),
        ]
    return [
        dict(a="lda2", b="via", xstage=["x11"]),
        dict(a="lda2", b="vmul", xstage=["x11"], ex="single"),
        dict(a="lda2", b="vmul", xstage=["x11"], ex="bsingle"),
    ]


def asm_lines(cfg, uid="UID", cols=0, strat=None):
    lines = Gen2(cfg, cols, strat).generate()
    if (strat or {}).get(
        "repair"
    ):  # BANK repair pass on the unrolled bundles (see bankfix.py)
        from bankfix import repair

        body = [
            i
            for i, l in enumerate(lines)
            if not l.startswith(".") and not l.endswith(":")
        ]
        new, b, a = repair(
            [lines[i] for i in body],
            {"p2": 0, "p4": 0, "p6": 0, "p3": 1, "p5": 1, "p7": 1},
        )
        for i, l in zip(body, new):
            lines[i] = l
        strat["_repair"] = (b, a)
    return [l.replace("UID", uid) for l in lines]


def simulate(cfg, cols=0, strat=None):
    from sim3 import Sim

    AB, BB, CB = 0x10000, 0x20000, 0x40000
    prog, labels = [], {}
    for l in asm_lines(cfg, cols=cols, strat=strat):
        if l.startswith(".p2align"):
            continue
        if l.endswith(":"):
            labels[l[:-1]] = len(prog)
            continue
        prog.append(l)
    s = Sim(Lay2(cfg, AB, BB, CB))
    init = {"p0": AB, "p1": BB, "p2": CB, "crrnd": 12}
    errs = s.run(prog, labels, init)
    for r in ("p0", "p1", "p2"):
        if s.regs.get(r) != init[r]:
            errs.append("pointer %s not restored" % r)
    nv = cfg.M8 * cfg.N8 * cfg.K8
    if s.vmacs != nv:
        errs.append("vmacs %d != %d" % (s.vmacs, nv))
    return s, errs


def func_text(cfg, lines, name="gemm_stripe"):
    s = "\n".join(lines)
    s = s.replace("$", "$$").replace("$${:uid}", "${:uid}")
    s = s.replace("\\", "\\5C").replace('"', "\\22").replace("\n", "\\0A")
    names = set(
        re.findall(
            r"(?<![\w.])(r\d+|p\d|m\d|dm\d|ex\d+|x\d+|lf\d|cm[lh]\d|bm[lh][lh]\d)(?!\w)",
            "\n".join(lines),
        )
    )
    names = {
        (
            ("dm" + n[-1])
            if n.startswith(("cm", "bm"))
            else ("ex" + n[1:] if n.startswith("x") else n)
        )
        for n in names
    }
    order = lambda n: (re.sub(r"\d", "", n), int(re.sub(r"\D", "", n)))
    clob = sorted((n for n in names if n not in ("p0", "p1", "p2")), key=order) + [
        "memory"
    ]
    cons = "{p0},{p1},{p2}," + ",".join("~{%s}" % c for c in clob)
    return f"""{sig(cfg, name)}
  tail call void @llvm.aie2p.set.ctrl.reg(i32 1, i32 12)
  %ai = ptrtoint ptr %a to i32
  %bi = ptrtoint ptr %b to i32
  %ci = ptrtoint ptr %c to i32
  call void asm sideeffect "{s}", "{cons}"(i32 %ai, i32 %bi, i32 %ci) #1
  ret void
}}"""


def ll_text(cfg, lines, extra=()):
    """extra: [(cfg, lines, name)] further asm functions in the same file (F32c first / last variants)"""
    funcs = "\n\n".join(
        [
            func_text(
                cfg,
                lines,
                cfg.name if cfg.case not in ("qkv", "qkvb", "qkvq") else "gemm_stripe",
            )
        ]
        + [func_text(c, l, n) for c, l, n in extra]
    )
    return f"""target datalayout = "e-m:e-p:20:32-i1:8:32-i8:8:32-i16:16:32-i32:32:32-f32:32:32-i64:32-f64:32-a:0:32-n32"
target triple = "aie2p-none-unknown-elf"

declare void @llvm.aie2p.set.ctrl.reg(i32, i32)

{funcs}

{helpers_ll(cfg) if cfg.case == 'mm' else f32acc_helpers_ll() if cfg.esz == 4 and cfg.bq else ''}

attributes #0 = {{ nounwind noinline }}
attributes #1 = {{ noduplicate nounwind }}
"""


def sig(cfg, name="gemm_stripe"):
    if cfg.case not in ("qkv", "qkvb", "qkvq"):
        return "define void @%s(ptr %%a, ptr %%b, ptr %%c) #0 {\nentry:" % cfg.name
    # gemm_stripe ABI: c0 = c + s * stripe (C elements: bf16, or f32 with --ctype f32); the generated code assumes half = cfg.half and the
    # (m2, n2, k1) it was generated for (one function, called from every call site; not inlined)
    return (
        (
            "define void @NAME(ptr %c_a, ptr %b, ptr %cbase, i32 %s, i32 %stripe, i32 %half, i32 %m2, i32 %n2, "
            "i32 %k1) #0 {\nentry:\n  %a = getelementptr i8, ptr %c_a, i20 0\n  %mul = mul nsw i32 %stripe, %s\n"
            "  %o = trunc i32 %mul to i20\n  %c = getelementptr inbounds CTY, ptr %cbase, i20 %o"
        )
        .replace("CTY", "float" if cfg.esz == 4 else "i16")
        .replace("NAME", name)
    )


def obj_text(cfg, lines, name="gemm_stripe"):
    """The kernel as a standalone assembler function (no inline asm: stock Peano assembles it to an object).
    Peano's AIE2P calling convention (llvm-aie AIE2PCallingConv.td CSR_AIE2P, and clang output of a probe):
    gemm_stripe(a, b, cbase, s, stripe, half, m2, n2, k1): pointers in p0, p1, p2, i32 in r0..r5; r8..r15, p6, p7
    and lr are callee-saved, vector registers are caller-saved; ret lr has 5 delay slots.
    The body expects p0 = A, p1 = B, p2 = C + s * stripe elements (the C pointer of this strip).
    """
    body = "\n".join(lines).replace("${:uid}", "0")
    reg = r"(?<![\w.])(r\d+|p\d)(?!\w)"
    used = set(re.findall(reg, body))
    # The arguments other than the three pointers, s and stripe are compile-time constants of the body, so their
    # registers are free once the glue has run: the body's callee-saved scalars move there and need no save.
    free = [r for r in ["r%d" % i for i in range(2, 8)] if r not in used]
    csr = [r for r in ["r%d" % i for i in range(8, 16)] + ["p6", "p7"] if r in used]
    ren = {r: free.pop(0) for r in csr if r.startswith("r") and free}
    body = re.sub(reg, lambda m: ren.get(m.group(1), m.group(1)), body)
    csr = [r for r in csr if r not in ren]
    frame = (4 * len(csr) + 63) // 64 * 64  # paddxm immediates are multiples of 64
    esz = 2 if cfg.esz == 4 else 1  # log2 of the C element bytes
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
    # p2 += (s * stripe) << esz (RULES R7: mul visible at +2, the rest at +1); crRnd = conv_even (12) for the
    # bfp16 conversions. r0, r1 and the scratch registers are dead before the body reads its own registers.
    out += [
        "mul r0, r0, r1; mova r7, #%d; mov r6, p2" % esz,
        "mov crrnd, #12",
        "lshl r0, r0, r7",
        "add r0, r6, r0",
        "movs p2, r0",
        ".p2align 4",
    ]
    out += [body]
    # ret lr has 5 delay slots; results of the body's last ops (pops land at +8) are in before the caller runs
    out += ["nop", "nop"]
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
    ]
    out += [".p2align 4"]
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--m", type=int, required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument(
        "--case", default="mm", choices=["mm", "fa_ab", "fa_gb", "qkv", "qkvb", "qkvq"]
    )
    ap.add_argument(
        "--half",
        type=int,
        default=None,
        help="case qkv: elements between the two C halves",
    )
    ap.add_argument(
        "--ctype",
        default=None,
        choices=["bf16", "f32"],
        help="C element type (qkvb / qkvq)",
    )
    ap.add_argument("--kpad", type=int, default=None)
    ap.add_argument("--suffix", default="")
    ap.add_argument(
        "--cols", type=int, default=0, help="column pairs per loop body (0 = auto)"
    )
    ap.add_argument(
        "--max-bundles",
        type=int,
        default=700,
        help="code budget for --strat auto (bundles)",
    )
    ap.add_argument(
        "--strat",
        default="auto",
        choices=["auto", "g2"],
        help="auto: try the conversion strategies in the simulator and keep the fastest; g2: the G2 one",
    )
    ap.add_argument("--sim", action="store_true")
    ap.add_argument(
        "--fl",
        action="store_true",
        help="qkvq f32: also emit gemm_stripe_first / gemm_stripe_last",
    )
    ap.add_argument(
        "--fl-loop",
        type=int,
        default=1,
        help="row pairs per loop body of first / last (0 = unrolled)",
    )
    ap.add_argument("-o", default=None)
    ap.add_argument("--asm", default=None)
    ap.add_argument(
        "--obj-asm",
        default=None,
        help="gemm_stripe as a standalone assembler function (no inline asm)",
    )
    a = ap.parse_args()
    cfg = Cfg2(a.m, a.k, a.n, a.case, a.kpad, a.suffix, half=a.half, ctype=a.ctype)
    strat = None
    if (
        a.strat == "auto"
    ):  # simulate strategies x column-pairs per segment, keep the fastest within the code budget
        best = None
        C = cfg.M8 // 2 if cfg.bq else cfg.N8 // 2
        for st in default_strats(cfg):
            # measured (LOG.md G2.5): for [n0][k0] B (fa_ab) the vmul path lost on hardware (0.97 vs 0.94 us/call at
            # 64x64x64) although it simulates 66 cycles shorter; keep the port path there
            if st.get("b") == "vmul" and not cfg.b_shuffled:
                continue
            for cols in (
                [a.cols] if a.cols else [c for c in range(1, C + 1) if C % c == 0]
            ):
                try:
                    nb = sum(
                        1
                        for l in asm_lines(cfg, cols=cols, strat=st)
                        if not l.startswith(".") and not l.endswith(":")
                    )
                    if nb > a.max_bundles:
                        continue
                    s_, e_ = simulate(cfg, cols, st)
                except Exception:
                    continue
                if not e_ and (best is None or s_.cycles < best[0]):
                    best = (s_.cycles, st, cols, nb)
        if best is None:
            sys.exit(
                "no strategy simulated clean within --max-bundles %d (or --half missing for the gemm_stripe cases)"
                % a.max_bundles
            )
        strat, a.cols = best[1], best[2]
        print("strategy", strat, "cols", a.cols, "bundles", best[3])
    if a.sim:
        s, errs = simulate(cfg, a.cols, strat)
        ideal = cfg.M8 * cfg.N8 * cfg.K8
        print(
            "sim %s %dx%dx%d: cycles=%d ideal=%d (%.0f%%) errors=%d"
            % (
                a.case,
                a.m,
                a.k,
                a.n,
                s.cycles,
                ideal,
                100.0 * ideal / s.cycles,
                len(errs),
            )
        )
        for e in errs[:15]:
            print("  ", e)
        if errs:
            sys.exit(1)
    if a.asm:
        with open(a.asm, "w") as f:
            f.write(
                "\t.text\n\t.p2align 4\n\t.globl f\nf:\n"
                + "\n".join(asm_lines(cfg, "0", a.cols, strat))
                + "\n"
            )
    if a.obj_asm:
        with open(a.obj_asm, "w") as f:
            f.write(
                obj_text(
                    cfg,
                    asm_lines(cfg, "${:uid}", a.cols, strat or default_strats(cfg)[0]),
                )
            )
    if a.o:
        extra = []
        strat = strat or default_strats(cfg)[0]
        if (
            a.fl
        ):  # F32c: gemm_stripe_first (overwrite) and gemm_stripe_last (accumulate + bf16 in place) too
            import copy

            for fl in ("first", "last"):
                c2 = copy.copy(cfg)
                c2.fl = fl
                st2 = dict(strat)
                if (
                    a.fl_loop
                ):  # program memory: first / last as jnz loops over a.fl_loop row pairs
                    st2["loop"] = a.fl_loop
                if a.sim:
                    s2, e2 = simulate(c2, a.cols, dict(st2))
                    print(
                        "sim %s: cycles=%d ideal=%d (%.0f%%) errors=%d"
                        % (fl, s2.cycles, ideal, 100.0 * ideal / s2.cycles, len(e2))
                    )
                    if e2:
                        print("  ", e2[:5])
                        sys.exit(1)
                extra.append(
                    (
                        c2,
                        asm_lines(c2, "${:uid}", a.cols, dict(st2)),
                        "gemm_stripe_" + fl,
                    )
                )
        with open(a.o, "w") as f:
            f.write(ll_text(cfg, asm_lines(cfg, "${:uid}", a.cols, strat), extra))


if __name__ == "__main__":
    main()

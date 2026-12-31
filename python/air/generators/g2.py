#!/usr/bin/env python3
"""Generator of gemm_stripe, the per-core AIE2P microkernel of the bfp16 GEMM (programming_examples/
matrix_multiplication/bfp16_generated_asm), as a standalone assembler function.

One call accumulates an m x n f32 tile of C with the product of an m x k strip of A and a k x n strip of B
(--m, --k, --n), all in 8x8 blocks; on a tile's first K step (its `first` argument) it writes the product instead,
so C needs no clearing:
  A  bfp16ebs8 (72 B blocks [m0][k0]), order [m2][k1][m1]: row pairs, then k, then the two rows of a pair
  B  bfp16ebs8 (72 B blocks [n0][k0]), order [n2][k1][n1]
  C  f32, two halves --half elements apart (row m1 = 0 / 1 of each row pair), each [m2][n2][n1][m0][n0]

Schedule: 2x2 blocks of 8x8 C tiles (a row pair x a column pair), one accumulation chain per tile; the chains of
consecutive blocks rotate over dm0..dm4 so a block's C loads overlap the previous block's VMACs. A and B
stream through the lf0 / lf1 fifos (fill.512 / pop.576) into ex0..ex5 / ex6..ex11; the A stream
restarts per block, the B stream per row pair. C tiles are loaded and stored as accumulator quarters (vlda / vst bm).
Everything is list-scheduled (dependences with operand cycles, slots and functional-unit stages from
llvm-aie's AIE2P scheduling model): one segment for the whole call, or a jnz loop over row pairs (--cols).
The strategy search simulates every strategy and loop body size with sim3 and keeps the fastest error-free kernel
within --max-bundles; --sim reports its simulation, --obj-asm writes it.
"""

import argparse
import heapq
import re
import sys

from .sim3 import Sim


def fmt(bd):
    """one bundle: the slot texts in the assembler's slot order"""
    order = ("lda", "ldb", "st", "alu", "mv", "lng", "vec")
    parts = [bd[s] for s in order if s in bd]
    return "; ".join(parts) if parts else "nop"


ESZ = 4  # bytes per C element (f32)
# the four 512-bit quarters of an accumulator dm
QN = ("bmll", "bmlh", "bmhl", "bmhh")

# functional-unit stages (llvm-aie AIE2PGenSchedule.td)
RES = {
    "c_ld": [("AGI", 0), ("DMADA", 1), ("DMWM", 6)],  # vlda bm (8721)
    "st_bm": [("DMXWRS", 1), ("DMADS", 1)],  # vst bm (9903)
}


class Cfg2:
    """problem shape in 8x8 blocks, and the element distance between the two C halves; with bsplit, B's second half
    of columns (n / 2 ..) comes from a second buffer (one row pair only)"""

    def __init__(self, m, k, n, half, bsplit=False, cstride=64):
        assert (
            m % 16 == 0 and n % 16 == 0 and k % 8 == 0
        ), "m, n multiples of 16, k of 8"
        self.M8, self.K8, self.N8 = m // 8, k // 8, n // 8
        self.half = half
        self.bsplit = bsplit
        self.cs = cstride  # elements between C's column blocks (an 8x8 block is 64)
        assert cstride % 64 == 0
        assert not bsplit or (
            m == 16 and n % 32 == 0
        ), "bsplit: m 16, n a multiple of 32"


class Lay2:
    """byte offsets of the A / B blocks and C element offsets; for the simulator, the A / B tile at each address and
    the C quarter (64 B) at each address, from the bases abase / bbase / cbase"""

    def __init__(self, cfg, abase, bbase, cbase, bbase2=None):
        self.cfg, self.K8 = cfg, cfg.K8
        self.a_tiles, self.b_tiles = {}, {}
        for mt in range(cfg.M8):
            for kt in range(cfg.K8):
                self.a_tiles[abase + self.a_off(mt, kt)] = ("A", mt, kt)
        h = cfg.N8 // 2 if cfg.bsplit else cfg.N8
        for nt in range(cfg.N8):
            for kt in range(cfg.K8):
                base, t = (bbase, nt) if nt < h else (bbase2 or 0, nt - h)
                self.b_tiles[base + self.b_off(t, kt)] = ("B", nt, kt)
        self.c_chunks = {}
        for mt in range(cfg.M8):
            for nt in range(cfg.N8):
                base = cbase + self.c_off(mt, nt) * ESZ
                for i in range(4):
                    self.c_chunks[base + 64 * i] = ((mt, nt), (i,))

    def a_off(self, mt, kt):
        return ((mt // 2 * self.cfg.K8 + kt) * 2 + mt % 2) * 72

    def b_off(self, nt, kt):
        return ((nt // 2 * self.cfg.K8 + kt) * 2 + nt % 2) * 72

    def c_off(self, mt, nt):
        c = self.cfg
        return (
            (mt % 2) * c.half
            + ((mt // 2) * (c.N8 // 2) + nt // 2) * 2 * c.cs
            + (nt % 2) * c.cs
        )

    def a_tile(self, addr):
        return self.a_tiles.get(addr)

    def b_tile(self, addr):
        return self.b_tiles.get(addr)


def canon(r):
    m = re.match(r"e?x(\d+)$", r)
    return "v" + m.group(1) if m else r


class Seg:
    """list scheduler: program order, RAW/WAR/WAW with operand cycles, slots, functional-unit stages."""

    def __init__(self):
        self.ops = []
        self.notail = False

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
                    preds[i].append((j, ro - wo + 1))
                if r in lastw:
                    j, wo2 = lastw[r]
                    preds[i].append((j, wo2 - wo + 1))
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
        sw = 1 if self.notail else 5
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
        # priority tweaks (stagger)
        height = [h + op.get("bias", 0) for h, op in zip(height, ops)]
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


class Gen2:
    CSETS = (("p2", "p3"), ("p4", "p5"))
    PTRS = ("p0", "p1", "p6", "p2", "p3", "p4", "p5", "p7")

    def __init__(self, cfg, cols, strat):
        self.cfg = cfg
        self.cols = cols
        self.strat = strat
        self.lay = Lay2(cfg, 0, 0, 0)
        self.ptr = {p: 0 for p in self.PTRS}
        self.mregs = {}
        self.lines = []
        self.nlab = 0
        self.last_block = self.restored = self.mregs_folded = False

    def mreg(self, d):
        if d not in self.mregs:
            assert len(self.mregs) < 8, "out of modifier registers"
            self.mregs[d] = "m%d" % len(self.mregs)
        return self.mregs[d]

    def move(self, seg, p, target):
        d = target - self.ptr[p]
        if d:
            if -512 <= d < 512 and d % 32 == 0:  # paddb immediate range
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

    def nptr(self):
        """one C pointer per n1 column block, m1 by immediate, when n1's distance does not fit an immediate (a C
        quarter's vlda / vst offset is in [-512, 511]); else one per m1 half, n1 by immediate
        """
        return self.cfg.cs * ESZ + 192 > 511

    def c_ptrs(self, rp, cp, cset):
        """byte offsets of the C pointer pair cset for block (rp, cp)"""
        lay = self.lay
        if self.nptr():
            return {
                cset[0]: lay.c_off(2 * rp, 2 * cp) * ESZ,
                cset[1]: lay.c_off(2 * rp, 2 * cp + 1) * ESZ,
            }
        return {
            cset[0]: lay.c_off(2 * rp, 2 * cp) * ESZ,
            cset[1]: lay.c_off(2 * rp + 1, 2 * cp) * ESZ,
        }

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

    def bstream(self, seg, ex, A=False):
        """one 72 B bfp16 tile from the lf1 (B) / lf0 (A) stream into ex (fill first if the fifo holds < 8 B)"""
        p, lf, pos, lv = (
            ("p0", "lf0", "r24", "alevel") if A else ("p1", "lf1", "r25", "level")
        )
        rd, wr = [(p, 0), (lf, 6), (pos, 0)], [(p, 1), (lf, 7), (pos, 1)]
        sl = ("ldb", "lda")
        if getattr(self, lv) + 64 < 72:
            seg.add(sl, "fill.512 [%s, %s, %s]" % (p, lf, pos), rd, wr)
            setattr(self, lv, getattr(self, lv) + 64)
            self.ptr[p] += 64
        seg.add(sl, "pop.576 %s, [%s, %s, %s]" % (ex, p, lf, pos), rd, wr + [(ex, 8)])
        setattr(self, lv, getattr(self, lv) - 8)
        self.ptr[p] += 64

    def block(self, seg, rp, cp, cset):
        """one 2x2 block of 8x8 C tiles (row pair rp, column pair cp): load the four f32 C tiles, K8 k steps of
        A / B pops and four VMACs, store the tiles. Chain c = m1 + 2 * n1 accumulates in dm((arot + c) mod 5).
        """
        cfg = self.cfg
        for p, v in self.c_ptrs(rp, cp, cset).items():
            self.move(seg, p, v)
        P0, P1 = cset
        if self.nptr():
            assert cfg.half * ESZ + 192 <= 511, "neither C distance fits an immediate"
            caddr = lambda m1, n1: ((P0 if n1 == 0 else P1), m1 * cfg.half * ESZ)
        else:
            caddr = lambda m1, n1: ((P0 if m1 == 0 else P1), n1 * cfg.cs * ESZ)
        chains = [(m1, n1) for n1 in range(2) for m1 in range(2)]
        acc = [(self.arot + c) % 5 for c in range(4)]
        self.arot += 4
        # restart the A stream at this row pair (the fifo is empty: 144*K8 B per row pair)
        self.move(seg, "p0", self.lay.a_off(2 * rp, 0))
        assert self.alevel == 0
        seg.add(("alu",), "movx r24, #0", [], [("r24", 1), ("lf0", 1)])
        # byte offsets of the (m1 0, n1 0) and (m1 1, n1 0) tiles
        X0 = self.lay.c_off(2 * rp, 2 * cp) * ESZ
        X1 = self.lay.c_off(2 * rp + 1, 2 * cp) * ESZ
        xof = lambda m1, n1, i: (X0 if m1 == 0 else X1) + n1 * cfg.cs * ESZ + 64 * i
        # memory tokens mem<byte offset>: each C quarter's store comes after its load
        for c, m1, n1, i in self.qorder(chains, False):
            p, off = caddr(m1, n1)
            seg.add(
                ("lda",),
                "vlda %s%d, [%s, #%d]" % (QN[i], acc[c], p, off + 64 * i),
                [(p, 0), ("mem%d" % xof(m1, n1, i), 0)],
                [("q%d_%d" % (acc[c], i), 7)],
                RES["c_ld"] + self.cbank(m1),
            )
        for kt in range(cfg.K8):
            ea = []
            for m1 in range(2):
                ea.append(self.aex[self.arot2 % len(self.aex)])
                self.arot2 += 1
                self.bstream(seg, ea[-1], A=True)
            eb = []
            for n1 in range(2):
                eb.append(self.bex[self.brot % len(self.bex)])
                self.brot += 1
                self.bstream(seg, eb[-1])
            conf = "r10" if kt == 0 else "r11"
            for c, (m1, n1) in enumerate(chains):
                a = acc[c]
                seg.add(
                    ("vec",),
                    "vmac.f dm%d, dm%d, %s, %s, %s" % (a, a, ea[m1], eb[n1], conf),
                    [(ea[m1], 0), (eb[n1], 0), (conf, 0)]
                    + [("q%d_%d" % (a, q), 3) for q in range(4)],
                    [("q%d_%d" % (a, q), 6) for q in range(4)],
                )
                if self.last_block and self.strat.get("stagger"):
                    # last block of the call: chains finish one after another so their stores overlap the rest
                    seg.ops[-1]["bias"] = (3 - c) * self.strat["stagger"]
        for c, m1, n1, i in self.qorder(chains, self.strat.get("so") == "qi"):
            p, off = caddr(m1, n1)
            seg.add(
                ("st",),
                "vst %s%d, [%s, #%d]" % (QN[i], acc[c], p, off + 64 * i),
                [(p, 0), ("q%d_%d" % (acc[c], i), 0)],
                [("mem%d" % xof(m1, n1, i), 1)],
                RES["st_bm"] + self.cbank(m1),
            )

    @staticmethod
    def qorder(chains, qi):
        """C quarter accesses (c, m1, n1, quarter): chain by chain, or (qi) the two m1 halves alternate quarter by
        quarter (per n1 pair), so loads and stores running side by side can sit in different banks
        """
        if qi:
            return [
                (c, m1, n1, i)
                for n1_ in range(2)
                for i in range(4)
                for c, (m1, n1) in enumerate(chains)
                if n1 == n1_
            ]
        return [(c, m1, n1, i) for c, (m1, n1) in enumerate(chains) for i in range(4)]

    @staticmethod
    def cbank(m1):
        """a C load and a C store of the same m1 half (one L1 bank in the GEMM's layout) never share a cycle (both
        access memory one cycle after issue, RES c_ld DMADA / st_bm DMADS)
        """
        return [("CBANK%d" % m1, 1)]

    def rows(self, rps, loop=None, nxt=None, seg=None):
        cfg = self.cfg
        seg = seg or Seg()
        u = 0
        for rp in rps:
            self.move(seg, "p1", 0)
            assert self.level == 0
            seg.add(("mv",), "mov r25, #0", [], [("r25", 1), ("lf1", 1)])
            for cp in range(cfg.N8 // 2):
                if cfg.bsplit and cp == cfg.N8 // 4:
                    # the second B buffer (r5, from the 7th argument): restart the stream there
                    assert self.level == 0
                    seg.add(("st",), "movs p1, r5", [("r5", 0)], [("p1", 1)])
                    self.ptr["p1"] = 0
                    seg.add(("mv",), "mov r25, #0", [], [("r25", 1), ("lf1", 1)])
                self.last_block = (
                    rp == rps[-1]
                    and cp == cfg.N8 // 2 - 1
                    and nxt is None
                    and loop is None
                )
                self.block(seg, rp, cp, self.CSETS[u % 2])
                u += 1
            self.last_block = False
        if nxt is not None:
            for p, v in self.targets(nxt).items():
                self.move(seg, p, v)
        elif loop is None:
            for p, r in (("p0", "r12"), ("p1", "r13"), ("p2", "r14")):
                seg.add(("st",), "movs %s, %s" % (p, r), [(r, 0)], [(p, 1)])
            self.restored = True
        if loop is None:
            self.fold(seg)
        return seg.schedule(loop)

    def fold(self, seg):
        """unrolled kernel = one segment: the modifier constants are list-scheduled with everything else"""
        if self.single:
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
            seg.notail = True

    def targets(self, rp):
        """pointer offsets at the start of row pair rp"""
        tgt = {"p0": self.lay.a_off(2 * rp, 0), "p1": 0}
        tgt.update(self.c_ptrs(rp, 0, self.CSETS[0]))
        if self.cfg.N8 // 2 >= 2:
            tgt.update(self.c_ptrs(rp, 1, self.CSETS[1]))
        return tgt

    def generate(self):
        cfg = self.cfg
        R = cfg.M8 // 2
        # both streamed: A in ex0..ex5, B in ex6..ex11
        self.aex = ["ex%d" % i for i in range(6)]
        self.bex = ["ex%d" % i for i in range(6, 12)]
        self.brot, self.level, self.arot, self.arot2, self.alevel = 0, 0, 0, 0, 0
        # row pairs per loop body: the dm rotation must be uniform across iterations
        if self.cols and not 1 <= self.cols <= R:
            raise ValueError(
                f"--cols {self.cols}: a loop body takes 1 to {R} row pairs (m / 16)"
            )
        RU = self.cols or 1
        while R % RU or (RU < R and (RU * cfg.N8 // 2) % 5):
            RU += 1
        self.single = R // RU < 2
        setup = Seg()
        setup.add(("lda", "alu", "mv"), "mova r11, #780", [], [("r11", 1)])
        # r10: the config of a chain's first VMAC, 780 | first (bit 0 zeroes the accumulator it reads): with first
        # (r2) set, the C tiles loaded ahead of it are ignored and the call writes C instead of accumulating into it
        setup.add(("alu",), "or r10, r2, r11", [("r2", 0), ("r11", 0)], [("r10", 1)])
        setup.add(("mv",), "mov r12, p0", [("p0", 0)], [("r12", 1)])
        setup.add(("mv",), "mov r13, p1", [("p1", 0)], [("r13", 1)])
        setup.add(("mv",), "mov r14, p2", [("p2", 0)], [("r14", 1)])
        for p in ("p3", "p4", "p5"):
            setup.add(("st",), "movs %s, p2" % p, [("p2", 0)], [(p, 1)])
            self.ptr[p] = 0
        if self.single:
            # setup, pointer moves and the whole body in one list-scheduled segment
            for p, v in self.targets(0).items():
                self.move(setup, p, v)
            self.emit(self.rows(list(range(R)), seg=setup))
        else:
            self.emit(setup.schedule())
            first = Seg()
            for p, v in self.targets(0).items():
                self.move(first, p, v)
            self.emit(first.schedule())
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
                tgt = self.targets(i * RU)
                for p in tgt:
                    assert tgt[p] == start[p] + i * delta[p], ("non-uniform rows", p)
            # the pointers after the last iteration (code after the loop sees these)
            for p in self.PTRS:
                self.ptr[p] = start[p] + (R // RU) * delta[p]
            self.emit(body)
        if not self.restored:
            end = Seg()
            for p, r in (("p0", "r12"), ("p1", "r13"), ("p2", "r14")):
                end.add(("st",), "movs %s, %s" % (p, r), [(r, 0)], [(p, 1)])
            self.emit(end.schedule())
        if not self.mregs_folded:
            consts = Seg()
            for d, r in self.mregs.items():
                consts.add(("lng",), "movxm %s, #%d" % (r, d), [], [(r, 1)])
            self.lines[0:0] = [fmt(b) for b in consts.schedule()]
        self.lines.append(".p2align 4")
        return self.lines


# Strategies the search tries (with every row-pair count per loop body): so = "qi" stores the two m1 halves
# quarter by quarter; stagger = priority step between the last block's chains. Every one keeps a C load and a C store
# of one bank out of the same bundle (cbank): on hardware that costs a stall cycle, the simulator does not
# model it.
STRATS = [
    dict(so="qi", stagger=4),
    dict(so="qi"),
    dict(),
]


def asm_lines(cfg, uid, cols, strat):
    lines = Gen2(cfg, cols, strat).generate()
    return [l.replace("UID", uid) for l in lines]


def simulate(cfg, cols, strat):
    """Simulate the call accumulating into C (first = 0) and writing it (first = 1): the second may read no
    accumulator. Returns the first simulation (its cycle count) and the errors of both.
    """
    s, errs = simulate_one(cfg, cols, strat, 0)
    errs += ["first=1: " + e for e in simulate_one(cfg, cols, strat, 1)[1]]
    return s, errs


def simulate_one(cfg, cols, strat, first):
    AB, BB, CB = 0x10000, 0x20000, 0x40000
    prog, labels = [], {}
    for l in asm_lines(cfg, "UID", cols, strat):
        if l.startswith(".p2align"):
            continue
        if l.endswith(":"):
            labels[l[:-1]] = len(prog)
            continue
        prog.append(l)
    BB2 = 0x30000
    s = Sim(Lay2(cfg, AB, BB, CB, BB2))
    init = {"p0": AB, "p1": BB, "p2": CB}
    errs = s.run(
        prog, labels, dict(init, r2=first, **({"r5": BB2} if cfg.bsplit else {}))
    )
    for r in ("p0", "p1", "p2"):
        if s.regs.get(r) != init[r]:
            errs.append("pointer %s not restored" % r)
    nv = cfg.M8 * cfg.N8 * cfg.K8
    if s.vmacs != nv:
        errs.append("vmacs %d != %d" % (s.vmacs, nv))
    return s, errs


def obj_text(lines, name="gemm_stripe", bsplit=False):
    """The kernel as a standalone assembler function (no inline asm: stock Peano assembles it to an object).
    Peano's AIE2P calling convention (llvm-aie AIE2PCallingConv.td CSR_AIE2P, and clang output of a probe):
    gemm_stripe(a, b, cbase, s, stripe, first): pointers in p0, p1, p2, i32 in r0..r2; r8..r15, p6, p7 and lr are
    callee-saved, vector registers are caller-saved; ret lr has 5 delay slots.
    The body expects p0 = A, p1 = B, p2 = C + s * stripe elements (the C pointer of this strip), r2 = first: 1 on
    the first K step of a C tile, whose VMACs then ignore the C they load (C = A B), else 0 (C += A B).
    With bsplit, gemm_stripe(a, b, cbase, s, stripe, first, b2): b2 (the second half of B's columns) in p3, kept in
    r5 for the body.
    """
    body = "\n".join(lines).replace("${:uid}", "0")
    reg = r"(?<![\w.])(r\d+|p\d)(?!\w)"
    used = set(re.findall(reg, body))
    # r3..r7 hold no argument: the body's callee-saved scalars move to those it does not use and need no save.
    free = [r for r in ["r%d" % i for i in range(2, 8)] if r not in used]
    csr = [r for r in ["r%d" % i for i in range(8, 16)] + ["p6", "p7"] if r in used]
    ren = {r: free.pop(0) for r in csr if r.startswith("r") and free}
    body = re.sub(reg, lambda m: ren.get(m.group(1), m.group(1)), body)
    csr = [r for r in csr if r not in ren]
    frame = (4 * len(csr) + 63) // 64 * 64  # paddxm immediates are multiples of 64
    esz = 2  # log2 of ESZ
    out = [
        "\t.text",
        "\t.p2align 4",
        "\t.globl " + name,
        "\t.type " + name + ",@function",
        name + ":",
    ]
    if bsplit:
        assert "r5" not in ren.values() and "r5" not in csr, "r5 holds b2"
        out += ["mov r5, p3"]
    if frame:
        out += ["paddxm [sp], #%d" % frame]
        out += ["st %s, [sp, #-%d]" % (r, frame - 4 * i) for i, r in enumerate(csr)]
    # p2 += (s * stripe) << esz (mul visible at +2, the rest at +1). r0, r1 and the scratch registers are
    # dead before the body reads its own registers.
    out += [
        "mul r0, r0, r1; mova r7, #%d; mov r6, p2" % esz,
        "nop",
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


def cast_text(name):
    """`name`(s, d, n): d[i] = bf16(s[i]) for i < n, round to nearest even (it sets crRnd to conv_even); n a
    multiple of 128, at least 256. d may be s: each 128-value block is loaded (8 x 64 B into accumulator quarters)
    before its four 64 B bf16 stores, which land below every block not yet loaded. One load and, in the loop,
    one store per cycle: a zero-overhead loop over the blocks after the first, the last block's stores in the
    delay slots of ret. The bundles around the loop are padded with nops so that its first and last bundles start
    on 16-byte boundaries, as the hardware loop needs."""
    body = name + "_body"
    end = name + "_end"
    lines = [
        "mova r1, #128; nopx",
        "vlda bmll4, [p0], #64; movxm ls, #" + body,
        "vlda bmlh4, [p0], #64; movxm le, #" + end,
        "vlda bmhl0, [p0], #64; ltu r27, r1, r0",
        "vlda bmhh0, [p0], #64; sel.nez r0, r0, r1, r27",
        "vlda bmhl1, [p0], #64; add r0, r0, #-1; mov r1, #-7",
        "vlda bmhh1, [p0], #64; lshl r0, r0, r1",
        "vlda bmhl2, [p0], #64; add r0, r0, #1; mov crrnd, #12",
        "vlda bmhh2, [p0], #64; nopb; nops; nopx; add.nc lc, r0, #-1; nopv",
        body + ":",
        "vlda bmll4, [p0], #64; nopb; nops; nopxm; nopv",
        "vlda bmlh4, [p0], #64; nopb; nops; nopxm; nopv",
        "vlda bmhl0, [p0], #64; nopb; nops; nopxm; nopv",
        "vlda bmhh0, [p0], #64; nopb; nops; nopxm; nopv",
        "vlda bmhl1, [p0], #64; nopb; vst.conv.bf16.fp32 cml4, [p1], #64; nopxm; nopv",
        "vlda bmhh1, [p0], #64; vst.conv.bf16.fp32 cmh0, [p1], #64; nopx",
        "vlda bmhl2, [p0], #64; vst.conv.bf16.fp32 cmh1, [p1], #64",
        end + ":",
        "vlda bmhh2, [p0], #64; nopb; vst.conv.bf16.fp32 cmh2, [p1], #64; nopxm; nopv",
        "nopa; nopb; nopx",
        "nop",
        "ret lr",
        "vst.conv.bf16.fp32 cml4, [p1], #64",
        "vst.conv.bf16.fp32 cmh0, [p1], #64",
        "vst.conv.bf16.fp32 cmh1, [p1], #64",
        "vst.conv.bf16.fp32 cmh2, [p1], #64",
        "nop",
    ]
    head = [
        "\t.text",
        "\t.p2align 4",
        "\t.globl " + name,
        "\t.type " + name + ",@function",
        name + ":",
    ]
    return "\n".join(head + lines + [".p2align 4"]) + "\n"


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--m", type=int, required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument(
        "--half",
        type=int,
        required=True,
        help="elements between the two C halves",
    )
    ap.add_argument(
        "--cols",
        type=int,
        default=0,
        help="row pairs per loop body (0 = try every divisor of m / 16)",
    )
    ap.add_argument(
        "--max-bundles",
        type=int,
        default=700,
        help="code budget of the strategy search (bundles)",
    )
    ap.add_argument("--sim", action="store_true", help="simulate the chosen kernel")
    ap.add_argument(
        "--cstride",
        type=int,
        default=64,
        help="elements between C's column blocks within a row block (default 64: contiguous)",
    )
    ap.add_argument(
        "--bsplit",
        action="store_true",
        help="B's second half of columns from a 7th argument (a second buffer); m 16",
    )
    ap.add_argument(
        "--name",
        default="gemm_stripe",
        help="symbol of the function (kernels for several tiles linked into one design need distinct names)",
    )
    ap.add_argument(
        "--obj-asm",
        default=None,
        help="write gemm_stripe, and gemm_stripe_cast (the C tile's in-place f32 -> bf16 cast), as standalone "
        "assembler functions",
    )
    a = ap.parse_args()
    cfg = Cfg2(a.m, a.k, a.n, a.half, a.bsplit, a.cstride)
    # simulate strategies x row pairs per loop body, keep the fastest within the code budget
    best = None
    R = cfg.M8 // 2
    for st in STRATS:
        for cols in [a.cols] if a.cols else [c for c in range(1, R + 1) if R % c == 0]:
            try:
                nb = sum(
                    1
                    for l in asm_lines(cfg, "UID", cols, st)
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
        sys.exit("no strategy simulated clean within --max-bundles %d" % a.max_bundles)
    strat, a.cols = best[1], best[2]
    print("strategy", strat, "cols", a.cols, "bundles", best[3])
    if a.sim:
        s, errs = simulate(cfg, a.cols, strat)
        ideal = cfg.M8 * cfg.N8 * cfg.K8
        print(
            "sim gemm_stripe %dx%dx%d: cycles=%d ideal=%d (%.0f%%) errors=%d"
            % (a.m, a.k, a.n, s.cycles, ideal, 100.0 * ideal / s.cycles, len(errs))
        )
        for e in errs[:15]:
            print("  ", e)
        if errs:
            sys.exit(1)
    if a.obj_asm:
        with open(a.obj_asm, "w") as f:
            f.write(
                obj_text(asm_lines(cfg, "${:uid}", a.cols, strat), a.name, a.bsplit)
            )
            f.write(cast_text(a.name + "_cast"))


if __name__ == "__main__":
    main()

"""Symbolic cycle simulator for gen/g2.py kernels (bf16 operands converted in-kernel); derived from sim2.py.

Symbolic cycle simulator for gen/g1.py kernels (general shapes, layouts, C types, modes).

Same timing convention as sim.py / RULES.md (reads at T+u-1, results visible at T+d). Accumulator registers are tracked
per 512-bit quarter (bmll/bmlh/bmhl/bmhh = quarters 0..3 of dm i; cml = 0,1; cmh = 2,3). Values are symbolic:
('acc', (mt, nt), quarter, count); vector inputs ('A', mt, kt) / ('B', nt, kt) from their addresses.
Fifo model: fill/pop load 64 B each from 64-aligned pointers, a pop consumes 72 B. A stream restart (pos register
r24/r25 = 0, then fill) is only allowed with an empty fifo: on hardware, bytes left over were not discarded (G1 tails).
"""

import re

QN = {
    "bmll": (0,),
    "bmlh": (1,),
    "bmhl": (2,),
    "bmhh": (3,),
    "cml": (0, 1),
    "cmh": (2, 3),
    "dm": (0, 1, 2, 3),
}
POSFIFO = {"r24": "lf0", "r25": "lf1"}


def qregs(name):
    m = re.match(r"(bmll|bmlh|bmhl|bmhh|cml|cmh|dm)(\d)$", name)
    return ["q%s_%d" % (m.group(2), q) for q in QN[m.group(1)]]


class SimError(Exception):
    pass


class Sim:
    """lay: object with a_tile(addr), b_tile(addr) -> tag or None, c_chunks: dict addr -> ((mt,nt), quarters),
    K8, mode ('acc' | 'over')."""

    def __init__(self, lay):
        self.lay = lay
        self.regs, self.pending, self.reads = {}, {}, {}
        self.mem = {}
        self.stores = {}
        self.bstores = {}
        self.opnd = dict(getattr(lay, "opnd_chunks", {}))
        for a, (tile, qs) in lay.c_chunks.items():
            self.mem[a] = (
                tuple(("acc", tile, q, 0) for q in qs)
                if lay.mode in ("acc", "last")
                else tuple(("junk",) for q in qs)
            )
        self.vmacs = 0
        self.errors = []

    def err(self, msg):
        self.errors.append(msg)
        if len(self.errors) > 30:
            raise SimError("\n".join(self.errors))

    def write(self, cyc, reg, val, desc):
        # x<i> is the mantissa part of ex<i>: writing one invalidates the other
        m = re.match(r"(e?)x(\d+)$", reg)
        if m:
            other = ("x" if m.group(1) else "ex") + m.group(2)
            self.pending.setdefault(cyc, []).append(
                (other, ("clobbered-by", reg), desc)
            )
        lst = self.pending.setdefault(cyc, [])
        for r, v, d in lst:
            if r == reg:
                self.err(
                    f"cycle {cyc}: two writes to {reg} in one cycle ({d} / {desc})"
                )
        lst.append((reg, val, desc))

    def at(self, cyc, fn):
        self.reads.setdefault(cyc, []).append(fn)

    def tile_at(self, addr):
        t = self.lay.a_tile(addr) or self.lay.b_tile(addr)
        return t or ("X", addr)

    def issue(self, T, op, pc):
        desc = f"@{T} pc{pc} {op}"
        m = re.match(r"(\S+)\s*(.*)$", op)
        mn, args = m.group(1), m.group(2)
        R = self.regs
        if mn.startswith("nop"):
            return None
        if mn == "vmul.f" and args.split(",")[1].strip().startswith(
            "y"
        ):  # bf16 Y x Y elementwise (x 1.0)
            d, s1, s2, cf = [x.strip() for x in args.split(",")]
            i1, i2 = int(s1[1:]), int(s2[1:])

            def rpy(T=T):
                a0, a1 = R.get("x%d" % (2 * i1)), R.get("x%d" % (2 * i1 + 1))
                o0, o1 = R.get("x%d" % (2 * i2)), R.get("x%d" % (2 * i2 + 1))
                if o0 != ("ONE",) or o1 != ("ONE",) or R.get(cf) != 60:
                    self.err(f"{desc}: vmul by-one operands {o0} {o1} cfg {R.get(cf)}")
                for qs, v in (((0, 1), a0), ((2, 3), a1)):
                    ok = v and v[0] in ("X", "S")
                    t = (
                        (("F",) + tuple(v[1:5]) + (("S",) if v[0] == "S" else ()))
                        if ok
                        else ("?",)
                    )
                    for q in qs:
                        self.write(T + 6, "q%s_%d" % (d[2:], q), t, desc)

            self.at(T, rpy)
            return None
        if mn == "vbcst.16":
            d, r = [x.strip() for x in args.split(",")]

            def rpb(T=T):
                self.write(T + 2, d, ("ONE",) if R.get(r) == 16256 else ("?",), desc)

            self.at(T, rpb)
            return None
        if mn == "vmov":
            d, r = [x.strip() for x in args.split(",")]

            def rpm(T=T):
                self.write(T + 2, d, R.get(r), desc)

            self.at(T, rpm)
            return None
        if mn in ("vmac.f", "vmul.f"):
            a = [x.strip() for x in args.split(",")]
            if mn == "vmac.f":
                d, acc, s1, s2, cf = a
            else:
                d, s1, s2, cf = a
                acc = None
            ctx = {}

            def r0(T=T):
                ctx["s1"], ctx["s2"], ctx["cf"] = R.get(s1), R.get(s2), R.get(cf)
                if acc is None:
                    self.finish_mac(T, d, None, ctx, desc)

            def r3(T=T):
                self.finish_mac(T, d, [R.get(q) for q in qregs(acc)], ctx, desc)

            self.at(T, r0)
            if acc is not None:
                self.at(T + 3, r3)
            return None
        mpop = re.match(r"(vlda|vldb)\.(pop\.576|fill\.512)$", mn)
        if mpop:
            ispop = mpop.group(2).startswith("pop")
            parts = [x.strip() for x in re.sub(r"[\[\]]", "", args).split(",")]
            dst, p, lf, pos = parts if ispop else [None] + parts
            ctx = {}

            def rp(T=T):
                ctx["p"] = R.get(p)
                if ctx["p"] % 64:
                    self.err(f'{desc}: unaligned stream pointer {ctx["p"]:#x}')
                self.write(T + 1, p, ctx["p"] + 64, desc)

            def rf(T=T):
                fifo = list(R.get(lf) or [])
                fifo.append((ctx["p"], 64))
                lvl = sum(n for _, n in fifo)
                if lvl > 128 + (72 if ispop else 0):
                    self.err(f"{desc}: fifo overflow {lvl}")
                if ispop:
                    if lvl < 72:
                        self.err(f"{desc}: fifo underflow {lvl}")
                    start, need, addr = fifo[0][0], 72, fifo[0][0]
                    while need > 0 and fifo:
                        s, n = fifo[0]
                        if s != addr:
                            self.err(f"{desc}: non-contiguous fifo {fifo}")
                            break
                        t = min(n, need)
                        need, addr = need - t, addr + t
                        if t == n:
                            fifo.pop(0)
                        else:
                            fifo[0] = (s + t, n - t)
                    self.write(T + 8, dst, self.tile_at(start), desc)
                self.write(T + 7, lf, tuple(fifo), desc)

            self.at(T, rp)
            self.at(T + 6, rf)
            return None
        if mn == "vldb":
            mm = re.match(
                r"(\w+),\s*\[(\w+)(?:,\s*#(-?\d+))?\](?:,\s*(#-?\d+|\w+))?$", args
            )
            h, p, imm, post = mm.group(1), mm.group(2), mm.group(3), mm.group(4)
            ctx = {}

            def rp(T=T):
                base = R.get(p)
                ctx["a"] = base + int(imm or 0)
                if post:
                    inc = int(post[1:]) if post.startswith("#") else R.get(post)
                    self.write(T + 1, p, base + inc, desc)

            def mem(T=T):
                t = self.opnd.get(ctx["a"])
                if t is None:
                    self.err(f'{desc}: vldb from non-operand address {ctx["a"]:#x}')
                self.write(T + 7, h, ("X",) + (t or ("?",)), desc)

            self.at(T, rp)
            self.at(T + 4, mem)
            return None
        if mn == "vshuffle":
            d, s1, s2, md = [x.strip() for x in args.split(",")]

            def rp(T=T):
                a, b, mode = R.get(s1), R.get(s2), R.get(md)
                ok = (
                    a
                    and b
                    and a[0] == "X"
                    and b[0] == "X"
                    and a[1:4] == b[1:4]
                    and a[4] == 0
                    and b[4] == 1
                    and mode in (52, 53)
                )
                if not ok:
                    self.err(f"{desc}: bad shuffle inputs {a} {b} mode {mode}")
                    v = ("?",)
                else:
                    v = ("S",) + a[1:4] + (mode - 52,)
                self.write(T + 1, d, v, desc)  # MV_Bypass forwarding (R25)

            self.at(T, rp)
            return None
        if mn == "vconv.fp32.bf16":
            d, s1 = [x.strip() for x in args.split(",")]

            def rp(T=T):
                v = R.get(s1)
                for q in qregs(d):
                    self.write(
                        T + 2,
                        q,
                        (
                            (("F",) + tuple(v[1:5]) + (("S",) if v[0] == "S" else ()))
                            if v and v[0] in ("X", "S")
                            else ("?",)
                        ),
                        desc,
                    )

            self.at(T, rp)
            return None
        if mn == "vconv.bfp16ebs8.fp32":
            d, s1 = [x.strip() for x in args.split(",")]

            def rp(T=T):
                qs = [R.get(q) for q in qregs(s1)]
                if R.get("crrnd") != 12:
                    self.err(f"{desc}: crrnd != 12")
                ok = (
                    all(q and q[0] == "F" for q in qs)
                    and len({q[1:4] for q in qs}) == 1
                    and [q[4] for q in qs] == [0, 0, 1, 1]
                )
                if not ok:
                    self.err(f"{desc}: bad conversion source {qs}")
                    v = ("?",)
                else:
                    kind, idx, kt = qs[0][1:4]
                    need = "S" if kind == "Bbf" and self.lay.b_shuffled else None
                    if kind == "Bbf" and self.lay.b_shuffled and qs[0][5:] != ("S",):
                        self.err(f"{desc}: B tile converted without transpose")
                    if kind == "Bbf" and not self.lay.b_shuffled and qs[0][5:]:
                        self.err(f"{desc}: B tile transposed but layout is [n0][k0]")
                    v = ("A" if kind == "Abf" else "B", idx, kt)
                self.write(T + 4, d, v, desc)

            self.at(T, rp)
            return None
        if mn in ("vlda.conv.fp32.bf16", "vlda", "vst.conv.bf16.fp32", "vst"):
            mm = re.match(
                r"(\w+),\s*\[(\w+)(?:,\s*#(-?\d+))?\](?:,\s*(#-?\d+|\w+))?$", args
            )
            h, p, imm, post = mm.group(1), mm.group(2), mm.group(3), mm.group(4)
            isload = mn.startswith("vlda")
            ctx = {}

            def rp(T=T):
                base = R.get(p)
                ctx["a"] = base + int(imm or 0)
                if post:
                    inc = int(post[1:]) if post.startswith("#") else R.get(post)
                    self.write(T + 1, p, base + inc, desc)
                if not isload:
                    ctx["v"] = tuple(R.get(q) for q in qregs(h))
                    if mn.startswith("vst.conv") and R.get("crrnd") != 12:
                        self.err(f"{desc}: crrnd != 12")

            def mem(T=T):
                a = ctx["a"]
                if isload and a in self.opnd:
                    t = self.opnd[a]
                    if (
                        mn == "vlda.conv.fp32.bf16"
                    ):  # bf16 operand chunk -> fp32 half of a staging accumulator
                        for q in qregs(h):
                            self.write(T + 7, q, ("F",) + t, desc)
                    else:  # plain 512-bit load into an x register
                        self.write(T + 7, h, ("X",) + t, desc)
                    return
                if self.lay.mode == "last" and mn == "vst.conv.bf16.fp32":
                    # F32c last: the f32 quarter at X is written as bf16 at cb + (X - cb) / 2 (c_f32_to_bf16(c, c, n))
                    cb = self.lay.cb
                    X = cb + 2 * (a - cb)
                    if X not in self.lay.c_chunks or (a - cb) % 32:
                        self.err(f"{desc}: bf16 store to {a:#x} matches no f32 quarter")
                        return
                    tile, qs = self.lay.c_chunks[X]
                    exp = tuple(("acc", tile, q, self.lay.K8) for q in qs)
                    if ctx["v"] != exp:
                        self.err(f'{desc}: bf16 store {ctx["v"]} expected {exp}')
                    self.bstores[a] = self.bstores.get(a, 0) + 1
                    f = a - (a - cb) % 64  # the f32 chunk these 32 bytes overwrite
                    if f in self.mem:
                        self.mem[f] = (("clobbered", a),)
                    return
                if a not in self.mem:
                    self.err(f"{desc}: C access to non-C address {a:#x}")
                    return
                tile, qs = self.lay.c_chunks[a]
                if len(qs) != len(qregs(h)):
                    self.err(f"{desc}: width mismatch")
                    return
                if isload:
                    if self.mem[a][0][0] == "clobbered":
                        self.err(
                            f"{desc}: load of f32 C chunk {a:#x} after a bf16 store overwrote it"
                        )
                    for q, v in zip(qregs(h), self.mem[a]):
                        self.write(T + 7, q, v, desc)
                else:
                    if self.bstores.get(a) or self.bstores.get(a + 32):
                        self.err(f"{desc}: f32 store over bf16 output at {a:#x}")
                    exp = tuple(("acc", tile, q, self.lay.K8) for q in qs)
                    if ctx["v"] != exp:
                        self.err(f'{desc}: store {ctx["v"]} expected {exp}')
                    self.mem[a] = ctx["v"]
                    self.stores[a] = self.stores.get(a, 0) + 1

            self.at(T, rp)
            self.at(T + 4, mem)
            return None
        if mn in ("padda", "paddb", "padds"):
            mm = re.match(r"\[(\w+)\],\s*(#-?\d+|\w+)$", args)
            p, inc = mm.group(1), mm.group(2)

            def rp(T=T):
                v = int(inc[1:]) if inc.startswith("#") else R.get(inc)
                self.write(T + 1, p, R.get(p) + v, desc)

            self.at(T, rp)
            return None
        if mn in ("add", "mul", "eqz", "mov", "movx", "mova", "movxm", "movs", "sub"):
            ops = [x.strip() for x in args.split(",")]
            lat = 2 if mn == "mul" else 1

            def val(x):
                return int(x[1:]) if x.startswith("#") else R.get(x)

            def rp(T=T):
                if mn == "add":
                    v = val(ops[1]) + val(ops[2])
                elif mn == "sub":
                    v = val(ops[1]) - val(ops[2])
                elif mn == "mul":
                    v = val(ops[1]) * val(ops[2])
                elif mn == "eqz":
                    v = 1 if val(ops[1]) == 0 else 0
                else:
                    v = val(ops[1])
                self.write(T + lat, ops[0], v, desc)
                if ops[0] in POSFIFO and v == 0 and R.get(POSFIFO[ops[0]]):
                    # HW (LOG.md G1): pos = 0 does not discard bytes left in the fifo; streams must end empty
                    self.err(
                        f"{desc}: stream restart with {R.get(POSFIFO[ops[0]])} left in the fifo"
                    )

            self.at(T, rp)
            return None
        if mn in ("jnz", "j"):
            a = [x.strip() for x in args.split(",")]
            return (mn, a[0] if mn == "jnz" else None, a[-1].lstrip("#"))
        raise SimError(f"unknown op {op}")

    def finish_mac(self, T, d, accv, ctx, desc):
        self.vmacs += 1
        s1, s2 = ctx["s1"], ctx["s2"]
        if ctx["cf"] != 780:
            self.err(f'{desc}: vmac config {ctx["cf"]}')
        ok = s1 and s2 and s1[0] == "A" and s2[0] == "B" and s1[2] == s2[2]
        if not ok:
            self.err(f"{desc}: bad operands {s1} {s2}")
            res = [("X",)] * 4
        else:
            tile, k = (s1[1], s2[1]), s1[2]
            if accv is None:
                if k != 0:
                    self.err(f"{desc}: vmul at k={k}")
                res = [("acc", tile, q, 1) for q in range(4)]
            else:
                exp = [("acc", tile, q, k) for q in range(4)]
                if accv != exp:
                    self.err(f"{desc}: acc {accv} expected {exp}")
                res = [("acc", tile, q, k + 1) for q in range(4)]
        for q, v in zip(qregs(d), res):
            self.write(T + 6, q, v, desc)

    def run(self, lines, labels, init, max_cycles=400000):
        self.regs.update(init)
        pc, T, branch, n = 0, 0, None, len(lines)
        while True:
            if T > max_cycles:
                raise SimError("cycle limit")
            for reg, v, d in self.pending.pop(T, []):
                self.regs[reg] = v
            if pc < n:
                for op in [o.strip() for o in lines[pc].split(";") if o.strip()]:
                    r = self.issue(T, op, pc)
                    if r:

                        def rj(T=T, r=r):
                            nonlocal branch
                            if r[0] == "j" or self.regs.get(r[1]):
                                branch = (T + 5, labels[r[2]])

                        self.at(T, rj)
            for fn in self.reads.pop(T, []):
                fn()
            if branch and branch[0] == T:
                pc, branch = branch[1], None
            else:
                pc += 1
            T += 1
            if pc >= n and not self.pending and not self.reads:
                break
        self.cycles = T
        if (
            self.lay.mode == "last"
        ):  # every bf16 32-byte granule of the tile written once, f32 stores at most once
            cb = self.lay.cb
            for X in self.lay.c_chunks:
                a = cb + (X - cb) // 2
                if self.bstores.get(a, 0) != 1:
                    self.err(
                        f"bf16 granule {a:#x} stored {self.bstores.get(a, 0)} times"
                    )
            for a in self.mem:
                if self.stores.get(a, 0) > 1:
                    self.err(f"C chunk {a:#x} stored {self.stores.get(a, 0)} times")
        else:
            for a in self.mem:
                if self.stores.get(a, 0) != 1:
                    self.err(f"C chunk {a:#x} stored {self.stores.get(a, 0)} times")
        return self.errors

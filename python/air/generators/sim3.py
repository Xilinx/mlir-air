"""Symbolic cycle simulator for the kernels g2 generates.

Timing convention: an operand is read at T+u-1 and a result is visible at T+d (llvm-aie's AIE2P scheduling model). Accumulator registers are tracked per
512-bit quarter (bmll/bmlh/bmhl/bmhh = quarters 0..3 of dm i). Values are symbolic: ('acc', (mt, nt), quarter, count);
vector inputs ('A', mt, kt) / ('B', nt, kt) from their addresses.
Fifo model: fill/pop load 64 B each from 64-aligned pointers, a pop consumes 72 B. A stream restart (pos register
r24/r25 = 0, then fill) is only allowed with an empty fifo: on hardware, bytes left over are not discarded.
"""

import re

QN = {
    "bmll": (0,),
    "bmlh": (1,),
    "bmhl": (2,),
    "bmhh": (3,),
    "dm": (0, 1, 2, 3),
}
POSFIFO = {"r24": "lf0", "r25": "lf1"}


def qregs(name):
    m = re.match(r"(bmll|bmlh|bmhl|bmhh|dm)(\d)$", name)
    return ["q%s_%d" % (m.group(2), q) for q in QN[m.group(1)]]


class SimError(Exception):
    pass


class Sim:
    """lay: object with a_tile(addr), b_tile(addr) -> tag or None, c_chunks: dict addr -> ((mt,nt), quarters), K8.
    C starts as the accumulator inputs (count 0); every chunk must be stored once with count K8.
    """

    def __init__(self, lay):
        self.lay = lay
        self.regs, self.pending, self.reads = {}, {}, {}
        self.mem = {}
        self.stores = {}
        for a, (tile, qs) in lay.c_chunks.items():
            self.mem[a] = tuple(("acc", tile, q, 0) for q in qs)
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
        if mn == "vmac.f":
            d, acc, s1, s2, cf = [x.strip() for x in args.split(",")]
            ctx = {}

            def r0(T=T):
                ctx["s1"], ctx["s2"], ctx["cf"] = R.get(s1), R.get(s2), R.get(cf)

            def r3(T=T):
                self.finish_mac(T, d, [R.get(q) for q in qregs(acc)], ctx, desc)

            self.at(T, r0)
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
        if mn in ("vlda", "vst"):
            mm = re.match(
                r"(\w+),\s*\[(\w+)(?:,\s*#(-?\d+))?\](?:,\s*(#-?\d+|\w+))?$", args
            )
            h, p, imm, post = mm.group(1), mm.group(2), mm.group(3), mm.group(4)
            isload = mn == "vlda"
            ctx = {}

            def rp(T=T):
                base = R.get(p)
                ctx["a"] = base + int(imm or 0)
                if post:
                    inc = int(post[1:]) if post.startswith("#") else R.get(post)
                    self.write(T + 1, p, base + inc, desc)
                if not isload:
                    ctx["v"] = tuple(R.get(q) for q in qregs(h))

            def mem(T=T):
                a = ctx["a"]
                if a not in self.mem:
                    self.err(f"{desc}: C access to non-C address {a:#x}")
                    return
                tile, qs = self.lay.c_chunks[a]
                if len(qs) != len(qregs(h)):
                    self.err(f"{desc}: width mismatch")
                    return
                if isload:
                    for q, v in zip(qregs(h), self.mem[a]):
                        self.write(T + 7, q, v, desc)
                else:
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
        if mn in ("add", "or", "mov", "movx", "mova", "movxm", "movs"):
            ops = [x.strip() for x in args.split(",")]

            def val(x):
                return int(x[1:]) if x.startswith("#") else R.get(x)

            def rp(T=T):
                if mn == "add":
                    v = val(ops[1]) + val(ops[2])
                elif mn == "or":
                    v = val(ops[1]) | val(ops[2])
                else:
                    v = val(ops[1])
                self.write(T + 1, ops[0], v, desc)
                if ops[0] in POSFIFO and v == 0 and R.get(POSFIFO[ops[0]]):
                    # on hardware, pos = 0 does not discard bytes left in the fifo; streams must end empty
                    self.err(
                        f"{desc}: stream restart with {R.get(POSFIFO[ops[0]])} left in the fifo"
                    )

            self.at(T, rp)
            return None
        if mn == "jnz":
            a = [x.strip() for x in args.split(",")]
            return (a[0], a[1].lstrip("#"))
        raise SimError(f"unknown op {op}")

    def finish_mac(self, T, d, accv, ctx, desc):
        self.vmacs += 1
        s1, s2 = ctx["s1"], ctx["s2"]
        # 780: accumulate; 781 (bit 0): the accumulator read is zero, only a chain's first VMAC of a call may
        if ctx["cf"] not in (780, 781):
            self.err(f'{desc}: vmac config {ctx["cf"]}')
        ok = s1 and s2 and s1[0] == "A" and s2[0] == "B" and s1[2] == s2[2]
        if not ok:
            self.err(f"{desc}: bad operands {s1} {s2}")
            res = [("X",)] * 4
        else:
            tile, k = (s1[1], s2[1]), s1[2]
            exp = [("acc", tile, q, k) for q in range(4)]
            if ctx["cf"] == 781 and k != 0:
                self.err(f"{desc}: zeroing VMAC at k step {k}")
            elif ctx["cf"] != 781 and accv != exp:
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
                            if self.regs.get(r[0]):
                                branch = (T + 5, labels[r[1]])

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
        for a in self.mem:
            if self.stores.get(a, 0) != 1:
                self.err(f"C chunk {a:#x} stored {self.stores.get(a, 0)} times")
        return self.errors

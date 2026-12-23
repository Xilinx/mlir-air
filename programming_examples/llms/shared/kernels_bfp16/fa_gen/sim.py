"""Symbolic cycle simulator for the generated AIE2P bundles (clean-room; timing from RULES.md).

Every op reads its operands at T+u-1 and makes results visible at T+d (RULES.md convention). Values are symbolic:
accumulator halves carry (tile, half, count), vector registers carry the tile they were popped from, so a VMAC that
reads a stale or wrong register, or a store of an unfinished tile, is reported. Only the mnemonics the generator
emits are modelled.
"""
import re

AB, BB, C0B, C1B = 0x10000, 0x30000, 0x50000, 0x58000  # symbolic base addresses


class SimError(Exception):
    pass


def split_ops(bundle):
    return [o.strip() for o in bundle.split(';') if o.strip()]


class Sim:
    def __init__(self, m2, n2, k1, half_bytes=None):
        self.m2, self.n2, self.k1 = m2, n2, k1
        self.T = m2 * n2
        self.strip = k1 * 2 * 72
        self.regs = {}
        self.pending = {}  # cycle -> list of (reg, value, opdesc)
        self.reads = {}  # cycle -> list of callbacks
        self.mem = {}
        self.memw = {}  # cycle -> list of (addr, val)
        self.memr = {}
        self.stores = {}
        for side, base in ((0, C0B), (1, C1B)):
            for bi in range(self.T):
                for n1 in range(2):
                    for h in range(2):
                        a = base + bi * 256 + n1 * 128 + h * 64
                        self.mem[a] = ('acc', a - h * 64, h, 0)
        self.vmacs = 0
        self.errors = []
        self.mt = {}  # plain x stores: address -> value (fused max sweep)

    # ---------- helpers
    def err(self, msg):
        self.errors.append(msg)
        if len(self.errors) > 20:
            raise SimError('\n'.join(self.errors))

    def tile_of(self, addr):
        if AB <= addr < AB + self.m2 * self.strip:
            off = addr - AB
            return ('A', off // 72) if off % 72 == 0 else ('X', addr)
        if BB <= addr < BB + self.n2 * self.strip:
            off = addr - BB
            return ('B', off // 72) if off % 72 == 0 else ('X', addr)
        return ('X', addr)

    def write(self, cyc, reg, val, desc):
        lst = self.pending.setdefault(cyc, [])
        for r, v, d in lst:
            if r == reg:
                self.err(f'cycle {cyc}: two writes to {reg} visible in the same cycle ({d} / {desc})')
        lst.append((reg, val, desc))

    def at(self, cyc, fn):
        self.reads.setdefault(cyc, []).append(fn)

    # ---------- op semantics
    def issue(self, T, op, pc):
        desc = f'@{T} pc{pc} {op}'
        m = re.match(r'(\S+)\s*(.*)$', op)
        mn, args = m.group(1), m.group(2)
        R = self.regs
        if mn in ('nop', 'nopa', 'nopb', 'nopx', 'nops', 'nopm', 'nopv', 'nopxm'):
            return None
        if mn == 'vmul.f':  # --cz chain start: the tile comes from the operands, k = 0
            d, s1, s2, cf = [x.strip() for x in args.split(',')]
            ctx = {}

            def r0m(T=T):
                ctx['s1'], ctx['s2'], ctx['cf'] = R.get(s1), R.get(s2), R.get(cf)

            def r3m(T=T):
                res = self.vmul(ctx['s1'], ctx['s2'], ctx['cf'], desc)
                self.write(T + 6, 'cml' + d[2:], res[0], desc)
                self.write(T + 6, 'cmh' + d[2:], res[1], desc)
            self.at(T, r0m)
            self.at(T + 3, r3m)
            return None
        if mn == 'vmac.f':
            d, a, s1, s2, cf = [x.strip() for x in args.split(',')]
            ctx = {}

            def r0(T=T):
                ctx['s1'], ctx['s2'], ctx['cf'] = R.get(s1), R.get(s2), R.get(cf)

            def r3(T=T):
                al, ah = R.get('cml' + a[2:]), R.get('cmh' + a[2:])
                res = self.vmac(al, ah, ctx['s1'], ctx['s2'], ctx['cf'], desc)
                self.write(T + 6, 'cml' + d[2:], res[0], desc)
                self.write(T + 6, 'cmh' + d[2:], res[1], desc)
            self.at(T, r0)
            self.at(T + 3, r3)
            return None
        mpop = re.match(r'(vlda|vldb)\.(pop\.576|fill\.512)$', mn)
        if mpop:
            ispop = mpop.group(2).startswith('pop')
            parts = [x.strip() for x in re.sub(r'[\[\]]', '', args).split(',')]
            if ispop:
                dst, p, lf, pos = parts
            else:
                p, lf, pos = parts
            ctx = {}

            def rp(T=T):
                ctx['p'] = R.get(p)
                self.write(T + 1, p, ctx['p'] + 64, desc)

            def rf(T=T):
                fifo = list(R.get(lf) or [])
                fifo.append((ctx['p'], 64))
                lvl = sum(n for _, n in fifo)
                if lvl > 128 + (72 if ispop else 0):
                    self.err(f'{desc}: fifo overflow {lvl}')
                if ispop:
                    if lvl < 72:
                        self.err(f'{desc}: fifo underflow {lvl}')
                    # take 72 contiguous bytes
                    start = fifo[0][0]
                    need, addr = 72, start
                    while need > 0 and fifo:
                        s, n = fifo[0]
                        if s != addr:
                            self.err(f'{desc}: non-contiguous fifo {fifo}')
                            break
                        t = min(n, need)
                        need -= t
                        addr += t
                        if t == n:
                            fifo.pop(0)
                        else:
                            fifo[0] = (s + t, n - t)
                    self.write(T + 8, dst, self.tile_of(start), desc)
                self.write(T + 7, lf, tuple(fifo), desc)
            self.at(T, rp)
            self.at(T + 6, rf)
            return None
        if mn in ('vldb', 'vlda') and not args.startswith('['):  # plain x load (the fused max sweep reads S)
            mm = re.match(r'(\w+),\s*\[(\w+)(?:,\s*#(-?\d+))?\](?:,\s*(#-?\d+|\w+))?$', args)
            x, p, imm, post = mm.group(1), mm.group(2), mm.group(3), mm.group(4)
            ctx = {}

            def rp(T=T):
                base = R.get(p)
                ctx['a'] = base + int(imm or 0)
                if post:
                    inc = int(post[1:]) if post.startswith('#') else R.get(post)
                    self.write(T + 1, p, base + inc, desc)

            def rm(T=T):
                a = ctx['a']
                self.write(T + 7, x, frozenset([self.mem.get(a, ('X', a))]), desc)
            self.at(T, rp)
            self.at(T + 4, rm)
            return None
        if mn == 'vmax_lt.bf16':
            d, _, s1, s2 = [x.strip() for x in args.split(',')]

            def r0(T=T):
                self.write(T + 2, d, (R.get(s1) or frozenset()) | (R.get(s2) or frozenset()), desc)
            self.at(T, r0)
            return None
        if mn == 'vst':  # plain x store (mt)
            mm = re.match(r'(\w+),\s*\[(\w+)(?:,\s*#(-?\d+))?\](?:,\s*(#-?\d+|\w+))?$', args)
            x, p, imm, post = mm.group(1), mm.group(2), mm.group(3), mm.group(4)

            def rp(T=T):
                base = R.get(p)
                a = base + int(imm or 0)
                self.mt[a] = R.get(x)
                if post:
                    inc = int(post[1:]) if post.startswith('#') else R.get(post)
                    self.write(T + 1, p, base + inc, desc)
            self.at(T, rp)
            return None
        if mn == 'vlda.conv.fp32.bf16':
            mm = re.match(r'(\w+),\s*\[(\w+)(?:,\s*#(-?\d+))?\](?:,\s*(#-?\d+|\w+))?$', args)
            h, p, imm, post = mm.group(1), mm.group(2), mm.group(3), mm.group(4)
            ctx = {}

            def rp(T=T):
                base = R.get(p)
                ctx['a'] = base + int(imm or 0)
                if post:
                    inc = int(post[1:]) if post.startswith('#') else R.get(post)
                    self.write(T + 1, p, base + inc, desc)

            def rm(T=T):
                a = ctx['a']
                if a not in self.mem:
                    self.err(f'{desc}: load from non-C address {a:#x}')
                self.write(T + 7, h, self.mem.get(a, ('X', a)), desc)
            self.at(T, rp)
            self.at(T + 4, rm)
            return None
        if mn == 'vst.conv.bf16.fp32':
            mm = re.match(r'(\w+),\s*\[(\w+)(?:,\s*#(-?\d+))?\](?:,\s*(#-?\d+|\w+))?$', args)
            h, p, imm, post = mm.group(1), mm.group(2), mm.group(3), mm.group(4)
            ctx = {}

            def rp(T=T):
                base = R.get(p)
                ctx['a'] = base + int(imm or 0)
                ctx['v'] = R.get(h)
                if post:
                    inc = int(post[1:]) if post.startswith('#') else R.get(post)
                    self.write(T + 1, p, base + inc, desc)
                if R.get('crrnd') != 12:
                    self.err(f'{desc}: crrnd != 12')

            def wm(T=T):
                a, v = ctx['a'], ctx['v']
                if a not in self.mem:
                    self.err(f'{desc}: store to non-C address {a:#x}')
                    return
                exp = ('acc', a - (a - (C0B if a < C1B else C1B)) % 128, ((a - (C0B if a < C1B else C1B)) % 128) // 64,
                       self.k1)
                if v != exp:
                    self.err(f'{desc}: store value {v} expected {exp}')
                self.mem[a] = v
                self.stores[a] = self.stores.get(a, 0) + 1
            self.at(T, rp)
            self.at(T + 4, wm)
            return None
        if mn in ('padda', 'paddb', 'padds'):
            mm = re.match(r'\[(\w+)\],\s*(#-?\d+|\w+)$', args)
            p, inc = mm.group(1), mm.group(2)

            def rp(T=T):
                v = int(inc[1:]) if inc.startswith('#') else R.get(inc)
                self.write(T + 1, p, R.get(p) + v, desc)
            self.at(T, rp)
            return None
        if mn in ('add', 'mul', 'eqz', 'mov', 'movx', 'mova', 'movxm', 'movs', 'sub'):
            ops = [x.strip() for x in args.split(',')]
            lat = 2 if mn == 'mul' else 1

            def val(x):
                if x.startswith('#'):
                    return int(x[1:])
                return R.get(x)

            def rp(T=T):
                if mn == 'add':
                    v = val(ops[1]) + val(ops[2])
                elif mn == 'sub':
                    v = val(ops[1]) - val(ops[2])
                elif mn == 'mul':
                    v = val(ops[1]) * val(ops[2])
                elif mn == 'eqz':
                    v = 1 if val(ops[1]) == 0 else 0
                else:
                    v = val(ops[1])
                self.write(T + lat, ops[0], v, desc)
            self.at(T, rp)
            return None
        if mn == 'jnz':
            r, lab = [x.strip() for x in args.split(',')]
            return ('jnz', r, lab.lstrip('#'))
        raise SimError(f'unknown op {op}')

    def vmac(self, al, ah, s1, s2, cf, desc):
        self.vmacs += 1
        bad = ('X', 0), ('X', 0)
        if cf != 780:
            self.err(f'{desc}: vmac config {cf}')
        if al and al[0] == 'ph':
            self.phantom = getattr(self, 'phantom', 0) + 1
            return al, ah
        if not (al and ah and al[0] == 'acc' and ah[0] == 'acc' and al[1] == ah[1] and al[2] == 0 and ah[2] == 1
                and al[3] == ah[3]):
            self.err(f'{desc}: bad accumulator halves {al} {ah}')
            return bad
        base, k = al[1], al[3]
        if k >= self.k1:  # phantom block (pointers wrapped to an already finished tile): result must never be stored
            self.phantom = getattr(self, 'phantom', 0) + 1
            return ('ph', base, 0, k + 1), ('ph', base, 1, k + 1)
        side = 0 if base < C1B else 1
        off = base - (C0B if side == 0 else C1B)
        bi, n1 = off // 256, (off % 256) // 128
        mi, ni = bi // self.n2, bi % self.n2
        ea = ('A', (mi * self.k1 + k) * 2 + side)
        eb = ('B', (ni * self.k1 + k) * 2 + n1)
        if s1 != ea or s2 != eb:
            self.err(f'{desc}: operands {s1} {s2}, expected {ea} {eb} (tile {base:#x} k={k})')
            return bad
        return ('acc', base, 0, k + 1), ('acc', base, 1, k + 1)

    def vmul(self, s1, s2, cf, desc):
        self.vmacs += 1
        if cf != 780:
            self.err(f'{desc}: vmul config {cf}')
        if not (s1 and s2 and s1[0] == 'A' and s2[0] == 'B'):
            self.err(f'{desc}: vmul operands {s1} {s2}')
            return ('X', 0), ('X', 0)
        ia, ib = s1[1], s2[1]
        side, n1 = ia % 2, ib % 2
        mi, ka = divmod(ia // 2, self.k1)
        ni, kb = divmod(ib // 2, self.k1)
        if ka != 0 or kb != 0:
            self.err(f'{desc}: vmul at k {ka} {kb}')
        base = (C0B if side == 0 else C1B) + (mi * self.n2 + ni) * 256 + n1 * 128
        return ('acc', base, 0, 1), ('acc', base, 1, 1)

    def run(self, bundles, labels, init, max_cycles=200000):
        """bundles: list of bundle strings; labels: name -> index; init: dict of initial register values."""
        self.regs.update(init)
        pc, T = 0, 0
        branch = None  # (cycle at which to redirect, target)
        n = len(bundles)
        while True:
            if T > max_cycles:
                raise SimError('cycle limit')
            # writes visible at T
            for reg, v, d in self.pending.pop(T, []):
                self.regs[reg] = v
            # issue bundle
            if pc < n:
                for op in split_ops(bundles[pc]):
                    r = self.issue(T, op, pc)
                    if r and r[0] == 'jnz':
                        def rj(T=T, r=r):
                            nonlocal branch
                            if self.regs.get(r[1]):
                                branch = (T + 5, labels[r[2]])
                        self.at(T, rj)
            # reads at T (order: as registered; reads see values visible at T)
            for fn in self.reads.pop(T, []):
                fn()
            if branch and branch[0] == T:
                pc = branch[1]
                branch = None
            else:
                pc += 1
            T += 1
            if pc >= n and not self.pending and not self.reads:
                break
        self.cycles = T
        # final checks
        for a, v in self.mem.items():
            if self.stores.get(a, 0) != 1:
                self.err(f'C chunk {a:#x} stored {self.stores.get(a, 0)} times')
            elif v[3] != self.k1:
                self.err(f'C chunk {a:#x} count {v[3]}')
        if self.vmacs < self.T * 4 * self.k1:
            self.err(f'only {self.vmacs} vmacs')
        return self.errors

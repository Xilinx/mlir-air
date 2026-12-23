#!/usr/bin/env python3
"""Clean-room rule-based generator of the AIE2P bfp16 gemm_stripe microkernel (one function-level inline asm in LLVM IR).

Usage (on the halo node; mk.sh does the 2-pass alignment, simulation, assembly and llc_p3 check):
  srun --jobid=<job> --overlap bash gen/mk.sh TAG --mode pipe [--m2 4 --n2 7 --k1 8]   -> work/k_TAG/kernel.ll
  gemm_gen.py [--m2 --n2 --k1] [--mode pipe|simple] [--pad B --endpad B] [-o kernel.ll] [--asm out.s] [--sim]
Constraints: mode pipe needs m2*n2 even and k1 a multiple of 4, >= 8 (checked: (4,7,8), (2,3,8), (3,4,8), (2,2,12),
(4,6,16) in the simulator; only (4,7,8) on hardware).

Timing/slot rules: ../RULES.md (R1..R15, D1). Interface/semantics: ../SPEC.md, ../ref/g1.cc.

Schedule (mode pipe): a block is a 2x2 set of 8x8 C tiles (chains c = m1 + 2*n1), k1 k-steps, VMAC(k, c) issued at
S + 4k + c (block period P = 4*k1). Chains {0,2} share one accumulator register and {1,3} another (D1); consecutive
blocks alternate between (dm0, dm1) and (dm2, dm3); dm4 holds chain 0's result and chain 3's C input around block
boundaries. The first VMAC of a chain takes its acc1 from the C-in register, the last VMAC writes its dst to the C-out
register, so C loads (bf16->fp32 converting loads) and stores (converting stores) overlap the neighbouring block's
VMACs. bfp16 A/B tiles come through the two load FIFOs (fill + pop), scheduled ALAP in a modulo reservation table.
The loop body is U=2 blocks, modulo-folded with a prologue; the last iteration runs the prefetch part of one phantom
block whose pointers wrap to block 0 (valid addresses, results never stored).
"""
import argparse
import sys

SLOTS = ('lda', 'ldb', 'st', 'alu', 'mv', 'vec')


class Op:
    __slots__ = ('t', 'slot', 'text')

    def __init__(self, t, slot, text):
        self.t, self.slot, self.text = t, slot, text


class Table:
    """Modulo reservation table: period P, slots; 'lng' uses alu+mv."""

    def __init__(self, P):
        self.P = P
        self.used = {}

    def free(self, t, slot):
        sl = ('alu', 'mv') if slot == 'lng' else (slot,)
        return all((t % self.P, s) not in self.used for s in sl)

    def take(self, t, slot, what='x'):
        sl = ('alu', 'mv') if slot == 'lng' else (slot,)
        for s in sl:
            assert (t % self.P, s) not in self.used, (t, s, what, self.used[(t % self.P, s)])
            self.used[(t % self.P, s)] = what


def build(m2, n2, k1, mode, cz=False, smax=False):
    """Returns dict with iteration ops (times relative to block 0 start), U, P, setup info."""
    K = k1
    T = m2 * n2
    strip = k1 * 2 * 72
    assert (2 * K * 72) % 64 == 0, 'stream must end on a 64B boundary per block'
    if mode == 'pipe':
        U, P = (4 if smax else 2), 4 * K  # smax: one m2 row group (n2 = 4 blocks) per loop iteration
        assert T % U == 0
    else:
        U, P = 1, 4 * K + 20
    tab = Table(P)
    ops = []  # Op list for ONE block at S=0, with register names templated by parity

    def emit(t, slot, text):
        tab.take(t, slot, text)
        ops.append(Op(t, slot, text))

    # ---- accumulator plan
    # reg(par, c) for steady-state chain register; cin(par, c), cout(par, c)
    if mode == 'pipe':
        pair = {0: ('dm0', 'dm1'), 1: ('dm2', 'dm3')}

        def R(par, c):
            return pair[par][c & 1]

        def cin(par, c):
            return 'dm4' if c == 3 else R(par, c)

        def cout(par, c):
            return 'dm4' if c == 0 else R(par, c)
        # C-in load times (relative to own block start): fixed ones and windows (ALAP)
        L = 4 * K
        cin_fixed = {(2, 0): -3, (2, 1): -2, (3, 0): -4, (3, 1): -1}
        cin_win = {0: (-L + 1, -5), 1: (-L + 3, -5)}
        st_time = {(0, 0): L + 2, (1, 0): L + 3, (1, 1): L + 4, (0, 1): L + 5, (2, 0): L + 6, (2, 1): L + 7,
                   (3, 0): L + 8, (3, 1): L + 9}
    else:
        def R(par, c):
            return 'dm%d' % c
        cin = cout = R
        cin_fixed = {}
        cin_win = {c: (-P + 4 * K + 12, c - 4) for c in range(4)}
        st_time = {}
        for i, c in enumerate(range(4)):
            st_time[(c, 0)] = 4 * K + 2 + 2 * c
            st_time[(c, 1)] = 4 * K + 3 + 2 * c

    # ---- VMACs
    exA = lambda k, m1: 'ex%d' % (4 * (k % 2) + m1)
    exB = lambda k, n1: 'ex%d' % (4 * (k % 2) + 2 + n1)
    vm = []
    for k in range(K):
        for c in range(4):
            m1, n1 = c & 1, c >> 1
            acc = '{CIN%d}' % c if k == 0 else '{R%d}' % c
            dst = '{COUT%d}' % c if k == K - 1 else '{R%d}' % c
            if cz and k == 0:  # --cz: C = A B^T, the chain starts with a VMUL (no C-in)
                emit(4 * k + c, 'vec', 'vmul.f %s, %s, %s, r11' % (dst, exA(k, m1), exB(k, n1)))
            else:
                emit(4 * k + c, 'vec', 'vmac.f %s, %s, %s, %s, r11' % (dst, acc, exA(k, m1), exB(k, n1)))

    # ---- C stores (pointer anchors: last store per side is post-increment by 256)
    def side_plan(items):
        # items: list of (t, c, h); returns {(c,h): (imm, post)}; anchor = last in time
        res = {}
        for side in (0, 1):
            its = sorted([x for x in items if (x[1] & 1) == side])
            last = its[-1]
            aoff = (last[1] >> 1) * 128 + last[2] * 64
            for t, c, h in its:
                off = (c >> 1) * 128 + h * 64
                res[(c, h)] = (off - aoff, (t, c, h) == last)
            res[('anchor', side)] = aoff
        return res
    sitems = [(t, c, h) for (c, h), t in st_time.items()]
    splan = side_plan(sitems)
    for (c, h), t in sorted(st_time.items(), key=lambda x: x[1]):
        imm, post = splan[(c, h)]
        p = 'p4' if (c & 1) == 0 else 'p5'
        half = '{OUTH%d%d}' % (c, h)
        if post:
            emit(t, 'st', 'vst.conv.bf16.fp32 %s, [%s], #256' % (half, p))
        else:
            emit(t, 'st', 'vst.conv.bf16.fp32 %s, [%s, #%d]' % (half, p, imm))

    # ---- C-in loads: fixed first, then windows ALAP on lda
    cin_time = dict(cin_fixed)
    for c, (lo, hi) in sorted(cin_win.items(), key=lambda x: -x[1][1]):
        for h in (1, 0):
            t = hi
            while t >= lo and not (tab.free(t, 'lda') and t not in cin_time.values()):
                t -= 1
            assert t >= lo, ('no lda slot for C-in', c, h)
            cin_time[(c, h)] = t
            tab.take(t, 'lda', 'cin')
            hi = t - 1
    for key in cin_fixed:
        tab.take(cin_fixed[key], 'lda', 'cin')
    litems = [(t, c, h) for (c, h), t in cin_time.items()]
    lplan = side_plan(litems)
    for (c, h), t in sorted(cin_time.items(), key=lambda x: x[1]):
        imm, post = lplan[(c, h)]
        p = 'p2' if (c & 1) == 0 else 'p3'
        half = '{INH%d%d}' % (c, h)
        if cz:  # no C-in: keep only the post-modify pointer steps (same lda slot), so the pointer walk is unchanged
            if post:
                ops.append(Op(t, 'lda', 'padda [%s], m2' % p))
        elif post:
            ops.append(Op(t, 'lda', 'vlda.conv.fp32.bf16 %s, [%s], m2' % (half, p)))
        else:
            ops.append(Op(t, 'lda', 'vlda.conv.fp32.bf16 %s, [%s, #%d]' % (half, p, imm)))

    # ---- stream ops (A: p0/lf0/r24, B: p1/lf1/r25); per block: padds (delta), then fill/pop sequence
    def stream_ops(isA):
        seq = []  # (kind, tile info)
        level = 0
        for k in range(K):
            for j in range(2):
                if level + 64 < 72:
                    seq.append(('fill', None))
                    level += 64
                seq.append(('pop', (k, j)))
                level += 64 - 72
        assert level == 0
        return seq

    def first_last(isA, k, j):
        if isA:  # A tile (k, m1=j): used by chains j (first) and j+2 (last)
            return 4 * k + j, 4 * k + j + 2
        return 4 * k + 2 * j, 4 * k + 2 * j + 1

    streams = {}
    for isA in (True, False):
        p, lf, pos = ('p0', 'lf0', 'r24') if isA else ('p1', 'lf1', 'r25')
        seq = stream_ops(isA)
        items = [['padd', -10 ** 6, 10 ** 6, 'padds [%s], %s' % (p, 'm0' if isA else 'm1')]]
        for kind, info in seq:
            if kind == 'pop':
                k, j = info
                first, last = first_last(isA, k, j)
                # previous occupant of the same ex register: tile (k-2, j), possibly previous block
                kp = k - 2
                pf, pl = first_last(isA, kp % K, j)
                prev_last = pl - (P if kp < 0 else 0)
                reg = exA(k, j) if isA else exB(k, j)
                items.append(['pop', prev_last - 7, first - 8, 'pop.576 %s, [%s, %s, %s]' % (reg, p, lf, pos)])
            else:
                items.append(['fill', -10 ** 6, 10 ** 6, 'fill.512 [%s, %s, %s]' % (p, lf, pos)])
        streams[isA] = (p, items)
    # ALAP over both streams: process ops from the end; each stream op must be < next op on its stream, and the
    # block's last op must precede the next block's first op (cyclic: iterate the bound to a fixpoint).
    import copy
    tab0 = copy.deepcopy(tab.used)
    nlen = len(ops)
    bound = {True: 10 ** 6, False: 10 ** 6}
    for attempt in range(20):
        tab.used = copy.deepcopy(tab0)
        del ops[nlen:]
        nxt = dict(bound)
        idx = {True: len(streams[True][1]) - 1, False: len(streams[False][1]) - 1}
        placed = {True: [], False: []}
        while idx[True] >= 0 or idx[False] >= 0:
            cand = []
            for s in (True, False):
                if idx[s] >= 0:
                    it = streams[s][1][idx[s]]
                    cand.append((min(it[2], nxt[s] - 1), s))
            cand.sort(reverse=True)
            hi, s = cand[0]
            it = streams[s][1][idx[s]]
            t = hi
            while True:
                sl = [x for x in (('st',) if it[0] == 'padd' else ('ldb', 'lda')) if tab.free(t, x)]
                if sl:
                    break
                t -= 1
            assert t >= it[1], ('stream op window', it, t)
            tab.take(t, sl[0], it[3])
            if it[0] == 'padd':
                ops.append(Op(t, 'st', it[3]))
            else:
                ops.append(Op(t, sl[0], ('vlda.' if sl[0] == 'lda' else 'vldb.') + it[3]))
            placed[s].append(t)
            nxt[s] = t
            idx[s] -= 1
        bad = [s for s in (True, False) if min(placed[s]) + P <= max(placed[s])]
        if not bad:
            break
        for s in bad:
            bound[s] = min(bound[s], min(placed[s]) + P)
    else:
        raise AssertionError('stream schedule does not converge')
    stream_span = {s: (min(placed[s]), max(placed[s])) for s in placed}

    # ---- loop control reservation: jnz (lng) at body position L-6, counter decrement two cycles earlier
    Lb = U * P
    tmax_it = (U - 1) * P + max(st_time.values())
    W0 = max(tmax_it - Lb + 1, 0)
    tab.take(W0 + Lb - 6, 'lng', 'jnz')
    tab.take(W0 + Lb - 8, 'alu', 'loopdec')

    # ---- scalar pointer logic for transition (this block -> next), in alu/mv slots
    # registers: cn r12, ct r13, ct2 r14, w r15, wt r16, wt2 r17, t1 r18, t2 r19, t3 r20, dA r21, dB r22, dC r23
    # constants: Kn2 r0, KT r1, K1152 r2, KmA r3, KmB r4, Km1152 r5, KmC r6, K256 r7 ; loop counter r8
    sc = [  # (slot, text, dsts, srcs, latency)
        ('alu', 'add r12, r12, #-1', ['r12'], ['r12'], 1),
        ('alu', 'add r13, r13, #-1', ['r13'], ['r13'], 1),
        ('alu', 'add r14, r14, #-1', ['r14'], ['r14'], 1),
        ('alu', 'eqz r15, r12', ['r15'], ['r12'], 1),
        ('alu', 'eqz r16, r13', ['r16'], ['r13'], 1),
        ('alu', 'eqz r17, r14', ['r17'], ['r14'], 1),
        ('alu', 'mul r18, r15, r0', ['r18'], ['r15'], 2),
        ('alu', 'mul r19, r16, r1', ['r19'], ['r16'], 2),
        ('alu', 'mul r20, r17, r1', ['r20'], ['r17'], 2),
        ('alu', 'add r12, r12, r18', ['r12'], ['r12', 'r18'], 1),
        ('alu', 'add r13, r13, r19', ['r13'], ['r13', 'r19'], 1),
        ('alu', 'add r14, r14, r20', ['r14'], ['r14', 'r20'], 1),
        ('alu', 'mul r18, r15, r2', ['r18'], ['r15'], 2),
        ('alu', 'mul r19, r16, r3', ['r19'], ['r16'], 2),
        ('alu', 'mul r22, r15, r4', ['r22'], ['r15'], 2),
        ('alu', 'mul r20, r17, r6', ['r20'], ['r17'], 2),
        ('alu', 'add r21, r18, r19', ['r21'], ['r18', 'r19'], 1),
        ('alu', 'add r23, r20, r7', ['r23'], ['r20'], 1),
        ('alu', 'add r21, r21, r5', ['r21'], ['r21'], 1),
        ('mv', 'mov m1, r22', ['m1'], ['r22'], 1),
        ('mv', 'mov m2, r23', ['m2'], ['r23'], 1),
        ('mv', 'mov m0, r21', ['m0'], ['r21'], 1),
    ]
    if smax:  # vmax_lt of the fused max sweep writes r16: the pointer logic uses r27 for wt instead
        sc = [(sl, tx.replace('r16', 'r27'), [d.replace('r16', 'r27') for d in ds], [x.replace('r16', 'r27') for x in ss], la)
              for sl, tx, ds, ss, la in sc]
    ready = {}
    lastread = {}
    t0 = 0
    jnz_t = None
    for slot, text, dsts, srcs, lat in sc:
        t = t0
        for s_ in srcs:
            t = max(t, ready.get(s_, t0))
        for d_ in dsts:  # WAR: do not overwrite before last read (all lat>=1 so t >= lastread suffices)
            t = max(t, lastread.get(d_, t0))
            t = max(t, ready.get(d_, t0) - lat + 1)
        while not tab.free(t, slot):
            t += 1
        emit(t, slot, text)
        for s_ in srcs:
            lastread[s_] = max(lastread.get(s_, t0), t)
        for d_ in dsts:
            ready[d_] = t + lat
    # deltas must be ready before their consumers
    # (m0/m1 used by next block's padds at P + t_padds, m2 by C-in post-modify loads of the next block)
    return dict(W0=W0, ops=ops, tab=tab, U=U, P=P, R=R, cin=cin, cout=cout, splan=splan, lplan=lplan, T=T, strip=strip,
                K=K, mode=mode)


def subst(text, par, b):
    R, cin, cout = b['R'], b['cin'], b['cout']
    for c in range(4):
        text = text.replace('{R%d}' % c, R(par, c)).replace('{CIN%d}' % c, cin(par, c)) \
            .replace('{COUT%d}' % c, cout(par, c))
        for h in range(2):
            hn = ('cml', 'cmh')[h]
            text = text.replace('{OUTH%d%d}' % (c, h), hn + cout(par, c)[2:])
            text = text.replace('{INH%d%d}' % (c, h), hn + cin(par, c)[2:])
    return text


def generate(m2, n2, k1, mode, pad=0, ptr='restore', cz=False, smax=False, smax_ops=True):
    b = build(m2, n2, k1, mode, cz, smax)
    U, P, T = b['U'], b['P'], b['T']
    L = U * P
    it_ops = []  # (t, slot, text) for one iteration
    for u in range(U):
        for op in b['ops']:
            # C-in loads belong to the block being loaded: block u loads use parity of u
            it_ops.append((op.t + u * P, op.slot, subst(op.text, u % 2, b)))
    tmin = min(t for t, _, _ in it_ops)
    tmax = max(t for t, _, _ in it_ops)
    W0 = max(tmax - L + 1, 0)
    assert tmin >= W0 - L, (tmin, W0, L)
    # jnz at body position L-6, loop counter decrement before
    jt = W0 + L - 6
    tab = b['tab']
    body = [dict() for _ in range(L)]
    pro = {}
    for t, slot, text in it_ops:
        if t >= W0:
            pos = t - W0
        else:
            pos = t + L - W0
            pro.setdefault(t, {})
            assert slot not in pro[t]
            pro[t][slot] = text
        assert slot not in body[pos], (slot, pos, body[pos], text)
        body[pos][slot] = text
    # loop control: lng at jt, add at an alu-free body slot before it
    jpos = L - 6
    assert 'alu' not in body[jpos] and 'mv' not in body[jpos], body[jpos]
    body[jpos]['lng'] = 'jnz r8, #.Lloop_UID'
    assert 'alu' not in body[jpos - 2]
    body[jpos - 2]['alu'] = 'add r8, r8, #-1'
    assert W0 == b['W0']
    # prologue: iteration-0 ops with t < W0 (block-0 stream padds dropped: they add 0), with the setup ops merged
    # ALAP into free slots before each register's first use.
    for t in list(pro):
        for sl in list(pro[t]):
            if t < 0 and pro[t][sl].startswith('padds [p0]') or t < 0 and pro[t][sl].startswith('padds [p1]'):
                del pro[t][sl]
    a = b['splan'][('anchor', 0)], b['splan'][('anchor', 1)]
    la = b['lplan'][('anchor', 0)], b['lplan'][('anchor', 1)]
    strip, K = b['strip'], b['K']
    import re as _re
    timeline = sorted([(t, sl, x) for t in pro for sl, x in pro[t].items()] +
                      [(t + W0, sl, x) for t, bd in enumerate(body) for sl, x in bd.items()])

    def first_use(reg):
        for t, sl, x in timeline:
            if _re.search(r'(?<![\w.])%s(?!\w)' % reg, x):
                return t
        return 10 ** 6

    def const(reg, v):
        if -1024 <= v < 1024:
            return [(('lda', 'mova %s, #%d' % (reg, v)), ('alu', 'movx %s, #%d' % (reg, v)),
                     ('mv', 'mov %s, #%d' % (reg, v))), reg, 1]
        return [(('lng', 'movxm %s, #%d' % (reg, v)),), reg, 1]
    # (alternatives, dst, latency) ; pointer ops handled in dependency order first
    setup = [
        [(('lda', 'padda [p2], #%d' % la[0]), ('ldb', 'paddb [p2], #%d' % la[0])), 'p2', 1],
        [(('lda', 'padda [p3], #%d' % la[1]), ('ldb', 'paddb [p3], #%d' % la[1])), 'p3', 1],
        [(('st', 'movs p4, p2'), ('mv', 'mov p4, p2')), 'p4b', 1],  # copy raw c0 before padda moves p2
        [(('st', 'movs p5, p3'), ('mv', 'mov p5, p3')), 'p5b', 1],
        [(('st', 'padds [p4], #%d' % a[0]),), 'p4', 1],
        [(('st', 'padds [p5], #%d' % a[1]),), 'p5', 1],
        const('r11', 780), const('r24', 0), const('r25', 0), [(('mv', 'mov m2, #256'),), 'm2', 1],
        const('r12', n2), const('r13', T), const('r14', T - 1), const('r8', T // U),
        const('r0', n2), const('r1', T), const('r2', strip), const('r3', -m2 * strip), const('r4', -n2 * strip),
        const('r5', -strip), const('r6', -T * 256), const('r7', 256),
    ]
    if ptr == 'restore':  # save the input pointer registers before their first use (restored in the tail)
        setup += [[(('st', 'movs m5, p0'), ('mv', 'mov m5, p0')), 'sv:p0', 1],
                  [(('st', 'movs m6, p1'), ('mv', 'mov m6, p1')), 'sv:p1', 1],
                  [(('st', 'movs m3, p2'), ('mv', 'mov m3, p2')), 'sv:p2', 1],
                  [(('st', 'movs m4, p3'), ('mv', 'mov m4, p3')), 'sv:p3', 1]]
    used = {t: set(pro[t].keys()) for t in pro}
    placed_t = {}

    def slot_free(t, sl):
        u = used.get(t, set())
        if sl == 'lng':
            return not ({'alu', 'mv', 'lng'} & u)
        if sl in ('alu', 'mv') and 'lng' in u:
            return False
        return sl not in u
    for alts, dst, lat in setup:
        fwd = False
        if dst == 'p4b':  # read p2 no later than the padda that moves it (same cycle reads the old value)
            hi, lo = placed_t['p2'], -10 ** 6
        elif dst == 'p5b':
            hi, lo = placed_t['p3'], -10 ** 6
        elif dst.startswith('sv:'):  # read the input value no later than its first use (same cycle reads old)
            hi, lo = min(first_use(dst[3:]), placed_t.get(dst[3:], 10 ** 6), W0 - 1), -10 ** 6
        elif dst in ('p4', 'p5'):  # after the copy, before the first store
            lo, hi, fwd = placed_t[dst + 'b'] + 1, min(first_use(dst) - lat, W0 - 1), True
        else:
            hi, lo = min(first_use(dst) - lat, W0 - 1), -10 ** 6
        t = lo if fwd else hi
        while True:
            ok = [(sl, x) for sl, x in alts if slot_free(t, sl)]
            if ok:
                break
            t += 1 if fwd else -1
        assert lo <= t <= hi, ('setup op cannot be placed', alts, lo, hi, t)
        sl, x = ok[0]
        used.setdefault(t, set()).add(sl)
        pro.setdefault(t, {})[sl] = x
        placed_t[dst] = t
    pro_b = [pro.get(t, {}) for t in range(min(pro), W0)]

    def fmt(bd):
        order = ('lda', 'ldb', 'st', 'alu', 'mv', 'lng', 'vec')
        parts = [bd[s] for s in order if s in bd]
        return '; '.join(parts) if parts else 'nop'
    lines_pro = [fmt(x) for x in pro_b]
    lines_body = [fmt(x) for x in body]
    # tail: wait until every result of the body (incl. phantom-block prefetch of the last pass) is written
    lat_of = [('pop.576', 8), ('vlda.conv', 7), ('vmac', 6), ('vst.conv', 5), ('mul ', 2)]
    need = 0
    for pos, bd in enumerate(body):
        for x in bd.values():
            l = 1
            for key, v in lat_of:
                if key in x:
                    l = v
            need = max(need, pos + l - L)
    tailb = [dict() for _ in range(need)]
    if ptr == 'restore':  # restore input pointers; every body write to them is visible by tail cycle 0
        while len(tailb) < 2:
            tailb.append({})
        tailb[0].update({'st': 'movs p0, m5', 'mv': 'mov p2, m3'})
        tailb[1].update({'st': 'movs p1, m6', 'mv': 'mov p3, m4'})
    tail = [fmt(x) for x in tailb]
    if smax:
        assert cz and n2 == 4 and U == 4 and m2 == 4, 'smax: the QK gemm (cz) with 4 row groups of 4 blocks'
        if smax_ops:
            fused_max_sweep(body, tailb, W0, L)
            lines_body = [fmt(x) for x in body]
            tail = [fmt(x) for x in tailb]
            # p6 = S - 1 row group (the first iteration sweeps a dummy group), p7 = mt - 128 (mt arrives in r26)
            lines_pro = ['movs p6, p2; mov p7, r26', 'padda [p6], #-512; paddb [p7], #-128; movxm m7, #3072',
                         'padda [p6], #-512'] + lines_pro
    return dict(pro=lines_pro, body=lines_body, tail=tail, ptr=ptr, W0=W0, L=L, b=b, iters=T // U)


def fused_max_sweep(body, tailb, W0, L):
    """--smax: the softmax max sweep folded into the QK gemm's loop. Iteration i (row group m2 = i, blocks 4i..4i+3)
    sweeps row group i-1, whose S tiles the previous iteration stored (last stores at t = 2..9 of this iteration,
    visible by t = 15): row blocks qb = i-1 (S + 1 KB per group, p6) and qb = i+3 (+4096), mt[qb] = elementwise max
    of the row block's 8 tiles (lo / hi 32-lane halves in x8 / x9, x10 / x11 the loads) stored at p7 (+0 / +512).
    S loads use ldb or lda (R49's vlda / vconv.bfp16 port clash does not arise: no bfp16 conversion here) and never share a bundle with a C store (vst.conv to S: same bank, R41). Times:
    AIE2PGenSchedule.td itineraries (vldb dst 7, vmax_lt reads 1 / writes 2, vst reads 1; RULES R44 convention).
    The last row group is swept after the loop (tailb). Registers: x8-x11, p6, p7, r16 (vmax_lt's compare)."""
    def ops_for(group_pad):
        # addressing (immediates are [-512, 511] bytes): p6 walks row block A's 16 vectors (post-increment 64),
        # jumps to row block B by m7 = 3072, walks B's 16, and (group_pad) steps back 4096 in 8 x -512; p7 stores
        # mt[A] lo / hi (+64, +448) then mt[B] lo / hi (+64, -448): net +128 per group
        def ld(x):
            return dict(sl=('ldb', 'lda'), tx=['vldb %s, [p6], #64' % x, 'vlda %s, [p6], #64' % x], rd=['p6'],
                        wr=[(x, 7), ('p6', 1)], sload=1)
        ops = []
        for half in ('A', 'B'):
            for k in range(8):
                if k == 0:
                    ops += [ld('x8'), ld('x9')]
                else:
                    ops += [ld('x10'), ld('x11'),
                            dict(sl=('mv',), tx='vmax_lt.bf16 x8, r16, x8, x10', rd=['x8', 'x10'], wr=[('x8', 2), ('r16', 2)]),
                            dict(sl=('mv',), tx='vmax_lt.bf16 x9, r16, x9, x11', rd=['x9', 'x11'], wr=[('x9', 2), ('r16', 2)])]
            st2 = (64, 448) if half == 'A' else (64, -448)
            ops += [dict(sl=('st',), tx='vst x8, [p7], #%d' % st2[0], rd=['x8', 'p7'], wr=[('p7', 1)]),
                    dict(sl=('st',), tx='vst x9, [p7], #%d' % st2[1], rd=['x9', 'p7'], wr=[('p7', 1)])]
            if half == 'A':
                ops.append(dict(sl=('lda', 'ldb'), tx=['padda [p6], m7', 'paddb [p6], m7'], rd=['p6', 'm7'], wr=[('p6', 1)]))
        if group_pad:
            ops += [dict(sl=('lda', 'ldb'), tx=['padda [p6], #-512', 'paddb [p6], #-512'], rd=['p6'], wr=[('p6', 1)])
                    for _ in range(8)]
        return ops

    def free(bd, sl, sload, prev):
        if sl in bd or (sl in ('alu', 'mv') and 'lng' in bd):
            return False
        if sload and any('vst' in x for x in bd.values()):
            return False
        # write-port clash (AIE2PGenSchedule.td): vlda / vldb x hold QEY_WA / QEY_WB_L0_PORT at +6, the FIFO pops of the
        # same slot at +7, so a plain load may not follow a pop of its slot by one cycle
        return not (sload and 'pop' in prev.get(sl, ''))

    def place(ops, slot_at, t0, t1):
        ready, lastread = {}, {}
        for op in ops:
            t = max([t0] + [ready.get(r, t0) for r in op['rd']])
            for r, wc in op['wr']:  # the write lands after every earlier read of the register (exposed pipeline)
                t = max(t, lastread.get(r, -10 ** 6) - wc + 1)
            while True:
                assert t < t1, ('fused max sweep does not fit', op['tx'])
                bd = slot_at(t)
                ok = [i for i, sl in enumerate(op['sl']) if free(bd, sl, op.get('sload'), slot_at(t - 1))]
                if ok:
                    break
                t += 1
            i = ok[0]
            bd[op['sl'][i]] = op['tx'][i] if isinstance(op['tx'], list) else op['tx']
            for r in op['rd']:
                lastread[r] = max(lastread.get(r, -10 ** 6), t)
            for r, wc in op['wr']:
                ready[r] = t + wc
        return t

    place(ops_for(True), lambda t: body[(t - W0) % L], max(16, W0), W0 + L)
    t_after = len(tailb)  # the last row group: after the tail (every body result, the last S stores too, landed)
    need = t_after

    def at_tail(t):
        if t < 0:
            return body[L + t]  # the loop's last bundles precede the tail
        while t >= len(tailb):
            tailb.append({})
        return tailb[t]
    place(ops_for(False), at_tail, t_after, 10 ** 6)
    while len(tailb) < need:
        tailb.append({})


PADB = {2: 'nop', 4: 'nopx', 6: 'nopxm', 8: 'nopa; nopv', 10: 'nopa; nopb; nopv', 12: 'nopa; nopb; nops; nopv',
        14: 'nopa; nopb; nopx; nops; nopv', 16: 'nopa; nopb; nops; nopx; nopm; nopv'}  # one bundle of the given byte size (probe work/probe/p4.s)


def tail_lines(g, endpad):
    t = list(g['tail'])
    if endpad:
        if t and t[-1] == 'nop':
            t[-1] = PADB[2 + endpad]
        else:
            t = t + [PADB[endpad]]
    return t


def asm_text(g, pad, uid='UID', endpad=0, endlabel=False):
    lines = ([PADB[pad]] if pad else []) + g['pro'] + ['.p2align 4', '.Lloop_%s:' % uid] + g['body'] + \
        tail_lines(g, endpad) + (['asmend:'] if endlabel else []) + ['.p2align 4']
    return [l.replace('UID', uid) for l in lines]


def simulate(g, m2, n2, k1, pad=0, endpad=0, smax=False):
    import sim as simmod
    from sim import Sim, AB, BB, C0B
    if smax:  # the FA layout: the m1 = 1 C half 4096 B after the m1 = 0 half (the sweep walks across)
        simmod.C1B = C0B + 0x1000
    C1B = simmod.C1B
    lines = ([PADB[pad]] if pad else []) + g['pro'] + g['body'] + tail_lines(g, endpad)
    labels = {'.Lloop_UID': (1 if pad else 0) + len(g['pro'])}
    s = Sim(m2, n2, k1)
    MT = 0x70000
    init = {'p0': AB, 'p1': BB, 'p2': C0B, 'p3': C1B, 'crrnd': 12, 'r26': MT}
    errs = s.run(lines, labels, init)
    if smax:  # mt[qb] lo / hi = the 8 final tiles of row block qb (side m1 = qb // 4, m2 = qb % 4)
        for qb in range(8):
            base = C0B if qb < 4 else C1B
            for h in range(2):
                want = frozenset(('acc', base + (4 * (qb % 4) + n2) * 256 + n1 * 128, h, k1)
                                 for n2 in range(4) for n1 in range(2))
                got = s.mt.get(MT + qb * 128 + h * 64)
                if got != want:
                    errs.append('mt[%d] half %d: %s' % (qb, h, 'missing' if got is None else sorted(got)[:3]))
    if g.get('ptr') == 'restore':
        for r in ('p0', 'p1', 'p2', 'p3'):
            if s.regs.get(r) != init[r]:
                errs.append('pointer %s not restored: %r != %r' % (r, s.regs.get(r), init[r]))
    return s, errs


def ll_text(asm_lines, ptr='restore', smax=False):
    s = '\n'.join(asm_lines)
    s = s.replace('$', '$$').replace('$${:uid}', '${:uid}')
    s = s.replace('\\', '\\5C').replace('"', '\\22').replace('\n', '\\0A')
    # clobber exactly the registers the asm text names (accumulator halves -> their dm register)
    import re as _re
    names = set(_re.findall(r'(?<![\w.])(r\d+|p\d|m\d|dm\d|ex\d+|x\d+|lf\d|cm[lh]\d)(?!\w)', '\n'.join(asm_lines)))
    names = {('dm' + n[3:]) if n.startswith('cm') else n for n in names}
    order = lambda n: (_re.sub(r'\d', '', n), int(_re.sub(r'\D', '', n)))
    clob = sorted((n for n in names if n not in ('p0', 'p1', 'p2', 'p3') + (('r26',) if smax else ())), key=order) + ['memory']
    if ptr == 'restore':
        cons = '{p0},{p1},{p2},{p3},' + ('{r26},' if smax else '') + ','.join('~{%s}' % c for c in clob)
        call = '''%ai = ptrtoint ptr %a to i32
  %bi = ptrtoint ptr %b to i32
  %c0i = ptrtoint ptr %c0 to i32
  %c1i = ptrtoint ptr %c1 to i32
''' + ('  %mti = ptrtoint ptr %mt to i32\n' if smax else '') + '''  call void asm sideeffect "{s}", "{cons}"(i32 %ai, i32 %bi, i32 %c0i, i32 %c1i''' + (', i32 %mti' if smax else '') + ''') #1'''
        call = call.replace('{s}', s).replace('{cons}', cons)
    else:
        cons = '={p0},={p1},={p2},={p3},0,1,2,3,' + ','.join('~{%s}' % c for c in clob)
        call = '%r = call { ptr, ptr, ptr, ptr } asm sideeffect "{s}", "{cons}"(ptr %a, ptr %b, ptr %c0, ptr %c1) #1'.replace('{s}', s).replace('{cons}', cons)
    mtp = ', ptr %mt' if smax else ''
    return f'''target datalayout = "e-m:e-p:20:32-i1:8:32-i8:8:32-i16:16:32-i32:32:32-f32:32:32-i64:32-f64:32-a:0:32-n32"
target triple = "aie2p-none-unknown-elf"

declare void @llvm.aie2p.set.ctrl.reg(i32, i32)

define linkonce_odr void @gemm_stripe(ptr %a, ptr %b, ptr %c, i32 %s, i32 %stripe, i32 %half, i32 %m2, i32 %n2, i32 %k1{mtp}) #0 {{
entry:
  tail call void @llvm.aie2p.set.ctrl.reg(i32 1, i32 12)
  %mul = mul nsw i32 %stripe, %s
  %o = trunc i32 %mul to i20
  %c0 = getelementptr inbounds i16, ptr %c, i20 %o
  %h = trunc i32 %half to i20
  %c1 = getelementptr inbounds i16, ptr %c0, i20 %h
  {call}
  ret void
}}

attributes #0 = {{ alwaysinline nounwind }}
attributes #1 = {{ noduplicate nounwind }}
'''


def obj_text(asm_lines, name='fa2_gemm_impl_z', half_bytes=4096):
    """The kernel as a standalone assembler function name(a, b, c) for Peano's AIE2P calling convention (pointers
    in p0..p2; r8..r15, p6, p7 and lr callee-saved; ret lr has 5 delay slots). The body expects p0 = A, p1 = B,
    p2 = C, p3 = C + half_bytes (the second C half), crRnd = 12 and r15..r23 zero, and restores p0..p3."""
    import re as _re
    body = '\n'.join(asm_lines)
    used = set(_re.findall(r'(?<![\w.])(r\d+|p\d)(?!\w)', body)) | {'r15'}
    csr = [r for r in ['r%d' % i for i in range(8, 16)] + ['p6', 'p7'] if r in used]
    frame = (4 * len(csr) + 63) // 64 * 64
    out = ['\t.text', '\t.p2align 4', '\t.globl ' + name, '\t.type ' + name + ',@function', name + ':']
    if frame:
        out += ['paddxm [sp], #%d' % frame]
        out += ['st %s, [sp, #-%d]' % (r, frame - 4 * i) for i, r in enumerate(csr)]
    # p3 = p2 + half (padds result at +1), crRnd, r15..r23 = 0 (movxm results at +1)
    out += ['mov p3, p2', 'movxm m0, #%d' % half_bytes, 'padds [p3], m0', 'mov crrnd, #12']
    out += ['movxm r%d, #0' % i for i in range(15, 24)]
    out += ['nop'] * 4
    out += ['.p2align 4', body]
    out += ['nop'] * 4  # results of the body's last ops are in before the restores / the caller
    out += ['lda %s, [sp, #-%d]' % (r, frame - 4 * i) for i, r in enumerate(csr)]
    if csr:
        out += ['nop'] * 6
    out += ['ret lr', 'nop', 'nop', 'nop', 'paddxm [sp], #-%d' % frame if frame else 'nop', 'nop', '.p2align 4']
    return '\n'.join(out) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--m2', type=int, default=4)
    ap.add_argument('--n2', type=int, default=7)
    ap.add_argument('--k1', type=int, default=8)
    ap.add_argument('--mode', default='pipe')
    ap.add_argument('--pad', type=int, default=0, help='bytes of nop bundle before the prologue (aligns the loop label)')
    ap.add_argument('-o', default=None)
    ap.add_argument('--asm', default=None, help='write standalone .s (label offset probe)')
    ap.add_argument('--endpad', type=int, default=0, help='extra bytes in the last tail bundle (16B-aligned end)')
    ap.add_argument('--ptr', default='restore', choices=['restore', 'tied'],
                    help='restore: pointers are i32 inputs pinned to p0..p3 and the asm restores them (default); '
                         'tied: pointers are tied p-register outputs')
    ap.add_argument('--sim', action='store_true')
    ap.add_argument('--cz', action='store_true', help='C = A B^T (no C load / accumulate)')
    ap.add_argument('--smax', action='store_true', help='with --cz (FA QK): fold the softmax max sweep (mt) into the loop')
    ap.add_argument('--pro-only', action='store_true', help='with --asm: only pad + prologue (size probe)')
    ap.add_argument('--obj-asm', default=None, help='write the kernel as a standalone assembler function')
    ap.add_argument('--name', default='fa2_gemm_impl_z', help='with --obj-asm: its symbol')
    a = ap.parse_args()
    g = generate(a.m2, a.n2, a.k1, a.mode, ptr=a.ptr, cz=a.cz, smax=a.smax)
    if a.sim:
        s, errs = simulate(g, a.m2, a.n2, a.k1, a.pad, a.endpad, smax=a.smax)
        print('sim: cycles=%d vmacs=%d errors=%d W0=%d prologue=%d body=%d' % (
            s.cycles, s.vmacs, len(errs), g['W0'], len(g['pro']), len(g['body'])))
        for e in errs[:20]:
            print('  ', e)
        if errs:
            sys.exit(1)
    if a.asm and a.pro_only:
        with open(a.asm, 'w') as f:
            f.write('\t.text\n\t.p2align 4\n\t.globl f\nf:\n' + '\n'.join(([PADB[a.pad]] if a.pad else []) + g['pro']) + '\nproend:\n')
    elif a.asm:
        with open(a.asm, 'w') as f:
            f.write('\t.text\n\t.p2align 4\n\t.globl f\nf:\n' + '\n'.join(asm_text(g, a.pad, '0', a.endpad, True)) + '\n')
    if a.o:
        with open(a.o, 'w') as f:
            f.write(ll_text(asm_text(g, a.pad, '${:uid}', a.endpad), a.ptr, a.smax))
    if a.obj_asm:
        with open(a.obj_asm, 'w') as f:
            f.write(obj_text(asm_text(g, a.pad, '0', a.endpad), a.name))


if __name__ == '__main__':
    main()

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The routed experts of a MoE layer on a full ELF: the row-split GEMM (device._gemm_rs) over up to MAX_JOBS jobs in
one run, each job an expert block of any mg (16-row groups). A job's weight rows and mg are run-time scalars, which a
full ELF takes as scratchpad parameters, so the host fills in numbers rather than building instructions. A job's A and
C slots are laid out for RS_MG groups (the GEMM's most): every stride is static, and a job's mg only sets how much of
its slot moves. A: [jobs, ...] (job a0 + s), C: [jobs, ...] (job c0 + s), B: a layer's weights as
[rows, 8 * RS_QB] (job s's block from row w_s). The cores read each job's mg from two packed scalars (4 bits a job,
MG_PACK jobs a scalar). Every column takes every round.

modules() gives the funcs (one per op and job count) for the model's prefill ELF (build.build_elf); SlotExperts runs
a layer's experts on them."""

from air import api as air
from air.api.types import bf16, f32, i8, i32

from .device import (  # noqa: F401
    FMT_Q4K,
    FMT_Q8,
    HR,
    MM,
    Q4K_COLS,
    RS_AT,
    RS_GLU,
    RS_GLU_A,
    RS_HALF,
    RS_MG,
    RS_OBJ,
    RS_PIECE,
    RS_PLAIN,
    RS_QB,
    RS_SLOT,
    RS_TG,
    TK,
    TN,
    rs_npad,
    rs_nr,
)

# jobs a run takes at most: 2 scratchpad parameters each (weight rows, mg) and 4 more, of the 32 a command reads
MAX_JOBS = 14
# jobs' mg a packed core scalar holds: 4 bits each in the 30 bits a core reads
MG_PACK = 7


def pack_mg(ms):
    """The cores' two scalars holding the jobs' mg (build's pk0, pk1)."""
    assert len(ms) <= 2 * MG_PACK and all(1 <= m <= RS_MG for m in ms), ms
    pk = [0, 0]
    for q, m in enumerate(ms):
        pk[q // MG_PACK] |= int(m) << (4 * (q % MG_PACK))
    return pk


def _gemm_rs_slots(wave, A, B, C, k, n, fmt, kern, puts, rtps, cfg, form, ns, slots):
    """The row-split GEMM with FastFlowLM's core-pair shared dequant: the
    cores of rows (0, 1) and (2, 3) of a column pair up, each dequantizes
    half of a K step's 64 columns (Q4_K: its packet; Q8_0: its two column
    pairs) into a shared L1 buffer of its own, and both multiply against
    both halves. One single-core herd per core, so each pair's buffers are
    distinct: a core is the only producer of its two buffers (one per step
    slot of a two-step trip) and the only consumer of its partner's, and
    each buffer has one call site per core, held with the buffer's (empty,
    full) counting tokens per step (gemm_rs.cc rs_dq, rs_take, rs_mm).
    The column's weights are split by half on the way down (memtile slices
    to two broadcasts), so a core receives only its half. The herd is
    cfg.gnc columns from cfg.gcol0; core row ty's A comes through the memtile
    of column cfg.gcol0 + ty."""
    GCOL0, GNC = cfg.gcol0, cfg.gnc
    assert GNC % 2 == 0 and HR <= GNC and GCOL0 + GNC <= 8, (GCOL0, GNC)
    ks = k // TK
    assert ks % 2 == 0 and n % TN == 0, (k, n)
    assert fmt == FMT_Q4K, "jobs of any mg take Q4_K weights"
    assert form != RS_GLU or (n % rs_nr(cfg) == 0 and GNC % 4 == 0), (n, GNC)
    npd = rs_npad(n, cfg)
    rounds = npd // rs_nr(cfg)
    # column tx's panels r GNC + tx below n: its first rnd[tx] rounds; in the
    # rest it only takes the row's A (the row broadcast feeds every column)
    rnd = [len(range(tx, n // TN, GNC)) for tx in range(GNC)]
    assert set(rnd) == {rounds}, ("slots: every column takes every round", rnd, rounds)
    zero, dqx, take, mm, cast, skip = kern
    a_in = air.channel("rAIn", size=[HR])
    a2l1 = air.channel("rA2L1", size=[1, HR], broadcast_shape=[GNC, HR])
    b_in = air.channel("rBIn", size=[GNC])
    # half h of a column's K step to its cores of rows h and h + 2
    b2l1 = [
        air.channel(f"rB2L1h{h}", size=[GNC, 1], broadcast_shape=[GNC, 2])
        for h in range(2)
    ]
    c2l2 = air.channel("rC2L2", size=[GNC, HR])
    c_out = air.channel("rCOut", size=[GNC])

    def shim():
        # per job s: its A (job a0 + s, its mg groups of the slot's RS_MG),
        # its weights (rows w_s of B), its C (job c0 + s)
        a0, c0, ws, ms = slots["a0"], slots["c0"], slots["w"], slots["m"]
        for s in range(ns):
            # its A: per K step, the job's mg groups of the slot's RS_MG
            for ty in range(HR):
                if form == RS_GLU_A:
                    v = A[a0 + s, ty, 0:ks, 0 : ms[s] * 4, 0:RS_PIECE]
                else:
                    v = A[a0 + s, ty, 0:ks, 0 : ms[s] * RS_AT]
                a_in.put(v.broadcast_to(rounds, *v.sizes), indices=[ty])
            ncb = k // Q4K_COLS
            # (round, block row, its half): per round the column pair's ncb
            # block rows (from row w_s + g ncb; the stride scales both parts
            # and the static one stays on the BD, so every BD shares w_s's one
            # parameter), and its half of each -- no axis of extent one, so
            # every column's weights are one task a job, the rounds its
            # iteration (a task a round would be awaited two back, ahead of
            # the other columns' rounds the A broadcast waits for)
            Bj = B[ws[s] : ws[s] + rounds * GNC // 2 * ncb, 0 : 8 * RS_QB]
            Bv = Bj.reshape(rounds, GNC // 2 * ncb, 8 * RS_QB)
            for tx in range(GNC):
                g, pr = tx // 2, tx % 2
                b_in.put(
                    Bv[
                        0 : rnd[tx],
                        g * ncb : g * ncb + ncb,
                        pr * 4 * RS_QB : (pr + 1) * 4 * RS_QB,
                    ],
                    indices=[tx],
                )
            # its C (job c0 + s), after its inputs: a channel arms only as
            # many drains ahead as its task queue holds, the rest where they
            # are, so a job's output is armed by the time its inputs are out
            if form != RS_GLU:
                # [column][round][its mg groups of the slot's RS_MG]
                L = HR * RS_TG * TN
                for tx in range(GNC):
                    c_out.get(C[c0 + s, tx, 0:rounds, 0 : ms[s] * L], indices=[tx])
            else:
                # the down's A: panel r GNC + tx is its K step r GNC / 4 +
                # tx // 4, piece tx % 4; the memtile sends [round][group][core
                # row]. The groups counted at run time, the rounds the BD's
                # iteration.
                Cv = C[
                    0 : C.shape[0],
                    0:HR,
                    0:rounds,
                    0 : GNC // 4,
                    0:RS_MG,
                    0:4,
                    0 : RS_SLOT // 2,
                ]
                Cv = Cv.transpose(0, 2, 4, 1, 3, 5, 6)
                for tx in range(GNC):
                    c_out.get(
                        Cv[
                            c0 + s,
                            0:rounds,
                            0 : ms[s],
                            0:HR,
                            tx // 4,
                            tx % 4,
                            0 : RS_SLOT // 2,
                        ],
                        indices=[tx],
                    )

    def drain():
        pass

    puts.append((shim, drain))
    # a trip takes two Q4_K K steps
    ktr = air.rtp(wave * 0 + ks // 2)
    # jobs and rounds per job: parameters too, so every op and job count runs
    # the same cores (segments of one name are one device)
    njb = air.rtp(wave * 0 + ns)
    nrd = air.rtp(wave * 0 + rounds)
    q8f = air.rtp(wave * 0 + 0)
    gluf = air.rtp(wave * 0 + int(form == RS_GLU))
    # the jobs' mg, 4 bits each, MG_PACK a scalar (a core reads 30 bits)
    pks = [air.rtp(p) for p in slots["pk"]]
    params = [ktr, q8f, gluf, njb, nrd] + pks
    rtps += params
    tok = {}  # shared buffer -> its (empty, full) counting tokens

    def core(tx, ty, mine, theirs):
        h_ = ty % 2
        with air.herd(
            [range(1), range(1)],
            name=f"gemm{tx}_{ty}",
            shape=(1, 1),
            link_with=RS_OBJ,
            at=(GCOL0 + tx, 2 + ty),
            params=params,
        ) as hd:

            @hd.body
            def _(_x, _y):
                a_l1 = [air.alloc([RS_AT], i8, scope=hd.private()) for _ in range(2)]
                b_l1 = [air.alloc([RS_QB], i8, scope=hd.private()) for _ in range(2)]
                acc = air.alloc([RS_MG * RS_TG * TN], f32, scope=hd.private())
                out = air.alloc(
                    [TN // MM, RS_TG // MM, MM, MM], bf16, scope=hd.private()
                )

                def half(slot):
                    empty, full = tok[id(mine[slot])]
                    empty.acquire()
                    dqx(b_l1[0], b_l1[1], mine[slot], slot, q8f)
                    full.release()
                    # the partner's half, read in place by rs_mm (out: a
                    # last memref, so AIR counts the buffer as read)
                    empty, full = tok[id(theirs[slot])]
                    full.acquire()
                    take(theirs[slot], out, slot)
                    # rs_take only keeps the pointer: rs_mm reads the slot
                    # after this release. The partner still cannot rewrite it
                    # under those reads: before it writes the slot again it
                    # takes this core's other slot, which this core gives only
                    # after its rs_mm calls on this one. So each trip hands
                    # over both slots, slot 1 included where a Q8_0 trip
                    # leaves it empty.
                    empty.release()

                def mul(buf, g, off, slot):
                    mm(buf, acc, g, off, h_, slot)

                for _j in air.sequential(njb):
                    # job _j's mg, from its pack
                    mg = air.ops.switch(
                        _j,
                        [
                            (
                                lambda q=q: (
                                    pks[q // MG_PACK].as_index() // 16 ** (q % MG_PACK)
                                )
                                % 16
                            )
                            for q in range(MAX_JOBS)
                        ],
                    ).as_index()
                    mgh, mgp, mgl, odd = mg // 2, mg, mg - 1, mg % 2
                    mgh1 = mgh
                    for _r in air.sequential(nrd):
                        zero(acc, mgp)
                        # Every get unconditional or alternating a0, a1 / b0,
                        # b1 in program order (the BD chain air-to-aie builds
                        # follows it, zero-trip loops included). Odd mg's tails
                        # are branches in the K loop, which moves both A
                        # buffers: they rotate for any mg and share one lock
                        # pair (a loop taking one of them alone would not). A
                        # Q8_0 trip's slot 1 is a no-op.
                        for _k in air.sequential(ktr):
                            for pp in range(2):
                                b2l1[h_].get(b_l1[pp], indices=[tx, ty // 2])
                            half(0)
                            for t in air.sequential(mgh):
                                for h in range(2):
                                    a2l1.get(a_l1[h], indices=[tx, ty])
                                    mul(a_l1[h], t * 2 + h, 0, 0)
                            with air.ops.branch(odd == 1):
                                a2l1.get(a_l1[0], indices=[tx, ty])
                                mul(a_l1[0], 0, mgl, 0)
                            half(1)
                            with air.ops.branch(odd == 1):
                                a2l1.get(a_l1[1], indices=[tx, ty])
                                mul(a_l1[1], 0, 0, 1)
                            for t in air.sequential(mgh1):
                                for h in range(2):
                                    a2l1.get(a_l1[h], indices=[tx, ty])
                                    mul(a_l1[h], t * 2 + h, odd, 1)
                        for g in air.sequential(mgp):
                            cast(acc, out, g, gluf)
                            c2l2.put(out.transpose(1, 2, 0, 3), indices=[tx, ty])

    def body(seg):
        for ty in range(HR):
            a_l2 = [
                air.alloc([RS_AT], i8, scope=seg.private(), column=GCOL0 + ty)
                for _ in range(2)
            ]
            for pp in range(2):
                a_in.get(a_l2[pp], indices=[ty])
            for pp in range(2):
                a2l1.put(a_l2[pp], indices=[0, ty])
        for tx in range(GNC):
            b_l2 = [
                air.alloc(
                    [2 * RS_QB], i8, scope=seg.private(), column=GCOL0 + tx, split=False
                )
                for _ in range(2)
            ]
            for pp in range(2):
                b_in.get(b_l2[pp], indices=[tx])
            for pp in range(2):
                for h in range(2):
                    b2l1[h].put(b_l2[pp][h * RS_QB : (h + 1) * RS_QB], indices=[tx, 0])
            c_l2 = air.alloc(
                [HR, RS_TG * TN],
                bf16,
                scope=seg.private(),
                column=GCOL0 + tx,
                split=False,
            )
            for ty in range(HR):
                c2l2.get(c_l2[ty : ty + 1, 0 : RS_TG * TN], indices=[tx, ty])
            c_out.put(c_l2, indices=[tx])
        # [column][row][step slot]: a core's half; the owner tile of a pair's
        # four is one of its cores (air-to-aie)
        sh = [
            [
                [air.alloc([RS_HALF], i8, scope=seg.shared()) for _ in range(2)]
                for _ in range(HR)
            ]
            for _ in range(GNC)
        ]
        # (empty, full) per buffer: its core writes between them, the
        # partner reads between (full, empty)
        for col in sh:
            for row in col:
                for b in row:
                    tok[id(b)] = (
                        air.counting_token(b, init=1),
                        air.counting_token(b),
                    )
        for tx in range(GNC):
            for ty in range(HR):
                core(tx, ty, sh[tx][ty], sh[tx][ty ^ 1])

    return body


def build(cfg, k, n, fmt, form, ns, jobs_cap, rows, name="rx", seg="seg"):
    """The module: A [jobs_cap, HR, ...], B [rows, 8 * RS_QB], C [jobs_cap, ...] (a job's slot laid out for RS_MG
    groups), scalars pk0, pk1 (the jobs' mg packed for the cores: job q at bits 4 (q % MG_PACK) of
    pk<q // MG_PACK>), a0, c0, w0 ... w<ns-1>, m0 ... m<ns-1> (the jobs' mg): 4 + 2 ns scratchpad parameters, at most
    32. seg: the segment's name (segments of one name are one device)."""
    from air.api._index import coerce_index

    seg_name = seg
    GNC = cfg.gnc
    ks, npd = k // TK, rs_npad(n, cfg)
    rounds = npd // rs_nr(cfg)
    assert 1 <= ns <= MAX_JOBS, ns
    cap = jobs_cap
    if form == RS_GLU_A:
        # [job][core row][K step][group][piece] of RS_SLOT bytes
        A = air.tensor([cap, HR, ks, RS_MG * 4, RS_SLOT], i8)
    else:
        # [job][core row][K step][group, RS_AT bytes]
        A = air.tensor([cap, HR, ks, RS_MG * RS_AT], i8)
    B = air.tensor([rows, 8 * RS_QB], i8)
    if form == RS_GLU:
        # the down's A: [job][core row][round][K step group][group][piece][half slot]
        C = air.tensor([cap, HR, rounds, GNC // 4, RS_MG, 4, RS_SLOT // 2], bf16)
    else:
        # [job][column][round][group, a core row's RS_TG x TN each]
        C = air.tensor([cap, GNC, rounds, RS_MG * HR * RS_TG * TN], bf16)
    # the packs first: every kernel of the device reads them as the same arguments
    names = (
        "pk0",
        "pk1",
        "a0",
        "c0",
        *(f"w{s}" for s in range(ns)),
        *(f"m{s}" for s in range(ns)),
    )
    assert len(names) <= 32, ("a command reads at most 32 scratchpad parameters", ns)
    sc = {v: air.tensor([], i32, name=v) for v in names}
    kern = (
        air.extern("rs_zero", link_with=RS_OBJ, scalars=[i32]),
        air.extern("rs_dq", link_with=RS_OBJ, scalars=[i32, i32]),
        air.extern("rs_take", link_with=RS_OBJ, scalars=[i32]),
        air.extern("rs_mm", link_with=RS_OBJ, scalars=[i32, i32, i32, i32]),
        air.extern("rs_cast", link_with=RS_OBJ, scalars=[i32, i32]),
        air.extern("rs_skip", link_with=RS_OBJ),
    )
    with air.launch(repeat=1, name=name, attrs=["air.preserve_shim_dma_order"]) as lch:

        @lch.body
        def _(wave):
            puts, rtps = [], []
            slots = dict(
                a0=coerce_index(sc["a0"]),
                c0=coerce_index(sc["c0"]),
                w=[coerce_index(sc[f"w{s}"]) for s in range(ns)],
                m=[coerce_index(sc[f"m{s}"]) for s in range(ns)],
                pk=[coerce_index(sc["pk0"]), coerce_index(sc["pk1"])],
            )
            body = _gemm_rs_slots(
                wave, A, B, C, k, n, fmt, kern, puts, rtps, cfg, form, ns, slots
            )
            for feed, _ in puts:
                feed()
            with air.segment(name=seg_name, params=rtps) as sg:

                @sg.body
                def _():
                    body(sg)

            for _, drain in puts:
                drain()

    return lch.build(target="npu2")


# ---- the experts of a MoE layer on these kernels (host side) ----

SEG = "xseg"  # the experts device's segment (devices of the prefill ELF differ in name)
OPS = (
    ("gu", RS_GLU),
    ("dn", RS_GLU_A),
)  # gate | up (its GLU drain writes the down's A), down


def modules(cfg, gu, dn, rows, cap=64):
    """The experts' funcs of the prefill ELF: rx_<op>_<ns> of the gate | up GEMM gu = (k, n) and the down dn, ns jobs
    each, 1 to MAX_JOBS, a job of up to cap per buffer; rows: the weight buffer's rows (B).
    """
    out = []
    for (op, form), (k, n) in zip(OPS, (gu, dn)):
        for ns in range(MAX_JOBS, 0, -1):
            out.append(
                str(
                    build(
                        cfg,
                        k,
                        n,
                        FMT_Q4K,
                        form,
                        ns,
                        cap,
                        rows,
                        name=f"rx_{op}_{ns}",
                        seg=SEG,
                    )
                )
            )
    return out


class SlotExperts:
    """engine.RSEngine.experts on the prefill ELF (elf_ctx.ElfCtx): the same blocks and parts, a part's jobs in calls
    of at most MAX_JOBS jobs of any mg, each job in an RS_MG slot of the part's A and C buffers. xe: the experts'
    RSEngine (its weights, buffers and config)."""

    def __init__(self, xe, ctx, cap=64):
        from . import device as D

        self.xe, self.ctx, self.cap = xe, ctx, cap
        self.group = 4 * D.Q4K_PF_BYTES  # a weight row of B
        self.dev_t, self.by_op = 0.0, {}

    def _call(self, op, a, w, c, j0, wrows, ms):
        name = f"run_rx_{op}_{len(ms)}"
        r = self.ctx.run_now(
            name, (a, w, c), pack_mg(ms) + [j0, j0] + list(wrows) + list(ms)
        )
        return r

    def experts(self, h, top_i, top_v, j, dn_off, gu, dn, parts=4, queued=None):
        """As RSEngine.experts."""
        import time

        import numpy as np
        import pyxrt as xrt

        from . import device as D
        from . import hostops as H

        xe = self.xe
        hr, tg, mg_max = D.HR, D.RS_TG, D.RS_MG
        cap = hr * tg * mg_max
        blocks = []
        flat = top_i.ravel()
        counts = np.bincount(flat, minlength=int(flat.max()) + 1)
        order = np.argsort(flat, kind="stable")
        start = np.concatenate([[0], np.cumsum(counts)])
        rows_all, wt_all = order // top_i.shape[1], top_v.ravel()[order]
        for e in np.argsort(-counts, kind="stable"):
            if counts[e] == 0:
                break
            rows = rows_all[start[e] : start[e + 1]]
            wt = wt_all[start[e] : start[e + 1]]
            for r0 in range(0, len(rows), cap):
                t = len(rows[r0 : r0 + cap])
                blocks.append(
                    (-(-t // (hr * tg)), int(e), rows[r0 : r0 + cap], wt[r0 : r0 + cap])
                )
        wl = xe.layer_wbo(j)
        rd = D.rs_npad(dn[1], xe.cfg) // D.rs_nr(xe.cfg)
        ksg, ksd = gu[0] // TK, dn[0] // TK
        sa = hr * ksg * mg_max * RS_AT  # a job's slot: the gate | up's A
        sd = hr * ksd * mg_max * 4 * RS_SLOT  # the down's A (the gate | up's C)
        sc = xe.cfg.gnc * rd * mg_max * hr * tg * TN * 2  # the down's C
        wrow_e = xe.expert_bytes // self.group
        state = []
        t0 = time.perf_counter()
        for p, bl in enumerate(blocks[i::parts] for i in range(parts)):
            if not bl:
                continue
            # by mg, largest first (stable), as RSEngine.experts: the scatter then adds each row's experts in the
            # same order
            bl = [bl[i] for i in sorted(range(len(bl)), key=lambda i: -bl[i][0])]
            nj = len(bl)
            assert nj <= self.cap, (nj, self.cap)
            ga = xe._bo(("slot_gu_a", p), nj * sa, 0)
            da = xe._bo(("slot_dn_a", p), nj * sd, 0)
            dc = xe._bo(("slot_dn_c", p), nj * sc, 2)
            if not state:
                self.ctx.use(SEG, (ga, wl, da))
            m = np.frombuffer(ga.map(), np.uint8, count=nj * sa)
            jobs = []
            for i, (mg, _, rows, _) in enumerate(bl):
                av = m[i * sa : (i + 1) * sa].reshape(hr, ksg, mg_max, RS_AT)[:, :, :mg]
                per = tg * mg
                for ty in range(hr):
                    r = rows[ty * per : (ty + 1) * per]
                    if len(r):
                        jobs.append((r, av[ty].transpose(1, 0, 2)))
            H.tile_a_rows_n(h, jobs, tg, TK)
            ga.sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE, nj * sa, 0)
            runs = []
            for op, a, c, woff in (("gu", ga, da, 0), ("dn", da, dc, dn_off)):
                for j0 in range(0, nj, MAX_JOBS):
                    ch = bl[j0 : j0 + MAX_JOBS]
                    wrows = [b[1] * wrow_e + woff // self.group for b in ch]
                    runs.append(self._call(op, a, wl, c, j0, wrows, [b[0] for b in ch]))
            state.append(dict(bl=bl, dc=dc, runs=runs))
        if queued is not None:
            queued()
        out = np.zeros((h.shape[0], dn[1]), np.float32)
        for s in state:
            self.ctx._wait(s["runs"], "experts")
            nb = len(s["bl"]) * sc
            s["dc"].sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE, nb, 0)
            cm = np.frombuffer(s["dc"].map(), np.dtype("uint16"), count=nb // 2)
            jobs = [(i * sc // 2, b[0], b[2], b[3]) for i, b in enumerate(s["bl"])]
            H.rs_scatter_n(out, cm, xe.cfg.gnc, rd, jobs, dn[1], slot_mg=mg_max)
        dt = time.perf_counter() - t0
        self.dev_t += dt
        self.by_op["experts"] = self.by_op.get("experts", 0.0) + dt
        return out

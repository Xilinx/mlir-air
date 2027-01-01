# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# The MoE half of a decode wave on FastFlowLM's Qwen3.5 tile map: its
# projections on the GEMV array, the assemble memtile, the RMS core, the router
# GEMV, router and GLU cores on column 5, and memtile 5 staging the RMS core's
# traffic. A wave is PER_WAVE layers; every core loops over them. The models
# keep their mixer cores and the kernels they declare.
#
# A shared expert adds its gate (if it has one) to the RMS core, its gate/up
# rounds to the GLU core and its down rounds to the RMS core.
import contextlib

from air import api as air
from air.api import bf16, f32, i32

from ....fused_decode.rms_core import moe_residual_add, moe_rms_norm
from ..decode.array import Phase
from ..decode.layer import copy_round, herd, l2, wave_loop
from . import glu as G
from . import router as R


def moe_l1(seg, n_experts):
    """The router GEMV's logits, the top-k scores, and the GLU core's go for
    the router's second turn. Each core that touches one holds its tokens
    (held) around the access."""
    logits = air.alloc([n_experts], f32, scope=seg.shared())
    scores = air.alloc([16], f32, scope=seg.shared())
    turn_go = air.alloc([16], f32, scope=seg.shared())
    # each buffer keeps its own (empty, full) counting tokens
    for b in (logits, scores, turn_go):
        b.handoff = (air.counting_token(b, init=1), air.counting_token(b))
    return logits, scores, turn_go


@contextlib.contextmanager
def held(buf, write):
    """A moe_l1 buffer handed over around the access in the body: the writer
    holds empty -> full, the reader full -> empty."""
    empty, full = buf.handoff
    (empty if write else full).acquire()
    yield
    (full if write else empty).release()


def memtile5(seg, pw, d, n_in, sides, m_in, to_rms, glu_y, xs_ch):
    """The RMS core's inputs and its side outputs: `n_in` inputs from the host,
    the MoE output, then one buffer per channel in `sides` from xs_ch."""
    # The memtiles' buffers serve every layer: allocated in the layer loop,
    # each would be doubled for ping-pong
    ins = [l2(seg, [d], 5) for _ in range(n_in)]
    moe5 = l2(seg, [d], 5)
    outs = [l2(seg, [d], 5) for _ in sides]
    for _j in wave_loop(pw):
        for b in ins:
            m_in.get(b)
            to_rms.put(b)
        glu_y.get(moe5)
        to_rms.put(moe5)
        for b in outs:
            xs_ch.get(b)
        for b, c in zip(outs, sides):
            c.put(b)


def assemble(seg, arr, pw, col, sizes, n_x, n_y, xn_ch, to_asm, broadcast):
    """The assemble memtile: xa takes the RMS core's `n_x` normed x a layer;
    the next buffers, of `sizes`, take one GLU or mixer output each, and the
    last `n_y` times. `broadcast(xa, bufs)` lists each column's inputs."""
    # One buffer for the normed x and one for the turns' GLU outputs: each is
    # broadcast before the next fills it (and a buffer filled more than once a
    # layer keeps the loop from being doubled for ping-pong, which would take
    # more locks than the memtile has)
    xa = l2(seg, [sizes[0]], col)
    bufs = [l2(seg, s if isinstance(s, list) else [s], col) for s in sizes[1:]]
    for _j in wave_loop(pw):
        for _ in range(n_x):
            xn_ch.get(xa)
        for b in bufs[:-1]:
            to_asm.get(b)
        for _t in range(n_y):
            to_asm.get(bufs[-1])
        arr.broadcast(lambda i: broadcast(xa, bufs, i))


def rms_core(
    arr,
    pw,
    at,
    d,
    rg_o,
    n_xn2,
    chans,
    shared=None,
    gated=True,
    xn_side=None,
    eps=1e-6,
    rounding_mode="downward",
):
    """Per layer: norm x, take o's rounds and add them, norm again, then add
    the MoE output. x carries over from layer to layer; only the wave's first
    takes it from the host. `shared` = the shared expert's down rounds, which
    this core takes and sends on, times sigmoid(xn2 . wsg) if `gated` (wsg a
    host input after w2). `xn_side` (default: with a shared expert) also sends
    the first normed x on xs_ch. `rounding_mode` is the one the model's
    operations on this core run in."""
    to_rms, xn_ch, xs_ch, out_dest = chans
    gate = bool(shared) and gated
    xn_side = bool(shared) if xn_side is None else xn_side
    names = ["x", "w1", "w2"] + ["wsg"] * gate + ["xn", "xn2", "mix"]
    names += ["sdn"] * bool(shared) + ["moe", "y", "xin"]
    # the inline norms' frame is past the design's 2 KiB default
    with herd("rms", at, rounding_mode=rounding_mode, stack_size=4096) as h:

        @h.body
        def _(tx):
            p = h.private()
            b = {n: air.alloc([d], bf16, scope=p, vector=16) for n in names}
            u = air.alloc([arr.round], bf16, scope=p, vector=16)
            if gate:
                gsc = air.alloc([16], bf16, scope=p, vector=16)
                part = air.alloc([16], f32, scope=p, vector=16)
            x, xn, xn2, mix, y = b["x"], b["xn"], b["xn2"], b["mix"], b["y"]
            for j in wave_loop(pw):
                ins = ("xin", "w1", "w2") + ("wsg",) * gate
                for n in ins:
                    to_rms.get(b[n])
                with air.ops.branch(j == 0):
                    x[:] = b["xin"][:]
                moe_rms_norm(xn, x, b["w1"], d, eps, p)
                xn_ch.put(xn)
                if xn_side:
                    xs_ch.put(xn)
                for jj in air.sequential(0, rg_o):
                    arr.out_y.get(u, indices=[0, out_dest])
                    copy_round(mix, u, jj)
                moe_residual_add(y, x, mix, d)
                moe_rms_norm(xn2, x, b["w2"], d, eps, p)
                if gate:
                    # done with xn2 before it goes
                    G.shared_gate_dot(xn2, b["wsg"], gsc, part)
                for _t in range(n_xn2):
                    xn_ch.put(xn2)
                xs_ch.put(xn2)
                if shared:
                    for jj in air.sequential(0, shared):
                        arr.out_y.get(u, indices=[0, out_dest])
                        copy_round(b["sdn"], u, jj)
                    if gate:
                        G.shared_gate_apply(gsc, b["sdn"])
                    xs_ch.put(b["sdn"])
                to_rms.get(b["moe"])
                moe_residual_add(y, x, b["moe"], d)
                xs_ch.put(y)


def router_gemv(x, blk, lg, logits, to_ab, ab_w, xs, nrb, ncb):
    """One layer's router logits: x times the router weights, block by block,
    into the shared logits; xs: bf16 [16] (router.router_mvm's)."""
    to_ab.get(x)
    R.router_zero(lg)
    for rb in air.sequential(0, nrb):
        for cb in air.sequential(0, ncb):
            ab_w.get(blk)
            R.router_mvm(blk, x, lg, xs, rb, cb)
    with held(logits, write=True):
        logits[:] = lg[:]


def router_core(
    arr,
    pw,
    at,
    ebase,
    lbase,
    n_experts,
    ncol,
    turns,
    wd,
    we,
    l1,
    logit_src=None,
    dense_parts=None,
    turn_loop=False,
    topk=None,
    minsize=False,
    stack_size=None,
):
    """Each layer's dense weights, then its turns of experts, on the array's
    shim channels. The logits come from the router GEMV core's shared L1, or
    with `logit_src(p)` (allocates in the core, returns a step `fill(lg)`)
    from wherever the caller computes them. `dense_parts`: the dense units
    as slices (lo, hi, when) sent in order, `when(j, put)` running put() for
    the layers j of the wave that read the slice (under runtime loops), or
    None for always: a layer kind with fewer units skips the slice its phases
    do not read. `turn_loop`: the turns as one runtime loop (one copy of
    their DMA issue code, for a core short of program memory). `topk(p)`
    returns the picker `pick(lg, idx, sc, a, b)` on scratch it allocates in
    p; by default router.router_topk_at, built for size with `minsize`. The
    core rounds downward; `stack_size` as air.herd's."""
    # the GLU core signals once between turns; the looped turns wait t times
    assert not turn_loop or turns <= 2, "turn_loop takes at most two turns"
    logits, scores, turn_go = l1
    with herd(
        "router",
        at,
        params=[ebase, lbase],
        rounding_mode="downward",
        stack_size=stack_size,
    ) as h:

        @h.body
        def _(tx):
            p = h.private()
            lg = air.alloc([n_experts], f32, scope=p, vector=16)
            idx = air.alloc([16], i32, scope=p, vector=16)
            sc = air.alloc([16], f32, scope=p, vector=16)
            go = air.alloc([16], f32, scope=p)
            if topk is None:
                scratch = R.TopkScratch(p, n_experts)

                def pick(lg, idx, sc, a, b):
                    R.router_topk_at(lg, idx, sc, scratch, a, b, minsize)

            else:
                pick = topk(p)
            fill = logit_src(p) if logit_src else None
            for j in wave_loop(pw):
                R.router_slot(idx, 8, lbase, j)
                for lo, hi, when in dense_parts or [(None, None, None)]:

                    def put(lo=lo, hi=hi):
                        arr.put_weights(
                            lambda i, hh: [wd[idx[8], i, lo:hi, 2 * hh : 2 * hh + 2, :]]
                        )

                    if when is None:
                        put()
                    else:
                        when(j, put)
                if fill:
                    fill(lg)
                else:
                    with held(logits, write=False):
                        lg[:] = logits[:]
                pick(lg, idx, sc, ebase, j)
                with held(scores, write=True):
                    scores[:] = sc[:]
                if turn_loop:
                    for t in air.sequential(0, turns):
                        # turn 1 waits for the GLU core to finish turn 0's
                        # gate/up: t trips, which is once only while turns <= 2
                        for _w in air.sequential(0, t):
                            with held(turn_go, write=False):
                                go[:] = turn_go[:]
                        arr.put_weights(
                            lambda i, hh: [
                                we[idx[ncol * t + i], :, 2 * hh : 2 * hh + 2, :]
                            ]
                        )
                else:
                    for t in range(turns):
                        # turn 1 waits for the GLU core to finish turn 0's gate/up
                        if t:
                            with held(turn_go, write=False):
                                go[:] = turn_go[:]
                        arr.put_weights(
                            lambda i, hh, t=t: [
                                we[idx[ncol * t + i], :, 2 * hh : 2 * hh + 2, :]
                            ]
                        )


def glu_core(
    arr, pw, at, dims, rounds, l1, chans, glu_dest, rounding_mode, shared=None
):
    """Per layer and turn: each expert's gate/up rounds through the GLU, its
    output to the array, then the down rounds weighted into the sum. `shared` =
    its gate/up rounds adds the shared expert's GLU first and its down output
    (from to_glu) to the sum. `rounding_mode` is the model's."""
    d, i_exp, ncol = dims
    slices, rg_dn, turns = rounds
    _, scores, turn_go = l1
    to_asm, glu_y, to_glu = chans
    with herd("glu", at, rounding_mode=rounding_mode) as h:

        @h.body
        def _(tx):
            p = h.private()
            u = air.alloc([arr.round], bf16, scope=p, vector=16)
            g = air.alloc([arr.round], bf16, scope=p, vector=16)
            if shared:
                hsl = air.alloc([i_exp], bf16, scope=p, vector=16)
            hh = air.alloc([ncol * i_exp], bf16, scope=p, vector=16)
            if shared:
                sdn = air.alloc([d], bf16, scope=p, vector=16)
            acc = air.alloc([d], f32, scope=p, vector=16)
            y = air.alloc([d], bf16, scope=p, vector=16)
            sc = air.alloc([16], f32, scope=p, vector=16)
            for _j in wave_loop(pw):
                if shared:
                    for jj in air.sequential(0, shared):
                        arr.out_y.get(u, indices=[0, glu_dest])
                        G.glu_shared_round(hsl, u, jj)
                    to_asm.put(hsl)
                G.acc_zero(acc)
                with held(scores, write=False):
                    sc[:] = scores[:]
                for t in range(turns):
                    for s_ in air.sequential(0, slices):
                        # every round lands in u
                        arr.out_y.get(u, indices=[0, glu_dest])
                        g[:] = u[:]
                        arr.out_y.get(u, indices=[0, glu_dest])
                        G.glu_expert_round(hh, g, u, s_)
                    to_asm.put(hh)
                    if t + 1 < turns:
                        with held(turn_go, write=True):
                            turn_go[:] = sc[:]
                    for rg in air.sequential(0, rg_dn):
                        arr.out_y.get(u, indices=[0, glu_dest])
                        G.moe_acc_round(acc, u, sc, t, rg)
                if shared:
                    to_glu.get(sdn)
                    G.moe_out(y, sdn, acc)
                else:
                    G.moe_out_routed(y, acc)
                glu_y.put(y)


def moe_phases(step, dims, rounds, dests, fresh=True, shared=None):
    """The array's MoE projections of a layer: the shared expert's gate/up and
    down when `shared` = their round counts, then each turn's experts."""
    d, i_exp = dims
    rg_gu, rg_dn, turns, ncb_x, ncb_h = rounds
    glu, rms = dests
    if shared:
        rg_sgu, rg_sdn = shared
        yield Phase(d, rg_sgu * ncb_x // 2, ncb_x, step, glu)
        yield Phase(i_exp, rg_sdn * ncb_h // 2, ncb_h, step, rms, xbuf=1)
    for _t in range(turns):
        yield Phase(d, rg_gu * ncb_x // 2, ncb_x, step, glu, fresh=fresh)
        yield Phase(i_exp, rg_dn * ncb_h // 2, ncb_h, step, glu, xbuf=1)


def layer_misc(m_in, ab_w, m, misc, lay, j, last, ab):
    """A layer's norm weights to the RMS core (x's slot too after the wave's
    first layer, which takes x from the host) and its router block from `ab`."""
    if j == 0:
        m_in.put(m[lay, misc["w1"][0] : misc[last][1]])
    else:
        m_in.put(m[lay, 0 : misc[last][1]])
    ab_w.put(m[lay, misc[ab][0] : misc["router"][1]])


class KVRows:
    """The KV cache of a MoE decode (kv_bos.KVBuffers for cap positions): per
    layer a slab of K's rows, then V's, [cap, DK] bf16 each. A decoder sets
    DK, self.kv, self.cap, self.kv_layers and self.xrt."""

    def seed(self, kv, n):
        """A prefill's K and V rows of its n positions, per layer:
        kv[layer] = (K [n, DK], V [n, DK])."""
        import numpy as np
        from ml_dtypes import bfloat16

        to_dev = self.xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE
        for l, (k, v) in enumerate(kv):
            bo, off = self.kv.locate(l)
            for r, t in enumerate((k, v)):
                rows = np.ascontiguousarray(np.asarray(t[:n], bfloat16)).view(np.uint8)
                at = off + r * self.cap * self.DK * 2
                bo.write(rows.ravel(), at)
                bo.sync(to_dev, rows.nbytes, at)

    def kv_rows(self, r0, r1):
        """Every layer's K and V rows [r0, r1) (positions r0 to r1 - 1), as
        seed takes them: ([K [r1 - r0, DK]] per layer, [V ...] per layer)."""
        import numpy as np
        from ml_dtypes import bfloat16

        fr = self.xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE
        nb = (r1 - r0) * self.DK * 2
        out = ([], [])
        for l in range(self.kv_layers):
            bo, off = self.kv.locate(l)
            for r in range(2):
                at = off + (r * self.cap + r0) * self.DK * 2
                bo.sync(fr, nb, at)
                m = np.frombuffer(bo.map(), np.uint8)[at : at + nb]
                out[r].append(m.view(bfloat16).reshape(r1 - r0, self.DK).copy())
        return out

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# The Gated DeltaNet mixer of a decode wave on FastFlowLM's Qwen3.5 tile map:
# memtile 4 staging the state, the alpha / beta core, the conv core and the
# gate core. `g` is the model's GDN layer module (its head counts, sizes and
# core positions); the models declare the channels and kernels and pass them.
from air import api as air
from air.api import bf16, f32, i8

from ..decode.layer import herd, l2, wave_loop
from ..moe import router as MR
from . import gate as GG
from . import prep as GP


def state_memtile(seg, ngw, g, chans):
    """Memtile 4: each GDN layer's state, head by head, out to the recurrence
    column's R cores and back. With six channels, (s_l3, s_in, s_out, s_l3o,
    s_l3b, s_l3ob), even heads come and go on the first host pair and odd
    heads on the second: through one shim channel each way, the 2 MB a layer
    each way holds up the recurrence."""
    s_l3, s_in, s_out, s_l3o = chans[:4]
    pairs = [(s_l3, s_l3o)] + ([(chans[4], chans[5])] if len(chans) == 6 else [])
    for _j in wave_loop(ngw):
        for _h in wave_loop(g.NV // len(pairs)):
            for src, dst in pairs:
                sb = l2(seg, [g.R, g.HD * 32], 4, f32)
                src.get(sb)
                for r in range(g.R):
                    s_in.put(sb[r, :], indices=[r])
                air.dealloc(sb)
                ob = l2(seg, [g.R, g.HD * 32], 4, f32)
                for r in range(g.R):
                    s_out.get(ob[r, :], indices=[r])
                dst.put(ob)
                air.dealloc(ob)


def ab_core(pw, ngw, g, ab_sh, chans, router=None, k=None):
    """Alpha / beta of every layer of the wave (an attention layer's weights
    are zero and its result unused), into the shared L1 for the conv core.
    `router(p)` allocates in the core and returns its per-layer step
    `(j, x, blk)`, run after alpha / beta on the same x. `k`: a model's own
    kernels (ab_zero, ab_mvm, ab_act) instead of prep.py's, which round
    downward."""
    to_ab, ab_w = chans
    with herd("ab", g.AB_AT, rounding_mode=None if k else "downward") as h:

        @h.body
        def _(tx):
            p = h.private()
            x = air.alloc([g.D], bf16, scope=p)
            # [A | dt bias] f32, at the head of the first block
            if k:
                adt = air.alloc([4 * g.NV], bf16, scope=p)
            else:
                adt = air.alloc([8 * g.NV], i8, scope=p, vector=64)
            blk = air.alloc([g.CB * g.RB], bf16, scope=p)
            ab = air.alloc([2 * g.NV], f32, scope=p)
            if not k:
                xs = air.alloc([16], bf16, scope=p, vector=16)
            after = router(p) if router else None
            for j in wave_loop(pw):
                to_ab.get(x)
                ab_w.get(blk)
                if k:
                    adt[:] = blk[0 : 4 * g.NV]
                    k.ab_zero(ab)
                else:
                    GP.adt_bytes(adt, blk)
                    MR.router_zero(ab)
                for rb in air.sequential(0, 2 * g.NV // g.RB):
                    for cb in air.sequential(0, g.NCB_X):
                        ab_w.get(blk)
                        if k:
                            k.ab_mvm(blk, x, ab, rb, cb)
                        else:
                            MR.router_mvm(blk, x, ab, xs, rb, cb)
                if k:
                    k.ab_act(ab, adt)
                else:
                    GP.ab_activate(ab, adt)
                with air.ops.branch(j < ngw):
                    ab_sh[:] = ab[:]
                if after:
                    after(j, x, blk)


def conv_core(arr, ngw, g, ab_sh, chans, dest, k=None):
    """Per GDN layer: the qkv rounds through the causal conv (q and k then
    L2-normed), then each value head's packed q, k, v and alpha / beta to the
    recurrence column. `k`: a model's own kernels (conv_k, l2n, pack) instead
    of prep.py's, which round downward."""
    cw_in, cw_out, kvq_ch = chans
    nq = g.NK * g.HD // 512
    with herd("conv", g.CONV_AT, rounding_mode=None if k else "downward") as h:

        @h.body
        def _(tx):
            p = h.private()
            # prep.py's bodies are written for 16 lanes
            vec = None if k else 16
            u = air.alloc([arr.round], bf16, scope=p, vector=vec)
            hx_ = air.alloc([7 * g.HD], bf16, scope=p, vector=vec)
            ho = air.alloc([3 * g.HD], bf16, scope=p, vector=vec)
            cv = air.alloc([g.QKV], bf16, scope=p, vector=vec)
            ab = air.alloc([2 * g.NV], f32, scope=p)
            if k:
                kvq = air.alloc([3 * g.SLOT], bf16, scope=p)
            else:
                kvq = air.alloc([6 * g.SLOT], i8, scope=p)
                sf, a0, a1, st = (
                    air.alloc([16], f32, scope=p, vector=16) for _ in range(4)
                )
            for _j in wave_loop(ngw):
                for lo, hi, norm in (
                    (0, nq, 1),
                    (nq, 2 * nq, 0),
                    (2 * nq, g.RG_QKV, None),
                ):
                    for rd in air.sequential(lo, hi):
                        arr.out_y.get(u, indices=[0, dest])
                        for kk in range(4):
                            c = rd * 4 + kk
                            cw_in.get(hx_)
                            if k:
                                k.conv_k(hx_, u, cv, ho, c)
                            else:
                                GP.gdn_conv_cache(hx_, u, cv, ho, sf, c)
                            cw_out.put(ho)
                            if norm is None:
                                continue
                            if k:
                                k.l2n(cv, c, norm)
                            else:
                                GP.gdn_l2norm(cv, a0, a1, st, c, norm)
                ab[:] = ab_sh[:]
                for hh in air.sequential(0, g.NV):
                    if k:
                        k.pack(cv, ab, kvq, hh)
                    else:
                        GP.gdn_pack(cv, ab, kvq, hh)
                    kvq_ch.put(kvq, indices=[0])


def gate_core(arr, pw, ngw, g, dq, chans, dest, k=None):
    """Per layer: z from the array, then the DeltaNet norm and SiLU gate (GDN
    layers) or the sigmoid gate (attention layers) on the mixer output. `k`:
    a model's own kernels (z_rd, dn, gsilu, gsig) instead of gate.py's, which
    round downward."""
    o_in, to_asm = chans
    with herd("gate", g.GATE_AT, rounding_mode=None if k else "downward") as h:

        @h.body
        def _(tx):
            p = h.private()
            u = air.alloc([arr.round], bf16, scope=p, vector=16)
            z = air.alloc([dq], bf16, scope=p, vector=16)
            wn = air.alloc([g.HD], bf16, scope=p, vector=16)
            o = air.alloc([dq], bf16, scope=p, vector=16)
            on = air.alloc([dq], bf16, scope=p, vector=16)
            if k is None:
                acc = air.alloc([16], f32, scope=p, vector=16)
                st = air.alloc([16], f32, scope=p, vector=16)
            for j in wave_loop(pw):
                for jj in air.sequential(0, g.RG_Z):
                    arr.out_y.get(u, indices=[0, dest])
                    if k:
                        k.z_rd(z, u, jj)
                    else:
                        GG.z_round(z, u, jj)
                o_in.get(wn)
                o_in.get(o)
                with air.ops.branch(j < ngw):
                    if k:
                        k.dn(on, o, wn)
                        k.gsilu(on, z, on, dq)
                    else:
                        GG.dn_norm_rhv(on, o, wn, acc, st)
                        GG.gate_silu(on, z, on)
                with air.ops.branch(j >= ngw):
                    if k:
                        k.gsig(on, z, o, dq)
                    else:
                        GG.gate_sigmoid(on, z, o)
                to_asm.put(on)

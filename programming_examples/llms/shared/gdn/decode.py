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
from ..decode import f32_math as F
from ..decode import sigmoid as SIG
from . import gate as GG
from . import prep as GP

# a core's stack with the float32 activations: their frames
F32_STACK = 4608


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


# ab_sh's (empty, full) counting tokens, by buffer: made at segment scope by
# whichever of ab_core and conv_core comes first.
_TOKENS = {}


def _ab_tokens(ab_sh):
    """ab_sh's (empty, full) tokens: ab_core holds empty -> full around its
    write, conv_core full -> empty around its read."""
    if id(ab_sh) not in _TOKENS:
        _TOKENS[id(ab_sh)] = (
            air.counting_token(ab_sh, init=1),
            air.counting_token(ab_sh),
        )
    return _TOKENS[id(ab_sh)]


def ab_core(pw, ngw, g, ab_sh, chans, router=None, f32_act=False):
    """Alpha / beta of every layer of the wave (an attention layer's weights
    are zero and its result unused), into the shared L1 for the conv core.
    `router(p)` allocates in the core and returns its per-layer step
    `(j, x, blk)`, run after alpha / beta on the same x. `f32_act`: exp and
    sigmoid in float32 (Qwen4)."""
    to_ab, ab_w = chans
    stack = F32_STACK if f32_act else None
    ab_empty, ab_full = _ab_tokens(ab_sh)
    with herd("ab", g.AB_AT, rounding_mode="downward", stack_size=stack) as h:

        @h.body
        def _(tx):
            p = h.private()
            x = air.alloc([g.D], bf16, scope=p)
            # [A | dt bias] f32, at the head of the first block
            adt = air.alloc([8 * g.NV], i8, scope=p, vector=64)
            blk = air.alloc([g.CB * g.RB], bf16, scope=p)
            ab = air.alloc([2 * g.NV], f32, scope=p)
            xs = air.alloc([16], bf16, scope=p, vector=16)
            fs = F.Scratch(p) if f32_act else None
            after = router(p) if router else None
            for j in wave_loop(pw):
                to_ab.get(x)
                ab_w.get(blk)
                GP.adt_bytes(adt, blk)
                MR.router_zero(ab)
                for rb in air.sequential(0, 2 * g.NV // g.RB):
                    for cb in air.sequential(0, g.NCB_X):
                        ab_w.get(blk)
                        MR.router_mvm(blk, x, ab, xs, rb, cb)
                if f32_act:
                    GP.ab_activate_f32(ab, adt, *fs.buffers())
                else:
                    GP.ab_activate(ab, adt)
                with air.ops.branch(j < ngw):
                    ab_empty.acquire()
                    ab_sh[:] = ab[:]
                    ab_full.release()
                if after:
                    after(j, x, blk)


def conv_core(arr, ngw, g, ab_sh, chans, dest, f32_act=False):
    """Per GDN layer: the qkv rounds through the causal conv (q and k then
    L2-normed), then each value head's packed q, k, v and alpha / beta to the
    recurrence column. `f32_act`: the conv's SiLU in float32 (Qwen4)."""
    cw_in, cw_out, kvq_ch = chans
    nq = g.NK * g.HD // 512
    ab_empty, ab_full = _ab_tokens(ab_sh)
    with herd("conv", g.CONV_AT, rounding_mode="downward") as h:

        @h.body
        def _(tx):
            p = h.private()
            # prep.py's bodies are written for 16 lanes
            u = air.alloc([arr.round], bf16, scope=p, vector=16)
            hx_ = air.alloc([7 * g.HD], bf16, scope=p, vector=16)
            ho = air.alloc([3 * g.HD], bf16, scope=p, vector=16)
            cv = air.alloc([g.QKV], bf16, scope=p, vector=16)
            ab = air.alloc([2 * g.NV], f32, scope=p)
            kvq = air.alloc([6 * g.SLOT], i8, scope=p)
            sf, a0, a1, st = (
                air.alloc([16], f32, scope=p, vector=16) for _ in range(4)
            )
            fs = F.Scratch(p) if f32_act else None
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
                            if f32_act:
                                GP.gdn_conv_cache_f32(
                                    hx_, u, cv, ho, sf, c, *fs.buffers()
                                )
                            else:
                                GP.gdn_conv_cache(hx_, u, cv, ho, sf, c)
                            cw_out.put(ho)
                            if norm is None:
                                continue
                            GP.gdn_l2norm(cv, a0, a1, st, c, norm)
                ab_full.acquire()
                ab[:] = ab_sh[:]
                ab_empty.release()
                for hh in air.sequential(0, g.NV):
                    GP.gdn_pack(cv, ab, kvq, hh)
                    kvq_ch.put(kvq, indices=[0])


def gate_core(arr, pw, ngw, g, dq, chans, dest, f32_act=None):
    """Per layer: z from the array, then the DeltaNet norm and SiLU gate (GDN
    layers) or the sigmoid gate (attention layers) on the mixer output.
    `f32_act` (Qwen4), the dispatch's index of the wave's first layer: the
    norm's last product and the gates' sigmoid in float32, and the GDN
    layers' gate sigmoid(z) too."""
    o_in, to_asm = chans
    params, stack = ([], None) if f32_act is None else ([f32_act], F32_STACK)
    with herd(
        "gate", g.GATE_AT, rounding_mode="downward", params=params, stack_size=stack
    ) as h:

        @h.body
        def _(tx):
            p = h.private()
            u = air.alloc([arr.round], bf16, scope=p, vector=16)
            z = air.alloc([dq], bf16, scope=p, vector=16)
            wn = air.alloc([g.HD], bf16, scope=p, vector=16)
            o = air.alloc([dq], bf16, scope=p, vector=16)
            on = air.alloc([dq], bf16, scope=p, vector=16)
            acc = air.alloc([16], f32, scope=p, vector=16)
            st = air.alloc([16], f32, scope=p, vector=16)
            if f32_act is not None:
                lb = [air.alloc([16], bf16, scope=p, vector=16) for _ in range(4)]
                ss = SIG.Scratch(p).buffers()
            for j in wave_loop(pw):
                for jj in air.sequential(0, g.RG_Z):
                    arr.out_y.get(u, indices=[0, dest])
                    GG.z_round(z, u, jj)
                o_in.get(wn)
                o_in.get(o)
                with air.ops.branch(j < ngw):
                    if f32_act is not None:
                        # the dispatch's first norm in the core's mode
                        with air.ops.branch(f32_act + j == 0) as first:
                            GG.dn_norm_rhv_f32(on, o, wn, acc, st, *lb)
                        with first.otherwise():
                            GG.dn_norm_rhv_f32_even(on, o, wn, acc, st, *lb)
                        GG.gate_sigmoid_f32(on, z, on, *ss)
                    else:
                        GG.dn_norm_rhv(on, o, wn, acc, st)
                        GG.gate_silu(on, z, on)
                with air.ops.branch(j >= ngw):
                    if f32_act is not None:
                        GG.gate_sigmoid_f32(on, z, o, *ss)
                    else:
                        GG.gate_sigmoid(on, z, o)
                to_asm.put(on)

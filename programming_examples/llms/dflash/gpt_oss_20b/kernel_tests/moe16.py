# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# The GPT-OSS MoE of one layer for 8 token rows on 4 columns of 4 cores, in
# turns of 4 experts, one per column. The plan (turns, experts, scores) is a
# run-time input and the layer's whole [32, 69, 23, 4, 2560] expert bundle one
# argument: one ELF for every layer and plan.
#
#   controller (CTL)   takes the plan's head, then one token per column and
#                      round (a gate/up pass or a down phase its cores are
#                      past), and starts every transfer itself at the
#                      expert's offset in the bundle: per turn and shim
#                      channel (row blocks 0-1 / 2-3) four gate/up passes and
#                      down, two in flight, each column block outermost; x
#                      (with the plan) to all spare memtiles once a turn.
#                      Empty slots start nothing.
#   column memtiles    the weight ring (dense16's): each 2560-byte block of a
#                      row group to the core of its row block; at the end the
#                      four cores' sums out.
#   spare memtiles     per turn x, re-fed once per gate/up pass; the column's
#                      h pieces as they come, into h as two-limb tiles (and a
#                      token to the controller per pass); then h, once.
#   cores (4 x 4)      core (c, r) takes row block r of every row group of
#                      the column's experts (moe16.cc): gate/up into 12
#                      accumulators per pass, the SwiGLU of each pair and its
#                      h piece out (down the column on the cascade bus, out of
#                      the bottom core); down against h, each block times the
#                      slot's scores into the core's sum.
#
# Every ring is count-free: what moves is decided by the controller's
# transfers. Each dispatch reconfigures the array, which restarts the cores.
# Test: real x2 of an 8-token prompt and its route, device against the
# emulation of the kernels' arithmetic and the float64 MoE; device time and
# effective weight GB/s; --sweep for the per-turn cost and the fixed floor.
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import model_b8 as M  # noqa: E402
from air import api as air  # noqa: E402
from air.api import f32, i32, ui8  # noqa: E402
from air.api._index import coerce_index  # noqa: E402

g = M.g
R, RB, BB, TOK, NCB = M.R, M.RB, M.BB, M.TOK, M.NCB
C = 4
COL0, ROW0 = 2, 2
XCOL = (1, 0, 6, 7)  # the spare memtile of each array column
CTL = (7, 2)  # the controller core
NRG = 69  # row groups of an expert: 46 gate/up, 23 down
UNIT = NRG * NCB  # steps of a turn
CH = M.CHUNK2  # 2304: an x chunk
HP = 2 * 4 * 72  # a core's h piece: 4 column tiles, two limbs
SUMW = 23 * TOK * RB  # a core's sum, float32 words
STW = 12 * 256 + 256 + 128 + 128 + SUMW  # the core's state (moe16.cc)
RING = 1 << 20
# debug builds (MOE16_DBG=k, see moe16.cc) also send the sum before a step's
# transfers
DEBUG = bool(os.environ.get("MOE16_DBG"))
PLAN_W = CH // 4  # the plan, int32 words: one x chunk
P_IDS, P_SC = 8, 64
TOKW = 64  # a token, int32 words


def compile_kernel():
    peano = os.environ["PEANO_INSTALL_DIR"]
    inc = Path(os.environ["MLIR_AIE_INSTALL_DIR"]) / "include"
    subprocess.run(
        [
            f"{peano}/bin/clang++",
            "-O2",
            "-std=c++20",
            "--target=aie2p-none-unknown-elf",
            "-DNDEBUG",
            "-D__AIE_API_AIE_ADF_HPP__",
            f"-I{inc}",
            f"-I{HERE.parent / 'kernels'}",
            *(
                [f"-DDBG={os.environ['MOE16_DBG']}"]
                if os.environ.get("MOE16_DBG")
                else []
            ),
            *(
                [f"-DDBGU={os.environ['MOE16_DBGU']}"]
                if os.environ.get("MOE16_DBGU")
                else []
            ),
            *(
                [f"-DDBGX={os.environ['MOE16_DBGX']}"]
                if os.environ.get("MOE16_DBGX")
                else []
            ),
            *(
                [f"-DWINDOW={os.environ['MOE16_WINDOW']}"]
                if os.environ.get("MOE16_WINDOW")
                else []
            ),
            *(["-DDBGSEQ"] if os.environ.get("MOE16_DBGSEQ") else []),
            *(
                [f"-DDBGT={os.environ['MOE16_DBGT']}"]
                if os.environ.get("MOE16_DBGT")
                else []
            ),
            "-c",
            str(HERE.parent / "kernels" / "moe16.cc"),
            "-o",
            "moe16.o",
        ],
        check=True,
    )


PASS_ROWS = (12, 12, 12, 10)  # the gate/up passes' row groups
NPAIRS = [n // 2 for n in PASS_ROWS]
SUM_AT = 12 * 256 + 256 + 128 + 128  # ST_SUM in moe16.cc


def build_module():
    k_ = lambda n, s=(): air.extern(  # noqa: E731
        n, link_with="moe16.o", scalars=list(s)
    )
    reset = k_("moe16_reset", [i32, i32])
    pre, xin, step, place = (
        k_("moe16_pre"),
        k_("moe16_xin"),
        k_("moe16_step"),
        k_("moe16_place"),
    )
    ctl_reset, ctl = k_("moe16_ctl_reset"), k_("moe16_ctl")

    WE = air.tensor([M.E, NRG, NCB, R, BB], ui8)
    # the plan chunk, then x's 23 chunks; two copies, so that the index the
    # controller reads (plan word 7, 0) does not fold away: a constant offset
    # would make the transfer one the host arms once, and its second start
    # would wait for an arm that never comes
    X = air.tensor([2, 1 + NCB, CH], ui8)
    PH = air.tensor([TOKW], i32)  # the plan's head
    Y = air.tensor([C, R, SUMW], f32)

    ch = air.channel
    w_ex = ch("WEx", size=[C, 2])
    w_l1 = ch("WL1", size=[C, R])
    x_b = ch("XB", size=[C, 1], broadcast_shape=[C, R])
    # x goes to the four spare memtiles at once: one shim, one transfer a turn
    x_l2 = ch("XL2", size=[1], broadcast_shape=[C])
    # a column's h pieces gather down the column on the cascade bus, and only
    # its bottom core sends them on: 16 h flows and 16 sum flows besides the
    # controller's do not fit across from row 2 to row 1
    casc = ch("Casc", size=[C, R - 1], channel_type="npu_cascade")
    h_a = ch("HA", size=[C])
    y_a = ch("YA", size=[C, R])
    y_o = ch("YO", size=[C])
    tok = ch("Tok", channel_type="npu_dma_packet")

    with air.launch(name="moe16") as launch:

        @launch.body
        def _():
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    tok.put(PH)
                    for i in range(C):
                        y_o.get(Y[i, :, :], indices=[i])

                    def l2(shape, col, dt=ui8):
                        return air.alloc(shape, dt, scope=seg.private(), column=col)

                    for i in range(C):
                        col = COL0 + i
                        # ---- the column memtile: weights in, sums out
                        lw = [l2([2, BB], col) for _ in range(2)]
                        for _ in air.sequential(0, RING):
                            for hh in range(2):
                                w_ex.get(lw[hh], indices=[i, hh])
                            for r in range(R):
                                w_l1.put(lw[r // 2][r % 2, :], indices=[i, r])
                        ly = l2([R, SUMW], col, f32)
                        for r in range(R):
                            y_a.get(ly[r, :], indices=[i, r])
                        y_o.put(ly, indices=[i])

                        # ---- the spare memtile: x, h, tokens. Each buffer
                        # one transfer a turn on XB, so the ring is one short
                        # circular BD chain
                        xc = XCOL[i]
                        lx = l2([1 + NCB, CH], xc)
                        lh = [l2([n, 2, R, HP // 2], xc) for n in NPAIRS]
                        ltk = l2([R * HP], xc)
                        for _ in air.sequential(0, RING):
                            x_l2.get(lx, indices=[i])
                            # a re-feed: one resident buffer sent once per
                            # gate/up pass (air-annotate-refeed)
                            for _g in air.sequential(0, 4):
                                x_b.put(lx, indices=[i, 0])
                            for p_ in range(4):
                                # per pair [core][limb][288] in to_tiles2
                                # order, then the pass's token piece
                                h_a.get(lh[p_].transpose(0, 2, 1, 3), indices=[i])
                                h_a.get(ltk, indices=[i])
                                tok.put(ltk[0 : 4 * TOKW])
                            for p_ in range(4):
                                x_b.put(lh[p_], indices=[i, 0])
                            # down's token piece
                            h_a.get(ltk, indices=[i])
                            tok.put(ltk[0 : 4 * TOKW])

                    # ---- the controller
                    with air.herd([range(1)], name="ctl", shape=(1,), at=CTL) as hc:

                        @hc.body
                        def _(tx):
                            p = hc.private()
                            pb = air.alloc([TOKW], i32, scope=p)
                            tb = air.alloc([TOKW], i32, scope=p)
                            cs = air.alloc([64], i32, scope=p)

                            # the four BD sites of a channel: A0, A1 (12
                            # row groups from a run-time one), B (10), C (23)
                            SHAPES = ((None, 12), (None, 12), (36, 10), (46, 23))

                            def view(e, row, site, hh):
                                lo, n = SHAPES[site]
                                if lo is None:
                                    ri = coerce_index(row)
                                    rows = slice(ri, ri + n)
                                else:
                                    rows = slice(lo, lo + n)
                                # [cb][row group][2 row blocks][block]
                                return WE[e, rows, :, 2 * hh : 2 * hh + 2, :].transpose(
                                    0, 2, 1, 3, 4
                                )

                            ctl_reset(cs)
                            for _ in air.sequential(0, RING):
                                tok.get(tb)
                                ctl(tb, pb, cs)
                                for c in range(C):
                                    for site in range(4):
                                        with air.ops.branch(cs[4 * c + site] > 0):
                                            e = cs[16 + 4 * c + site]
                                            row = cs[32 + 4 * c + site]
                                            for hh in range(2):
                                                w_ex.put(
                                                    view(e, row, site, hh),
                                                    indices=[c, hh],
                                                )
                                with air.ops.branch(cs[48] > 0):
                                    # plan word 7 is 0: an offset the core
                                    # reads makes the core start it
                                    x_l2.put(X[pb[7], :, :], indices=[0])

                    # ---- the cores
                    with air.herd(
                        [range(C), range(R)],
                        name="moe",
                        shape=(C, R),
                        at=(COL0, ROW0),
                    ) as h:

                        @h.body
                        def _(tx, ty):
                            p = h.private()
                            ws = [air.alloc([BB], ui8, scope=p) for _ in range(2)]
                            xs = [air.alloc([CH], ui8, scope=p) for _ in range(2)]
                            xc = air.alloc([CH], ui8, scope=p)  # the block's x
                            st = air.alloc([STW], f32, scope=p)
                            hp = air.alloc([HP], ui8, scope=p)
                            # the cascade moves int32 words; the DMA, bytes
                            hb = air.alloc([R * HP // 4], i32, scope=p)
                            hu = air.alloc([R * HP], ui8, scope=p)
                            cnt = air.alloc([32], i32, scope=p)
                            reset(cnt, tx, ty)
                            for _ in air.sequential(0, RING):

                                def out():
                                    with air.ops.branch(cnt[6] > 0):
                                        y_a.put(
                                            st[SUM_AT : SUM_AT + SUMW], indices=[tx, ty]
                                        )

                                for wh in range(2):
                                    pre(cnt, st)
                                    if DEBUG:
                                        out()
                                    # x chunks alternate between the two
                                    # buffers, whichever site takes them
                                    for flag, xb in ((0, 0), (1, 1), (2, 0), (3, 1)):
                                        with air.ops.branch(cnt[flag] > 0):
                                            x_b.get(xs[xb], indices=[tx, ty])
                                            xin(xs[xb], xc, st, cnt)
                                    if DEBUG:
                                        out()
                                    w_l1.get(ws[wh], indices=[tx, ty])
                                    step(xc, ws[wh], st, hp, cnt)
                                    with air.ops.branch(cnt[5] > 0):
                                        # the pieces of the cores above,
                                        # this core's, on down; a buffer a
                                        # DMA sends is written in the block
                                        # of its put
                                        with air.ops.branch(ty < R - 1):
                                            casc.get(hb, indices=[tx, ty])
                                        with air.ops.branch(ty > 0) as up:
                                            place(hp, hb, hu, cnt)
                                            casc.put(hb, indices=[tx, ty - 1])
                                        with up.otherwise():
                                            place(hp, hb, hu, cnt)
                                            h_a.put(hu, indices=[tx])
                                    out()

    return launch.build(target="npu2")


# ------------------------------------------------------------------ host


def make_plan(ex, sc):
    """The plan tensor: turns, turns per column, the slots' experts and
    scores."""
    slots = len(ex)
    T = slots // 4
    p = np.zeros(PLAN_W, np.int32)
    p[0] = T
    p[7] = 0  # the x transfer's offset
    ids = np.full(32, -1, np.int32)
    ids[:slots] = ex
    for c in range(C):
        p[1 + c] = sum(1 for t in range(T) if ids[4 * t + c] >= 0)
        # a column's live slots come first
        assert all(ids[4 * t + c] >= 0 for t in range(p[1 + c]))
    p[P_IDS : P_IDS + 32] = ids
    f = p.view(np.float32)
    s = np.zeros((32, TOK), np.float32)
    s[:slots] = sc
    f[P_SC : P_SC + 32 * TOK] = s.ravel()
    return p.view(np.uint8)


def rows(blk):
    """[rg, cb, rb, BB] -> [rg * rb, cb, BB], the emulation's row blocks."""
    return blk.transpose(0, 2, 1, 3).reshape(-1, NCB, BB)


def emulate(we, x, ex, sc):
    """The MoE with the cores' arithmetic: h = SwiGLU of the emulated gate and
    up, bf16; y = emulated down of h times the score."""
    xp = np.pad(np.asarray(x, np.float32), ((0, 0), (0, M.D_PAD - M.D)))
    y = np.zeros((TOK, M.D_PAD))
    for e, s in zip(ex, sc):
        if e < 0:
            continue
        t = we[e]
        eg = M.emulate_mxfp4(rows(t[0:46:2]), xp).astype(np.float64)
        eu = M.emulate_mxfp4(rows(t[1:46:2]), xp).astype(np.float64)
        h = M.swiglu(eg, eu).astype(np.float32).astype(bfloat16).astype(np.float32)
        yd = M.emulate_mxfp4(rows(t[46:]), h).astype(np.float64)
        y += s[:, None] * yd
    return y[:, : M.D]


def from_device(out):
    """[C, R, 23 rg, 8, 32] -> the columns' sum [8, D]."""
    o = np.asarray(out, np.float64).reshape(C, R, 23, TOK, RB).sum(0)
    return o.transpose(2, 1, 0, 3).reshape(TOK, M.D_PAD)[:, : M.D]


def check_debug(ev, got, we, x, ex):
    """Debug events 9 (pass 0's accumulators) and 10 (an h chunk)."""
    xp = np.pad(np.asarray(x, np.float32), ((0, 0), (0, M.D_PAD - M.D)))
    for c in range(C):
        t = we[ex[c]]
        if ev == 9:
            ref = M.emulate_mxfp4(rows(t[0:12]), xp)  # [8, 12 rg * 4 rb * 32]
            ref = ref.reshape(TOK, 12, R, 4, 8)
            for r in range(R):
                a = got[c, r, : 12 * 256].reshape(12, 4, 8, 8)  # rg, rt, tok, row
                a = a.transpose(2, 0, 1, 3)  # tok, rg, rt, row
                _, rel = M.compare(a, ref[:, :, r])
                print(f"pass 0 acc column {c} row {r}: rel L2 {rel:.2e}")
        elif ev == 11:
            s_ = int(os.environ["MOE16_DBGU"])
            n = 12
            cb, j = s_ // n, s_ % n
            want_x = M.to_tiles2(x).reshape(NCB, CH)[cb]
            for r in range(R):
                gb = got[c, r].view(np.uint8)
                want_w = t[j, cb, r]
                acc = got[c, r, 1216 : 1216 + 256]
                print(
                    f"step {s_} column {c} core {r}: x equal "
                    f"{np.mean(gb[:CH] == want_x):.3f}, w equal "
                    f"{np.mean(gb[CH : CH + BB] == want_w):.3f}; acc nan "
                    f"{np.isnan(acc).sum()}, absmax {np.nanmax(np.abs(acc)):.3g}"
                )
                if r == 0 and c == 0:
                    allx = M.to_tiles2(x).reshape(NCB, CH)
                    eq = [float(np.mean(gb[:CH] == allx[k])) for k in range(NCB)]
                    print("x vs chunks:", " ".join(f"{v:.2f}" for v in eq))
                    print("x bytes", gb[:16], "want", want_x[:16])
        else:
            k = int(os.environ["MOE16_DBGU"])
            eg = M.emulate_mxfp4(rows(t[0:46:2]), xp).astype(np.float64)
            eu = M.emulate_mxfp4(rows(t[1:46:2]), xp).astype(np.float64)
            h = M.swiglu(eg, eu).astype(np.float32).astype(bfloat16).astype(np.float32)
            want = M.to_tiles2(h).reshape(NCB, CH)[k]
            for r in range(R):
                gb = got[c, r].view(np.uint8)[:CH]
                hv = M.from_tiles2(gb, 128)
                wv = M.from_tiles2(want, 128)
                _, rel = M.compare(hv, wv)
                print(
                    f"h chunk {k} column {c} core {r}: rel L2 {rel:.2e}, "
                    f"bytes equal {np.mean(gb == want):.3f}"
                )


def device_ms(run, be, args, perf):
    be.n_perf_iters, be.n_warmup_iters = perf, 5
    dev = []
    for _ in range(3):
        run(*args)
        dev.append(be.last_latency_us)
    be.n_perf_iters = 0
    return min(dev) * 1e-3


def sweep(run, be, w, x2, L, a, results):
    """Device time against the turn count: the per-turn cost and the fixed
    floor, from synthetic plans with every slot live."""
    name = f"model.layers.{L}.ffn_gate_up_down_exps.weight"
    we = np.ascontiguousarray(w._f.get_slice(name)[:].view(torch.uint8).numpy())
    x = x2.astype(np.float32)
    rng = np.random.default_rng(0)
    turns = [int(v) for v in a.sweep.split(",")]
    pts = []
    for T in turns:
        ex = np.arange(4 * T, dtype=np.int32)
        sc = rng.uniform(0.05, 0.5, (4 * T, TOK))
        plan = make_plan(ex, sc)
        xt = np.concatenate([plan.reshape(1, CH), M.to_tiles2(x).reshape(NCB, CH)])
        xt = np.ascontiguousarray(np.stack([xt, xt]).reshape(2, 1 + NCB, CH))
        ph = np.ascontiguousarray(plan.view(np.int32)[:TOKW])
        out = np.zeros((C, R, SUMW), np.float32)
        got = run(we, xt, ph, out)[3]
        rel = None
        if T == max(turns):
            _, rel = M.compare(from_device(got), emulate(we, x, ex, sc))
        ms = device_ms(run, be, (we, xt, ph, out), a.perf)
        gbps = 4 * T * M.EXPERT_LAYER_BYTES / ms / 1e6
        pts.append((T, ms))
        tail = f", vs emulation rel L2 {rel:.2e}" if rel is not None else ""
        print(f"sweep T={T}: device {ms:.3f} ms, {gbps:.1f} GB/s{tail}")
        results.append(dict(turns=T, device_ms=ms, gbps=gbps, rel_vs_emulation=rel))
    if len(pts) > 1:
        t_, m_ = np.array(pts, np.float64).T
        slope, floor = np.polyfit(t_, m_, 1)
        print(
            f"sweep fit: {slope:.3f} ms per turn "
            f"({4 * M.EXPERT_LAYER_BYTES / slope / 1e6:.1f} GB/s steady), "
            f"floor {floor:.3f} ms"
        )
        results.append(dict(ms_per_turn=slope, floor_ms=floor))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-p", "--print-module-only", action="store_true")
    ap.add_argument("--layers", default="0,5")
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--perf", type=int, default=20)
    ap.add_argument("--output")
    ap.add_argument("--compile-only", action="store_true")
    ap.add_argument(
        "--sweep",
        help="turn counts to time on layer 0 with synthetic full plans "
        "(experts 0 .. 4T-1), e.g. 1,2,4,8; the largest is also checked",
    )
    a = ap.parse_args()
    if a.print_module_only:
        print(build_module())
        return
    if a.compile_only:
        from air.backend.xrt import XRTBackend

        compile_kernel()
        be = XRTBackend(instance_name="moe16", output_format="elf", stack_size=4096)
        be.compile(build_module())
        print("compiled")
        return
    from air.backend.xrt import XRTBackend
    from plan_b8 import normed_rows

    layers = [int(v) for v in a.layers.split(",")]
    compile_kernel()
    w = g.GptOssQ4nx()
    t0 = time.perf_counter()
    x2s = normed_rows(w, layers)
    print(f"x2 of {layers}: {time.perf_counter() - t0:.1f} s")
    be = XRTBackend(instance_name="moe16", output_format="elf", stack_size=4096)
    run = be.load(be.compile(build_module()))
    results, ok = [], True
    if a.sweep:
        sweep(run, be, w, x2s[layers[0]], layers[0], a, results)
        layers = []
    for L in layers:
        name = f"model.layers.{L}.ffn_gate_up_down_exps.weight"
        we = w._f.get_slice(name)[:].view(torch.uint8).numpy()
        assert we.shape == (M.E, NRG, NCB, R, BB), we.shape
        we = np.ascontiguousarray(we)
        x2 = x2s[L]
        wr, br = w.router(L)
        top, wts = M.route(x2, wr, br)
        ex, sc = M.plan(top, wts)
        union = int((ex >= 0).sum())
        T = len(ex) // 4
        x = x2.astype(np.float32)
        plan = make_plan(ex, sc)
        xt = np.concatenate([plan.reshape(1, CH), M.to_tiles2(x).reshape(NCB, CH)])
        xt = np.ascontiguousarray(np.stack([xt, xt]).reshape(2, 1 + NCB, CH))
        ph = np.ascontiguousarray(plan.view(np.int32)[:TOKW])
        out = np.zeros((C, R, SUMW), np.float32)
        times, got = [], None
        if os.environ.get("MOE16_DBG") in ("9", "10", "11"):
            got = np.asarray(run(we, xt, ph, out)[3]).reshape(C, R, SUMW)
            check_debug(int(os.environ["MOE16_DBG"]), got, we, x, ex)
            continue
        if os.environ.get("MOE16_DBG"):
            got = run(we, xt, ph, out)[3]
            st = np.asarray(got).reshape(C, R, SUMW)[:, :, :32].view(np.int32)
            print(f"debug event {os.environ['MOE16_DBG']}: state per core\n{st}")
            continue
        for _ in range(a.repeat):
            t1 = time.perf_counter()
            got = run(we, xt, ph, out)[3]
            times.append(time.perf_counter() - t1)
        y_dev = from_device(got)
        y_emu = emulate(we, x, ex, sc)
        if os.environ.get("MOE16_DUMP"):
            np.savez(
                os.environ["MOE16_DUMP"] + f"_{L}.npz",
                got=np.asarray(got),
                y_emu=y_emu,
                ex=ex,
                sc=sc,
                x=x,
            )
        y_ref = M.moe_reference(w, L, x2, ex, sc)
        _, rel_e = M.compare(y_dev, y_emu)
        _, rel_r = M.compare(y_dev, y_ref)
        _, rel_er = M.compare(y_emu, y_ref)
        passed = rel_e < 1e-2
        be.n_perf_iters, be.n_warmup_iters = a.perf, 5
        dev = []
        for _ in range(3):
            run(we, xt, ph, out)
            dev.append(be.last_latency_us)
        be.n_perf_iters = 0
        dbest = min(dev) * 1e-6
        gbps = union * M.EXPERT_LAYER_BYTES / dbest / 1e9
        res = dict(
            layer=L,
            union=union,
            turns=T,
            slots=[int(v) for v in ex],
            rel_vs_emulation=float(rel_e),
            rel_vs_float64=float(rel_r),
            emulation_vs_float64=float(rel_er),
            device_ms=dbest * 1e3,
            device_ms_all=[d * 1e-3 for d in dev],
            gbps=gbps,
            dispatch_ms=[t_ * 1e3 for t_ in times],
            passed=bool(passed),
        )
        print(
            f"layer {L}: union {union} turns {T}: vs emulation rel L2 {rel_e:.2e}, "
            f"vs float64 {rel_r:.2e} (emulation vs float64 {rel_er:.2e}) "
            f"{'PASS' if passed else 'FAIL'}; device {dbest * 1e3:.3f} ms "
            f"(start+wait, mean of {a.perf}, best of 3) -> {gbps:.1f} GB/s; "
            f"dispatch best {min(times) * 1e3:.3f} ms"
        )
        results.append(res)
        ok &= passed
    be.unload()
    if a.output:
        Path(a.output).write_text(json.dumps(results, indent=2) + "\n")
    print("PASS!" if ok else "failed.")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()

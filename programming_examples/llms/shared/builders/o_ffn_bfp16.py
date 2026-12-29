# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""O projection + residual + FFN with bfp16 GEMMs: one air.api kernel of 8 launches.

  1. pack      attn [S][E] bf16              -> pa, the O GEMM's packed bfp16 A
  2. O GEMM    pa x wo                        -> proj [S][E] bf16
  3. add       proj + x                       -> res1
  4. norm      RMSNorm(res1) * ffn_norm, packed -> pn (the normed activations are not written)
  5-6. gate|up two GEMMs pn x [gate | up] (weights interleaved per 64 columns), each with an epilogue that writes
               act(gate) * up (SiLU, or GELU in its tanh form) straight into ps, the down GEMM's packed bfp16 A
               (half of its K tiles each)
  7. down GEMM ps x wd                        -> down [S][E] bf16
  8. add       down + res1                    -> out [S * E]
In a post-norm layer (OLMo2's) 3-4 are RMSNorm(proj) * attn_norm (the layer kernel's, layer_bfp16) + x -> res1 and
res1 packed as it is -> pn, and 8 is RMSNorm(down) * ffn_norm + res1. With sandwich norms (Gemma's) 3 and 8 are
RMSNorm(proj) * post_attn_norm + x and RMSNorm(down) * post_ffn_norm + res1, 4 as above.

The GEMMs are matrix_multiplication/bfp16_generated_asm's design (A and B in bfp16ebs8, f32 accumulation in L1,
generated AIE2P assembly microkernels); O and gate|up keep B in the memtiles with staggered columns, down streams A
and B (its B slice of all K does not fit a memtile). Weights are packed on the host once (pack_weights).

Args, in order: attn, wo, x, ffn_norm, wgu0, wgu1, wd (inputs), pa, proj, res1, pn, ps, down, out, then with
sandwich norms post_attn_norm, post_ffn_norm (inputs); with packed_attn the packed attention output pa first, no attn: pa, wo,
x, ffn_norm, wgu0, wgu1, wd, proj, res1, pn, ps, down, out.
"""

import math
import sys
import types
from pathlib import Path

import numpy as np

sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(Path(__file__).resolve().parents[3])
]

from air import api as air
from air.api.types import bf16, i8

from air_examples.matrix_multiplication.bfp16_generated_asm import gemm as bg
from air_examples.llms.shared.builders.o_ffn_multi import _emit_add

from air_examples.llms.shared.builders.bfp16_parts import (  # noqa: E402
    PS,
    emit_pack,
    emit_rmsp,
    emit_row_norm,
    externs,
    fitting,
    rmsp_supports,
    swiglu_epilogue,
    kernel_objects,  # noqa: F401 (the callers build the objects through this module)
)

# Tasks a shim channel's queue holds; the control program waits for the oldest before starting more (AIRRtToNpu's
# kShimFeedsInFlight)
SHIM_QUEUE = 4


class OShapes:
    """The O GEMM of a layer with sequence S and embedding E: its A the attention output of width q_dim (E if
    None), its C [S][E]."""

    def __init__(self, seq, emb, q_dim=None):
        self.S, self.E = seq, emb
        self.Q = Q = q_dim or emb  # the O GEMM's K: the attention output's width
        assert seq % 512 == 0 and emb % 64 == 0 and Q % 64 == 0
        # the widest C tile whose 8-column herd row divides E and whose B slice the memtile holds at K = Q (tm 64);
        # tn 80 for E = 1280
        o_tns = [tn for tn in (128, 112, 96, 80, 64) if emb % (8 * tn) == 0]
        assert o_tns, f"O GEMM: no C tile's herd row divides E = {emb}"
        self.o = fitting(lambda tn: bg.Config(seq, Q, emb, tm=64, tn=tn, nch=3), o_tns)
        o_tn = self.o.tn
        # O runs as the fewest GEMMs (parts) of at most 5 column groups: 8 narrow ones (E = 4096 at tn 64) write C in
        # more pieces than a shim channel has buffer descriptors for
        self.o_parts = column_parts(self.o)
        self.op = {
            p: bg.Config(seq, Q, p * 8 * o_tn, tm=64, tn=o_tn, nch=3)
            for p in set(self.o_parts)
        }
        self.tiles = {(64, o_tn)}


class Shapes(OShapes):
    """The four GEMMs of a layer with sequence S, embedding E and FFN hidden size `hidden`. The kernel runs the FFN
    at H, hidden rounded up to a multiple of 2048: the added gate and up columns and down rows are zeros, so
    SiLU(0) * 0 adds nothing."""

    def __init__(
        self,
        seq,
        emb,
        hidden,
        q_dim=None,
        eps=1e-5,
        post_norm=False,
        act="silu",
        sandwich=False,
    ):
        super().__init__(seq, emb, q_dim)
        self.hidden = hidden
        self.eps = eps  # the FFN RMSNorm's (the post-norms')
        # norms after the sublayers (OLMo2): RMSNorm(O) + x and RMSNorm(down) + res1, the FFN's input unnormed
        self.post_norm = post_norm
        # norms before and after the sublayers (Gemma's): RMSNorm(O) * post_attn_norm + x and RMSNorm(down) *
        # post_ffn_norm + res1, the FFN's input normed as without
        self.sandwich = sandwich
        assert not (post_norm and sandwich) and act in ("silu", "gelu")
        self.act = act  # the FFN's gate activation: SiLU, or GELU in its tanh form
        self.H = H = -(-hidden // 2048) * 2048
        assert hidden % 64 == 0 and rmsp_supports(emb)
        # down's C tile: 128 x 64 first
        d_tm, d_tn = next(
            (tm, tn)
            for tm, tn in ((128, 64), (64, 112), (64, 96), (64, 64))
            if emb % (8 * tn) == 0
        )
        # each gate|up half covers half of H: its N = H / 2 gate + H / 2 up columns, interleaved per 64; a half
        # runs as the fewest GEMMs (parts) of at most 8 column groups: more need more memtile buffer descriptors
        # than a channel has. Past the K whose B slice the memtile holds, A and B stream ("s"), in parts of at
        # most 16 passes and 5 column groups (as down)
        gu = lambda n, order: bg.Config(  # noqa: E731
            seq, emb, n, tm=64, tn=128, nch=2, order=order
        )
        self.gufull = fitting(lambda order: gu(H, order), ("b", "s"))
        most = 8 if self.gufull.order == "b" else min(5, 16 // self.gufull.gm)
        assert most, f"gate|up: {self.gufull.gm} row groups need more than 16 passes"
        n = -(-self.gufull.gn // most)
        # the column groups of each part: as even as they can be, the first ones one larger
        self.gu_parts = [
            self.gufull.gn // n + (q < self.gufull.gn % n) for q in range(n)
        ]
        self.gu = {g: gu(g * 1024, self.gufull.order) for g in set(self.gu_parts)}
        # down runs as the fewest column parts of at most 16 passes and at most 5 column groups each: a streamed
        # GEMM with more hangs on the device. 6 column groups (N = 3072) hang even at 6 passes (seq 512); 5
        # (N = 2560) run at 20 passes.
        # A part of more than one row group also has at most SHIM_QUEUE column groups. Its B channels take one
        # shim task per column group, each sent once per row group. With more tasks than a shim channel's queue
        # holds, the control program waits for a channel's first B task before it sends the A of that column
        # group's later row groups, which that task needs: the device hangs (Qwen3-4B at seq 1024: 2 row groups,
        # 5 column groups).
        self.dfull = bg.Config(seq, H, emb, tm=d_tm, tn=d_tn, order="s")
        self.nd = next(
            (
                n
                for n in range(1, self.dfull.gn + 1)
                if self.dfull.gn % n == 0
                and self.dfull.gm * self.dfull.gn // n <= 16
                and self.dfull.gn // n <= (5 if self.dfull.gm == 1 else SHIM_QUEUE)
            ),
            None,
        )
        assert (
            self.nd
        ), f"down GEMM: {self.dfull.gm} row groups need more than 16 passes"
        self.d = bg.Config(seq, H, emb // self.nd, tm=d_tm, tn=d_tn, order="s")
        # the C tiles of its GEMMs; down's A is bf16 (O's and gate|up's are i8): a symbol of its own
        self.tiles |= {(64, 128), (d_tm, d_tn, "_dn")}


def tensors(sh, packed_attn=False):
    """The kernel's tensors, in argument order (a namespace; attn is None with packed_attn)."""
    from types import SimpleNamespace

    S, E, H, o, d = sh.S, sh.E, sh.H, sh.o, sh.d
    t = SimpleNamespace(attn=None)
    if packed_attn:
        t.pa = air.tensor([S * sh.Q * 9 // 8], i8, name="pa")
    else:
        t.attn = air.tensor([S, sh.Q], bf16, name="attn")
    t.wo = air.tensor([o.gn, o.hn, o.kt * o.b_tile], i8, name="wo")
    t.x = air.tensor([S, E], bf16, name="x")
    t.ffn_norm = air.tensor([E], bf16, name="ffn_norm")
    gf = sh.gufull
    t.wgu = [
        air.tensor([gf.gn, gf.hn, gf.kt * gf.b_tile], i8, name=f"wgu{h}")
        for h in range(2)
    ]
    df = sh.dfull
    t.wd = air.tensor([df.gn, df.hn, df.kt * df.b_tile], i8, name="wd")
    if not packed_attn:
        t.pa = air.tensor([S * sh.Q * 9 // 8], i8, name="pa")
    t.proj = air.tensor([S, E], bf16, name="proj")
    t.res1 = air.tensor([S, E], bf16, name="res1")
    t.pn = air.tensor([S * E * 9 // 8], i8, name="pn")
    t.ps = air.tensor([S // 64, H // 64, PS], bf16, name="ps")
    t.down = air.tensor([S, E], bf16, name="down")
    t.out = air.tensor([S * E], bf16, name="out")
    if sh.sandwich:
        t.post_attn_norm = air.tensor([E], bf16, name="post_attn_norm")
        t.post_ffn_norm = air.tensor([E], bf16, name="post_ffn_norm")
    return t


def _a_rows(P, cfg):
    Pv = P.reshape(cfg.M // cfg.tm, cfg.kt, cfg.a_strip)
    return lambda r: Pv[r : r + 1, :, :]


def o_bodies(launch, sh, t, k):
    """Register the O projection's launch bodies on `launch` (the pack launch only when t.attn is set): tensors t
    (attn, pa, wo, proj as `tensors`), kernels k (bfp16_parts.externs); sh an OShapes.
    """
    S, o = sh.S, sh.o
    if t.attn is not None:

        @launch.body
        def _():
            emit_pack(t.attn, t.pa, S, sh.Q, kc=math.gcd(sh.Q, 256))

    gemm_parts(launch, o, sh.o_parts, sh.op, t.pa, t.wo, t.proj, k, "o")


def column_parts(cfg, most=5):
    """The column groups of each part of cfg's GEMM run as the fewest GEMMs of at most `most` column groups (more
    write C in more pieces than a shim channel has buffer descriptors for), as even as they can be.
    """
    n = -(-cfg.gn // most)
    return [cfg.gn // n + (q < cfg.gn % n) for q in range(n)]


def gemm_parts(launch, cfg, parts, pcfg, A, B, C, k, prefix):
    """Register the launch bodies of the GEMM C [M][N] bf16 = A (packed bfp16, cfg's A strips) x B (packed, by
    column group) as `parts` (column groups per part), each part's configuration pcfg[groups].
    """
    cv = C.reshape(cfg.gm, cfg.hm * cfg.tm, cfg.gn, cfg.hn, cfg.tn)

    def part(q):
        g0, pc = sum(parts[:q]), pcfg[parts[q]]

        def body():
            bg.emit(
                pc,
                A,
                B[g0 : g0 + pc.gn, :, :],
                C,
                k.mm if (cfg.tm, cfg.tn) == (64, 128) else k.gemm(cfg.tm, cfg.tn),
                prefix=f"{prefix}{q}" if len(parts) > 1 else prefix,
                a_row=_a_rows(A, cfg),
                c_pass=lambda g, x, r: cv[
                    r : r + 1, :, g0 + g : g0 + g + 1, x : x + 1, :
                ],
            )

        return body

    for q in range(len(parts)):
        launch.body(part(q))


def bodies(launch, sh, t, k):
    """Register the launch bodies on `launch`: tensors t (as `tensors`; the pack launch only when t.attn is set),
    kernels k (bfp16_parts.externs)."""
    S, E, H = sh.S, sh.E, sh.H
    d = sh.d

    def add(a, b, dst, out_2d, name):
        n = S * E
        _emit_add(
            a,
            b,
            dst,
            n,
            E,
            n // 8,
            bf16,
            16,
            8,
            1,
            out_2d,
            name + "_seg",
            name + "_herd",
        )

    o_bodies(launch, sh, t, k)

    if (
        sh.post_norm or sh.sandwich
    ):  # RMSNorm(proj) * its weight into down, free until the down GEMM
        w_pa = t.post_attn_norm if sh.sandwich else t.attn_norm
        launch.body(lambda: emit_row_norm(t.proj, t.down, w_pa, S, 0, E, sh.eps, "pan"))
        launch.body(lambda: add(t.down, t.x, t.res1, True, "radd"))
    else:
        launch.body(lambda: add(t.proj, t.x, t.res1, True, "radd"))
    if sh.post_norm:  # the FFN's input unnormed
        launch.body(
            lambda: emit_pack(t.res1, t.pn, S, E, kc=math.gcd(E, 256), prefix="fpk")
        )
    else:
        launch.body(
            lambda: emit_rmsp(t.res1, t.ffn_norm, t.pn, S, E, prefix="frp", eps=sh.eps)
        )

    def gate_up(h, q):
        # N tile (g, x) of part q of half h (column groups g0 ..) is SwiGLU column tile h * H / 128 +
        # (g0 + g) * hn + x of ps
        g0, gu = sum(sh.gu_parts[:q]), sh.gu[sh.gu_parts[q]]
        off = h * H // 128 + g0 * gu.hn

        def c_pass(g, xx, r):
            c = off + g * gu.hn + xx
            return t.ps[r * gu.hm : (r + 1) * gu.hm, c : c + 1, :]

        def body():
            bg.emit(
                gu,
                t.pn,
                t.wgu[h][g0 : g0 + gu.gn, :, :],
                t.ps,
                k.mm,
                prefix=f"gu{h}{q}" if len(sh.gu_parts) > 1 else f"gu{h}",
                a_row=_a_rows(t.pn, gu),
                c_pass=c_pass,
                epi=swiglu_epilogue(k.geglu if sh.act == "gelu" else k.swiglu),
                c_out=PS,
            )

        return body

    for h in range(2):
        for q in range(len(sh.gu_parts)):
            launch.body(gate_up(h, q))

    def down(q):
        # column groups q * d.gn .. of the down GEMM
        cv = t.down.reshape(d.gm, d.hm * d.tm, sh.nd * d.gn, d.hn, d.tn)

        def c_pass(g, x, r):
            c = q * d.gn + g
            return cv[r : r + 1, :, c : c + 1, x : x + 1, :]

        def body():
            if d.tm == 128:
                # a 128-row A strip's K step = the two 64-row strips' K steps of ps back to back
                pv = t.ps.reshape(S // 128, 2, H // 64, PS)
                a_row = lambda r: pv[r : r + 1, :, :, :].transpose(  # noqa: E731
                    0, 2, 1, 3
                )
            else:
                a_row = lambda r: t.ps[r : r + 1, :, :]  # noqa: E731
            bg.emit(
                d,
                t.ps,
                t.wd[q * d.gn : (q + 1) * d.gn, :, :],
                t.down,
                k.dn if (d.tm, d.tn) == (128, 64) else k.gemm(d.tm, d.tn, "_dn"),
                crow=True,
                prefix=f"dn{q}" if sh.nd > 1 else "dn",
                a_row=a_row,
                c_pass=c_pass,
            )

        return body

    for q in range(sh.nd):
        launch.body(down(q))

    if sh.post_norm or sh.sandwich:  # RMSNorm(down) * its weight into proj, done with
        w_pf = t.post_ffn_norm if sh.sandwich else t.ffn_norm
        launch.body(lambda: emit_row_norm(t.down, t.proj, w_pf, S, 0, E, sh.eps, "fan"))
        launch.body(lambda: add(t.proj, t.res1, t.out, False, "fadd"))
    else:
        launch.body(lambda: add(t.down, t.res1, t.out, False, "fadd"))


def build_o_ffn_bfp16(
    seq=2048,
    emb=2048,
    hidden=8192,
    packed_attn=False,
    q_dim=None,
    eps=1e-5,
    act="silu",
    sandwich=False,
):
    """The kernel (an air.api launch of 8 bodies) as an MLIR module; its objects come from
    kernel_objects(emb, Shapes(...).tiles). packed_attn: the attention output arrives packed (flash_attn_bfp16's pa,
    the first argument); no pack launch. q_dim: the attention output's width (the O GEMM's K), if not emb. eps, act,
    sandwich: as Shapes'.
    """
    sh = Shapes(seq, emb, hidden, q_dim, eps, act=act, sandwich=sandwich)
    k = externs(emb)
    t = tensors(sh, packed_attn)
    with air.launch(name="o_ffn") as launch:
        bodies(launch, sh, t, k)
    return launch.build(target="npu2")


def pack_o(sh, wo):
    """wo [Q][E] (x @ W orientation) -> the O GEMM's packed B operand (an int8 view); sh an OShapes."""
    w = bg.pack_b(sh.o, np.asarray(wo, dtype=np.float32))
    return w.view(np.int8).reshape(sh.o.gn, sh.o.hn, -1)


def pack_weights(sh, wo, w_gate, w_up, w_down):
    """Host packing, once per layer: wo [E][E], w_gate / w_up [E][H], w_down [H][E] (x @ W orientation) -> the
    GEMMs' packed B operands (int8 views): wo, wgu0, wgu1 (gate and up columns interleaved per 64, half of H each),
    wd."""
    E, H, pad = sh.E, sh.H, sh.H - sh.hidden
    f32 = lambda w: np.asarray(w, dtype=np.float32)  # noqa: E731
    g = np.pad(f32(w_gate), ((0, 0), (0, pad)))
    u = np.pad(f32(w_up), ((0, 0), (0, pad)))
    wgu = []
    for h in range(2):
        cols = slice(h * H // 2, (h + 1) * H // 2)
        gi = g[:, cols].reshape(E, H // 128, 1, 64)
        ui = u[:, cols].reshape(E, H // 128, 1, 64)
        wgu.append(
            bg.pack_b(sh.gufull, np.concatenate([gi, ui], axis=2).reshape(E, H))
            .view(np.int8)
            .reshape(sh.gufull.gn, sh.gufull.hn, -1)
        )
    return (
        pack_o(sh, wo),
        wgu[0],
        wgu[1],
        bg.pack_b(sh.dfull, np.pad(f32(w_down), ((0, pad), (0, 0))))
        .view(np.int8)
        .reshape(sh.dfull.gn, sh.dfull.hn, -1),
    )

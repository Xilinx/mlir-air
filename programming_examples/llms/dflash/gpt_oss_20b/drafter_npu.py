# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The GPT-OSS-20B DFlash and DFlare drafters on the NPU (drafter_torch.py's
Drafter, same interface).

Per layer three dispatches of persistent, bound runs (verify_b8's way):
  draft_attn  attn16's program with the drafter's cores: QKV (Q4_1) -> pre
              core (kernels/draft_pre.cc: + bias, q_norm / k_norm per head,
              RoPE at P + t, 1/8) -> the 8 rows' K/V into the drafter's
              device cache at P .. P + 7 -> NON-causal attention over keys 0
              .. P + 7, no sinks (kernels/draft_attn.cc) -> O (no bias)
  draft_gu    dense16 over gate then up (120 row groups x 23 column blocks)
  draft_dn    dense16 over down (24 row groups x 60 column blocks)
The host does the embedding, the RMSNorms, o's bias, SiLU(gate) up and the
residuals in float64, then the target's LM head (verify_b8's dense16 head
program, 7 dispatches; shared with the target when given). Context K/V of
the target's taps come from prepass.py (numpy) and go straight into the
device cache.

KV cache, one tensor per layer: attn16's [4 pairs][CAPB blocks][2 heads]
[K block | V block] (a pair's stream one contiguous range: a strided one
needs a repeat count per block, at most 63).
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "kernel_tests"))

import model_b8 as M  # noqa: E402
import attn16 as A  # noqa: E402
import dense16 as DN  # noqa: E402
import verify_b8 as V  # noqa: E402
import prepare_draft as PD  # noqa: E402
from air import api as air  # noqa: E402
from air.api import bf16, f32, i32, ui8  # noqa: E402

g = M.g
R, RB, BB, TOK, NCB, NCB_O, D = M.R, M.RB, M.BB, M.TOK, M.NCB, M.NCB_O, M.D
C = 4
PCOL, ROW0 = A.PCOL, A.ROW0
CAP, CAPB = A.CAP, A.CAPB
CW, YW, QB, KN, UNIT = A.CW, A.YW, A.QB, A.KN, A.UNIT
NPIECE, RING = A.NPIECE, A.RING
LAYERS, FFN = PD.LAYERS, PD.FFN
STP = 3392  # the pre core's st (draft_pre.cc)
SINK = -30000.0  # disables the sinks: e^(sink - m) underflows
BUILD = Path(os.environ.get("GPT_OSS_DRAFT_BUILD", str(M.BUILD / "drafter")))
HEAD_ROOT = os.environ.get("GPT_OSS_HEAD_ROOT", str(M.BUILD / "verify_b8"))

# bytes of one layer's part of each big buffer
WA_N = C * 2 * A.NBLK * 2 * BB
WGU_N = PD.NRG_GU * PD.NCB_GU * R * BB
WDN_N = PD.NRG_DN * PD.NCB_DN * R * BB
KV_N = CAPB * 4 * 2 * 2048 * 2
BL_N = 4 * UNIT * 2


def compile_kernels():
    """q41_b8.o, draft_pre.o, draft_attn.o in the current directory."""
    import subprocess

    from q41_b8 import compile_kernel

    compile_kernel()
    peano = os.environ["PEANO_INSTALL_DIR"]
    inc = Path(os.environ["MLIR_AIE_INSTALL_DIR"]) / "include"
    for name in ("draft_pre", "draft_attn"):
        subprocess.run(
            [
                f"{peano}/bin/clang++",
                "-O2",
                "-std=c++20",
                "--target=aie2p-none-unknown-elf",
                "-DNDEBUG",
                "-D__AIE_API_AIE_ADF_HPP__",
                "-Wno-deprecated-declarations",
                "-Wno-unused-function",
                f"-I{inc}",
                f"-I{HERE / 'kernels'}",
                "-c",
                str(HERE / "kernels" / f"{name}.cc"),
                "-o",
                f"{name}.o",
            ],
            check=True,
        )


def build_attn():
    """The drafter's attention half of one layer for 8 rows (attn16's
    dispatch, non-causal, q/k norm): X1 [23][CW] i32 (x1 tiles), WD (the
    layer's q, k, v, o), BLOB [4][UNIT] bf16, KVC [4][CAPB][2][2048] bf16
    (inout), Y [6][C][R][YW] f32 (o_proj without bias); run-time scalars P,
    bt = P // 16, n = bt + 2 (blocks streamed)."""
    arr = A.Array()
    ka = lambda s, sc=(), o="draft_attn.o": air.extern(  # noqa: E731
        s, link_with=o, scalars=list(sc)
    )
    setup = ka("dra_setup", [i32])
    init, tail, mark = ka("dra_init"), ka("dra_tail"), ka("dra_mark")
    blk, fin = ka("dra_blk"), ka("dra_fin")
    pre_init, pre_feed, pre_head = (
        ka(n, o="draft_pre.o") for n in ("dpre_init", "dpre_feed", "dpre_head")
    )
    pre_blob = ka("dpre_blob", [i32], o="draft_pre.o")

    X1 = air.tensor([NCB, CW], i32)
    WD = air.tensor([C, 2, A.NBLK, 2 * BB], ui8)
    BLOB = air.tensor([4, UNIT], bf16)
    KVC = air.tensor([4, CAPB, 2, 2048], bf16, inout=True)
    Y = air.tensor([A.NRG_B, C, R, YW], f32)
    scal = [air.tensor([], i32, name=n) for n in ("P", "bt", "n")]

    ch = air.channel
    ot = [ch(f"Ot{p}", size=[1], broadcast_shape=[C]) for p in range(4)]
    feed = [ch(f"Feed{p}") for p in range(4)]
    pb = ch("Pb", size=[1], broadcast_shape=[4])
    pre = [ch(f"Pre{p}", size=[2]) for p in range(4)]
    kvin = [ch(f"KvIn{p}") for p in range(4)]
    kvc = [ch(f"Kv{p}", size=[2]) for p in range(4)]
    wb = [ch(f"Wb{p}", size=[2]) for p in range(4)]
    casc = [ch(f"Casc{p}", size=[1, 1], channel_type="npu_cascade") for p in range(4)]

    def pair(p, rt):
        Pp, NNp = rt[0], rt[2]
        with air.herd(
            [range(1)], name=f"pre{p}", shape=(1,), at=(PCOL[p], 4), params=[]
        ) as hp:

            @hp.body
            def _(tx):
                p_ = hp.private()
                bu = air.alloc([1024], bf16, scope=p_)
                stp = air.alloc([STP], bf16, scope=p_)
                cnt = air.alloc([16], i32, scope=p_)
                fb = air.alloc([YW], f32, scope=p_)
                qr = air.alloc([2 * 4096], bf16, scope=p_)
                kv = air.alloc([2 * 1024], f32, scope=p_)
                qbs = [air.alloc([QB], ui8, scope=p_) for _ in range(2)]
                kns = [air.alloc([KN], bf16, scope=p_) for _ in range(2)]
                pre_init(cnt)
                for _ in air.sequential(0, 16):
                    pb.get(bu, indices=[p])
                    pre_blob(bu, stp, cnt, p)
                for _ in air.sequential(0, NPIECE):
                    feed[p].get(fb)
                    pre_feed(fb, qr, kv, cnt)
                for j in range(2):
                    pre_head(qr, kv, stp, qbs[j], kns[j], cnt)
                    pre[p].put(qbs[j], indices=[j])
                    pre[p].put(kns[j], indices=[j])

        with air.herd(
            [range(1), range(2)],
            name=f"att{p}",
            shape=(1, 2),
            at=(PCOL[p], ROW0),
            params=[Pp, NNp],
        ) as ha:

            @ha.body
            def _(tx, ty):
                p_ = ha.private()
                qb = air.alloc([QB], ui8, scope=p_)
                kf = air.alloc([4 * 8 * 72], ui8, scope=p_)
                vf = air.alloc([4 * 8 * 72], ui8, scope=p_)
                m = air.alloc([TOK * 16], bf16, scope=p_)
                sm = air.alloc([160], bf16, scope=p_)
                y = air.alloc([TOK * 9 * 64], f32, scope=p_)
                kvb = air.alloc([2048], bf16, scope=p_)
                kn = air.alloc([KN], bf16, scope=p_)
                ob = air.alloc([CW * 4], i32, scope=p_)
                wbuf = air.alloc([2048], bf16, scope=p_)
                st = air.alloc([16], i32, scope=p_)
                setup(st, Pp)
                pre[p].get(qb, indices=[ty])
                pre[p].get(kn, indices=[ty])
                init(kn, m, y)
                for _ in air.sequential(0, NNp.as_index()):
                    kvc[p].get(kvb, indices=[ty])
                    mark(st)
                    with air.ops.branch(st[3] > 0):
                        tail(kvb, st, kn, wbuf)
                        wb[p].put(wbuf, indices=[ty])
                    blk(qb, kvb, kf, vf, m, sm, y, st)
                with air.ops.branch(ty == 0) as lo:
                    casc[p].get(ob, indices=[tx, ty])
                    ot[p].put(ob, indices=[0])
                    fin(y, m, kn, ob)
                    ot[p].put(ob, indices=[0])
                with lo.otherwise():
                    fin(y, m, kn, ob)
                    casc[p].put(ob, indices=[tx, ty - 1])

    with air.launch(name="draft_attn", repeat=1) as launch:

        @launch.body
        def _(w):
            rt = [air.rtp(t.value) for t in scal]
            with air.segment(name="seg", params=rt) as seg:

                @seg.body
                def _():
                    def l2(shape, col, dt=ui8):
                        return air.alloc(shape, dt, scope=seg.private(), column=col)

                    arr.host(X1, WD, Y)
                    Pp, BTp, NNp = rt
                    bt, n = BTp.as_index(), NNp.as_index()
                    pb.put(BLOB, indices=[0])
                    for p in range(4):
                        kvin[p].put(KVC[p, 0:n, :, :])
                    for p in range(4):
                        for j in range(2):
                            wb[p].get(KVC[p, bt : bt + 2, j, :], indices=[j])
                    for i in range(C):
                        arr.column(l2, i, lambda grp, i=i: feed[i].put(grp))
                        arr.xmem(l2, i, lambda k, buf, i=i: ot[k].get(buf, indices=[i]))
                    for p in range(4):
                        lu = l2([2, 2048], PCOL[p], bf16)
                        for _ in air.sequential(0, RING):
                            kvin[p].get(lu)
                            for j in range(2):
                                kvc[p].put(lu[j, :], indices=[j])
                    for p in range(4):
                        pair(p, rt)
                    arr.herd()

    return launch.build(target="npu2")


def attn_scalars(P):
    assert 0 <= P and P + TOK <= CAP
    bt = P // 16
    return P, bt, bt + 2


def compile_all(root):
    from q41_b8 import compile_kernel as q41_kernel

    return dict(
        attn=V.compile_program(
            root, "draft_attn", compile_kernels, build_attn, "draft_attn"
        ),
        gu=V.compile_program(
            root,
            "draft_gu",
            q41_kernel,
            lambda: DN.build_module(PD.NRG_GU, PD.NCB_GU),
            "dense16",
        ),
        dn=V.compile_program(
            root,
            "draft_dn",
            q41_kernel,
            lambda: DN.build_module(PD.NRG_DN, PD.NCB_DN),
            "dense16",
        ),
    )


# ------------------------------------------------------------------ host packing


def bf16r(x):
    return np.asarray(x, np.float32).astype(bfloat16).astype(np.float32)


def pack_lb(small, l):
    """Per KV head: q bias [8][64] | k bias hi, lo | v bias hi, lo [64] |
    sinks [8] (SINK), 24 zeros | q_norm [64] | k_norm [64], bf16 [1024]."""
    bq, bk, bv = (small[f"{l}.b{n}"].astype(np.float64) for n in "qkv")
    lb = np.zeros((8, 1024), bfloat16)
    for h in range(8):
        kh, kl = A.limbs16(bk[64 * h : 64 * h + 64])
        vh, vl = A.limbs16(bv[64 * h : 64 * h + 64])
        lb[h, :512] = bq[512 * h : 512 * h + 512].astype(np.float32).astype(bfloat16)
        lb[h, 512:768] = np.concatenate([kh, kl, vh, vl])
        lb[h, 768:776] = SINK
        lb[h, 800:864] = small[f"{l}.q_norm"].astype(bfloat16)
        lb[h, 864:928] = small[f"{l}.k_norm"].astype(bfloat16)
    return lb


def pack_rws(cos, sin):
    """cos hi | sin hi | cos lo | sin lo, bf16 [8 tokens][32] each (lo zero:
    cos and sin are bf16)."""
    z = np.zeros_like(cos)
    return np.concatenate(
        [np.asarray(a, np.float32).ravel() for a in (cos, sin, z, z)]
    ).astype(bfloat16)


def kv_blocks(kvm):
    """A layer's cache bytes as [CAPB][4 pairs][2 heads][2048] bf16 (a view
    of the [4][CAPB] tensor)."""
    return kvm.view(bfloat16).reshape(4, CAPB, 2, 2048).transpose(1, 0, 2, 3)


def write_rows(kvb, k, v, p0):
    """k, v [n, 8 heads, 64] (k after norm and RoPE) into the cache blocks
    kvb at positions p0 .. p0 + n - 1; returns the block range touched."""
    n = k.shape[0]
    b0, b1 = p0 // 16, (p0 + n - 1) // 16 + 1
    pos = np.arange(p0, p0 + n)
    b, j = pos // 16 - b0, pos % 16
    blocks = kvb[b0:b1].astype(np.float32).reshape(b1 - b0, 4, 2, 2048)
    kk = np.asarray(k, np.float32).reshape(n, 4, 2, 8, 8)  # [n][pair][head][d tile][8]
    vv = np.asarray(v, np.float32).reshape(n, 4, 2, 8, 8)
    # K [8 dim tiles][16 keys][8]; V [2 key halves][8 dim tiles][8 keys][8]
    kb = blocks[..., :1024].reshape(b1 - b0, 4, 2, 8, 16, 8)
    vb = blocks[..., 1024:].reshape(b1 - b0, 4, 2, 2, 8, 8, 8)
    kb[b, :, :, :, j, :] = kk
    vb[b, :, :, j // 8, :, j % 8, :] = vv
    kvb[b0:b1] = blocks.astype(bfloat16)
    return b0, b1


def read_rows(kvb, n):
    """(k, v) [n, 8, 64] float32 at positions 0 .. n - 1 of cache blocks kvb."""
    nb = -(-n // 16)
    t = kvb[:nb].astype(np.float32)  # [nb][4][2][2048]
    k = t[..., :1024].reshape(nb, 4, 2, 8, 16, 8).transpose(0, 4, 1, 2, 3, 5)
    v = t[..., 1024:].reshape(nb, 4, 2, 2, 8, 8, 8).transpose(0, 3, 5, 1, 2, 4, 6)
    return k.reshape(nb * 16, 8, 64)[:n], v.reshape(nb * 16, 8, 64)[:n]


class Embed:
    """The target's embedding rows as float32, by numpy indexing of the
    bundle's bf16 table (a torch index on it is far slower)."""

    def __init__(self, w):
        w.embed(torch.as_tensor([0]))  # loads the table
        self.table = w._embed.view(torch.int16).numpy()

    def __call__(self, ids):
        return self.table[np.asarray(ids, np.int64)].view(bfloat16).astype(np.float32)


def silu(x):
    return x / (1 + np.exp(-x))


# ------------------------------------------------------------------ the head


class Head:
    """The target's LM head on the NPU: verify_b8's dense16 head program over
    the target bundle's head; `owner` is a Fused24 / VerifyB8 that already
    holds it (shares its weights and runs), else loaded here."""

    def __init__(self, w, dev=None, owner=None, root=HEAD_ROOT, spin=True):
        import pyxrt as xrt

        self.spin = spin
        if owner is not None:
            self.prog, self.runs = owner.head, owner.head_runs
            self.XL, self.xlm, self.YL, self.ylm = (
                owner.XL,
                owner.xlm,
                owner.YL,
                owner.ylm,
            )
            self.b = owner.b
            return
        art = V.compile_program(
            root,
            "lm_head",
            __import__("q41_b8").compile_kernel,
            lambda: DN.build_module(V.NRG_HEAD, NCB),
            "dense16",
        )
        dev = dev or xrt.device(0)
        b = self.b = V.Bufs(dev)
        self.prog = V.Program(dev, art)
        f = Path(root) / "weights_tiled" / "lm_head.npy"
        if not f.is_file():
            f.parent.mkdir(parents=True, exist_ok=True)
            np.save(f.with_name("lm_head.tmp.npy"), V.lm_head_bundle(w))
            os.replace(f.with_name("lm_head.tmp.npy"), f)
        self.WL, wl = b.new(V.NRG_LM * NCB * R * BB)
        wl[:] = np.asarray(np.load(f, mmap_mode="r")).view(np.uint8).ravel()
        self.WL.sync(b.TO)
        self.XL, self.xlm = b.new(NCB * M.CHUNK2)
        self.YL, self.ylm = b.new(V.NRG_LM * R * A.YW * 4)
        wn, yn = V.NRG_HEAD * NCB * R * BB, V.NRG_HEAD * R * A.YW * 4
        self.runs = [
            self.prog.run(
                [b.sub(self.WL, wn, i * wn), self.XL, b.sub(self.YL, yn, i * yn)]
            )
            for i in range(V.NHEAD)
        ]

    def __call__(self, x):
        """logits [8, vocab] float32 of x [8, D] (normed)."""
        xt = V.to_tiles2(x)
        self.xlm[: xt.nbytes] = xt.view(np.uint8)
        self.XL.sync(self.b.TO, xt.nbytes, 0)
        for run, _ in self.runs:
            self.prog.go(run, self.spin)
        self.YL.sync(self.b.FROM)
        y = self.ylm.view(np.float32)
        return (
            y.reshape(V.NRG_LM, R, TOK, RB)
            .transpose(2, 0, 1, 3)
            .reshape(TOK, -1)[:, : V.VOCAB]
        )


# ------------------------------------------------------------------ runtime


class DrafterNPU:
    """drafter_torch.Drafter's interface on the NPU: reset(), add_context(taps,
    positions), draft(ids, P) -> (argmax of rows 1..7, logits [7, vocab])."""

    def __init__(
        self,
        arch,
        w,
        head=None,
        root=str(BUILD),
        cache=None,
        snapshot=None,
        spin=True,
        log=print,
        dev=None,
    ):
        import pyxrt as xrt

        import prepass as PP

        self.arch, self.w, self.spin = arch, w, spin
        t0 = time.time()
        arts = compile_all(Path(root))
        d = PD.prepare(arch, cache, log=log, snap=snapshot)
        log(f"drafter programs and weights ready in {time.time() - t0:.0f} s")
        t0 = time.time()
        self.dev = dev or xrt.device(0)
        b = self.b = V.Bufs(self.dev)
        small = dict(np.load(d / "small.npz"))
        self.small = small
        self.pp = PP.Prepass(arch, snapshot)
        self.embed = Embed(w)
        self.taps = self.pp.taps
        self.mask_id = self.pp.mask_id
        self.rope = self.pp.rope
        self.WA, wa = b.new(LAYERS * WA_N)
        self.WGU, wgu = b.new(LAYERS * WGU_N)
        self.WDN, wdn = b.new(LAYERS * WDN_N)
        self.KV, self.kvm = b.new(LAYERS * KV_N)
        self.BL, self.blm = b.new(LAYERS * BL_N)
        wa[:] = np.load(d / "wa.npy", mmap_mode="r").view(np.uint8).ravel()
        wgu[:] = np.load(d / "wgu.npy", mmap_mode="r").view(np.uint8).ravel()
        wdn[:] = np.load(d / "wdn.npy", mmap_mode="r").view(np.uint8).ravel()
        self.kvm[:] = 0
        bl = self.blm.view(bfloat16).reshape(LAYERS, 4, 2, 2, 1024)
        for l in range(LAYERS):
            bl[l, :, :, 1] = pack_lb(small, l).reshape(4, 2, 1024)
        for bo in (self.WA, self.WGU, self.WDN, self.KV, self.BL):
            bo.sync(b.TO)
        self.XA, self.xam = b.new(NCB * M.CHUNK2)
        self.YA, self.yam = b.new(A.NRG_B * C * R * YW * 4)
        self.XG, self.xgm = b.new(PD.NCB_GU * M.CHUNK2)
        self.YG, self.ygm = b.new(PD.NRG_GU * R * YW * 4)
        self.XD, self.xdm = b.new(PD.NCB_DN * M.CHUNK2)
        self.YD, self.ydm = b.new(PD.NRG_DN * R * YW * 4)
        self.att = V.Program(self.dev, arts["attn"])
        self.gu = V.Program(self.dev, arts["gu"])
        self.dn = V.Program(self.dev, arts["dn"])
        sub = b.sub
        self.att_runs = [
            self.att.run(
                [
                    self.XA,
                    sub(self.WA, WA_N, l * WA_N),
                    sub(self.BL, BL_N, l * BL_N),
                    sub(self.KV, KV_N, l * KV_N),
                    self.YA,
                ]
            )
            for l in range(LAYERS)
        ]
        self.gu_runs = [
            self.gu.run([sub(self.WGU, WGU_N, l * WGU_N), self.XG, self.YG])[0]
            for l in range(LAYERS)
        ]
        self.dn_runs = [
            self.dn.run([sub(self.WDN, WDN_N, l * WDN_N), self.XD, self.YD])[0]
            for l in range(LAYERS)
        ]
        # head: a Head, None (load one here) or False (none: unit checks)
        self.head = Head(w, self.dev, spin=spin) if head is None else head
        self.L = [
            dict(
                n1=small[f"{l}.n1"].astype(np.float64),
                n2=small[f"{l}.n2"].astype(np.float64),
                bo=small[f"{l}.bo"].astype(np.float64),
            )
            for l in range(LAYERS)
        ]
        self.final = small["norm"].astype(np.float64)
        self.P_set = [None] * LAYERS
        self.rws_at = None
        self.n_ctx = 0
        log(f"drafter on the device in {time.time() - t0:.0f} s")
        self.reset_times()

    def reset_times(self):
        self.t = dict.fromkeys(
            ("prepass", "ctx_put", "host", "attn", "gu", "dn", "head"), 0.0
        )
        self.n = 0

    def reset(self):
        self.n_ctx = 0

    # ------------------------------------------------------------ context

    def add_context(self, taps, positions):
        """taps: per tap layer [n, D] (float, the target's hidden states of
        rows at `positions`, contiguous from the cache's end): their context
        K/V into every layer's device cache."""
        t0 = time.perf_counter()
        pos = np.asarray(positions)
        assert pos[0] == self.n_ctx and np.all(np.diff(pos) == 1)
        kv = self.pp(taps, pos)  # per layer (k, v) [n, 8, 64]
        t1 = time.perf_counter()
        for l, (k, v) in enumerate(kv):
            m = self.kvm[l * KV_N : (l + 1) * KV_N]
            b0, b1 = write_rows(kv_blocks(m), k, v, int(pos[0]))
            nb = 2 * 2048 * 2
            for p in range(4):
                self.KV.sync(self.b.TO, (b1 - b0) * nb, l * KV_N + (p * CAPB + b0) * nb)
        self.n_ctx = int(pos[-1]) + 1
        self.t["prepass"] += t1 - t0
        self.t["ctx_put"] += time.perf_counter() - t1

    def read_kv(self, l, n):
        """(k, v) [n, 8, 64] of layer l's device cache (read back)."""
        self.KV.sync(self.b.FROM, KV_N, l * KV_N)
        return read_rows(kv_blocks(self.kvm[l * KV_N : (l + 1) * KV_N]), n)

    # ------------------------------------------------------------ the block

    def forward(self, ids, P):
        """The block ids (8) at positions P .. P + 7 over the cache's P
        context rows: logits [8, vocab] float32 (row 0 included)."""
        clock = time.perf_counter
        t, b = self.t, self.b
        assert P == self.n_ctx, (P, self.n_ctx)
        t0 = clock()
        h = self.embed(ids).astype(np.float64)
        if self.rws_at != P:
            cos, sin = self.rope(np.arange(P, P + TOK))
            bl = self.blm.view(bfloat16).reshape(LAYERS, 4, 2, 2, 1024)
            bl[:, :, :, 0] = pack_rws(cos, sin)
            self.BL.sync(b.TO)
            self.rws_at = P
        for l in range(LAYERS):
            p = self.L[l]
            xt = V.to_tiles2(M.rmsnorm(h, p["n1"]))
            self.xam[: xt.nbytes] = xt.view(np.uint8)
            self.XA.sync(b.TO, xt.nbytes, 0)
            run, pad = self.att_runs[l]
            if self.P_set[l] != P:
                self.att.scalars(pad, dict(enumerate(attn_scalars(P), 5)))
                self.P_set[l] = P
            t1 = clock()
            self.att.go(run, self.spin)
            t2 = clock()
            self.YA.sync(b.FROM)
            h = h + A.from_device(self.yam.view(np.float32)) + p["bo"]
            xt = V.to_tiles2(M.rmsnorm(h, p["n2"]))
            self.xgm[: xt.nbytes] = xt.view(np.uint8)
            self.XG.sync(b.TO, xt.nbytes, 0)
            t3 = clock()
            self.gu.go(self.gu_runs[l], self.spin)
            t4 = clock()
            self.YG.sync(b.FROM)
            y = (
                self.ygm.view(np.float32)
                .reshape(PD.NRG_GU, R, TOK, RB)
                .transpose(2, 0, 1, 3)
                .reshape(TOK, -1)
                .astype(np.float64)
            )
            m = silu(y[:, :FFN]) * y[:, FFN:]
            xt = V.to_tiles2(m)
            self.xdm[: xt.nbytes] = xt.view(np.uint8)
            self.XD.sync(b.TO, xt.nbytes, 0)
            t5 = clock()
            self.dn.go(self.dn_runs[l], self.spin)
            t6 = clock()
            self.YD.sync(b.FROM)
            y = (
                self.ydm.view(np.float32)
                .reshape(PD.NRG_DN, R, TOK, RB)
                .transpose(2, 0, 1, 3)
                .reshape(TOK, -1)[:, :D]
            )
            h = h + y
            t7 = clock()
            t["host"] += (t1 - t0) + (t3 - t2) + (t5 - t4) + (t7 - t6)
            t["attn"] += t2 - t1
            t["gu"] += t4 - t3
            t["dn"] += t6 - t5
            t0 = t7
        logits = self.head(M.rmsnorm(h, self.final))
        t["head"] += clock() - t0
        self.n += 1
        return logits

    def draft(self, last, P):
        """The block [last, mask x 7] at P .. P + 7: (argmax of rows 1..7,
        logits [7, vocab])."""
        lg = self.forward([int(last)] + [self.mask_id] * (TOK - 1), P)[1:]
        return lg.argmax(-1), lg


def make(impl, arch, w, head=None, **kw):
    """The NPU drafter: impl "ops" (DrafterNPU, per-layer dispatches) or
    "fused" (drafter_npu_fused.DrafterFused, one dispatch). head None: the
    one-dispatch 32-core head (drafter_npu_head.Head32)."""
    if head is None:
        import drafter_npu_head as H

        head = H.Head32(w, kw.get("dev"), log=kw.get("log", print))
        kw["dev"] = head.dev
    kw["head"] = head
    if impl == "fused":
        import drafter_npu_fused as F

        return F.DrafterFused(arch, w, **kw)
    return DrafterNPU(arch, w, **kw)

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The 8-token verify pass of GPT-OSS-20B on the NPU from three dispatch
programs: per layer the attention half (kernel_tests/attn16.py: QKV, K/V
into the device cache, attention, O) and the MoE (kernel_tests/moe16.py),
then the LM head (kernel_tests/dense16.py over the repacked Q4_1 head).

Every weight and the KV cache are device buffers loaded once (one buffer per
kind, a layer's part a sub-buffer of it); each program has one run per layer
with its buffers bound once, so a dispatch writes only its small inputs (x
tiles, the plan, the scratchpad scalars) and reads its output. The host does
the norms, the router and its plan, bo and the residuals, as stage_b8.py.

main(): against the CPU Reference at each context P, a verify at P on a cache
seeded from the Reference, then one at P + 8 on the device's own cache; then
the time of a verify and where it goes. --bench-switch: the cost of
alternating the attention and the MoE programs' hardware contexts.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "kernel_tests"))

import model_b8 as M  # noqa: E402
import attn16 as A  # noqa: E402
import moe16 as X  # noqa: E402
import dense16 as DN  # noqa: E402

g = M.g
TOK, R, RB, BB, NCB = M.TOK, M.R, M.RB, M.BB, M.NCB
LAYERS = M.LAYERS
VOCAB = g.VOCAB
LM_RB = VOCAB // RB  # 6284 row blocks of the head
# dense16 re-sends x once per row group of a column, and a lock counts 63:
# the head goes as NHEAD dispatches of NRG_HEAD row groups (58 per column)
NRG_HEAD = 232
NHEAD = -(-LM_RB // (R * NRG_HEAD))  # 7
NRG_LM = NHEAD * NRG_HEAD  # 1624
STACK = 4096

# bytes of one layer's part of each big buffer
WD_N = A.C * 2 * A.NBLK * 2 * BB  # 17,285,120
WE_N = M.E * X.NRG * NCB * R * BB  # 520,028,160
KV_N = 4 * A.CAPB * 2 * 2048 * 2  # 8,421,376
BL_N = 4 * A.UNIT * 2  # 32,768


# ------------------------------------------------------- fast x tiles


def _max8(a):
    """max over the last axis (length 8): numpy reduces a short inner axis
    slowly, an outer one fast."""
    return np.ascontiguousarray(a.reshape(-1, 8).T).max(0).reshape(a.shape[:-1])


def _encode(x):
    """M.bfp_encode of float32 x [8, K] by bit operations: bf16 rounding to
    nearest even, the group's largest exponent, the scale built as a float."""
    u = np.ascontiguousarray(x, np.float32).view(np.uint32)
    u = (u + np.uint32(0x7FFF) + ((u >> 16) & 1)) & np.uint32(0xFFFF0000)
    v = u.view(np.float32).reshape(TOK, -1, 8)
    e = _max8(((u >> 23) & 0xFF).reshape(TOK, -1, 8)).astype(np.int32)
    small = e < 8
    e[small] = 127
    sc = ((M.BFP_SHIFT + 254 - e) << 23).astype(np.uint32).view(np.float32)[..., None]
    m = np.rint(v * sc)
    over = _max8(np.abs(m)) > 127
    if over.any():
        e = e + over
        sc = np.where(over[..., None], sc * np.float32(0.5), sc)
        m = np.rint(v * sc)
    e[small] = 0
    m[small] = 0
    return e.astype(np.uint8), m.astype(np.int8)


def _decode(e, m):
    sc = np.where(e == 0, 0, (e.astype(np.int32) - M.BFP_SHIFT) << 23)
    return (
        m.astype(np.float32) * sc.astype(np.uint32).view(np.float32)[..., None]
    ).reshape(TOK, -1)


def _tiles(e, m):
    t = np.empty((e.shape[1], TOK, 9), np.uint8)
    t[..., 0] = e.T
    t[..., 1:] = m.view(np.uint8).transpose(1, 0, 2)
    return t.reshape(-1, M.CHUNK)


def to_tiles2(x):
    """M.to_tiles2, bit for bit (checked by check_tiles), ~3.5x faster: the
    hi limb's own encoding is its tiles' and the lo limb is encoded once."""
    x = np.asarray(x, np.float32)
    k = -(-x.shape[1] // M.CB) * M.CB
    if k != x.shape[1]:
        x = np.pad(x, ((0, 0), (0, k - x.shape[1])))
    e1, m1 = _encode(x)
    lo = x - _decode(e1, m1)
    return np.stack([_tiles(e1, m1), _tiles(*_encode(lo))], 1).reshape(-1)


def check_tiles(n=200):
    """to_tiles2 against M.to_tiles2 on random rows of many scales."""
    rng = np.random.default_rng(1)
    for i in range(n):
        x = rng.standard_normal((TOK, M.D)) * 10.0 ** rng.uniform(-6, 6)
        x *= rng.standard_normal((1, M.D)) ** 3
        if i % 7 == 0:
            x[:, rng.integers(0, M.D, 500)] = 0
        if i % 11 == 0:
            x *= 1e-38
        if not np.array_equal(to_tiles2(x), M.to_tiles2(x)):
            raise AssertionError(f"fast to_tiles2 differs from model_b8's (case {i})")


@contextmanager
def cwd(d):
    old = os.getcwd()
    os.chdir(d)
    try:
        yield
    finally:
        os.chdir(old)


def kernel_sources(module):
    """The kernel sources a module links: kernels/<x>.cc for each x.o it
    names, and the files they include from kernels/; every kernel when an
    object has no source of that name. So one program's stamp does not
    change with another's kernels."""
    import re

    kernels = HERE / "kernels"
    objects = set(re.findall(r'link_with = "([\w.]+)\.o"', str(module)))
    todo = [kernels / f"{o}.cc" for o in objects]
    if not objects or not all(f.is_file() for f in todo):
        return sorted(kernels.glob("*"))
    seen = set()
    while todo:
        f = todo.pop()
        if f in seen or not f.is_file():
            continue
        seen.add(f)
        todo += [kernels / n for n in re.findall(r'#include "([^"]+)"', f.read_text())]
    return sorted(seen)


def _stamp(module, key):
    """The build's kernel sources, the Python that builds and compiles it,
    module text and key, hashed."""
    h = hashlib.sha256()
    files = kernel_sources(module) + sorted((HERE / "kernel_tests").glob("*.py"))
    for f in files + [HERE / "model_b8.py"]:
        h.update(f.read_bytes())
    h.update(str(module).encode())
    h.update(repr(key).encode())
    return h.hexdigest()


def compile_program(root, name, kernel, module, instance):
    """Build module() in root/name unless it holds this build: (ELF, kernel
    name, params.txt, host side)."""
    from air.backend.xrt import XRTBackend, _HostSide

    d = (Path(root) / name).resolve()
    d.mkdir(parents=True, exist_ok=True)
    with cwd(d):
        m = module()
    st, sf = _stamp(m, (name, instance, STACK)), d / "stamp.json"
    if (
        sf.is_file()
        and json.loads(sf.read_text()).get("stamp") == st
        and (d / "air.elf").is_file()
    ):
        kname = json.loads(sf.read_text())["kernel"]
    else:
        sf.unlink(missing_ok=True)
        t0 = time.time()
        with cwd(d):
            kernel()
            art = XRTBackend(
                instance_name=instance, output_format="elf", stack_size=STACK
            ).compile(m)
        kname = art.kernel
        sf.write_text(json.dumps(dict(stamp=st, kernel=kname)))
        print(f"compiled {name} in {time.time() - t0:.0f} s", flush=True)
    return dict(
        elf=str(d / "air.elf"),
        kernel=kname,
        params=str(d / "params.txt"),
        host=_HostSide(str(d / "air_project" / "host")),
    )


def compile_all(root):
    from q41_b8 import compile_kernel as q41_kernel

    return dict(
        attn=compile_program(
            root, "attn16", A.compile_kernels, A.build_module, "attn16"
        ),
        moe=compile_program(root, "moe16", X.compile_kernel, X.build_module, "moe16"),
        head=compile_program(
            root,
            "lm_head",
            q41_kernel,
            lambda: DN.build_module(NRG_HEAD, NCB),
            "dense16",
        ),
    )


class Program:
    """A program's hardware context and kernel, and runs of it with their
    buffers bound once."""

    def __init__(self, dev, art):
        import pyxrt as xrt

        self.xrt, self.dev, self.art = xrt, dev, art
        self.ctx = xrt.hw_context(dev, xrt.elf(art["elf"]))
        self.kern = xrt.ext.kernel(self.ctx, art["kernel"])
        with open(art["params"]) as f:
            self.nparams = int(f.read().split()[0])
        self.table = None
        if art["host"].table is not None:
            t = art["host"].table
            self.table = xrt.ext.bo(dev, t.nbytes)
            np.frombuffer(self.table.map(), np.uint8)[:] = t.view(np.uint8)
            self.table.sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
        self.done = xrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED

    def run(self, bos):
        """A run with bos (and the control table) bound: (run, scratchpad)."""
        from aie.utils.hostruntime.xrtruntime.parameter_scratchpad import (
            ParameterScratchpad,
        )

        run = self.xrt.run(self.kern)
        for i, b in enumerate(list(bos) + ([self.table] if self.table else [])):
            run.set_arg(i, b)
        pad = (
            ParameterScratchpad(run, self.art["params"], device=self.dev)
            if self.nparams
            else None
        )
        return run, pad

    def scalars(self, pad, scalars):
        """Write the run's scratchpad parameters from {argument: value}."""
        for name, v in self.art["host"].parameters(self.art["params"], scalars):
            pad.write(name, np.int32(v))
        pad.sync()

    def go(self, run, spin=True):
        """Start the run and wait: spin on its state (a blocked host wakes
        late), or block in wait2."""
        from air.backend.xrt import _check_run_state

        run.start()
        if spin:
            t_end = time.perf_counter() + 30
            while run.state() != self.done:
                if time.perf_counter() > t_end:
                    raise TimeoutError(f"not done after 30 s: {run.state()}")
        _check_run_state(run.wait2())


def embedding(w):
    """The bundle's input embedding [vocabulary, D] as a numpy BF16 view of
    the reader's table (the values w.embed gives, without a torch call per
    block)."""
    w.embed(torch.as_tensor([0]))  # loads the table
    return w._embed.view(torch.int16).numpy().view(bfloat16)


def lm_head_bundle(w):
    """The FLM-grouped head [3142, 23, 2, BB] as dense16's bundle [NRG_LM,
    23, 4, BB]: row block j = 2 group + k; zero rows past the vocabulary."""
    t = w.raw("lm_head.weight").view(torch.uint8).numpy()
    rb = t.transpose(0, 2, 1, 3).reshape(-1, NCB, BB)  # [6284, 23, BB]
    assert rb.shape[0] == LM_RB
    out = np.zeros((NRG_LM * R, NCB, BB), np.uint8)
    out[:LM_RB] = rb
    return np.ascontiguousarray(out.reshape(NRG_LM, R, NCB, BB).transpose(0, 2, 1, 3))


class Bufs:
    """Device buffers: one ext.bo each, a mapped numpy view."""

    def __init__(self, dev):
        import pyxrt as xrt

        self.xrt, self.dev = xrt, dev
        self.TO = xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE
        self.FROM = xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE

    def new(self, nbytes):
        bo = self.xrt.ext.bo(self.dev, int(nbytes))
        return bo, np.frombuffer(bo.map(), np.uint8)

    def sub(self, parent, n, off):
        return self.xrt.bo(parent, int(n), int(off))


class VerifyB8:
    """The verify pass's device buffers, its three programs and the host
    side of a layer."""

    def __init__(self, w, root, cap=A.CAP, spin=True, log=print, tiled=None):
        import pyxrt as xrt

        assert cap <= A.CAP, f"the attention program is built for {A.CAP} keys"
        self.w, self.root, self.cap, self.spin = w, Path(root), cap, spin
        self.emb = embedding(w)
        self.root.mkdir(parents=True, exist_ok=True)
        arts = compile_all(self.root)
        self.dev = xrt.device(0)
        b = self.b = Bufs(self.dev)
        t0 = time.time()
        cache = Path(tiled) if tiled else self.root / "weights_tiled"
        cache.mkdir(parents=True, exist_ok=True)

        def cached(name, make):
            f = cache / f"{name}.npy"
            if not f.is_file():
                np.save(cache / f"{name}.tmp.npy", make())
                os.replace(cache / f"{name}.tmp.npy", f)
            return np.load(f, mmap_mode="r")

        # big buffers, a layer's part a sub-buffer
        self.WD, wd = b.new(LAYERS * WD_N)
        self.WE, we = b.new(LAYERS * WE_N)
        self.KV, self.kvm = b.new(LAYERS * KV_N)
        self.BL, self.blm = b.new(LAYERS * BL_N)
        self.kvm[:] = 0
        bl = self.blm.view(bfloat16).reshape(LAYERS, 4, 2, 2, 1024)
        L = []
        for l in range(LAYERS):
            wd[l * WD_N : (l + 1) * WD_N] = (
                np.asarray(cached(f"wd{l}", lambda: A.pack_wd(w, l)))
                .view(np.uint8)
                .ravel()
            )
            t = w.raw(f"model.layers.{l}.ffn_gate_up_down_exps.weight")
            we[l * WE_N : (l + 1) * WE_N] = t.view(torch.uint8).numpy().ravel()
            bl[l, :, :, 1] = A.pack_lb(w, l).reshape(4, 2, 1024)
            n1, n2 = (t.double().numpy() for t in w.norms(l))
            wr, br = (t.double().numpy() for t in w.router(l))
            L.append(
                dict(n1=n1, n2=n2, wr=wr, br=br, bo=w.attn(l)["bo"].double().numpy())
            )
        self.L = L
        for bo in (self.WD, self.WE, self.KV, self.BL):
            bo.sync(b.TO)
        self.rws_at = None
        # the small buffers
        self.XA, self.xam = b.new(NCB * M.CHUNK2)
        self.YA, self.yam = b.new(A.NRG_B * A.C * R * A.YW * 4)
        self.XM, self.xmm = b.new(2 * (1 + NCB) * X.CH)
        self.PH, self.phm = b.new(X.TOKW * 4)
        self.YM, self.ymm = b.new(X.C * R * X.SUMW * 4)
        self.WL, wl = b.new(NRG_LM * NCB * R * BB)
        wl[:] = (
            np.asarray(cached("lm_head", lambda: lm_head_bundle(w)))
            .view(np.uint8)
            .ravel()
        )
        self.WL.sync(b.TO)
        self.XL, self.xlm = b.new(NCB * M.CHUNK2)
        self.YL, self.ylm = b.new(NRG_LM * R * A.YW * 4)
        self.final = w.final_norm().double().numpy()
        log(f"weights on the device in {time.time() - t0:.0f} s")
        # programs and their runs
        self.att = Program(self.dev, arts["attn"])
        self.moe = Program(self.dev, arts["moe"])
        self.head = Program(self.dev, arts["head"])
        self.kv = [b.sub(self.KV, KV_N, l * KV_N) for l in range(LAYERS)]
        self.att_runs = [
            self.att.run(
                [
                    self.XA,
                    b.sub(self.WD, WD_N, l * WD_N),
                    b.sub(self.BL, BL_N, l * BL_N),
                    self.kv[l],
                    self.YA,
                ]
            )
            for l in range(LAYERS)
        ]
        self.moe_runs = [
            self.moe.run([b.sub(self.WE, WE_N, l * WE_N), self.XM, self.PH, self.YM])
            for l in range(LAYERS)
        ]
        wn, yn = NRG_HEAD * NCB * R * BB, NRG_HEAD * R * A.YW * 4
        self.head_runs = [
            self.head.run(
                [b.sub(self.WL, wn, i * wn), self.XL, b.sub(self.YL, yn, i * yn)]
            )
            for i in range(NHEAD)
        ]
        self.P_set = [None] * LAYERS
        self.reset_times()

    # ------------------------------------------------------------ helpers

    def reset_times(self):
        self.t = dict.fromkeys(
            ("host", "put", "attn", "moe", "head", "get", "params"), 0.0
        )
        self.n = 0
        self.unions = []

    def _put(self, bo, m, a):
        a = np.ascontiguousarray(a).view(np.uint8).ravel()
        m[: a.nbytes] = a
        bo.sync(self.b.TO, a.nbytes, 0)

    def _get(self, bo, m, nbytes):
        bo.sync(self.b.FROM, nbytes, 0)
        return m[:nbytes]

    def seed(self, kv):
        """kv[layer] = (k, v) [n, 8, 64] (post bias, k post RoPE) of the
        context's n positions: the device cache, the rest zero."""
        for l in range(LAYERS):
            m = self.kvm[l * KV_N : (l + 1) * KV_N].view(bfloat16)
            m[:] = 0
            A.seed_kv(
                np.asarray(kv[l][0]),
                np.asarray(kv[l][1]),
                m.reshape(4, A.CAPB, 2, 2048),
            )
            self.KV.sync(self.b.TO, KV_N, l * KV_N)

    def read_kv(self, l, n):
        """(k, v) [n, 8, 64] float32 of the device cache of layer l."""
        self.KV.sync(self.b.FROM, KV_N, l * KV_N)
        m = self.kvm[l * KV_N : (l + 1) * KV_N].view(bfloat16)
        return A.read_kv(m.reshape(4, A.CAPB, 2, 2048), n)

    # ------------------------------------------------------------ the pass

    def forward(self, ids, P, taps=()):
        """The 8 tokens ids at positions P .. P + 7 on a cache holding 0 ..
        P - 1: (logits [8, vocab] float32, {layer: hidden [8, D]} for the
        layers in taps). The 8 rows' K, V go into the cache."""
        clock = time.perf_counter
        t, b = self.t, self.b
        assert 0 <= P and P + TOK <= self.cap
        t0 = clock()
        h = self.emb[np.asarray(ids, np.int64)].astype(np.float64)
        if self.rws_at != P:
            bl = self.blm.view(bfloat16).reshape(LAYERS, 4, 2, 2, 1024)
            bl[:, :, :, 0] = A.pack_rws(P)
            t1 = clock()
            t["host"] += t1 - t0
            self.BL.sync(b.TO)
            self.rws_at = P
            t0 = clock()
            t["put"] += t0 - t1
        out = {}
        self.tops = []  # the router's top-4 per row, per layer
        for l in range(LAYERS):
            p = self.L[l]
            # ---- attention half
            xt = to_tiles2(M.rmsnorm(h, p["n1"]))
            t1 = clock()
            self._put(self.XA, self.xam, xt)
            run, pad = self.att_runs[l]
            t2 = clock()
            if self.P_set[l] != P:
                self.att.scalars(pad, dict(enumerate(A.scalars(P, l), 5)))
                self.P_set[l] = P
            t3 = clock()
            self.att.go(run, self.spin)
            t4 = clock()
            y = self._get(self.YA, self.yam, self.yam.nbytes).view(np.float32)
            t5 = clock()
            h = h + A.from_device(y) + p["bo"]
            x2 = M.rmsnorm(h, p["n2"])
            top, wts = M.route(x2, p["wr"], p["br"])
            ex, sc = M.plan(top, wts)
            self.tops.append(top)
            self.unions.append(int((ex >= 0).sum()))
            plan = X.make_plan(ex, sc)
            xm = self.xmm.reshape(2, 1 + NCB, X.CH)
            xm[:, 0] = plan.reshape(X.CH)
            xm[:, 1:] = to_tiles2(x2).reshape(NCB, X.CH)
            t6 = clock()
            self.XM.sync(b.TO)
            self._put(self.PH, self.phm, plan.view(np.int32)[: X.TOKW])
            t7 = clock()
            self.moe.go(self.moe_runs[l][0], self.spin)
            t8 = clock()
            ym = self._get(self.YM, self.ymm, self.ymm.nbytes).view(np.float32)
            t9 = clock()
            h = h + X.from_device(ym)
            if l in taps:
                out[l] = h.copy()
            t10 = clock()
            t["host"] += (t1 - t0) + (t6 - t5) + (t10 - t9)
            t["put"] += (t2 - t1) + (t7 - t6)
            t["params"] += t3 - t2
            t["attn"] += t4 - t3
            t["moe"] += t8 - t7
            t["get"] += (t5 - t4) + (t9 - t8)
            t0 = t10
        # ---- LM head
        xt = to_tiles2(M.rmsnorm(h, self.final))
        t1 = clock()
        self._put(self.XL, self.xlm, xt)
        t2 = clock()
        for run, _ in self.head_runs:
            self.head.go(run, self.spin)
        t3 = clock()
        y = self._get(self.YL, self.ylm, self.ylm.nbytes).view(np.float32)
        t4 = clock()
        logits = (
            y.reshape(NRG_LM, R, TOK, RB)
            .transpose(2, 0, 1, 3)
            .reshape(TOK, -1)[:, :VOCAB]
        )
        t5 = clock()
        t["host"] += (t1 - t0) + (t5 - t4)
        t["put"] += t2 - t1
        t["head"] += t3 - t2
        t["get"] += t4 - t3
        self.n += 1
        return logits, out


# ---------------------------------------------------------------- switch bench


def bench_switch(root, n=20, log=print):
    """The cost of alternating the attention and MoE programs: two hardware
    contexts, layer 0's real weights, persistent buffers; (a) n attention
    runs, (b) n MoE runs, (c) n attention/MoE pairs, each with spin and with
    wait2. Device: start to done; wall: with the inputs' write and sync and
    the output's sync."""
    import pyxrt as xrt

    arts = compile_all(root)
    w = g.GptOssQ4nx()
    dev = xrt.device(0)
    b = Bufs(dev)
    att, moe = Program(dev, arts["attn"]), Program(dev, arts["moe"])
    WD, wd = b.new(WD_N)
    wd[:] = A.pack_wd(w, 0).view(np.uint8).ravel()
    WE, we = b.new(WE_N)
    we[:] = (
        w.raw("model.layers.0.ffn_gate_up_down_exps.weight")
        .view(torch.uint8)
        .numpy()
        .ravel()
    )
    BL, bl = b.new(BL_N)
    bl[:] = A.pack_blob(A.pack_lb(w, 0), 140).view(np.uint8).ravel()
    KV, kv = b.new(KV_N)
    kv[:] = 0
    XA, xam = b.new(NCB * M.CHUNK2)
    YA, yam = b.new(A.NRG_B * A.C * R * A.YW * 4)
    XM, xmm = b.new(2 * (1 + NCB) * X.CH)
    PH, phm = b.new(X.TOKW * 4)
    YM, ymm = b.new(X.C * R * X.SUMW * 4)
    for bo in (WD, WE, BL, KV):
        bo.sync(b.TO)
    rng = np.random.default_rng(0)
    x = rng.standard_normal((TOK, M.D))
    xam[:] = M.to_tiles2(x)
    top = np.stack([rng.choice(M.E, 4, replace=False) for _ in range(TOK)])
    ex, sc = M.plan(top, np.full((TOK, 4), 0.25))
    plan = X.make_plan(ex, sc)
    xm = xmm.reshape(2, 1 + NCB, X.CH)
    xm[:, 0] = plan.reshape(X.CH)
    xm[:, 1:] = M.to_tiles2(x.astype(np.float32)).reshape(NCB, X.CH)
    phm[:] = plan.view(np.uint8)[: X.TOKW * 4]
    for bo in (XA, XM, PH):
        bo.sync(b.TO)
    ra, pa = att.run([XA, WD, BL, KV, YA])
    att.scalars(pa, dict(enumerate(A.scalars(140, 0), 5)))
    rm, _ = moe.run([WE, XM, PH, YM])
    union = int((ex >= 0).sum())
    log(f"switch bench: MoE union {union} ({len(ex) // 4} turns), attention P=140")

    def one(prog, run, xin, yout):
        c = time.perf_counter
        t0 = c()
        for bo in xin:
            bo.sync(b.TO)
        t1 = c()
        prog.go(run, spin)
        t2 = c()
        yout.sync(b.FROM)
        t3 = c()
        return t2 - t1, t3 - t0

    res = {}
    for spin in (True, False):
        mode = "spin" if spin else "wait2"
        for _ in range(3):  # warm
            one(att, ra, [XA], YA)
            one(moe, rm, [XM, PH], YM)
        a_ = [one(att, ra, [XA], YA) for _ in range(n)]
        m_ = [one(moe, rm, [XM, PH], YM) for _ in range(n)]
        pa_, pm_ = [], []
        for _ in range(n):
            pa_.append(one(att, ra, [XA], YA))
            pm_.append(one(moe, rm, [XM, PH], YM))
        for name, v in (
            ("attn alone", a_),
            ("moe alone", m_),
            ("attn alternating", pa_),
            ("moe alternating", pm_),
        ):
            d = np.array(v) * 1e3
            r = dict(
                dev_mean=d[:, 0].mean(),
                dev_med=float(np.median(d[:, 0])),
                dev_min=d[:, 0].min(),
                dev_max=d[:, 0].max(),
                wall_mean=d[:, 1].mean(),
                wall_med=float(np.median(d[:, 1])),
            )
            res[f"{mode} {name}"] = r
            log(
                f"{mode:5s} {name:17s}: device mean {r['dev_mean']:.3f} median "
                f"{r['dev_med']:.3f} [{r['dev_min']:.3f}, {r['dev_max']:.3f}] ms; "
                f"wall mean {r['wall_mean']:.3f} median {r['wall_med']:.3f} ms"
            )
        extra = (
            res[f"{mode} attn alternating"]["dev_med"]
            - res[f"{mode} attn alone"]["dev_med"]
            + res[f"{mode} moe alternating"]["dev_med"]
            - res[f"{mode} moe alone"]["dev_med"]
        ) / 2
        res[f"{mode} extra_per_switch_ms"] = extra
        log(f"{mode}: extra per switch (median) {extra:.3f} ms")
    return res


# ---------------------------------------------------------------- test


def reference_head(w):
    return w.lm_head().double().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--contexts", default="20,140,600")
    ap.add_argument("--root", default=str(M.BUILD / "verify_b8"))
    ap.add_argument("--timing", type=int, default=5, help="verifies to time")
    ap.add_argument("--time-at", type=int, default=1016, help="P of the timed verifies")
    ap.add_argument("--wait2", action="store_true", help="block in wait2, no spin")
    ap.add_argument("--bench-switch", action="store_true")
    ap.add_argument(
        "--cache-check",
        action="store_true",
        help="after the device-cache verify, the float64 layers on the device's "
        "own cache: does the device follow its cache (drift) or not (a fault)",
    )
    ap.add_argument("--compile-only", action="store_true")
    ap.add_argument("--output")
    a = ap.parse_args()
    result = {}
    if a.compile_only:
        compile_all(a.root)
        print("compiled")
        return
    if a.bench_switch:
        result["switch"] = bench_switch(a.root)
        if a.output:
            Path(a.output).write_text(
                json.dumps(result, indent=2, default=float) + "\n"
            )
        print("PASS!")
        return
    check_tiles()
    w = g.GptOssQ4nx()
    t0 = time.time()
    vb = VerifyB8(w, a.root, spin=not a.wait2)
    print(f"set up in {time.time() - t0:.0f} s", flush=True)
    head = reference_head(w)
    contexts = [int(v) for v in a.contexts.split(",") if v]
    ok = True
    runs = []
    for P in contexts:
        ids = A.prompt(w, P + 2 * TOK)
        t0 = time.time()
        ref = g.Reference(w)
        ref.forward(ids[:P])
        kv = [
            (k.transpose(0, 1).double().numpy(), v.transpose(0, 1).double().numpy())
            for k, v in ref.kv
        ]
        vb.seed(kv)
        print(f"P={P}: reference prefill and seed {time.time() - t0:.0f} s", flush=True)
        # 0: the seeded cache at P; 1: the device's own cache at P + 8;
        # 2 (control): the Reference's cache through P + 8, the same block
        for step in range(3):
            pos = P + min(step, 1) * TOK
            blk = ids[pos : pos + TOK]
            label = ("seeded", "device cache", "reseeded control")[step]
            if step < 2:
                collect = []
                ref.forward(blk, collect=collect)
            else:
                vb.seed(
                    [
                        (
                            k.transpose(0, 1).double().numpy()[:pos],
                            v.transpose(0, 1).double().numpy()[:pos],
                        )
                        for k, v in ref.kv
                    ]
                )
            logits, taps = vb.forward(blk, pos, taps=range(LAYERS))
            rows = []
            for l in range(LAYERS):
                want, want_top = collect[l]
                cos, rel = M.compare(taps[l], want.numpy())
                same = sum(
                    set(x) == set(y)
                    for x, y in zip(vb.tops[l].tolist(), want_top.tolist())
                )
                rows.append(
                    dict(layer=l, cos=float(cos), rel=float(rel), same_experts=same)
                )
            print(
                f"P={pos} ({label}): per-layer hidden rel/same experts "
                + " ".join(f"{r['rel']:.1e}/{r['same_experts']}" for r in rows),
                flush=True,
            )
            ref_lg = M.rmsnorm(collect[-1][0].double().numpy(), vb.final) @ head.T
            got = logits.argmax(-1)
            want = ref_lg.argmax(-1)
            agree = int((got == want).sum())
            _, lrel = M.compare(logits, ref_lg)
            # a miss: the Reference's own logit gap between its pick and the
            # device's, in units of the row's logit standard deviation
            gaps = [
                dict(
                    row=r,
                    ref_gap=float(ref_lg[r, want[r]] - ref_lg[r, got[r]]),
                    ref_gap_sd=float(
                        (ref_lg[r, want[r]] - ref_lg[r, got[r]]) / ref_lg[r].std()
                    ),
                    dev_gap=float(logits[r, got[r]] - logits[r, want[r]]),
                )
                for r in range(TOK)
                if got[r] != want[r]
            ]
            # the cache rows this verify wrote, against the Reference's
            kerr = []
            for l in (0, LAYERS - 1):
                kd, vd = vb.read_kv(l, pos + TOK)
                kr = ref.kv[l][0].transpose(0, 1).numpy()[pos : pos + TOK]
                vr = ref.kv[l][1].transpose(0, 1).numpy()[pos : pos + TOK]
                kerr.append(
                    (
                        float(M.compare(kd[pos:], kr)[1]),
                        float(M.compare(vd[pos:], vr)[1]),
                    )
                )
            print(
                f"P={pos} ({label}): argmax agree {agree}/8 device {got.tolist()} "
                f"reference {want.tolist()}; logits rel {lrel:.2e}; new cache rows "
                f"rel (k, v) layer 0 {kerr[0][0]:.1e} {kerr[0][1]:.1e}, layer 23 "
                f"{kerr[1][0]:.1e} {kerr[1][1]:.1e}"
                + "".join(
                    f"; row {d['row']} miss: Reference gap {d['ref_gap']:.3f} "
                    f"({d['ref_gap_sd']:.3f} sd), device gap {d['dev_gap']:.3f}"
                    for d in gaps
                ),
                flush=True,
            )
            if step == 1 and a.cache_check:
                # the float64 layers over the device's cache rows 0 .. pos - 1
                caches = [vb.read_kv(l, pos) for l in range(LAYERS)]
                hh = w.embed(torch.as_tensor(list(blk))).double().numpy()
                cc = []
                for l in range(LAYERS):
                    hh, _, _ = M.layer_reference(w, l, hh, caches[l], pos)
                    cc.append(float(M.compare(taps[l], hh)[1]))
                lg64 = M.rmsnorm(hh, vb.final) @ head.T
                a64 = lg64.argmax(-1)
                print(
                    f"P={pos} float64 on the device cache: argmax {a64.tolist()}, "
                    f"device agrees {int((a64 == got).sum())}/8, Reference "
                    f"{int((a64 == want).sum())}/8; device per-layer rel to it "
                    + " ".join(f"{v:.1e}" for v in cc),
                    flush=True,
                )
                result.setdefault("cache_check", []).append(
                    dict(P=pos, argmax=a64.tolist(), layers_rel=cc)
                )
            if step != 1:
                ok &= agree == TOK
            runs.append(
                dict(
                    P=pos,
                    cache=label,
                    argmax_agree=agree,
                    device=got.tolist(),
                    reference=want.tolist(),
                    misses=gaps,
                    logits_rel=float(lrel),
                    new_kv_rel=kerr,
                    layers=rows,
                )
            )
    result["runs"] = runs
    # ---- timing: the last checked block on its cache, and a block at
    # time_at (the cache past the seeded rows zero)
    if a.timing:
        cases = [(pos, blk, f"P={pos}, the last checked block")] if runs else []
        cases.append((a.time_at, A.prompt(w, TOK), f"P={a.time_at}, prompt tokens"))
        result["timing"] = []
        for P, blk, what in cases:
            vb.forward(blk, P)  # warm, the scalars of P set
            vb.reset_times()
            walls = []
            for _ in range(a.timing):
                t0 = time.perf_counter()
                logits, _ = vb.forward(blk, P)
                int(logits.argmax(-1)[0])
                walls.append(time.perf_counter() - t0)
            n = vb.n
            br = {k: v / n * 1e3 for k, v in vb.t.items()}
            wall = float(np.mean(walls)) * 1e3
            br["other"] = wall - sum(br.values())
            union = float(np.mean(vb.unions))
            turns = float(np.mean([-(-u // 4) for u in vb.unions]))
            print(
                f"verify at {what}: wall {wall:.2f} ms (mean of {n}; min "
                f"{min(walls) * 1e3:.2f}, max {max(walls) * 1e3:.2f}); "
                + ", ".join(f"{k} {v:.2f}" for k, v in br.items())
                + f"; MoE union {union:.1f} experts, {turns:.2f} turns per layer",
                flush=True,
            )
            b1 = 57.5
            for name, tau in (("DFlare", 4.74), ("DFlash", 4.27)):
                print(
                    f"  {name}: tau {tau} -> {tau / wall * 1e3:.1f} tok/s target "
                    f"only (B1 decode {1e3 / b1:.1f} tok/s); drafter not included"
                )
            result["timing"].append(
                dict(
                    case=what,
                    union=union,
                    turns=turns,
                    wall_ms=wall,
                    walls_ms=[x * 1e3 for x in walls],
                    breakdown_ms=br,
                )
            )
    result["passed"] = bool(ok)
    if a.output:
        Path(a.output).write_text(json.dumps(result, indent=2, default=float) + "\n")
    print("PASS!" if ok else "failed.")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()

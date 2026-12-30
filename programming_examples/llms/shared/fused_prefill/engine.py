# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Host side of the fused prefill device: one hw_context, the GEMM weight
sites, attention with insts built per chunk by the compiler's TXN builder, and
the KV records.

A model's prefill subclasses Engine and runs a layer at a time over the
prompt's 128-token chunks: gemm_start and attn_start queue one chunk's op,
gemm_wait and attn_wait collect it, so the host's work on one chunk overlaps
the device's on the next. Norms, rope and residuals are its own (hostops).
"""

import json
import time
from pathlib import Path

import numpy as np
import pyxrt as xrt
from ml_dtypes import bfloat16

from air.backend.txn_builder import TxnBuilder

from . import device as D
from . import hostops as H
from . import packing as P
from . import txn_batch as TB

TO, FROM = (
    xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE,
    xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE,
)


class _Run:
    """An xrt.run that can be rebuilt on a fresh context with the same args.
    start() first switches the context's array to the run's device when the
    context holds more than one (Ctx.host)."""

    def __init__(self, ctx, args):
        self.ctx, self.args = ctx, list(args)
        self.make()

    def start(self):
        if self.ctx.switched():
            self.ctx.switches.to(self.ctx.device)
        self.r.start()

    def make(self):
        self.r = xrt.run(self.ctx.kern)
        for i, v in enumerate(self.args):
            self.r.set_arg(i, v)

    def set_arg(self, i, v):
        self.args[i] = v
        self.r.set_arg(i, v)


class Ctx:
    """One xclbin on its own hw_context, with prepared runs. close() releases
    the context (BOs survive); open() makes it again and rebinds the runs.

    A guest (host) runs either on its own context or, hosted, on its base's,
    whose array the switches move between the devices."""

    def __init__(self, dev, xclbin):
        self.dev = dev
        self.xb = xrt.xclbin(str(xclbin))
        dev.register_xclbin(self.xb)
        self.runs = []
        # the device whose runs these are; the switches of a context that
        # several devices share (host), None while it holds this one alone;
        # a guest's base Ctx, and whether its runs go to the base's context
        self.device, self.switches, self.base, self.hosted = "base", None, None, False
        self.open()

    def open(self):
        self.own = xrt.hw_context(self.dev, self.xb.get_uuid())
        self.own_kern = xrt.kernel(self.own, "MLIR_AIE")
        if self.switches is not None and self.base is None:
            self.switches.reset()
        self.bind()

    def bind(self):
        """Make the runs on the context they go to now (own, or the base's)."""
        on = self.base if self.hosted else None
        self.ctx = on.own if on else self.own
        self.kern = on.own_kern if on else self.own_kern
        for r in self.runs:
            r.make()

    def switched(self):
        """Whether a run of this Ctx goes through the switches."""
        return self.switches is not None and (self.base is None or self.hosted)

    def close(self):
        # every run holds its kernel, and so the context: the switch runs too
        hosting = self.switches is not None and self.base is None
        for r in self.runs + (list(self.switches.runs.values()) if hosting else []):
            r.r = None
        self.kern = self.ctx = self.own = self.own_kern = None

    def bo(self, nbytes, arg):
        return xrt.bo(
            self.dev,
            max(int(nbytes), 4096),
            xrt.bo.host_only,
            self.kern.group_id(3 + arg),
        )

    def insts(self, words):
        words = np.asarray(words, np.uint32)
        ib = xrt.bo(self.dev, words.nbytes, xrt.bo.cacheable, self.kern.group_id(1))
        view = np.frombuffer(ib.map(), np.uint32, count=words.size)
        view[:] = words
        ib.sync(TO)
        return ib, view

    def run(self, ib, n, bos):
        r = _Run(self, [3, ib, n, *bos])
        self.runs.append(r)
        return r

    def host(self, guest, name, switches_dir, dummy):
        """Run guest (the Ctx of another device of the build, `name` in its
        switches, switches.py) on this hardware context: guest's own closes,
        its runs move to this context's kernel, and a run of either device
        first switches the array to its device by the switch kernel in
        switches_dir (a run of this context like any other: the context runs
        them in order). dummy: buffers for the switch kernels' arguments."""
        if self.switches is None:
            self.switches = Switches(self, switches_dir, dummy)
        guest.device, guest.switches, guest.base = name, self.switches, self
        guest.hosted = True
        guest.bind()


class Switches:
    """The switch kernels between the devices of one hardware context
    (switches.py: <from>_then_<to>.txn), and the device its array holds: the
    base xclbin's when the context opens."""

    def __init__(self, ctx, folder, dummy):
        self.ctx, self.dummy, self.runs = ctx, dummy, {}
        index = json.loads((Path(folder) / "switches.json").read_text())
        for name, f in index.items():
            words = np.fromfile(Path(folder) / f, np.uint32)
            ib, _ = ctx.insts(words)
            self.runs[name] = _Run(self, [3, ib, len(words), *dummy])
        self.reset()

    # a _Run's context: the kernel is the base context's own
    kern = property(lambda self: self.ctx.own_kern)

    def switched(self):
        return False

    def reset(self):
        self.cur = "base"
        for r in self.runs.values():
            r.make()
            r.started = False

    def to(self, device):
        if device == self.cur:
            return
        run = self.runs[f"{self.cur}_then_{device}"]
        if run.started:  # an xrt.run starts again only once waited (long done)
            st = run.r.wait()
            if "COMPLETED" not in str(st):
                raise RuntimeError(f"switch {self.cur} -> {device}: {st}")
        run.r.start()  # not waited: the context runs the next run after it
        run.started = True
        self.cur = device


def view(bo, dtype, shape):
    return np.frombuffer(bo.map(), dtype, count=int(np.prod(shape))).reshape(shape)


def built_max_len(build_dir, default):
    """The longest prompt a build takes: its manifest's max_len, else default."""
    man = json.loads((Path(build_dir) / "manifest.json").read_text())
    return man.get("max_len") or default


def expert_slack(dn):
    """The bytes past an expert WE buffer's last expert that a down GEMM
    `dn` = (k, n) reads (its rows padded to the device's multiple), zero."""
    k, n = dn
    return (-(-n // D.NR) * D.NR - n) // 128 * (k // D.Q4K_COLS) * 4 * D.Q4K_PF_BYTES


class Engine:
    def __init__(self, build_dir, cfg, max_len=2048):
        self.dir = Path(build_dir)
        self.cfg = cfg
        self.man = json.loads((self.dir / "manifest.json").read_text())
        # the operand format of the device's GEMMs (packing.a_layout), and
        # whether it has ops for chunk pairs (_pair)
        self.gemm_format = self.man.get("gemm_format", "bfp16")
        self.gemm_pairs = self.man.get("gemm_pairs", True)
        # the attention's operands: "bfp16" q and KV records with o in 8x8
        # tiles (attn_bfp16.cc), or "bf16" q, records and o in 8x8 blocks
        # (kv_rec, q_write, o_read), V in "attn_v_chunks" column chunks
        self.attn_format = self.man.get("attn_format", "bfp16")
        self.attn_v_chunks = self.man.get("attn_v_chunks", 1)
        if self.attn_format == "bf16":
            # every chunk whole 8-column blocks of V
            n = self.attn_v_chunks
            ok = isinstance(n, int) and n >= 1
            if not ok or any(g.dh % (8 * n) for g in cfg.attn.values()):
                raise ValueError(
                    f"attn_v_chunks {n!r} does not split every attention "
                    "group's dh into 8-column blocks"
                )
        self.max_len = max_len
        # first kernel BO argument of each group: the GEMM's, then the
        # attention groups' in config order
        self.slot = {"g": 0}
        self.slot.update({a: 3 + 3 * i for i, a in enumerate(cfg.attn)})
        self.nargs = 3 + 3 * len(cfg.attn)
        H.load(str(self.dir))
        self.dev = xrt.device(0)
        self.fp = Ctx(self.dev, self.dir / "fused_prefill.xclbin")
        # every op's runtime sequence of the device, as C++ that builds its insts
        self.txn = TxnBuilder(str(self.dir / "fused_prefill.txn.h"))
        self.dev_t, self.by_op = 0.0, {}
        self.suspended = False
        self.guests = []  # engines run on this one's context (host)
        self.dummy = [self.fp.bo(4096, i) for i in range(self.nargs)]
        self.abuf, self.sites, self.expert_slots = {}, {}, {}
        self.chunk_bufs, self.chunk_runs, self.chunk_attn = {}, {}, {}
        self.n_chunks = 0
        self.held = set()

    # ---- device plumbing ----

    def _insts(self, name, *args):
        """The insts of op `name`'s runtime sequence, for its run-time args."""
        return np.asarray(self.txn(f"seg_{name}", *args), np.uint32)

    def _go(self, run, tag, out):
        # Unless out's first cache line is flushed before the dispatch, the
        # host can read that line back with the previous dispatch's bytes.
        out.sync(TO, 64, 0)
        t0 = time.perf_counter()
        run.start()
        st = run.r.wait()
        dt = time.perf_counter() - t0
        self.dev_t += dt
        self.by_op[tag] = self.by_op.get(tag, 0.0) + dt
        if "COMPLETED" not in str(st):
            raise RuntimeError(f"fused prefill {tag}: {st}")

    def _a_buf(self, k, chunks):
        """A new zeroed A buffer for GEMMs of depth k on `chunks` chunks, and
        its view [HR, K steps, chunk, tile]."""
        dt, shape = P.a_layout(self.gemm_format, k, chunks)
        a = self.fp.bo(np.prod(shape) * np.dtype(dt).itemsize, 0)
        am = view(a, dt, shape)
        am[:] = 0
        return a, am

    def pack_q4(self, q, scale, mn):
        """Q4NX weights as the device's GEMM reads them (packing.pack_q4)."""
        return P.pack_q4(q, scale, mn, self.gemm_format)

    def pack_bf16(self, w):
        """bf16 weights as the device's GEMM reads them (packing.pack_bf16)."""
        return P.pack_bf16(w, self.gemm_format)

    def gemm_site(self, site, k, n, packed, wq, laid_out=False):
        """Load one weight matrix (packed by self.pack_q4 if wq is 1, by
        self.pack_bf16 if 0; Q4_K row groups [row groups * column blocks, 4,
        block] if 3, the bundle's blocks, which it lays out for the device, or
        with laid_out already in the device's layout, [.., 4, 5120])."""
        fp = self.fp
        npd = P.n_pad(n)
        if k not in self.abuf:
            a, am = self._a_buf(k, 1)
            self.abuf[k] = dict(a=a, am=am[:, : k // D.TK, 0], last=None)
        if wq == 3:
            # the panels past n read zero blocks
            ncb = k // D.Q4K_COLS
            need = (npd // (2 * D.TN) - 1) * ncb + D.k_pad(k) // (2 * D.TK)
            packed = np.pad(packed, ((0, max(0, need - len(packed))), (0, 0), (0, 0)))
            if not laid_out:
                packed = H.q4k_prefill(packed)
        else:
            # the device's K steps past k read zero packets
            kp = packed.shape[1] * D.k_pad(k) // k
            packed = np.pad(packed, ((0, 0), (0, kp - packed.shape[1]), (0, 0)))
        w = fp.bo(packed.nbytes, 1)
        w.write(packed.tobytes(), 0)
        w.sync(TO)
        c = fp.bo(D.M * npd * 2, 2)
        self.sites[site] = dict(
            k=k,
            n=n,
            npd=npd,
            wq=wq,
            w=w,
            c=c,
            cm=view(c, bfloat16, (D.M, npd)),
            runs={},
        )

    def _write_a(self, k, x):
        ab = self.abuf[k]
        if ab["last"] is not x:
            H.tile_a(x, ab["am"], D.TM, D.TK)
            ab["a"].sync(TO)
            ab["last"] = x

    def _gemm(self, site, act, t):
        s = self.sites[site]
        if act not in s["runs"]:
            name = f"g_{s['k']}_{s['npd']}_{act}_{s['wq']}_0"
            ins = self._insts(name)
            ib, _ = self.fp.insts(ins)
            bos = list(self.dummy)
            bos[0:3] = [self.abuf[s["k"]]["a"], s["w"], s["c"]]
            s["runs"][act] = (self.fp.run(ib, len(ins), bos), ib, name)
        self._go(s["runs"][act][0], site.split(".")[-1], s["c"])
        s["c"].sync(FROM, t * s["npd"] * 2, 0)
        return s

    def _out(self, s, t):
        return H.bf16_to_f32(s["cm"], t, s["n"])

    def mm(self, site, x, act=0):
        t = x.shape[0]
        self._write_a(self.sites[site]["k"], x)
        return self._out(self._gemm(site, act, t), t)

    # ---- chunk-parallel GEMMs: per chunk A and C buffers, queued dispatches

    def chunk_rows(self, n):
        """(r0, t) of the prompt's chunks. The GEMMs then run on chunks 2i and
        2i + 1 together, one weight read for both (_pair)."""
        chunks = [(r0, min(D.M, n - r0)) for r0 in range(0, n, D.M)]
        self.n_chunks = len(chunks)
        return chunks

    def _pair(self, c):
        """(pair, slot) of chunk c when it runs with a partner, else None:
        always on a device without pair ops. Two chunks run one at a time: a
        pair would keep the device idle until the host has prepared both."""
        if not self.gemm_pairs or self.n_chunks < 3 or c | 1 >= self.n_chunks:
            return None
        return c // 2, c % 2

    def a_chunk(self, k, c):
        """The A buffer of chunk c for GEMMs of depth k, and chunk c's tiled
        view into it. Paired chunks share a buffer, their tiles of each K
        step side by side."""
        pr = self._pair(c)
        key = ("a", k, pr[0] if pr else c, pr is not None)
        if key not in self.chunk_bufs:
            self.chunk_bufs[key] = self._a_buf(k, 1 + (pr is not None))
        a, am = self.chunk_bufs[key]
        return a, am[:, : k // D.TK, pr[1] if pr else 0]

    def _chunk_run(self, site, c, act, role):
        s = self.sites[site]
        pr = self._pair(c)
        p = int(pr is not None)
        name = f"g_{s['k']}_{s['npd']}_{act}_{s['wq']}_{p}"
        g = pr[0] if pr else c
        key = (name, role, g)
        if key not in self.chunk_runs:
            if name not in self.chunk_bufs:
                ins = self._insts(name)
                self.chunk_bufs[name] = (self.fp.insts(ins)[0], len(ins))
            ib, n = self.chunk_bufs[name]
            ck = ("c", role, s["npd"], g, p)
            if ck not in self.chunk_bufs:
                cb = self.fp.bo((1 + p) * D.M * s["npd"] * 2, 2)
                cm = view(cb, bfloat16, (1 + p, D.M, s["npd"]))
                self.chunk_bufs[ck] = (cb, cm)
            bos = list(self.dummy)
            bos[0:3] = [self.a_chunk(s["k"], c)[0], s["w"], self.chunk_bufs[ck][0]]
            self.chunk_runs[key] = (self.fp.run(ib, n, bos), self.chunk_bufs[ck])
        return self.chunk_runs[key]

    def gemm_start(self, site, c, act=0, role=None):
        """Queue site's GEMM on chunk c's A buffer; gemm_wait returns its
        output, bf16 [M, n_pad]. Outputs are per (role, chunk), so a role's
        output is overwritten by its next dispatch on that chunk. A paired
        chunk's dispatch starts with its partner's, so a stage starts all its
        chunks before it waits on any."""
        s = self.sites[site]
        tag = site.split(".")[-1]
        run, (cb, cm) = self._chunk_run(site, c, act, role or tag)
        pr = self._pair(c)
        slot = pr[1] if pr else 0
        if pr and slot == 0:
            self.held.add(run)
        else:
            self.held.discard(run)
            run.set_arg(4, s["w"])
            for part in range(len(cm)):
                cb.sync(TO, 64, part * cm[0].nbytes)
            run.start()
        return run, cb, cm[slot], s["npd"], site, slot * cm[0].nbytes, tag

    def warm(self, site):
        """Configure the device now rather than in the first prompt: the first
        dispatch on a hw_context pays for it (~130 ms)."""
        self.gemm_wait(self.gemm_start(site, 0), 1)

    def wait(self, pend, nbytes=None, offset=0):
        run, out, tag = pend[0], pend[1], pend[-1]
        assert run not in self.held, f"{tag}: its pair was never started"
        t0 = time.perf_counter()
        st = run.r.wait()
        dt = time.perf_counter() - t0
        self.dev_t += dt
        self.by_op[tag] = self.by_op.get(tag, 0.0) + dt
        if "COMPLETED" not in str(st):
            raise RuntimeError(f"fused prefill {tag}: {st}")
        if nbytes is None:
            out.sync(FROM)
        else:
            out.sync(FROM, nbytes, offset)

    def gemm_wait(self, pend, t):
        self.wait(pend, t * pend[3] * 2, pend[5])
        return pend[2]

    # ---- routed experts (Qwen3.6's grouped dispatch) ----

    def hold_experts(self, layers, experts, expert_bytes, dn):
        """WE: `layers` layers' `experts` routed experts of expert_bytes each,
        laid out for the device (hostops.q4k_prefill of the decode's [up |
        gate row groups interleaved, then down]), which the caller fills
        through the returned uint8 view and syncs. After them, zeros for the
        rows a down GEMM `dn` = (k, n) pads n to."""
        lb = experts * expert_bytes
        self.we_bo = xrt.ext.bo(self.dev, layers * lb + expert_slack(dn))
        self.we_map = np.frombuffer(self.we_bo.map(), np.uint8)
        self.we_map[layers * lb :] = 0
        self.we_experts, self.we_bytes, self.wsub = experts, expert_bytes, {}
        return self.we_map

    def expert_wbo(self, j, e, part, k, n, offset=0):
        """The sub-buffer of WE that layer j's expert e's GEMM `part` (depth k,
        width n), `offset` bytes into the expert, reads."""
        key = (j, e, part)
        if key not in self.wsub:
            group = 4 * D.Q4K_PF_BYTES  # one column block of a 128-row group
            groups = -(-n // D.NR) * D.NR // 128 * (k // D.Q4K_COLS)
            off = (j * self.we_experts + e) * self.we_bytes + offset
            self.wsub[key] = xrt.bo(self.we_bo, groups * group, off)
        return self.wsub[key]

    def expert_slot(self, part, k, n, i, pair, wq=3):
        """Dispatch slot i of the expert GEMM `part` (depth k, width n, weight
        format wq) on one chunk of rows or (pair) two: its A and C buffers and
        run. The weights are the run's argument 4, set per dispatch."""
        key = (part, i, pair)
        if key not in self.expert_slots:
            npd = -(-n // D.NR) * D.NR
            ins = self._insts(f"g_{k}_{npd}_0_{wq}_{pair}")
            ib, _ = self.fp.insts(ins)
            a, am = self._a_buf(k, 1 + pair)
            c = self.fp.bo((1 + pair) * D.M * npd * 2, 2)
            cm = view(c, bfloat16, ((1 + pair) * D.M, npd))
            bos = list(self.dummy)
            bos[0:3] = [a, self.dummy[1], c]
            run = self.fp.run(ib, len(ins), bos)
            steps = k // D.TK
            self.expert_slots[key] = dict(
                a=a,
                am=[am[:, :steps, h] for h in range(1 + pair)],
                c=c,
                cm=cm,
                run=run,
                npd=npd,
                tag=part,
            )
        return self.expert_slots[key]

    def expert_start(self, st, wbo):
        st["run"].set_arg(4, wbo)
        # flush each chunk's first output line: unflushed, it can read back
        # with the previous dispatch's bytes
        chunk = D.M * st["npd"] * 2
        for c in range(len(st["am"])):
            st["c"].sync(TO, 64, c * chunk)
        st["t0"] = time.perf_counter()
        st["run"].start()

    def expert_wait(self, st, t):
        r = st["run"].r.wait()
        dt = time.perf_counter() - st["t0"]
        self.dev_t += dt
        self.by_op[st["tag"]] = self.by_op.get(st["tag"], 0.0) + dt
        if "COMPLETED" not in str(r):
            raise RuntimeError(f"fused prefill {st['tag']}: {r}")
        st["c"].sync(FROM, t * st["npd"] * 2, 0)
        return st["cm"]

    def experts(self, h, top_i, top_v, wbo, gu, dn, score=None, times=None):
        """The routed experts' weighted sum over h [n, k] (float32, already
        rounded to bf16), float32 [n, dn width]. Per expert, busiest first, its
        rows in blocks of up to two chunks: the interleaved up | gate GEMM
        `gu` = (k, n), the GLU on the host, the down GEMM `dn` = (k, n), its
        rows scattered into the output by their weights (top_v [n, top k]
        against top_i). wbo(e, part) is expert e's weights for part "gu" or
        "down". With `score` [n] the shared expert, wbo(None, part), is one
        more block over every row, times its score. The next block's up | gate
        runs while the host takes the previous one's down. `times` (a dict)
        gets the host's share under "experts_host"."""
        n, M = h.shape[0], D.M
        out = np.zeros((n, dn[1]), np.float32)
        zero = np.zeros(dn[1], np.float32)
        blocks = []
        counts = np.bincount(top_i.ravel(), minlength=int(top_i.max()) + 1)
        for e in np.argsort(-counts, kind="stable"):
            if counts[e] == 0:
                break
            rows, slot = np.nonzero(top_i == e)
            wt = top_v[rows, slot]
            for r0 in range(0, len(rows), 2 * M):
                blocks.append((int(e), rows[r0 : r0 + 2 * M], wt[r0 : r0 + 2 * M]))
        if score is not None:
            rows = np.arange(n)
            for r0 in range(0, n, 2 * M):
                blocks.append((None, rows[r0 : r0 + 2 * M], score[r0 : r0 + 2 * M]))

        def host(t0):
            if times is not None:
                times["experts_host"] = (
                    times.get("experts_host", 0.0) + time.perf_counter() - t0
                )

        def start_gu(i):
            e, rows, _ = blocks[i]
            pair = int(len(rows) > M)
            st = self.expert_slot("gu", *gu, i % 2, pair)
            for hh in range(1 + pair):
                H.tile_a_rows(h, rows[hh * M : (hh + 1) * M], st["am"][hh], D.TM, D.TK)
            st["a"].sync(TO)
            self.expert_start(st, wbo(e, "gu"))
            return st

        def finish_dn(i, st):
            e, rows, wt = blocks[i]
            y = self.expert_wait(st, len(rows))
            t0 = time.perf_counter()
            H.scatter_add_rows(out, y, rows, wt, zero, dn[1])
            host(t0)

        gus = {0: start_gu(0)} if blocks else {}
        prev = None
        for i, (e, rows, wt) in enumerate(blocks):
            if i + 1 < len(blocks):
                gus[i + 1] = start_gu(i + 1)
            t = len(rows)
            pair = int(t > M)
            g = self.expert_wait(gus.pop(i), t)
            t0 = time.perf_counter()
            st = self.expert_slot("down", *dn, i % 2, pair)
            for hh in range(1 + pair):
                r = slice(hh * M, min(t, (hh + 1) * M))
                H.glu_tile_a(
                    g[r], r.stop - r.start, gu[1] // 2, st["am"][hh], D.TM, D.TK
                )
            st["a"].sync(TO)
            host(t0)
            self.expert_start(st, wbo(e, "down"))
            if prev is not None:
                finish_dn(*prev)
            prev = (i, st)
        if prev is not None:
            finish_dn(*prev)
        return out

    # ---- attention ----

    def attn_setup(self):
        self.attn = {}
        for op, groups in D.attn_ops(self.cfg).items():
            self.attn[op] = dict(
                seq=self.man["attn"][op],
                groups=groups,
                hg=self.man["heads"] // len(groups),
            )

    def _attn_part(self, g, hg, s, bos):
        """One group's q and o buffers for hg heads."""
        n = hg * D.M * g.dh
        if self.attn_format == "bf16":
            q = self.fp.bo(n * 2, s)
            qm = view(q, bfloat16, (hg, D.M, g.dh))
        else:
            q = self.fp.bo(n * 9 // 8, s)
            qm = view(q, np.uint8, (hg, D.M * g.dh * 9 // 8))
        o = self.fp.bo(n * 2, s + 2)
        qm[:] = 0
        bos[s : s + 3] = [q, self.dummy[s + 1], o]
        om = view(o, bfloat16, (hg, D.M, g.dh))
        return dict(q=q, qm=qm, o=o, om=om, hg=hg, g=g)

    def q_stage(self, p):
        """bf16 [hg, M, dh] to write part p's q into, which q_write packs."""
        shape = (p["hg"], D.M, p["g"].dh)
        if getattr(self, "q16", None) is None or self.q16.shape != shape:
            self.q16 = np.zeros(shape, bfloat16)
        return self.q16

    def q_write(self, p, q16):
        """Part p's q from q16 (q_stage) into its buffer."""
        if self.attn_format == "bf16":
            H.q_tiles(q16, p["qm"])
        else:
            H.q_bfp(q16, p["g"].lkp, p["qm"])

    def o_read(self, p, t, h0, k, dst):
        """Rows [0, t) of part p's o into heads [h0, h0 + hg) of dst, the
        A of GEMMs of depth k."""
        if self.attn_format == "bf16":
            H.o_tiles(p["om"], t, h0, k, dst, D.TM, D.TK)
        else:
            H.o_tile(p["om"], t, h0, k, dst, D.TM, D.TK, p["g"].lkp)

    @staticmethod
    def _nkv(g, n):
        """The cores read K blocks in pairs; the extra one is masked."""
        return n + n % 2

    def attn_chunk(self, op, c):
        """Chunk c's attention dispatch state for op: per group its q and o
        buffers (_attn_part), and its own insts and run."""
        key = (op, c)
        if key not in self.chunk_attn:
            at = self.attn[op]
            fp, bos, parts = self.fp, list(self.dummy), []
            for a in at["groups"]:
                parts.append(
                    self._attn_part(self.cfg.attn[a], at["hg"], self.slot[a], bos)
                )
            # the stream's length does not depend on (nkv, q0, k0[, nk])
            g = self.cfg.attn[at["groups"][0]]
            nk = (g.lkp,) if g.noncausal else ()
            ib, iv = fp.insts(self._insts(at["seq"], 1, 0, 0, *nk))
            self.chunk_attn[key] = dict(
                parts=parts, ib=ib, iv=iv, run=fp.run(ib, iv.size, bos), pt=None
            )
        return self.chunk_attn[key]

    def attn_start(self, kv, c, r0, t, nk=None):
        """Queue chunk c's attention (tokens [r0, r0+t)) on its q buffers,
        which the caller has filled; attn_wait returns the parts. A
        noncausal op (Attn.noncausal) reads keys [0, nk), whose records the
        caller has written."""
        op = kv["op"]
        at, ch = self.attn[op], self.attn_chunk(op, c)
        g = self.cfg.attn[at["groups"][0]]
        q0 = r0 // g.lkp
        nend = -(-(r0 + t) // g.lkp)
        window = (self.cfg.windows or {}).get(op)
        k0 = max(0, q0 - window // g.lkp) if window else 0
        if g.noncausal:
            nend = -(-nk // g.lkp)
        rec = self.kv_rec(g) * 2
        for a, p, kp in zip(at["groups"], ch["parts"], kv["parts"]):
            p["q"].sync(TO)
            sk = (id(kp["bo"]), k0)
            sub = kp.setdefault("subs", {}).get(sk)
            if sub is None:
                sub = xrt.bo(kp["bo"], kp["bo"].size() - k0 * rec, k0 * rec)
                kp["subs"][sk] = sub
            ch["run"].set_arg(3 + self.slot[a] + 1, sub)
            p["o"].sync(TO, 64, 0)
        pt = (self._nkv(g, nend - k0), q0, k0) + ((nk,) if g.noncausal else ())
        if ch["pt"] != pt:
            ch["iv"][:] = self._insts(at["seq"], *pt)
            ch["ib"].sync(TO)
            ch["pt"] = pt
        ch["run"].start()
        return ch["run"], ch, f"attn {op}"

    def attn_wait(self, pend):
        run, ch, tag = pend
        t0 = time.perf_counter()
        st = run.r.wait()
        dt = time.perf_counter() - t0
        self.dev_t += dt
        self.by_op[tag] = self.by_op.get(tag, 0.0) + dt
        if "COMPLETED" not in str(st):
            raise RuntimeError(f"fused prefill {tag}: {st}")
        for p in ch["parts"]:
            p["o"].sync(FROM)
        return ch["parts"]

    def kv_rec(self, g):
        """bf16 elements of one K block's record (D.kv_rec when bfp16)."""
        return 2 * g.lkp * g.dh if self.attn_format == "bf16" else D.kv_rec(g)

    def kv_write(self, k, v, c0, t, g, dst):
        """Columns [c0, c0 + dh) of K/V bf16 [t, ld] as records from dst on."""
        if self.attn_format == "bf16":
            dvt = g.dh // self.attn_v_chunks
            H.kv_rec_bf16(k, v, c0, t, g.dh, g.lkp, dvt, dst)
        else:
            H.kv_rec_bfp(k, v, c0, t, g.dh, g.lkp, dst)

    def kv_bo(self, op, kv_heads=None):
        """The KV records of one layer for attention op `op`: per group, per
        KV head, a block per lkp tokens. Given the model's kv_heads, groups
        that take the same KV heads share their records."""
        groups = D.attn_ops(self.cfg)[op]
        parts, made = [], {}
        for i, a in enumerate(groups):
            g = self.cfg.attn[a]
            # the cores read an even number of blocks, so one past the last
            last = -(-self.max_len // g.lkp)
            nblk = g.max_blocks if g.kv_heads > 1 else last + 1
            assert nblk > last, (nblk, g.lkp, self.max_len)
            shape = (g.kv_heads, nblk, self.kv_rec(g))
            h0 = i * kv_heads // len(groups) if kv_heads else None
            key = (h0, g._replace(col=0)) if kv_heads else a
            if key not in made:
                bo = self.fp.bo(int(np.prod(shape)) * 2, self.slot[a] + 1)
                made[key] = (bo, view(bo, bfloat16, shape))
            bo, m = made[key]
            parts.append(dict(bo=bo, m=m, a=a))
        return dict(op=op, parts=parts)

    def kv_append(self, kv, r0, k, v):
        """K/V [T, kv_heads, dh] of tokens [r0, r0+T) as KV records (r0 is a
        whole number of blocks); each of the op's groups takes the KV heads of
        its q heads."""
        groups, done = len(kv["parts"]), set()
        for i, p in enumerate(kv["parts"]):
            if id(p["bo"]) in done:
                continue
            done.add(id(p["bo"]))
            h0 = i * k.shape[1] // groups
            g = self.cfg.attn[p["a"]]
            b0 = r0 // g.lkp
            rec = self.kv_rec(g) * 2
            nblk = p["m"].shape[1]
            nb = -(-k.shape[0] // g.lkp)
            for h in range(g.kv_heads):
                kb = np.ascontiguousarray(k[:, h0 + h]).astype(bfloat16)
                vb = np.ascontiguousarray(v[:, h0 + h]).astype(bfloat16)
                t, dst = kb.shape[0], p["m"][h, b0]
                self.kv_write(kb, vb, 0, t, g, dst)
                p["bo"].sync(TO, nb * rec, (h * nblk + b0) * rec)

    # ---- context ----

    def contexts(self):
        return [self.fp]

    def host(self, guest, name):
        """Run the engine `guest` (device `name` of this build's switches,
        switches.py) on this engine's hardware context, when the build has
        them (True); else guest keeps a context of its own (False). Its
        suspend / resume then follow this engine's: suspend this one first,
        resume it first."""
        folder = self.dir / "switches"
        if not (folder / "switches.json").exists():
            return False
        self.fp.host(guest.fp, name, folder, self.dummy)
        self.guests.append(guest)
        return True

    def share(self, on):
        """Run the hosted engines on this engine's context (on), or each on its
        own: a prompt that leaves this context unused but for them (one whose
        attention another context runs, attn_o) is better off without the
        switches."""
        for g in self.guests:
            if g.fp.hosted != on:
                g.fp.hosted = on
                g.fp.bind()

    def other_context_ran(self):
        """Another hardware context (attn_o's ELF) ran on the NPU: this one's
        array comes back as its xclbin's device, whichever it held."""
        if self.fp.switches is not None:
            self.fp.switches.reset()

    def suspend(self):
        """Release the hw_contexts; the weight BOs stay. prefill() resumes."""
        if not self.suspended:
            for c in self.contexts():
                c.close()
            self.suspended = True

    def resume(self):
        if self.suspended:
            for c in self.contexts():
                c.open()
            self.suspended = False


class RSEngine(Engine):
    """Engine of a Config.rs device (device._gemm_rs). A dense GEMM takes HR
    chunks per dispatch, chunk 4 i + s on core row s (16 x RS_MG rows); an
    expert block of up to 4 x 16 x RS_MG rows runs at the mg its rows need.
    The device writes C in its tile order; gemm_wait and the experts untile it
    (hostops.rs_untile)."""

    G = D.HR

    def gemm_site(self, site, k, n, packed, fmt):
        """One weight matrix: fmt FMT_Q8, packed [Config.gnc, ...] by
        packing.rs_pack_q8; FMT_Q4K, the prefill's layout of the Q4_K blocks
        [row groups * column blocks, 4, 5120] (rows past n read zeros)."""
        npd = D.rs_npad(n, self.cfg)
        if fmt == D.FMT_Q4K:
            need = npd // 128 * (k // D.Q4K_COLS)
            packed = np.pad(packed, ((0, need - len(packed)), (0, 0), (0, 0)))
        w = self.fp.bo(packed.nbytes, 1)
        w.write(np.ascontiguousarray(packed).tobytes(), 0)
        w.sync(TO)
        self.sites[site] = dict(k=k, n=n, npd=npd, fmt=fmt, w=w, runs={})

    def _a_rs(self, k, mg):
        """A zeroed A buffer [HR, K steps, mg, tile] of a row-split op."""
        ks = k // D.TK
        a = self.fp.bo(D.HR * ks * mg * D.RS_AT, 0)
        am = view(a, np.uint8, (D.HR, ks, mg, D.RS_AT))
        am[:] = 0
        return a, am

    def _c_rs(self, npd, mg):
        c = self.fp.bo(
            self.cfg.gnc * npd // D.rs_nr(self.cfg) * mg * D.HR * D.RS_TG * D.TN * 2, 2
        )
        return c, view(c, bfloat16, (self.cfg.gnc, c.size() // (2 * self.cfg.gnc)))

    def a_chunk(self, k, c):
        """Chunk c's A, the GEMM's 32-row tiles [4, K steps, tile] (a view of
        core row c % HR's [K step][group][16-row tile])."""
        g, s = divmod(c, self.G)
        key = ("a", k, g)
        if key not in self.chunk_bufs:
            self.chunk_bufs[key] = self._a_rs(k, D.RS_MG)
        a, am = self.chunk_bufs[key]
        ks = k // D.TK
        return a, am[s].reshape(ks, D.RS_MG // 2, 2 * D.RS_AT).transpose(1, 0, 2)

    def gemm_start(self, site, c, act=0, role=None):
        """Queue site's GEMM on chunk c; the group's dispatch starts with its
        last chunk (or the prompt's), so a stage starts all its chunks before
        it waits on any."""
        assert act == 0, "the row-split GEMM has no activation drain"
        s = self.sites[site]
        tag = site.split(".")[-1]
        role = role or tag
        g, slot = divmod(c, self.G)
        name = f"r_{s['k']}_{s['n']}_{s['fmt']}_{D.RS_MG}_{D.RS_PLAIN}"
        key = (name, role, g)
        if key not in self.chunk_runs:
            if name not in self.chunk_bufs:
                ins = self._insts(name)
                self.chunk_bufs[name] = (self.fp.insts(ins)[0], len(ins))
            ib, n = self.chunk_bufs[name]
            ck = ("c", role, s["npd"], g)
            if ck not in self.chunk_bufs:
                self.chunk_bufs[ck] = self._c_rs(s["npd"], D.RS_MG)
            bos = list(self.dummy)
            bos[0:3] = [self.a_chunk(s["k"], c)[0], s["w"], self.chunk_bufs[ck][0]]
            self.chunk_runs[key] = dict(
                run=self.fp.run(ib, n, bos), c=self.chunk_bufs[ck], done=True
            )
        st = self.chunk_runs[key]
        if slot < self.G - 1 and c < self.n_chunks - 1:
            self.held.add(st["run"])
        else:
            self.held.discard(st["run"])
            st["run"].set_arg(4, s["w"])
            st["c"][0].sync(TO, 64, 0)
            st["done"] = False
            st["t0"] = time.perf_counter()
            st["run"].start()
        return dict(st=st, site=s, slot=slot, c=c, role=role, tag=tag)

    def gemm_wait_tiles(self, pend):
        """Wait for chunk pend's group; its output as the device wrote it:
        (tiles bf16 [Config.gnc, ...], rounds, mg, core row of the chunk)."""
        self._finish(pend)
        return (
            pend["st"]["c"][1],
            pend["site"]["npd"] // D.rs_nr(self.cfg),
            D.RS_MG,
            pend["slot"],
        )

    def gemm_wait(self, pend, t, out=None):
        """Chunk pend's first t output rows, bf16 [M, n_pad] (row-major); with
        out (bf16 or float32 [t, >= n]), its first n columns there instead."""
        self._finish(pend)
        st, s = pend["st"], pend["site"]
        rounds = s["npd"] // D.rs_nr(self.cfg)
        if out is not None:
            H.rs_untile(st["c"][1], rounds, D.RS_MG, pend["slot"], 1, t, s["n"], out)
            return out
        key = ("rows", pend["role"], s["npd"], pend["c"])
        if key not in self.chunk_bufs:
            self.chunk_bufs[key] = np.empty((D.M, s["npd"]), bfloat16)
        dst = self.chunk_bufs[key]
        H.rs_untile(st["c"][1], rounds, D.RS_MG, pend["slot"], 1, t, s["npd"], dst)
        return dst

    def _finish(self, pend):
        st, tag = pend["st"], pend["tag"]
        assert st["run"] not in self.held, f"{tag}: its group was never started"
        if not st["done"]:
            t0 = time.perf_counter()
            r = st["run"].r.wait()
            dt = time.perf_counter() - t0
            self.dev_t += dt
            self.by_op[tag] = self.by_op.get(tag, 0.0) + dt
            if "COMPLETED" not in str(r):
                raise RuntimeError(f"fused prefill {tag}: {r}")
            st["c"][0].sync(FROM)
            st["done"] = True

    def warm(self, site):
        self.chunk_rows(1)
        self.gemm_wait(self.gemm_start(site, 0), 1)

    # ---- routed experts (FastFlowLM's moe(): a run per part over all jobs) ----

    def layer_wbo(self, j):
        """The sub-buffer of WE holding layer j's experts (hold_experts)."""
        key = ("layer", j)
        if key not in self.wsub:
            lb = self.we_experts * self.we_bytes
            size = min(lb + expert_slack(self._dn), self.we_bo.size() - j * lb)
            self.wsub[key] = xrt.bo(self.we_bo, size, j * lb)
        return self.wsub[key]

    def hold_experts(self, layers, experts, expert_bytes, dn):
        self._dn = dn
        return super().hold_experts(layers, experts, expert_bytes, dn)

    def _batch(self, k, n, mg, form):
        """The batch template (txn_batch.Batch) of the expert op at mg."""
        key = ("batch", k, n, mg, form)
        if key not in self.expert_slots:
            rounds = D.rs_npad(n, self.cfg) // D.rs_nr(self.cfg)
            ins = self._insts(f"r_{k}_{n}_{D.FMT_Q4K}_{mg}_{form}")
            self.expert_slots[key] = TB.Batch(ins, rounds)
        return self.expert_slots[key]

    def _bo(self, key, nbytes, arg):
        """A buffer kept per key, grown (by a quarter more) when too small."""
        b = self.expert_slots.get(key)
        if b is None or b.size() < nbytes:
            b = self.fp.bo(nbytes * 5 // 4, arg)
            self.expert_slots[key] = b
        return b

    def _start_batch(self, key, groups, a, w, c):
        """Start one run of the batched sequence of groups (txn_batch.build)
        on A a, weights w and C c."""
        n = TB.size(groups)
        ent = self.expert_slots.get(("insts", key))
        if ent is None or ent[1].size < n:
            ib, iv = self.fp.insts(np.zeros(n * 5 // 4, np.uint32))
            bos = list(self.dummy)
            bos[0:3] = [a, w, c]
            ent = (ib, iv, self.fp.run(ib, n, bos))
            self.expert_slots[("insts", key)] = ent
        ib, iv, run = ent
        words = TB.build(groups, iv)  # straight into the insts buffer
        ib.sync(TO, 4 * len(words), 0)
        for i, v in enumerate((len(words), a, w, c)):
            run.set_arg(2 + i, v)
        c.sync(TO, 64, 0)
        run.t0 = time.perf_counter()
        run.start()
        return run

    def _wait_batch(self, run, tag, c, nbytes):
        r = run.r.wait()
        dt = time.perf_counter() - run.t0
        self.dev_t += dt
        self.by_op[tag] = self.by_op.get(tag, 0.0) + dt
        if "COMPLETED" not in str(r):
            raise RuntimeError(f"fused prefill {tag}: {r}")
        if nbytes:
            c.sync(FROM, nbytes, 0)

    def experts(self, h, top_i, top_v, j, dn_off, gu, dn, parts=4, queued=None):
        """The routed experts' weighted sum of layer j (hold_experts), as
        FastFlowLM's prefill: per expert, busiest first, blocks of up to
        4 x 16 x RS_MG rows (core row ty taking rows 16 mg ty .. 16 mg
        (ty + 1)), all of them in one gate | up run whose GLU drain writes the
        down's A (device.RS_GLU; the gate | up weights laid out as rs_glu
        takes them, prefill.py) and one down run reading it (txn_batch), the
        blocks by mg, largest first. The blocks go in `parts` parts, so the
        host's tiling and scatter of one overlap the device's runs on the
        others. dn_off: the down weights' bytes into an expert. queued(), if
        given, runs once every run is queued, before the waits for the down
        runs (a caller's own device work then queues behind them)."""
        hr, tg = D.HR, D.RS_TG
        cap = hr * tg * D.RS_MG
        blocks = []
        # each expert's (row, slot)s in row-major order: one stable sort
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
                mg = -(-t // (hr * tg))
                blocks.append((mg, int(e), rows[r0 : r0 + cap], wt[r0 : r0 + cap]))
        wl = self.layer_wbo(j)
        npd = D.rs_npad(dn[1], self.cfg)
        rd = npd // D.rs_nr(self.cfg)
        ksg, ksd = gu[0] // D.TK, dn[0] // D.TK
        assert gu[1] == 2 * dn[0], (gu, dn)
        # bytes per mg unit: the gate | up's A, the down's A (RS_GLU's), its C
        unit = dict(
            ga=hr * ksg * D.RS_AT,
            da=hr * ksd * 4 * D.RS_SLOT,
            dc=self.cfg.gnc * rd * hr * tg * D.TN * 2,
        )

        def groups(bl, order, mgs, off, k, nn, form, woff):
            """per mg, largest first: (batch, [A, weights, C] offsets)"""
            out_ = []
            for mg in sorted(set(mgs.tolist()), reverse=True):
                idx = np.nonzero(mgs == mg)[0]
                es = np.array([bl[order[i]][1] for i in idx], np.int64)
                o = np.stack([off[0][idx], es * self.we_bytes + woff, off[1][idx]], 1)
                out_.append((self._batch(k, nn, mg, form), o))
            return out_

        state = []
        for p, bl in enumerate(blocks[i::parts] for i in range(parts)):
            if not bl:
                continue
            order = sorted(range(len(bl)), key=lambda i: -bl[i][0])
            mgs = np.array([bl[i][0] for i in order], np.int64)
            o = {u: np.concatenate([[0], np.cumsum(mgs * b)]) for u, b in unit.items()}
            ga = self._bo(("gu_a", p), int(o["ga"][-1]), 0)
            da = self._bo(("dn_a", p), int(o["da"][-1]), 0)
            dc = self._bo(("dn_c", p), int(o["dc"][-1]), 2)
            m = np.frombuffer(ga.map(), np.uint8, count=int(o["ga"][-1]))
            jobs = []
            for i, b in enumerate(order):
                mg, _, rows, _ = bl[b]
                av = m[o["ga"][i] : o["ga"][i + 1]].reshape(hr, ksg, mg, D.RS_AT)
                per = tg * mg
                for ty in range(hr):
                    r = rows[ty * per : (ty + 1) * per]
                    if len(r):
                        jobs.append((r, av[ty].transpose(1, 0, 2)))
            H.tile_a_rows_n(h, jobs, tg, D.TK)
            ga.sync(TO, int(o["ga"][-1]), 0)
            g = groups(bl, order, mgs, (o["ga"], o["da"]), *gu, D.RS_GLU, 0)
            run = self._start_batch(("gu", p), g, ga, wl, da)
            state.append(dict(bl=bl, order=order, mgs=mgs, o=o, da=da, dc=dc, gu=run))
        for p, s in enumerate(state):
            # the down as soon as its gate | up is through
            self._wait_batch(s["gu"], "egu", s["da"], 0)
            o = s["o"]
            g = groups(s["bl"], s["order"], s["mgs"], (o["da"], o["dc"]), *dn,
                       D.RS_GLU_A, dn_off)  # fmt: skip
            s["dn"] = self._start_batch(("dn", p), g, s["da"], wl, s["dc"])
        if queued is not None:
            queued()
        # made while the device runs: fresh pages cost a zero fill
        out = np.zeros((h.shape[0], dn[1]), np.float32)
        for p, s in enumerate(state):
            bl, order, o, c = s["bl"], s["order"], s["o"], s["dc"]
            nb = int(o["dc"][-1])
            self._wait_batch(s["dn"], "edn", c, nb)
            cm = np.frombuffer(c.map(), bfloat16, count=nb // 2)
            jobs = [
                (int(o["dc"][i]) // 2, bl[b][0], bl[b][2], bl[b][3])
                for i, b in enumerate(order)
            ]
            H.rs_scatter_n(out, cm, self.cfg.gnc, rd, jobs, dn[1])
        return out

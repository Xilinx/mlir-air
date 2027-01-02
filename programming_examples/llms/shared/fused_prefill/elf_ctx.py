# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""A model's prefill devices in one full ELF on one hw_context.

aircc builds every device of the prefill into one ELF: a device several funcs
drive gets cfg_<dev> (configure it, keep the configuration), td_<dev> (tear
the kept configuration down) and run_<func> (run the func on the kept
configuration) beside each func's own sequence (airrt-to-npu), and the ELF has a
reconfig_init entry that loads the control overlay. ElfCtx dispatches them:
a func's run configures its device first only when the array holds another
(td_<current>, then cfg_<device>, before the run), so a device's funcs run
back to back on one configuration.

Three rules keep the array's state what the sequences expect (a teardown of
a configuration the array no longer holds hangs):
  - reconfig_init only when nothing of ours is resident;
  - the array keeps nothing across an idle context or another context's
    dispatch, and opening another hw_context is enough to lose it: park()
    tears the resident device down before either, and the next run starts
    from reconfig_init;
  - a sequence that configures devices of its own and ends torn down (attn_o's
    layer) runs after free().

ElfCtx also stands in for engine.Ctx (bo / insts / run), so the Engine's
dispatch code runs on it unchanged: an op's "insts" are its sequence name and
run-time scalars (Prog), which a run writes into its scratchpad with the
rules aircc writes beside the ELF.
"""

import json
import time
from pathlib import Path

import numpy as np
import pyxrt as xrt

TO = xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE


class Prog:
    """An op's insts on an ElfCtx: its func's name and run-time scalars."""

    size = 1

    def __init__(self, name, args):
        self.name, self.args = name, tuple(int(a) for a in args)

    def __len__(self):
        return 1


class _Insts:
    """The insts buffer of a run: its Prog, replaced in place (the Engine
    rewrites an attention run's insts for each chunk)."""

    size = 1

    def __init__(self, prog):
        self.prog = prog

    def __setitem__(self, key, prog):
        self.prog = prog

    def sync(self, *args):
        pass


class _Run:
    """engine._Run on an ElfCtx: run_<func>, its device configured first, its
    scratchpad written when its scalars change."""

    def __init__(self, ctx, insts, bos):
        self.ctx, self.insts, self.bos = ctx, insts, list(bos)
        self.r, self.x, self.last = self, None, None

    def set_arg(self, i, v):
        self.bos[i - 3] = v  # engine numbering: opcode, insts, count, BOs
        if self.x is not None:
            self.x.set_arg(i - 3, v)

    def start(self):
        c, p = self.ctx, self.insts.prog
        name = f"run_{p.name}"
        c.use(c.device[p.name], self.bos)
        if self.x is None:
            self.x = xrt.run(c.kernel(name))
            for i in range(c.nbo[p.name]):
                self.x.set_arg(i, self.bos[i])
            self.last = None
        if self.last != p.args:
            c.scratch(self.x, name, [0] * c.nbo[p.name] + list(p.args))
            self.last = p.args
        self.x.start()

    def wait(self, *args):
        return self.x.wait(*args)


class ElfCtx:
    """The ELF in elf_dir (build.build_elf): elf.json names its file, the
    device of each func, and the buffer arguments of each of its main
    sequences (the funcs', cfg_<device>'s)."""

    def __init__(self, dev, elf_dir):
        from aie.utils.hostruntime.parameter_scratchpad import ParameterScratchpad
        from air.backend.xrt import _HostSide

        self.dev, self.dir = dev, Path(elf_dir)
        man = json.loads((self.dir / "elf.json").read_text())
        self.path = str(self.dir / man["elf"])
        self.device = man["device"]  # func -> its device
        self.nbo = man["buffers"]  # main sequence -> its buffer arguments
        self.params = str(self.dir / "params.txt")
        self.rules = _HostSide(str(self.dir / "host")).rules(self.params)
        self._scratchpad = ParameterScratchpad
        self._ctx, self.k, self.enc = None, {}, {}
        self.cur, self.need_init = None, True
        self.dummy = []
        self.switches = (
            []
        )  # the last switch's runs (use), checked by the next use, park or free
        self.runs = []  # the Engine's prepared runs (_Run)
        self.by_op = {}

    # ---- engine.Ctx ----

    def open(self):
        pass

    def close(self):
        """Nothing resident and the hw_context released, so the decode runs
        with no other context open; the next use reopens it."""
        self.park()
        for r in self.runs:
            r.x = None
        self.k.clear()
        self._ctx = None

    def bo(self, nbytes, arg=None):
        return xrt.ext.bo(self.dev, max(int(nbytes), 4096))

    def insts(self, prog):
        i = _Insts(prog)
        return i, i

    def run(self, insts, n, bos):
        r = _Run(self, insts, bos)
        self.runs.append(r)
        return r

    # ---- kernels ----

    @property
    def ctx(self):
        """The hw_context, opened on first use."""
        if self._ctx is None:
            self._ctx = xrt.hw_context(self.dev, xrt.elf(self.path))
        return self._ctx

    def kernel(self, name):
        """main:<name>; its scratchpad's encoding on first use."""
        if name not in self.k:
            self.k[name] = xrt.ext.kernel(self.ctx, f"main:{name}")
            enc = None
            try:
                ps = self._scratchpad(self.params, f"main:{name}")
            except (KeyError, ValueError, RuntimeError):
                ps = None  # a sequence without parameters
            if ps is not None:
                rs = [
                    (ps.slot(n).index, ps.slot(n).shift, a, sc, ad, pre, div)
                    for n, a, sc, ad, pre, div in self.rules
                    if n in ps.names
                ]
                if rs:
                    enc = tuple(np.array(c, np.int64) for c in zip(*rs))
                    enc += (ps.table.size,)
            self.enc[name] = enc
        return self.k[name]

    def scratch(self, run, name, args):
        """run's scratchpad from its sequence's arguments by index (buffers as
        0). A parameter of the device's cores can name an argument this
        sequence lacks: its cores are not driven here, so it reads 0."""
        enc = self.enc[name]
        if enc is None:
            return
        idx, shift, arg, scale, addend, pre, div, nw = enc
        a = np.zeros(max(len(args), int(arg.max()) + 1), np.int64)
        a[: len(args)] = args
        words = ((scale * ((a[arg] + pre) // div) + addend) << shift) & 0xFFFFFFFF
        sp = run.get_ctrl_scratchpad_bo()
        table = np.frombuffer(sp.map(), np.uint32, count=nw)
        table[:] = 0
        table[idx] = words.astype(np.uint32)
        sp.sync(TO)

    def _start(self, name, bos=()):
        r = xrt.run(self.kernel(name))
        n = self.nbo.get(name, 0)
        while len(self.dummy) < n:
            self.dummy.append(self.bo(4096))
        for i in range(n):
            r.set_arg(i, bos[i] if i < len(bos) else self.dummy[i])
        r.start()
        return r

    def run_now(self, name, bos, scalars):
        """Start main:<name> (a run_ sequence, its device configured by the
        caller's use()) on bos, its scalars in its scratchpad."""
        r = xrt.run(self.kernel(name))
        for i, bo in enumerate(bos):
            r.set_arg(i, bo)
        self.scratch(r, name, [0] * len(bos) + list(scalars))
        r.start()
        return r

    @staticmethod
    def _wait(runs, what):
        for r in runs:
            st = r.wait(20000)
            if "COMPLETED" not in str(st):
                raise RuntimeError(f"{what}: {st}")

    # ---- the array's configuration ----

    def use(self, device, bos=(), again=False):
        """device configured and kept, unless it already is (with again,
        configured afresh even so: a device whose runs write the buffer
        descriptors of its memtile chains, which run on after its run ends,
        cannot run twice on one configuration). The switch is queued, not
        waited for: the context runs its runs in order, so the caller's runs
        start after it. The previous switch is checked first, so no more than
        one switch's runs are ever outstanding."""
        if self.cur == device and not again:
            return
        t0 = time.perf_counter()
        self._settle()
        if self.need_init:
            self.switches.append(self._start("reconfig_init"))
        elif self.cur is not None:
            self.switches.append(self._start(f"td_{self.cur}"))
        self.switches.append(self._start(f"cfg_{device}", bos))
        self.cur, self.need_init = device, False
        self.by_op["switch"] = self.by_op.get("switch", 0.0) + time.perf_counter() - t0

    def _settle(self):
        """The queued switches ended, each checked."""
        runs, self.switches = self.switches, []
        self._wait(runs, "switch")

    def park(self):
        """Nothing resident, before the context idles or another context
        opens or runs; the next use starts from reconfig_init."""
        if self.cur is not None and self._ctx is not None:
            self.switches.append(self._start(f"td_{self.cur}"))
        self._settle()
        self.cur, self.need_init = None, True

    def free(self):
        """The array as reconfig_init leaves it, for a sequence that configures
        devices of its own and ends torn down."""
        if self.need_init:
            self.switches.append(self._start("reconfig_init"))
        elif self.cur is not None:
            self.switches.append(self._start(f"td_{self.cur}"))
        self._settle()
        self.cur, self.need_init = None, False

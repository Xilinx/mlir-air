# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""A MoE layer's routed experts on the Q4_K experts kernel (shared/builders/moe_experts_q4k.py): each expert's rows
in jobs of ROWS, JOBS jobs per dispatch, the weights straight from the fused prefill's copy of the layer's experts
(its WE buffer, bound as a sub-buffer: the kernel's context shares the engine's device). The host gathers the rows
into the kernel's packed bfp16 A (hostops.tile_a_rows_n) and adds the weighted outputs back
(hostops.scatter_add_rows_n); a dispatch's host work overlaps the previous dispatch.

The kernel is compiled when the model loads, in a directory that hashes its shapes and the sources it is built from.
"""

import hashlib
import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

from . import hostops as H
from ..infra.cache import bfp16_sources_digest
from .layer import _cwd

ROWS, JOBS = 256, 16  # rows per job, jobs per dispatch

_LLMS = Path(__file__).resolve().parents[2]
if str(_LLMS / "llama32_1b") not in sys.path:
    sys.path.insert(0, str(_LLMS / "llama32_1b"))


class ExpertsQ4K:
    """The routed experts of layers with d-wide rows and intermediate size inter, `slots` experts per layer, each
    `stride` column-block groups apart in the layer's WE part; device: the engine's pyxrt device.
    """

    def __init__(self, cache_dir, device, d, inter, slots, stride):
        import pyxrt as xrt
        from air.backend.xrt import XRTBackend
        from llama32_1b_prefill import _bfp16_backend
        from air_examples.llms.shared.builders import moe_experts_q4k as X
        from air_examples.llms.shared.builders.bfp16_parts import kernel_objects

        self.d = d
        self.sh = sh = X.Shapes(JOBS, d, inter, slots, ROWS, stride)
        key = repr((d, inter, slots, stride, ROWS, JOBS))
        digest = hashlib.sha256((key + bfp16_sources_digest()).encode()).hexdigest()
        self.dir = Path(cache_dir).resolve() / f"experts_q4k_{digest[:16]}"
        self.dir.mkdir(parents=True, exist_ok=True)
        with _cwd(self.dir):
            kernel_objects(d, sh.tiles, q4k=True)
            mod = X.build_moe_experts_q4k(JOBS, d, inter, slots, ROWS, stride)
            self.backend = XRTBackend(**_bfp16_backend("experts"), device=device)
            art = self.backend.compile(
                mod
            )  # the compile cache keeps an unchanged build
            self.backend.load(art)
        self.art, self.host = art, art.host
        self.params = str(self.dir / "params.txt")
        g, dn = sh.gu, sh.d
        self.a_shape = (JOBS * ROWS // 64, g.kt, g.a_strip)
        nb = lambda *s: int(np.prod(s))  # noqa: E731
        self.bo_a = [xrt.ext.bo(device, nb(*self.a_shape)) for _ in range(2)]
        self.bo_ps = xrt.ext.bo(device, nb(JOBS * ROWS // 64, dn.kt, dn.a_strip))
        self.bo_out = [xrt.ext.bo(device, JOBS * ROWS * d * 2) for _ in range(2)]
        self.am = [
            np.frombuffer(b.map(), np.uint8).reshape(self.a_shape) for b in self.bo_a
        ]
        self.om = [
            np.frombuffer(b.map(), bfloat16).reshape(JOBS, ROWS, d) for b in self.bo_out
        ]
        self.runs = [None, None]

    def suspend(self):
        """Release the kernel's hardware context (the next run reloads it)."""
        self.backend.unload()

    def _start(self, slot, we, jobs):
        """Dispatch `jobs` [(expert, ...)] (at most JOBS; the rest of the slots repeat the last) in buffer slot
        `slot` on we (the layer's WE part, a pyxrt buffer)."""
        import pyxrt as xrt
        from aie.utils.hostruntime.xrtruntime.parameter_scratchpad import (
            ParameterScratchpad,
        )

        run = xrt.run(self.backend.kernel)
        for i, bo in enumerate((self.bo_a[slot], we, self.bo_ps, self.bo_out[slot])):
            run.set_arg(i, bo)
        es = [int(j[0]) for j in jobs]
        es += [es[-1]] * (JOBS - len(es))
        scalars = {4 + i: e for i, e in enumerate(es)}
        p = ParameterScratchpad(run, self.params)
        for name, value in self.host.parameters(self.params, scalars):
            p.write(name, np.int32(value))
        p.sync()
        run.start()
        return run

    def run(self, we, h, top_i, top_v):
        """The experts' weighted sum of h (float32 [n, d], the normed rows) on we (the layer's experts, a pyxrt
        buffer): row r's experts top_i[r] with weights top_v[r]. Each expert's rows, the busiest experts first, in
        jobs of at most ROWS."""
        import pyxrt as xrt
        from air.backend.xrt import _check_run_state

        # suspended: reload, in the build directory (the artifact's paths are relative to it)
        if self.backend.kernel is None:
            with _cwd(self.dir):
                self.backend.load(self.art)
        TO = xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE
        FROM = xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE
        zero = np.zeros(self.d, np.float32)
        out = np.zeros((h.shape[0], self.d), np.float32)
        jobs = experts_jobs(top_i, top_v, self.sh.NE)
        groups = [jobs[i : i + JOBS] for i in range(0, len(jobs), JOBS)]
        pend = None  # (slot, run, group) of the dispatch in flight

        def finish(slot, run, grp):
            _check_run_state(run.wait2())
            self.bo_out[slot].sync(FROM)
            H.scatter_add_rows_n(
                out,
                [(self.om[slot][i, : len(r)], r, w) for i, (_, r, w) in enumerate(grp)],
                zero,
                self.d,
            )

        for gi, grp in enumerate(groups):
            slot = gi % 2
            am = self.am[slot].reshape(JOBS, ROWS // 64, *self.a_shape[1:])
            H.tile_a_rows_n(h, [(r, am[i]) for i, (_, r, _) in enumerate(grp)], 64, 128)
            self.bo_a[slot].sync(TO)
            run = self._start(slot, we, grp)
            if pend is not None:
                finish(*pend)
            pend = (slot, run, grp)
        if pend is not None:
            finish(*pend)
        return out


def experts_jobs(top_i, top_v, slots):
    """[(expert, rows, weights)] of the routing top_i / top_v [n, k] (expert slots and their weights per row):
    each expert's rows in row order, in jobs of at most ROWS, the busiest experts first.
    """
    flat = top_i.ravel()
    counts = np.bincount(flat, minlength=slots)
    by_e = np.argsort(flat, kind="stable")
    first = np.concatenate([[0], np.cumsum(counts)])
    jobs = []
    for e in np.argsort(-counts, kind="stable"):
        if counts[e] == 0:
            break
        f = by_e[first[e] : first[e + 1]]
        rows, wt = f // top_i.shape[1], top_v.ravel()[f]
        for r0 in range(0, len(rows), ROWS):
            jobs.append((e, rows[r0 : r0 + ROWS], wt[r0 : r0 + ROWS]))
    return jobs

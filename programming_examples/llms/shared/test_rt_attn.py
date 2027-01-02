# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""rt_attn's run-time attention builds (flash_attn_bfp16's nlx) on the NPU against the fixed kernels of the same
rows, byte for byte: a continuation's halves take the run-time builds, which must give the output a prompt from its
first row gets. Muse Glimmer's shape (32 q heads, 2 kv heads, head dim 128, window 2048) on tensors of 8192 rows:
causal halves whose keys stream through the memtile (past the held keys), from an even and an odd q pass and with
its keys rounded up to whole windows, one
whose keys are held, and windowed halves, which load only their window's keys. Every row of pa outside the half
must stay as it was. Then one build in a prefill ELF (elf_ctx.ElfCtx), run twice in a row as a block's two halves
may be: its runs write its memtile chains' buffer descriptors, so the second needs its device configured afresh.
"""

import os
import sys
import time
import types
from pathlib import Path

import numpy as np

# programming_examples/ is reached as the air_examples package, never put on sys.path
sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(Path(__file__).resolve().parents[2])
]

from air_examples.llms.shared.fused_prefill import rt_attn as FA  # noqa: E402
from air_examples.llms.shared.fused_prefill.rt_models import RtDesc  # noqa: E402

ROWS = 8192
DESC = RtDesc(6656, 128, 32, 2, 19968, 1, q_gate=True, window=2048, max_len=ROWS)
CASES = {  # name: (first row, end row, windowed)
    "stream": (6144, 8192, False),
    "stream_odd": (6400, 8192, False),
    # KC (30 blocks) rounded up to whole windows (32)
    "stream_round": (5632, 7680, False),
    "held": (4096, 6144, False),
    "window": (6144, 8192, True),
    "window_last": (7936, 8192, True),
}


def packed(n, lib):
    """qp, kvp of random q, k, v of n rows on tensors of ROWS rows (rt_hostops.c qkv_post_fa)."""
    from ml_dtypes import bfloat16

    nq, nkv, dh = DESC.heads, DESC.kv_heads, DESC.dh
    rng = np.random.default_rng(1)
    qkv = rng.standard_normal((n, (nq + 2 * nkv) * dh)).astype(np.float32)
    w = qkv.shape[1]
    op, nb = 64 * dh * 9 // 8, ROWS // 64
    qp = np.zeros(nq * nb * op, np.uint8)
    kvp = np.zeros(nkv * nb * 2 * op, np.uint8)
    slots = FA.q_slots(DESC)
    qslot = None if slots is None else np.ascontiguousarray(slots, np.int32)
    ch, pan = 128, 112
    npan = -(-w // pan)
    for r0 in range(0, n, ch):
        t = min(ch, n - r0)
        acc = np.zeros((npan, ch, pan), np.float32)
        blk = np.zeros((t, npan * pan), np.float32)
        blk[:, :w] = qkv[r0 : r0 + t]
        acc[:, :t] = blk.reshape(t, npan, pan).transpose(1, 0, 2)
        qg = np.zeros((t, w), bfloat16)
        kb = np.empty((t, nkv * dh), bfloat16)
        vb = np.empty((t, nkv * dh), bfloat16)
        lib.qkv_post_fa(
            acc.ctypes.data, None, 0, ch, 0, r0, t, w, nq, nkv, dh, nq * dh, None, None, None, 0, 1e-6,
            None, None, 0, float(np.log2(np.e) / np.sqrt(dh)), None if qslot is None else qslot.ctypes.data,
            None, 0, nb, qp.ctypes.data, kvp.ctypes.data, qg.ctypes.data, w, kb.ctypes.data, vb.ctypes.data,
        )  # fmt: skip
    return qp, kvp


def fixed_kernel(s, e, windowed):
    """The fixed kernel (rt_attn.kernel's tuple) of the queries of rows [s, e), whatever rt_attn picks."""
    w = DESC.window if windowed and e > DESC.window else None
    return (e, w, s, e, ROWS)


def run(dev, v, s, qp, kvp, out):
    """Kernel v's pa (every row, from a pa of 0xA5 bytes) and its device time in ms."""
    import pyxrt as xrt

    path = out / f"{FA.name(*v)}.elf"
    pa_size = ROWS * DESC.heads * DESC.dh * 9 // 8
    bos = [xrt.ext.bo(dev, n) for n in (qp.size, kvp.size, pa_size)]
    for b, a in zip(bos, (qp, kvp, np.full(pa_size, 0xA5, np.uint8))):
        np.frombuffer(b.map(), np.uint8, count=a.size)[:] = a
        b.sync(FA.TO)
    if v[0] == "rt":
        k = FA._RtKernel(dev, path, DESC, v)
        r = k.run(s // 256, bos)
    else:
        hc = xrt.hw_context(dev, xrt.elf(str(path)))
        kern = xrt.ext.kernel(hc, path.with_suffix(".kernel").read_text())
        r = xrt.run(kern)
        for i, b in enumerate(bos):
            r.set_arg(i, b)
    t0 = time.perf_counter()
    r.start()
    st = FA.poll(r)
    dt = (time.perf_counter() - t0) * 1e3
    assert "COMPLETED" in st, f"{FA.name(*v)} ended in {st}"
    bos[2].sync(FA.FROM)
    return np.frombuffer(bos[2].map(), np.uint8, count=pa_size).copy(), dt


def elf_twice(dev, v, other, s, qp, kvp, out):
    """Build v's pa from two runs in a row of its func in a prefill ELF that also holds build `other` (ElfCtx,
    configured afresh for each, as FaAttn runs it); every row of each."""
    import pyxrt as xrt

    from air_examples.llms.shared.builders.flash_attn_bfp16 import (
        rt_window,
        runtime_args,
    )
    from air_examples.llms.shared.fused_prefill.build import build_elf
    from air_examples.llms.shared.fused_prefill.elf_ctx import ElfCtx

    texts, objs = FA.elf_texts(out / "elf_src", DESC, [v, other])
    build_elf(out / "elf", texts, objs, {"omit_pingpong": "L2"})
    ec = ElfCtx(dev, out / "elf")
    pa_size = ROWS * DESC.heads * DESC.dh * 9 // 8
    bos = [xrt.ext.bo(dev, n) for n in (qp.size, kvp.size, pa_size)]
    for b, a in zip(bos, (qp, kvp)):
        np.frombuffer(b.map(), np.uint8, count=a.size)[:] = a
        b.sync(FA.TO)
    f, outs = FA.elf_name(v), []
    for _ in range(2):
        np.frombuffer(bos[2].map(), np.uint8, count=pa_size)[:] = 0xA5
        bos[2].sync(FA.TO)
        ec.use(ec.device[f], bos, again=True)
        args = runtime_args(s // 256, v[1], v[2], rt_window(v[3], DESC.dh))
        st = FA.poll(ec.run_now(f"run_{f}", bos, args))
        assert "COMPLETED" in st, f"{f} (ELF) ended in {st}"
        bos[2].sync(FA.FROM)
        outs.append(np.frombuffer(bos[2].map(), np.uint8, count=pa_size).copy())
    ec.park()
    return outs


def main():
    import pyxrt as xrt

    from air_examples.llms.shared.fused_prefill.rt_host import host_lib

    out = Path("rt_attn_builds").resolve()
    out.mkdir(exist_ok=True)
    kernels = {
        nm: (fixed_kernel(s, e, w), FA.kernel(DESC, s, e, w, rt=True))
        for nm, (s, e, w) in CASES.items()
    }
    built = set()
    for fixed, rt in kernels.values():
        for v in (fixed, rt):
            if v not in built:
                FA.build(out, DESC, *v)
                built.add(v)
    lib = host_lib(out)
    dev = xrt.device(0)
    blk = DESC.heads * DESC.dh * 64 * 9 // 8  # pa bytes of 64 rows
    ok = True
    for nm, (s, e, w) in CASES.items():
        fixed, rt = kernels[nm]
        qp, kvp = packed(e, lib)
        want, tf = run(dev, fixed, s, qp, kvp, out)
        got, tr = run(dev, rt, s, qp, kvp, out)
        a, b = s // 64 * blk, e // 64 * blk
        same = np.array_equal(want[a:b], got[a:b])
        kept = bool(np.all(got[:a] == 0xA5) and np.all(got[b:] == 0xA5))
        ok &= same and kept and not np.all(want[a:b] == 0xA5)
        print(
            f"{nm}: {FA.name(*rt)} vs {FA.name(*fixed)}: "
            f"{'bit-identical' if same else 'DIFFERENT'}, other rows {'kept' if kept else 'WRITTEN'} "
            f"({tr:.2f} vs {tf:.2f} ms) {'PASS' if same and kept else 'FAIL'}",
            flush=True,
        )
    # the held case's build twice in a prefill ELF
    s, e, w = CASES["held"]
    fixed, rt = kernels["held"]
    qp, kvp = packed(e, lib)
    want, _ = run(dev, fixed, s, qp, kvp, out)
    a, b = s // 64 * blk, e // 64 * blk
    runs = elf_twice(dev, rt, kernels["window"][1], s, qp, kvp, out)
    same = all(np.array_equal(want[a:b], got[a:b]) for got in runs)
    ok &= same
    print(
        f"elf_twice: {FA.name(*rt)} twice in a prefill ELF: {'bit-identical' if same else 'DIFFERENT'} "
        f"{'PASS' if same else 'FAIL'}",
        flush=True,
    )
    print("PASS!" if ok else "FAIL!")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

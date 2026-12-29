# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Host chains past a memtile's limits: more BDs than it holds active at once,
# and more runs than one push repeats.
#
# Each of LAYERS trips of the segment's loop fills two L2 buffers once and sends
# them R times ("held"), then fills and sends each buffer once, G * NQ times in
# all ("streamed"); a core copies every strip it gets back out. The buffers'
# transfers take their length (strips) from a run-time scalar, so their memtile
# channels are host chains. The fills of a trip read different numbers of times
# are one BD each: G * NQ + 2 of them. Past 24 the chain is cut into segments
# the host runs in turn; a send chain that runs more than 256 times holds copies
# of its BDs and runs in one push. In the third case every trip puts its own
# input and gets its own output (per-trip DDR transfers, more than a shim
# channel's task queue holds): the host runs each trip's later segments among
# them, before the first wait that needs the trip.

import argparse
import os
import tempfile

import filelock
import numpy as np

from air import api as air
from air.api.types import i8, i32
from air.backend.xrt import XRTBackend

S = 1024  # bytes a core takes per get
NS = 4  # strips of a buffer
NH = 2  # buffers


def build_module(layers, R, G, NQ, per_trip=False):
    n_in = NH * NS * S + G * NQ * NS * S
    n_out = R * NH * NS * S + G * NQ * NS * S
    A = air.tensor([layers * n_in], i8, name="A")
    B = air.tensor([layers * n_out], i8, name="B")
    N = air.tensor([], i32, name="N")
    l3l2 = air.channel("L3L2")
    l2l1 = air.channel("L2L1")
    out = air.channel("Out")

    with air.launch([range(1)], name="segments") as launch:

        @launch.body
        def _(gl):
            n = air.rtp(N.value)
            with air.segment(name="seg", params=[n]) as seg:

                @seg.body
                def _():
                    buf = [
                        air.alloc([NS, S], i8, scope=seg.private()) for _ in range(NH)
                    ]
                    ext = {"extent": n.as_index()}

                    def trip():
                        for u in range(NH):
                            l3l2.get(buf[u], **ext)
                        for _r in air.sequential(R):
                            for u in range(NH):
                                l2l1.put(buf[u], **ext)
                        for _g in air.sequential(G):
                            for _q in air.sequential(0, NQ, NH):
                                for u in range(NH):
                                    l3l2.get(buf[u], **ext)
                                    l2l1.put(buf[u], **ext)

                    if per_trip:
                        for l in range(layers):
                            l3l2.put(A[l * n_in : (l + 1) * n_in])
                            out.get(B[l * n_out : (l + 1) * n_out])
                            trip()
                    else:
                        for _l in air.sequential(layers):
                            trip()
                    if not per_trip:
                        l3l2.put(A)
                    with air.herd([range(1)], name="h", shape=(1,)) as h:

                        @h.body
                        def _(tx):
                            for _i in air.sequential(layers * n_out // S):
                                tin = air.alloc([S], i8, scope=h.private())
                                tout = air.alloc([S], i8, scope=h.private())
                                l2l1.get(tin)
                                tout[:] = tin[:]
                                out.put(tout)

                    if not per_trip:
                        out.get(B)

    return launch.build(target="npu2"), n_in, n_out


def expected(A, layers, R, n_in):
    held = NH * NS * S
    parts = []
    for l in range(layers):
        x = A[l * n_in : (l + 1) * n_in]
        parts += [x[:held]] * R + [x[held:]]
    return np.concatenate(parts)


# (name, layers, R, G, NQ, per-trip DDR transfers): 26 fills a trip
# (segments); a send chain of 6 * (40 + 4) = 264 runs (copies); 26 fills a
# trip with each trip's own DDR transfers, 6 trips
CASES = [
    ("segments", 2, 3, 4, 6, False),
    ("copies", 6, 40, 2, 4, False),
    ("per_trip", 6, 3, 4, 6, True),
]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="run.py")
    parser.add_argument("-p", "--print-module-only", action="store_true")
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()

    ok = True
    for name, layers, R, G, NQ, per_trip in CASES:
        module, n_in, n_out = build_module(layers, R, G, NQ, per_trip)
        if args.print_module_only:
            print(module)
            continue
        backend = XRTBackend(
            output_format="xclbin",
            instance_name="segments",
            emit_txn_cpp=True,
            omit_while_true_loop=False,
            omit_pingpong="L2",
        )
        art = backend.compile(module)
        if args.compile_only:
            print(f"{name}: compiled")
            continue
        A = np.random.default_rng(0).integers(-128, 128, layers * n_in, dtype=np.int8)
        with filelock.FileLock(os.path.join(tempfile.gettempdir(), "npu.lock")):
            run = backend.load(art)
            got = np.asarray(run(A, np.zeros(layers * n_out, np.int8), NS)[1]).view(
                np.int8
            )
            backend.unload()
        good = np.array_equal(got, expected(A, layers, R, n_in))
        ok &= good
        print(f"{name}: {'ok' if good else 'MISMATCH'}")
    if not args.print_module_only:
        print("PASS!" if ok else "failed.")
        exit(0 if ok else -1)

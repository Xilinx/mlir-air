# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# A memtile channel whose transfers have a run-time length, in a loop of the
# segment: a host chain.
#
# Each of TRIPS trips of the segment's loop fills an L2 buffer with the first L
# of NB blocks and sends them on; the core adds the trip to every word. L is a
# run-time scalar. The memtile's channels repeat a chain every dispatch, so the
# host writes the whole chain, each BD's length from L, and starts it at the
# start of the dispatch; the dispatch waits for it at its end.

import argparse
import os
import tempfile

import filelock
import numpy as np

from air import api as air
from air.api.types import i32
from air.backend.xrt import XRTBackend

NB, BLK, TRIPS = 8, 256, 2


def build_module():
    KV = air.tensor([NB, BLK], i32)
    Y = air.tensor([TRIPS, NB, BLK], i32)
    L = air.tensor([], i32, name="L")
    kv_in = air.channel("KvIn")
    kv_out = air.channel("KvOut")
    yout = air.channel("YOut")

    with air.launch(name="host_chain_l2", repeat=1) as launch:

        @launch.body
        def _(w):
            n = air.rtp(L.value)
            with air.segment(name="seg", params=[n]) as seg:

                @seg.body
                def _():
                    kv = air.alloc([NB, BLK], i32, scope=seg.private())
                    for _t in air.sequential(0, TRIPS):
                        kv_in.put(KV[:, :], extent=n.as_index())
                        kv_in.get(kv, extent=n.as_index())
                        kv_out.put(kv, extent=n.as_index())

                    with air.herd([range(1)], name="fwd", shape=(1,), params=[n]) as f:

                        @f.body
                        def _(tx):
                            blk = air.alloc([BLK], i32, scope=f.private())
                            o = air.alloc([BLK], i32, scope=f.private())
                            for t in air.sequential(0, TRIPS):
                                for _b in air.sequential(0, n.as_index()):
                                    kv_out.get(blk)
                                    o[:] = blk[:] + t
                                    yout.put(o)

            Yb = Y.reshape([TRIPS * NB, BLK])
            for t in range(TRIPS):
                yout.get(Yb[t * NB : (t + 1) * NB, :], extent=L)

    return launch.build(target="npu2")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="run.py")
    parser.add_argument("-p", "--print-module-only", action="store_true")
    parser.add_argument("--L", type=str, default="3,1,8,5")
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()

    mlir_module = build_module()
    if args.print_module_only:
        print(mlir_module)
        exit(0)

    kv = (np.arange(NB)[:, None] * 1000 + np.arange(BLK)[None, :] + 1).astype(np.int32)
    backend = XRTBackend(
        output_format="xclbin",
        instance_name="host_chain_l2",
        emit_txn_cpp=True,
        omit_pingpong="L2",
    )
    art = backend.compile(mlir_module)
    if args.compile_only:
        print("compiled")
        exit(0)
    with filelock.FileLock(os.path.join(tempfile.gettempdir(), "npu.lock")):
        run = backend.load(art)
        ok = True
        for L in [int(v) for v in args.L.split(",")]:
            y = run(kv, np.zeros((TRIPS, NB, BLK), np.int32), L)[1].reshape(
                TRIPS, NB, BLK
            )
            want = np.zeros((TRIPS, NB, BLK), np.int32)
            for t in range(TRIPS):
                want[t, :L] = kv[:L] + t
            good = np.array_equal(y, want)
            ok &= good
            print(f"L={L}: {'ok' if good else 'MISMATCH'}")
        backend.unload()
    print("PASS!" if ok else "failed.")
    exit(0 if ok else -1)

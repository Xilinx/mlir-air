# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Control-packet configuration (aircc --ctrl-pkt-configure) of a kernel of two
# launches, so two devices configured one after the other in one dispatch.
#
# The first launch feeds its core on two circuit-switched channels and the
# second on two packet-switched ones, from the same columns' shim MM2S
# channels: the control packets of each configuration share those channels
# with the inputs. y1 = x - r, then y = y1 + 2 * r = x + r. The kernel runs
# twice, so the second dispatch starts from the first one's teardown.

import numpy as np

from air import api as air
from air.api.types import i32
from air.backend.xrt import XRTBackend

N = 4096


def build():
    x = air.tensor([N], i32, name="x")
    r = air.tensor([N], i32, name="r")
    y1 = air.tensor([N], i32, name="y1")
    y = air.tensor([N], i32, name="y")
    with air.launch(name="ctrl_pkt_configure", target="npu2") as launch:

        def stage(a, b, out, scale, channel_type):
            ca = air.channel("A_" + out.name, channel_type=channel_type)
            cb = air.channel("B_" + out.name, channel_type=channel_type)
            co = air.channel("O_" + out.name)

            def body():
                ca.put(a)
                cb.put(b)
                with air.segment(name="s_" + out.name) as seg:

                    @seg.body
                    def _():
                        with air.herd([range(1), range(1)], name="h_" + out.name) as h:

                            @h.body
                            def _(tx, ty):
                                la = air.alloc([N], i32, scope=h.private())
                                lb = air.alloc([N], i32, scope=h.private())
                                lo = air.alloc([N], i32, scope=h.private())
                                ca.get(la)
                                cb.get(lb)
                                lo[:] = la[:] + lb[:] * scale
                                co.put(lo)

                co.get(out)

            return body

        launch.body(stage(x, r, y1, -1, None))
        launch.body(stage(y1, r, y, 2, "npu_dma_packet"))
    return launch.build()


if __name__ == "__main__":
    k = XRTBackend(
        target_device="npu2",
        omit_while_true_loop=False,
        output_format="elf",
        instance_name="ctrl_pkt_configure",
        ctrl_pkt_configure=True,
    ).compile_and_load(build())
    rng = np.random.default_rng(0)
    x = rng.integers(-(2**20), 2**20, N).astype(np.int32)
    r = rng.integers(-(2**20), 2**20, N).astype(np.int32)
    ok = True
    for run in range(2):
        out = k(x, r, np.zeros(N, np.int32), np.zeros(N, np.int32))
        ok &= np.array_equal(np.asarray(out[2]), x - r)
        ok &= np.array_equal(np.asarray(out[3]), x + r)
    print("PASS!" if ok else "failed.")
    exit(0 if ok else 1)

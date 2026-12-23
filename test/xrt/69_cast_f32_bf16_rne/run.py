# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# air.api f32 -> bf16 cast, in place on two views of one L1 byte buffer (an
# f32 accumulator cast to bf16 in its first half), and ops.fill of an f32
# buffer loaded with ones first, checked bit for bit against numpy's round to
# nearest even. A quarter of the inputs are exact ties, a quarter one below, a
# quarter one above. The herd leaves its rounding mode unset.

import numpy as np
from ml_dtypes import bfloat16
from air import api as air
from air.api import ops
from air.api.types import bf16, f32, i8
from air.backend.xrt import XRTBackend

N = 4096
x = air.tensor([N * 4], i8, name="x")
y = air.tensor([N * 2], i8, name="y")
w = air.tensor([N], f32, name="w")
z = air.tensor([N], f32, name="z")
with air.launch(name="rne", target="npu2") as launch:

    @launch.body
    def _():
        with air.herd([range(1), range(1)], name="h") as h:

            @h.body
            def _(tx, ty):
                buf = air.alloc([N * 4], i8, scope=h.private())
                acc = buf.view_as(f32, [N], vector=16)
                out = buf.view_as(bf16, [N], vector=32)
                zz = air.alloc([N], f32, scope=h.private(), vector=16)
                ops.load(zz, w[:])
                ops.fill(zz, 0.0)
                ops.store(zz, z[:])
                ops.load(buf, x[:])
                out[:] = ops.cast(acc[:], bf16)
                ops.store(buf[0 : N * 2], y[:])


rng = np.random.default_rng(0)
base = rng.standard_normal(N).astype(np.float32)
u = base.view(np.uint32).copy()
u[: N // 4] = (
    u[: N // 4] & 0xFFFF0000
) | 0x8000  # exact ties, both parities of the kept LSB
u[N // 4 : N // 2] = (u[N // 4 : N // 2] & 0xFFFF0000) | 0x7FFF  # just below a tie
u[N // 2 : 3 * N // 4] = (u[N // 2 : 3 * N // 4] & 0xFFFF0000) | 0x8001  # just above
xin = u.view(np.float32)
k = XRTBackend(target_device="npu2", omit_while_true_loop=False).compile_and_load(
    launch.build()
)
r = k(
    xin.view(np.int8),
    np.zeros(N * 2, np.int8),
    np.ones(N, np.float32),
    np.ones(N, np.float32),
)
got, zres = np.asarray(r[1]).view(np.uint16), np.asarray(r[3])
ref = xin.astype(bfloat16).view(np.uint16)
d = np.flatnonzero(got != ref)
print(f"mismatch vs RNE: {d.size} of {N}; fill zero: {np.all(zres == 0)}")
ok = d.size == 0 and np.all(zres == 0)
print("PASS!" if ok else "failed.")
exit(0 if ok else 1)

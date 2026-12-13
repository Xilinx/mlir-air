# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""4096-wide B16: four resident four-row owners, DMA normalized cache in DDR.

Residual/gamma/output buffers and arithmetic reuse the four-row B8 owner.
B16 adds a 512-word source buffer and, on the paired output writers, a
separate 512-word cascade receive buffer.
The former two cache cores become residual owners. Y scratch caches all
16 normalized rows; no normalization replay computation is introduced.
"""

from common import owner_ops


class B16Owners:
    def __init__(self, f, replay):
        self.f = f
        self.bf, self.fp, self.i32 = (
            f.BF16Type.get(),
            f.F32Type.get(),
            f.IntegerType.get_signless(32),
        )
        self.l1 = f.IntegerAttr.get(f.T.i32(), f.MemorySpace.L1)
        self.l2 = f.IntegerAttr.get(f.T.i32(), f.MemorySpace.L2)
        assert (
            f.K == 4096 and f.BATCH == 16 and f.NORMALIZATION_CACHE and f.XMT_PCOL == 4
        )

    def mem(self, n, space=None, dtype=None):
        return self.f.MemRefType.get(
            [n], dtype or self.bf, memory_space=space or self.l1
        )

    def ix(self, n):
        return self.f.arith.ConstantOp.create_index(n)

    def ci(self, n):
        return self.f.arith.ConstantOp(self.f.IntegerAttr.get(self.i32, n), None).result

    def gate(self, arm, body):
        f = self.f
        branch = f.IfOp(
            f.arith.cmpi(f.arith.CmpIPredicate.ne, arm, self.ci(0)), [], has_else=False
        )
        branch.operation.attributes["air.arm_select"] = f.UnitAttr.get()
        with f.InsertionPoint(branch.thenRegion.blocks[0]):
            body()
            f.yield_([])

    def emit(self, arm):
        f = self.f
        ix = self.ix
        ci = self.ci
        # Route the host stream through one L2 DMA endpoint, then broadcast
        # chunks on chip. The shim placer need not pack a four-way fanout.
        for _ in f.for_(ix(0), ix(2), ix(1)):
            source = f.AllocOp(self.mem(2048, self.l2), [], [])
            source.operation.attributes["air.memtile_col"] = f.IntegerAttr.get(
                self.i32, 3
            )
            f.ChannelGet("owner_source_host", source)
            f.ChannelPut("owner_source_all", source, indices=[ix(0), ix(0)])
            f.DeallocOp(source)
            f.yield_([])

        # The existing projection packet order is converted to [token,512]
        # before the two independent four-row writes. One staging allocation
        # cannot alias either core's live normalization output.
        def updates():
            for _ in f.for_(ix(0), ix(f.I2P[1] + f.I2P[3]), ix(1)):
                buf = f.AllocOp(self.mem(16 * 512, self.l2), [], [])
                buf.operation.attributes["air.memtile_col"] = f.IntegerAttr.get(
                    self.i32, 2
                )
                offsets, sizes, strides = f.outy_tokmajor(512)
                f.ChannelGet(
                    "outY",
                    buf,
                    indices=[ix(0), ix(f.RMS_DEST)],
                    offsets=[ix(v) for v in offsets],
                    sizes=[ix(v) for v in sizes],
                    strides=[ix(v) for v in strides],
                )
                # All owners drain the four row groups in the same order;
                # each retains only its own group. One broadcast endpoint
                # replaces four independent cross-array update routes.
                f.ChannelPut("owner_update_all", buf, indices=[ix(0), ix(0)])
                f.DeallocOp(buf)
                f.yield_([])

        self.gate(arm, updates)

        for owner in range(4):

            air, T = f.air_api, f.api_types
            rms = air.herd(
                range(1),
                name=f"rms_owner_{owner}",
                at=((2, 2), (5, 2), (2, 3), (5, 3))[owner],
                rounding_mode="to_nearest_even",
                stack_size=2048,
                params=[air.rtp(arm)],
            )

            @rms.body
            def _(tx):
                A = rms.params[0].value
                scope = rms.private()

                def buf(n, dtype=T.bf16):
                    b = air.alloc([n], dtype, scope=scope, vector=16)
                    b.value.owner.attributes["air.disable_alloc_sink"] = (
                        f.UnitAttr.get()
                    )
                    return b

                xb = buf(4 * 4096)
                weights = [buf(4096) for _ in range(2)]
                out, update = buf(2048), buf(2048)
                source = buf(512)
                peer = buf(512) if owner < 2 else None
                tmp = owner_ops.OwnerScratch(scope)
                all_buffers = [xb, *weights, out, update, source]
                if peer is not None:
                    all_buffers.append(peer)

                # The host stream carries every owner's rows, then the two
                # gamma vectors; each owner keeps its own rows.
                def receive(dst=None, n=1):
                    for c in air.sequential(0, n):
                        f.ChannelGet(
                            "owner_source_all",
                            source.value,
                            indices=[ix(owner), ix(0)],
                        )
                        if dst is not None:
                            owner_ops.owner_copy(dst, c * 512, source, 0, 512)

                if owner:
                    receive(n=owner * 32)
                receive(xb, 32)
                if owner < 3:
                    receive(n=(3 - owner) * 32)
                for w in weights:
                    receive(w, 8)

                def send():
                    if owner >= 2:
                        for part in air.sequential(0, 4):
                            f.ChannelPut(
                                "owner_pair",
                                out.value,
                                indices=[ix(owner - 2)],
                                offsets=[(part * 512).materialize()],
                                sizes=[512],
                                strides=[1],
                            )
                    else:
                        f.ChannelPut(f"owner_fill_{owner}", out.value)
                        # The cascade receiver never writes the pending DMA
                        # output; the copies carry its write dependency.
                        for part in air.sequential(0, 4):
                            f.ChannelGet("owner_pair", peer.value, indices=[ix(owner)])
                            owner_ops.owner_copy(out, part * 512, peer, 0, 512)
                        f.ChannelPut(f"owner_fill_{owner}", out.value)

                def normalized(w):
                    owner_ops.owner_factors(tmp, xb, 4, 4096, f.RMS_EPS)
                    for chunk in air.sequential(0, 8):
                        owner_ops.owner_norm_chunk(tmp, out, xb, w, 4, 4096, chunk, 512)
                        send()

                def accumulated():
                    for chunk in air.sequential(0, 8):
                        for group in range(4):
                            f.ChannelGet(
                                "owner_update_all",
                                update.value,
                                indices=[ix(owner), ix(0)],
                            )
                            if group == owner:
                                owner_ops.owner_accumulate(
                                    xb, update, 4, 4096, chunk, 512
                                )

                normalized(weights[0])

                def decode_tail():
                    accumulated()
                    normalized(weights[1])
                    accumulated()
                    for chunk in air.sequential(0, 8):
                        for row in range(4):
                            owner_ops.owner_copy(
                                out, row * 512, xb, row * 4096 + chunk * 512, 512
                            )
                        send()

                self.gate(A, decode_tail)
                tmp.free()
                for b in reversed(all_buffers):
                    air.dealloc(b)

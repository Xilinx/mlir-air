# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Two eight-row residual owners and normalized caches for Qwen3-4B B16.

Owner storage: 40 KiB residual, 10 KiB gamma, two 2 KiB staging buffers,
a 1-KiB source buffer, the owner ops' scratch and a 2-KiB stack. Fill chunks
are 128 elements per row. Two caches join 256-wide projection packets with
separate receive/output storage to preserve DMA ownership.
"""

from common import owner_ops


class B16Owners:
    def __init__(self, f):
        self.f = f
        assert f.K == 2560 and f.BATCH == 16 and f.NORMALIZATION_CACHE
        assert f.XCHUNK == 256 and f.XMT_PCOL == 4
        self.bf, self.fp, self.i32 = (
            f.BF16Type.get(),
            f.F32Type.get(),
            f.IntegerType.get_signless(32),
        )
        self.l1 = f.IntegerAttr.get(f.T.i32(), f.MemorySpace.L1)
        self.l2 = f.IntegerAttr.get(f.T.i32(), f.MemorySpace.L2)

        fn = f.extern

        self.replay = fn(
            "b16_normalized_cache_chunk",
            [self.mem(2048), self.mem(8 * f.K), self.i32],
            "norm_cache.o",
        )
        self.join = fn(
            "b16_normalized_cache_join",
            [self.mem(4096), self.mem(2048), self.mem(8 * f.K), self.i32],
            "norm_cache.o",
        )
        f.channel_decl("owner_source_host", size=[1])
        broadcast = f.Channel("owner_source_all", size=[1, 1], broadcast_shape=[2, 1])
        broadcast.operation.attributes["air.shared_resident_ring"] = f.UnitAttr.get()
        for owner in range(2):
            for name in (
                "owner_fill",
                "owner_replay",
                "owner_update",
                "owner_final",
            ):
                f.channel_decl(f"{name}_{owner}", size=[1])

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
            f.arith.cmpi(f.arith.CmpIPredicate.ne, arm, self.ci(0)),
            [],
            has_else=False,
        )
        branch.operation.attributes["air.arm_select"] = f.UnitAttr.get()
        with f.InsertionPoint(branch.thenRegion.blocks[0]):
            body()
            f.yield_([])

    def emit(self, arm):
        f = self.f
        ix = self.ix
        ci = self.ci

        # One shim endpoint, then circuit broadcast. This avoids backpressured
        # host-to-owner packet streams sharing arbiters with control packets.
        for _ in f.for_(ix(0), ix(2), ix(1)):
            source = f.AllocOp(self.mem(512, self.l2), [], [])
            source.operation.attributes["air.memtile_col"] = f.IntegerAttr.get(
                self.i32, 3
            )
            f.ChannelGet("owner_source_host", source)
            f.ChannelPut("owner_source_all", source, indices=[ix(0), ix(0)])
            f.DeallocOp(source)
            f.yield_([])

        def updates():
            for _ in f.for_(ix(0), ix(f.I2P[1] + f.I2P[f.DOWN_PHASE]), ix(1)):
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
                # One DMA task per owner streams four narrow packets. Keeping
                # the four chunks in one descriptor preserves the shared
                # buffer's two-reader release chain in current AIR lowering.
                for owner in range(2):
                    f.ChannelPut(
                        f"owner_update_{owner}",
                        buf,
                        offsets=[0, 0, owner * 4096],
                        sizes=[4, 8, 128],
                        strides=[128, 512, 1],
                    )
                f.DeallocOp(buf)
                f.yield_([])

        self.gate(arm, updates)

        for owner in range(2):

            air, T = f.air_api, f.api_types
            rms = air.herd(
                range(1),
                name=f"rms_owner_{owner}",
                at=(2 if owner == 0 else 5, 2),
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

                xb = buf(8 * f.K)
                weights = [buf(f.K) for _ in range(2)]
                out, update = buf(1024), buf(1024)
                source = buf(512)
                tmp = owner_ops.OwnerScratch(scope)
                buffers = [xb, *weights, out, update, source]

                # The host stream carries both owners' rows, then the two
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

                rows = 8 * f.K // 512
                if owner:
                    receive(n=rows)
                receive(xb, rows)
                if not owner:
                    receive(n=rows)
                for w in weights:
                    receive(w, f.K // 512)

                def normalized(w):
                    owner_ops.owner_factors(tmp, xb, 8, f.K, f.RMS_EPS)
                    for chunk in air.sequential(0, 20):
                        owner_ops.owner_norm_chunk(tmp, out, xb, w, 8, f.K, chunk, 128)
                        f.ChannelPut(f"owner_fill_{owner}", out.value)

                def accumulated():
                    for chunk in air.sequential(0, 20):
                        f.ChannelGet(f"owner_update_{owner}", update.value)
                        owner_ops.owner_accumulate(xb, update, 8, f.K, chunk, 128)

                normalized(weights[0])

                def tail():
                    accumulated()
                    normalized(weights[1])
                    accumulated()
                    f.ChannelPut(f"owner_final_{owner}", xb.value)

                self.gate(A, tail)
                tmp.free()
                for b in reversed(buffers):
                    air.dealloc(b)

            @f.herd(name=f"norm_cache_{owner}", sizes=[1, 1], operands=[arm])
            def cache(tx, ty, sx, sy, A, owner=owner):
                slab, out = f.AllocOp(self.mem(8 * f.K), [], []), f.AllocOp(
                    self.mem(2048 if owner == 0 else 4096), [], []
                )
                peer = f.AllocOp(self.mem(2048), [], []) if owner else None
                for buf in (slab, out, *([peer] if peer is not None else [])):
                    buf.operation.attributes["air.disable_alloc_sink"] = (
                        f.UnitAttr.get()
                    )

                def emit(count):
                    f.ChannelGet(f"owner_fill_{owner}", slab)
                    for _ in f.for_(ix(0), count, ix(1)):
                        for chunk in f.for_(ix(0), ix(10), ix(1)):
                            if owner == 0:
                                f.CallOp(
                                    self.replay,
                                    [out, slab, f.arith.index_cast(self.i32, chunk)],
                                )
                                f.ChannelPut("owner_replay_0", out)
                            else:
                                # Receive the first eight rows, then fill our
                                # eight rows in the same output packet. This
                                # fits in L1 and removes the L2 join entirely.
                                f.ChannelGet(
                                    "owner_replay_0",
                                    peer,
                                    offsets=[0],
                                    sizes=[2048],
                                    strides=[1],
                                )
                                f.CallOp(
                                    self.join,
                                    [
                                        out,
                                        peer,
                                        slab,
                                        f.arith.index_cast(self.i32, chunk),
                                    ],
                                )
                                f.ChannelPut("xnorm", out)
                            f.yield_([])
                        f.yield_([])

                decoding = f.arith.cmpi(f.arith.CmpIPredicate.ne, A, ci(0))
                emit(f.arith.select(decoding, ix(f.REFEED[0]), ix(f.VOCAB_RNDS)))
                self.gate(A, lambda: emit(ix(f.REFEED[f.GATEUP_PHASE])))
                if peer is not None:
                    f.DeallocOp(peer)
                f.DeallocOp(out)
                f.DeallocOp(slab)

            cache.attributes["link_with"] = f.StringAttr.get("norm_cache.o")
            cache.attributes["x_loc"] = f.IntegerAttr.get(
                f.T.i64(), 2 if owner == 0 else 5
            )
            cache.attributes["y_loc"] = f.IntegerAttr.get(
                f.T.i64(), 3 if owner == 0 else 5
            )

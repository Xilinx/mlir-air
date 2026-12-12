# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Four-row owner mapping shared by the 8B B8 graphs.

Core coordinates: RMS (2,2)/(5,2), caches (2,3)/(5,5). RoPE moves to (2,5),
while the two attention relays keep (2,4)/(5,4). Together with the existing
projection, attention and GLU cores, this occupies all 32 compute tiles.

MemTile (2,1) demultiplexes residual updates to the two owners. (3,1) joins
normalized halves into the original packet stream; the FFN intermediate
cache moves from (3,1) to (5,1). Activation broadcast stays at (4,1). This split leaves each owner room for its gamma vectors and staging buffers.
"""

from common import owner_ops


class ShardedOwners:
    def __init__(self, f, replay):
        self.f = f
        self.replay = replay
        self.bf, self.fp, self.i32 = (
            f.BF16Type.get(),
            f.F32Type.get(),
            f.IntegerType.get_signless(32),
        )
        self.l1 = f.IntegerAttr.get(f.T.i32(), f.MemorySpace.L1)
        self.l2 = f.IntegerAttr.get(f.T.i32(), f.MemorySpace.L2)
        assert (
            f.K % 512 == 0
            and f.BATCH == 8
            and f.NORMALIZATION_CACHE
            and f.XMT_PCOL == 4
        )
        # a row's 512-wide chunks
        self.chunks = f.K // 512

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

        # The existing projection packet order is converted to [token,512]
        # before the two independent four-row writes. One staging allocation
        # cannot alias either core's live normalization output.
        def updates():
            for _ in f.for_(ix(0), ix(f.I2P[1] + f.I2P[3]), ix(1)):
                buf = f.AllocOp(self.mem(8 * 512, self.l2), [], [])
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
                for owner in range(2):
                    f.ChannelPut(
                        f"owner_update_{owner}",
                        buf,
                        offsets=[owner * 2048],
                        sizes=[2048],
                        strides=[1],
                    )
                f.DeallocOp(buf)
                f.yield_([])

        self.gate(arm, updates)

        def join(count):
            for _ in f.for_(ix(0), ix(count * self.chunks), ix(1)):
                buf = f.AllocOp(self.mem(4096, self.l2), [], [])
                buf.operation.attributes["air.memtile_col"] = f.IntegerAttr.get(
                    self.i32, 3
                )
                for owner in range(2):
                    f.ChannelGet(
                        f"owner_replay_{owner}",
                        buf,
                        offsets=[owner * 2048],
                        sizes=[2048],
                        strides=[1],
                    )
                f.ChannelPut("xnorm", buf, offsets=[0], sizes=[4096], strides=[1])
                f.DeallocOp(buf)
                f.yield_([])

        def voc():
            join(f.VOCAB_RNDS)
            f.yield_([])

        def dec():
            join(f.REFEED[0] + f.REFEED[2])
            f.yield_([])

        f.index_switch(
            [],
            f.arith.index_cast(f.IndexType.get(), arm),
            [0],
            case_body_builder=lambda op, i, cv: voc(),
            default_body_builder=lambda op: dec(),
        )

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

                xb = buf(4 * f.K)
                weights = [buf(f.K) for _ in range(2)]
                out, update = buf(2048), buf(2048)
                tmp = owner_ops.OwnerScratch(scope)
                all_buffers = [xb, *weights, out, update]
                for b in [xb, *weights]:
                    f.ChannelGet(f"owner_source_{owner}", b.value)

                def normalized(w):
                    owner_ops.owner_factors(tmp, xb, 4, f.K, f.RMS_EPS)
                    for chunk in air.sequential(0, self.chunks):
                        owner_ops.owner_norm_chunk(tmp, out, xb, w, 4, f.K, chunk, 512)
                        f.ChannelPut(
                            f"owner_fill_{owner}",
                            out.value,
                            offsets=[0],
                            sizes=[2048],
                            strides=[1],
                        )

                def accumulated():
                    for chunk in air.sequential(0, self.chunks):
                        f.ChannelGet(f"owner_update_{owner}", update.value)
                        owner_ops.owner_accumulate(xb, update, 4, f.K, chunk, 512)

                normalized(weights[0])

                def decode_tail():
                    accumulated()
                    normalized(weights[1])
                    accumulated()
                    f.ChannelPut(
                        f"owner_final_{owner}",
                        xb.value,
                        offsets=[0],
                        sizes=[4 * f.K],
                        strides=[1],
                    )

                self.gate(A, decode_tail)
                tmp.free()
                for b in reversed(all_buffers):
                    air.dealloc(b)

            @f.herd(name=f"norm_cache_{owner}", sizes=[1, 1], operands=[arm])
            def cache(tx, ty, sx, sy, A, owner=owner):
                slab, out = f.AllocOp(self.mem(4 * f.K), [], []), f.AllocOp(
                    self.mem(2048), [], []
                )
                for buf in (slab, out):
                    buf.operation.attributes["air.disable_alloc_sink"] = (
                        f.UnitAttr.get()
                    )

                def emit(count):
                    f.ChannelGet(f"owner_fill_{owner}", slab)
                    for _ in f.for_(ix(0), count, ix(1)):
                        for chunk in f.for_(ix(0), ix(self.chunks), ix(1)):
                            f.CallOp(
                                self.replay,
                                [out, slab, f.arith.index_cast(self.i32, chunk)],
                            )
                            f.ChannelPut(
                                f"owner_replay_{owner}",
                                out,
                                offsets=[0],
                                sizes=[2048],
                                strides=[1],
                            )
                            f.yield_([])
                        f.yield_([])

                decoding = f.arith.cmpi(f.arith.CmpIPredicate.ne, A, ci(0))
                emit(f.arith.select(decoding, ix(f.REFEED[0]), ix(f.VOCAB_RNDS)))
                self.gate(A, lambda: emit(ix(f.REFEED[2])))
                f.DeallocOp(out)
                f.DeallocOp(slab)

            cache.attributes["link_with"] = f.StringAttr.get("norm_cache.o")
            cache.attributes["x_loc"] = f.IntegerAttr.get(
                f.T.i64(), 2 if owner == 0 else 5
            )
            cache.attributes["y_loc"] = f.IntegerAttr.get(
                f.T.i64(), 3 if owner == 0 else 5
            )

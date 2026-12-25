# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Eight-row residual owners for Qwen3-4B B16 and B24.

B16 has two owners, each with a normalized cache core that replays its rows
to the projections. B24 has three owners and no caches: they form a cascade
chain, 0 -> 1 -> 2, recompute each chunk's normalized rows on every replay as
bfp16ebs8 blocks, and owner 2 sends all three groups' blocks to the
activation MemTile.

Owner storage: 40 KiB residual, 10 KiB gamma, two 2 KiB staging buffers,
a 1-KiB source buffer, the owner ops' scratch and a 2-KiB stack. Fill chunks
are 128 elements per row. Two caches join 256-wide projection packets with
separate receive/output storage to preserve DMA ownership.
"""

from air.api import ops
from common import owner_ops


class B16Owners:
    def __init__(self, f):
        self.f = f
        assert f.K == 2560 and f.BATCH in (16, 24) and f.NORMALIZATION_CACHE
        self.groups = f.BATCH // 8
        self.chain = self.groups == 3
        assert self.chain == f.X_BFP16
        assert f.XCHUNK == 256 and f.XMT_PCOL == 4
        self.bf, self.fp, self.i32 = (
            f.BF16Type.get(),
            f.F32Type.get(),
            f.IntegerType.get_signless(32),
        )
        self.l1 = f.IntegerAttr.get(f.T.i32(), f.MemorySpace.L1)
        self.l2 = f.IntegerAttr.get(f.T.i32(), f.MemorySpace.L2)

        f.channel_decl("owner_source_host", size=[1])
        broadcast = f.Channel(
            "owner_source_all", size=[1, 1], broadcast_shape=[self.groups, 1]
        )
        broadcast.operation.attributes["air.shared_resident_ring"] = f.UnitAttr.get()
        if self.chain:
            for link in range(2):
                f.channel_decl(
                    f"owner_casc_{link}", size=[1], channel_type="npu_cascade"
                )
        for owner in range(self.groups):
            for name in (
                "owner_fill",
                "owner_replay",
                "owner_update",
                "owner_final",
            ):
                ch = f.channel_decl(f"{name}_{owner}", size=[1])
                if self.chain and owner == 2 and name == "owner_final":
                    # Owner 2's xnorm sends are replayed a run-time number of
                    # times, which needs an MM2S channel of their own.
                    ch.operation.attributes["air.tile_dma_channel"] = f.IntegerAttr.get(
                        self.i32, 1
                    )

    @staticmethod
    def half_xfer(n, hh=0):
        """Half of a group's blocks: n bytes from byte hh * n."""
        return dict(offsets=[hh * n], sizes=[n], strides=[1])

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
                buf = f.AllocOp(self.mem(f.BATCH * 512, self.l2), [], [])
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
                for owner in range(self.groups):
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

        owner_at = f.B24_FP["owners"] if self.chain else [(2, 2), (5, 2)]
        for owner in range(self.groups):

            air, T = f.air_api, f.api_types
            rms = air.herd(
                range(1),
                name=f"rms_owner_{owner}",
                at=owner_at[owner],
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
                if self.chain:
                    # One part's normalized rows, and where owner 2 receives
                    # half a peer group's blocks.
                    staged = buf(2048, T.i8)
                    out = staged.view_as(T.bf16, [1024], vector=32)
                else:
                    staged = out = buf(1024)
                update = buf(1024)
                source = buf(512)
                tmp = owner_ops.OwnerScratch(scope)
                buffers = [xb, *weights, staged, update, source]
                if self.chain:
                    # A 256-wide chunk of one group: 32 blocks. Owner 2 also
                    # keeps its own while it forwards the two peer groups.
                    tiles = air.alloc([32], T.bfp16ebs8, scope=scope)
                    own = (
                        air.alloc([32], T.bfp16ebs8, scope=scope)
                        if owner == 2
                        else None
                    )
                    buffers += [tiles] + ([own] if own else [])
                    half = 16 * T.bfp16ebs8.block_bytes
                    tile_bytes = tiles.storage.reshape(2 * half)
                    own_bytes = own.storage.reshape(2 * half) if own else None

                def copy_bytes(dst, d_at, src, s_at, n):
                    for j in air.sequential(0, n, 128):
                        dst[d_at + j : d_at + j + 128][...] = src[
                            s_at + j : s_at + j + 128
                        ]

                def norm_blocks(w, dst, part):
                    """dst = 16 blocks of the normalized 128-wide part `part`."""
                    owner_ops.owner_norm_tiles(tmp, out, xb, w, f.K, part, 128)
                    ops.encode_bfp16(out.reshape(16, 8, 8), dst)

                def replayed(w, count):
                    """Send the normalized rows `count` times down the chain."""
                    owner_ops.owner_factors(tmp, xb, 8, f.K, f.RMS_EPS)
                    for _ in f.for_(ix(0), count, ix(1)):
                        for chunk in air.sequential(0, f.K // 256):
                            if owner < 2:
                                # Normalize first, then pass owner 0's
                                # blocks on: the cascade sends wait for owner
                                # 2, which normalizes its own chunk meanwhile.
                                dest = f"owner_casc_{owner}"
                                for hh in range(2):
                                    norm_blocks(
                                        w, tiles[hh * 16 : hh * 16 + 16], chunk * 2 + hh
                                    )
                                for _p in range(owner):
                                    for hh in range(2):
                                        f.ChannelGet(
                                            f"owner_casc_{owner - 1}",
                                            staged.value,
                                            **self.half_xfer(half),
                                        )
                                        f.ChannelPut(
                                            dest, staged.value, **self.half_xfer(half)
                                        )
                                for hh in range(2):
                                    f.ChannelPut(
                                        dest, tiles.value, **self.half_xfer(half, hh)
                                    )
                                continue
                            # Owner 2: the two peer groups off the cascade,
                            # then its own, one send per group. A cascade
                            # receive is not ordered after a pending send of
                            # the same buffer, so the peers' blocks land in
                            # `staged` and reach `tiles` by core copy.
                            for hh in range(2):
                                norm_blocks(
                                    w, own[hh * 16 : hh * 16 + 16], chunk * 2 + hh
                                )
                            for part in f.for_(ix(0), ix(3), ix(1)):
                                is_peer = f.IfOp(
                                    f.arith.cmpi(
                                        f.arith.CmpIPredicate.ult, part, ix(2)
                                    ),
                                    [],
                                    has_else=True,
                                )
                                with f.InsertionPoint(is_peer.thenRegion.blocks[0]):
                                    for hh in range(2):
                                        f.ChannelGet(
                                            "owner_casc_1",
                                            staged.value,
                                            **self.half_xfer(half),
                                        )
                                        copy_bytes(
                                            tile_bytes, hh * half, staged, 0, half
                                        )
                                    f.yield_([])
                                with f.InsertionPoint(is_peer.elseRegion.blocks[0]):
                                    copy_bytes(tile_bytes, 0, own_bytes, 0, 2 * half)
                                    f.yield_([])
                                f.ChannelPut("xnorm", tiles.value)
                                f.yield_([])
                        f.yield_([])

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
                for source_owner in range(self.groups):
                    receive(xb if source_owner == owner else None, rows)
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

                if self.chain:
                    decoding = f.arith.cmpi(f.arith.CmpIPredicate.ne, A, ci(0))
                    replayed(
                        weights[0],
                        f.arith.select(decoding, ix(f.REFEED[0]), ix(f.VOCAB_RNDS)),
                    )
                else:
                    normalized(weights[0])

                def tail():
                    accumulated()
                    if self.chain:
                        replayed(weights[1], ix(f.REFEED[f.GATEUP_PHASE]))
                    else:
                        normalized(weights[1])
                    accumulated()
                    f.ChannelPut(f"owner_final_{owner}", xb.value)

                self.gate(A, tail)
                tmp.free()
                for b in reversed(buffers):
                    air.dealloc(b)

            if self.chain:
                continue
            cache = air.herd(
                range(1),
                name=f"norm_cache_{owner}",
                at=(2, 3) if owner == 0 else (5, 5),
                rounding_mode="to_nearest_even",
                params=[air.rtp(arm)],
            )

            @cache.body
            def _(tx):
                A = cache.params[0].value
                scope = cache.private()

                def buf(n):
                    b = air.alloc([n], T.bf16, scope=scope, vector=16)
                    b.value.owner.attributes["air.disable_alloc_sink"] = (
                        f.UnitAttr.get()
                    )
                    return b

                slab = buf(8 * f.K)
                out = buf(2048 if owner == 0 else 4096)
                peer = buf(2048) if owner else None

                # Two [row8,128] chunks regrouped into one [row8,256] packet.
                def regroup(at, chunk):
                    for sub in range(2):
                        for row in air.sequential(0, 8):
                            owner_ops.owner_copy(
                                out,
                                at + row * 256 + sub * 128,
                                slab,
                                (chunk * 2 + sub) * 1024 + row * 128,
                                128,
                                64,
                            )

                def emit(count):
                    f.ChannelGet(f"owner_fill_{owner}", slab.value)
                    for _ in f.for_(ix(0), count, ix(1)):
                        for chunk in air.sequential(0, 10):
                            if owner == 0:
                                regroup(0, chunk)
                                f.ChannelPut("owner_replay_0", out.value)
                            else:
                                # Receive the first eight rows, then fill our
                                # eight rows in the same output packet. This
                                # fits in L1 and removes the L2 join entirely.
                                f.ChannelGet(
                                    "owner_replay_0",
                                    peer.value,
                                    offsets=[0],
                                    sizes=[2048],
                                    strides=[1],
                                )
                                owner_ops.owner_copy(out, 0, peer, 0, 2048, 64)
                                regroup(2048, chunk)
                                f.ChannelPut("xnorm", out.value)
                        f.yield_([])

                decoding = f.arith.cmpi(f.arith.CmpIPredicate.ne, A, ci(0))
                emit(f.arith.select(decoding, ix(f.REFEED[0]), ix(f.VOCAB_RNDS)))
                self.gate(A, lambda: emit(ix(f.REFEED[f.GATEUP_PHASE])))
                if peer is not None:
                    air.dealloc(peer)
                air.dealloc(out)
                air.dealloc(slab)

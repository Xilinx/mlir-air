# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""B8/B16/B24 attention: eight four-query/head shards and two Q/K relays.

B24 sends the O projection its rows as bfp16ebs8 blocks.

This file is the selected fused-shards attention graph used by target and drafter builds.
Keep each query's key-block order and pair grouping unchanged. The full decoder
supplies one KV stream per head-column after its append/readback dependency.
"""


class ParallelAttentionGraph:
    def __init__(self, f):
        self.f = f
        self.bf, self.fp, self.i32 = (
            f.BF16Type.get(),
            f.F32Type.get(),
            f.IntegerType.get_signless(32),
        )
        self.l1 = f.IntegerAttr.get(f.T.i32(), f.MemorySpace.L1)
        self.l2 = f.IntegerAttr.get(f.T.i32(), f.MemorySpace.L2)
        f.channel_decl("parallel_attention_output", size=[4])
        f.channel_decl(
            "parallel_attention_cascade", size=[4], channel_type="npu_cascade"
        )
        for group in range(2):
            for name in ("pqcol", "pkcol", "pqkout"):
                f.channel_decl(f"{name}{group}", size=[1])
        for cu in range(4):
            for name in ("pk", "pv"):
                ch = f.Channel(f"{name}{cu}", size=[1, 1], broadcast_shape=[1, 2])
                ch.operation.attributes["air.shared_resident_ring"] = f.UnitAttr.get()
        from common import attn_ops

        # one declaration for every shard of the module
        self.pv_seed = attn_ops.pv_seed_kernel()

    # each shard core's stack: the attention arithmetic's frame
    STACK = 6656

    def buffer(self, h, n, dtype=None, vector=32):
        """An L1 buffer of the herd h, kept where it is allocated."""
        b = self.f.air_api.alloc(
            [n], dtype or self.f.api_types.bf16, scope=h.private(), vector=vector
        )
        b.value.owner.attributes["air.disable_alloc_sink"] = self.f.UnitAttr.get()
        return b

    def mem(self, n, space=None, dtype=None):
        return self.f.MemRefType.get(
            [n], dtype or self.bf, memory_space=space or self.l1
        )

    def ix(self, n):
        return self.f.arith.ConstantOp.create_index(n)

    def ci(self, n):
        return self.f.arith.ConstantOp(self.f.IntegerAttr.get(self.i32, n), None).result

    def query(self, slab, rows=None):
        f = self.f
        for group in range(2):
            f.ChannelPut(
                f"pqcol{group}",
                slab,
                offsets=[0, 0, group * 16, 0],
                sizes=[f.BATCH if rows is None else rows, 16, 16, 8],
                strides=[4096, 8, 128, 1],
            )

    def gate(self, arm, body):
        f = self.f

        def idle():
            f.yield_([])

        def decode():
            body()
            f.yield_([])

        f.index_switch(
            [],
            f.arith.index_cast(f.IndexType.get(), arm),
            [0],
            case_body_builder=lambda op, i, cv: idle(),
            default_body_builder=lambda op: decode(),
        )

    def rounds(self, length):
        f = self.f
        return f.arith.index_cast(
            f.IndexType.get(),
            f.arith.divui(f.arith.addi(length, self.ci(f.BATCH + 14)), self.ci(16)),
        )

    def emit(self, length, arm):
        f = self.f
        ix = self.ix
        for group in range(2):

            def memory(group=group):
                # L2 lowers to persistent lock-driven DMA rings; only the shim
                # producers and core consumers count live blocks. Each ring
                # has two slots, allocated separately and used in turn, so a
                # hop fills one slot while it drains the other. (Two slots
                # allocated inside a two-trip loop lower to one buffer.)
                def l2(col):
                    buf = f.AllocOp(self.mem(8192, self.l2), [], [])
                    buf.operation.attributes["air.memtile_col"] = f.IntegerAttr.get(
                        self.i32, col
                    )
                    return buf

                # Distribute the K/V relay buffers across memory tiles to fit
                # the six MM2S channels per memory tile.
                keys = [l2(2 if group == 0 else 4) for _ in range(2)]
                values = [l2(3 + group) for _ in range(2)]
                for kb, vb in zip(keys, values):
                    for kind, buf in (("K", kb), ("V", vb)):
                        f.ChannelGet(
                            (
                                f"inKV_{kind}_group{group}"
                                if f.BATCH >= 16
                                else f"inKV_{kind}"
                            ),
                            buf,
                            indices=[] if f.BATCH >= 16 else [ix(group)],
                        )
                    f.ChannelPut(
                        f"pkcol{group}",
                        kb,
                        offsets=[0, 0, 0, 0],
                        sizes=[2, 32, 16, 8],
                        strides=[256, 8, 512, 1],
                    )
                    for local in range(2):
                        f.ChannelPut(
                            f"pv{2*group+local}",
                            vb,
                            indices=[ix(0), ix(0)],
                            offsets=[0, 0, 0, local * 256],
                            sizes=[2, 32, 8, 8],
                            strides=[4096, 8, 512, 1],
                        )
                # A layout whose memory tile 3 is otherwise full keeps one
                # Q/K stage slot (ATTN_STAGE_SLOTS).
                slots = getattr(f, "ATTN_STAGE_SLOTS", 2)
                stages = [l2(3 + group) for _ in range(slots)]
                for stage in stages:
                    f.ChannelGet(f"pqkout{group}", stage)
                    for local in range(2):
                        f.ChannelPut(
                            f"pk{2*group+local}",
                            stage,
                            indices=[ix(0), ix(0)],
                            offsets=[local * 4096],
                            sizes=[4096],
                            strides=[1],
                        )
                for buf in keys + values + stages:
                    f.DeallocOp(buf)

            self.gate(arm, memory)

            self.relay(group, length, arm)

        for cu in range(4):
            self.shard(cu, length, arm)

    def relay(self, group, length, arm):
        """KV group `group`'s relay core: per wave the two query frames, then
        the key blocks, onto its two shards' memory tile stage."""
        f, ix = self.f, self.ix
        air_api = f.air_api
        from common import attn_ops

        h = air_api.herd(
            range(1),
            name=f"qk_relay{group}",
            at=(
                f.B24_FP["relays"][group]
                if f.BATCH == 24
                else (2 if group == 0 else 5, 4)
            ),
            params=[air_api.rtp(length), air_api.rtp(arm)],
        )

        @h.body
        def _(tx):
            L, A = h.params[0].value, h.params[1].value
            qi, ki, stage = [self.buffer(h, 8192) for _ in range(3)]

            def run():
                frames = f.arith.addi(self.rounds(L), ix(2))
                for frame in f.for_(
                    ix(0), f.arith.muli(frames, ix(f.BATCH // 8)), ix(1)
                ):
                    local_frame = f.arith.remui(frame, frames)
                    branch = f.IfOp(
                        f.arith.cmpi(f.arith.CmpIPredicate.ult, local_frame, ix(2)),
                        [],
                        has_else=True,
                    )
                    with f.InsertionPoint(branch.thenRegion.blocks[0]):
                        f.ChannelGet(f"pqcol{group}", qi.value)
                        attn_ops.relay_query(stage, qi)
                        f.yield_([])
                    with f.InsertionPoint(branch.elseRegion.blocks[0]):
                        f.ChannelGet(f"pkcol{group}", ki.value)
                        attn_ops.relay_key(stage, ki)
                        f.yield_([])
                    f.ChannelPut(f"pqkout{group}", stage.value)
                    f.yield_([])

            self.gate(A, run)
            for b in (stage, ki, qi):
                air_api.dealloc(b)

    def shard(self, cu, length, arm):
        """Shard cu's two cores, four queries of its eight heads each; the
        second joins its output rows into the first's over the cascade."""
        f, ix = self.f, self.ix
        air_api, api_types = f.air_api, f.api_types
        from air.api import ops
        from air.api._index import coerce_index, materialize_index
        from common import attn_ops

        causal = int(f.CAUSAL)
        h = air_api.herd(
            [range(1), range(2)],
            name=f"attention_shards{cu}",
            shape=(1, 2),
            at=(3 + cu // 2, 2 + 2 * (cu % 2)),
            rounding_mode="to_nearest_even",
            params=[air_api.rtp(length), air_api.rtp(arm)],
            stack_size=self.STACK,
        )

        @h.body
        def _(tx, ty):
            L, A = h.params[0].value, h.params[1].value
            k, v, o = self.buffer(h, 4096), self.buffer(h, 4096), self.buffer(h, 8192)
            s, r = self.buffer(h, 768), self.buffer(h, 768)
            # the running max, corrections and denominators are read 16 lanes
            # at a time
            m = self.buffer(h, 64, vector=16)
            c = self.buffer(h, 32, api_types.f32, vector=16)
            den = self.buffer(h, 64, api_types.i32, vector=16)
            bfp = f.X_BFP16
            if bfp:
                # Once a wave's rows are joined in o, y2 is dead: its bytes
                # and the ones after hold the wave's blocks until the send
                # completes. y stays a separate buffer, so that the compiler
                # can tell y's accesses from y2's.
                blk = api_types.bfp16ebs8.block_bytes
                y = self.buffer(h, 2048, api_types.f32)
                acc = self.buffer(h, 128 * blk, api_types.i8)
                y2 = acc.view_as(api_types.f32, [2048], vector=32)
                blocks = acc.view_as(api_types.bfp16ebs8, [8, 16])
            else:
                y, y2 = self.buffer(h, 2048, api_types.f32), self.buffer(
                    h, 2048, api_types.f32
                )
            sc = attn_ops.Scratch(h.private(), causal, self.pv_seed)
            # The query lives in the output's first half until the output is
            # formed.
            q = o[0:4096]
            first = ty * 4
            ty_v = materialize_index(ty)
            length_i = coerce_index(h.params[0])

            def run():
                # Each wave owns its query/output slab until output DMA
                # releases it; the next wave must not overwrite pending output.
                for wave in f.for_(ix(0), ix(f.BATCH // 8), ix(1)):
                    mask_length = (
                        length_i + first + coerce_index(wave) * 8
                        if causal
                        else length_i + (f.BATCH - 1)
                    )
                    frames = f.arith.addi(self.rounds(L), ix(2))
                    for local_frame in f.for_(ix(0), frames, ix(1)):
                        frame = coerce_index(local_frame)
                        block = frame - 2

                        def consume_value():
                            f.ChannelGet(f"pv{cu}", v.value, indices=[ix(0), ty_v])
                            attn_ops.pv_tile(
                                s,
                                v,
                                y,
                                y2,
                                den,
                                c,
                                block,
                                mask_length,
                                causal,
                                sc,
                                reuse=bool(f.PV_REUSE),
                            )

                        f.ChannelGet(f"pk{cu}", k.value, indices=[ix(0), ty_v])
                        with ops.branch(frame < 2) as head:
                            with ops.branch(frame == ty):
                                attn_ops.copy_query(o, k)
                        with head.otherwise():
                            attn_ops.qk_tile(
                                q, k, m, c, s, block, mask_length, causal, sc
                            )
                            if not f.EARLY_KEY_RELEASE:
                                consume_value()
                        if f.EARLY_KEY_RELEASE:
                            # Finish K's last-use region before acquiring V.
                            with ops.branch(frame >= 2):
                                consume_value()
                        f.yield_([])
                    attn_ops.fin_tile(y, y2, den, o, first, sc)
                    with ops.branch(ty == 1) as send:
                        for part in f.for_(ix(0), ix(8), ix(1)):
                            attn_ops.join_send(s, o, coerce_index(part))
                            f.ChannelPut(
                                "parallel_attention_cascade", s.value, indices=[ix(cu)]
                            )
                            f.yield_([])
                    with send.otherwise():
                        for part in f.for_(ix(0), ix(8), ix(1)):
                            f.ChannelGet(
                                "parallel_attention_cascade", r.value, indices=[ix(cu)]
                            )
                            attn_ops.join_receive(o, r, coerce_index(part))
                            f.yield_([])
                        if bfp:
                            # o is [row][DH / 8][head][8]; the blocks go in
                            # column order: head, then DH / 8.
                            rows = o.reshape(8, 16, 8, 8)
                            # The joined rows are in o, so r, the join's
                            # receive buffer, stages eight blocks' rows at a
                            # time.
                            for head in air_api.sequential(0, 8):
                                for d in (0, 8):
                                    ops.encode_bfp16(
                                        rows[
                                            :, d : d + 8, head : head + 1, :
                                        ].transpose(2, 1, 0, 3),
                                        blocks[head : head + 1, d : d + 8],
                                        staging=r,
                                    )
                            f.ChannelPut(
                                "parallel_attention_output",
                                acc.value,
                                indices=[ix(cu)],
                                offsets=[ix(0)],
                                sizes=[ix(128 * blk)],
                                strides=[ix(1)],
                            )
                        else:
                            f.ChannelPut(
                                "parallel_attention_output", o.value, indices=[ix(cu)]
                            )
                    f.yield_([])

            self.gate(A, run)
            for b in (den,) + ((acc, y) if bfp else (y2, y)) + (c, m, r, s, o, v, k):
                air_api.dealloc(b)

    def gather(self, slab):
        f = self.f
        if f.X_BFP16:
            # Each shard's 128 blocks of a wave, at its 1024 columns.
            blk = f.api_types.bfp16ebs8.block_bytes
            for cu in range(4):
                f.ChannelGet(
                    "parallel_attention_output",
                    slab,
                    indices=[self.ix(cu)],
                    offsets=[self.ix(0), self.ix(cu * 128 * blk)],
                    sizes=[self.ix(f.BATCH // 8), self.ix(128 * blk)],
                    strides=[self.ix(512 * blk), self.ix(1)],
                )
            return
        # Two eight-row core sends form one complete producer transaction for
        # B16. Independent shard receivers let every shard drain wave 0 while
        # wave 1 starts; the projection reader waits for all complete receives.
        # B16 builds use AIR's automatic lock strategy for this fan-in. Forcing
        # a chain here serializes the receivers and can stall shared KV supply.
        for cu in range(4):
            f.ChannelGet(
                "parallel_attention_output",
                slab,
                indices=[self.ix(cu)],
                offsets=[self.ix(0), self.ix(0), self.ix(0), self.ix(cu * 1024)],
                sizes=[self.ix(f.BATCH), self.ix(16), self.ix(8), self.ix(8)],
                strides=[self.ix(4096), self.ix(8), self.ix(128), self.ix(1)],
            )

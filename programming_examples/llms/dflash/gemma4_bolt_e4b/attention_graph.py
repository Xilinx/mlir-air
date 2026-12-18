# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Gemma4 attention of the eight-token decoder (attention_ops.py).

Each KV head has one shard per two tokens; a shard computes two tokens' four
query heads.
A shard has two inbound DMA channels, so Q reaches it on K's: the K stream is
four Q frames, one per shard, then the K blocks, and every shard keeps its own
frame. The K and V streams read whole KV rows (a run-time length needs a
contiguous shim transfer); a memory tile sends each head's half to that
head's shards as [DH/8][row][8].

Q frames are read from DDR, where the rope core's output lands in frame
order, [shard][token][q head % 4][KV head][DH]; tests/check_attention.py
checks this graph on its own.
"""

from air import api as air_api
from air.api import ops
from air.api.types import bf16, f32

TOKENS_PER_SHARD = 2
Q_PER_KV = 4


class GemmaAttention:
    """One request (REQUESTS == 1): the batch's tokens share one cache, two
    tokens to a shard. Several requests, one token each: a shard, a K/V
    stream and a length per request; a shard's frame holds its token's four
    query heads, and the second token's rows are ignored."""

    def __init__(
        self,
        f,
        dh=512,
        kv_heads=2,
        cols=(3, 4),
        ring_cols=((2, 4), (3, 3)),
        out_cols=(3, 5),
    ):
        self.f, self.dh, self.kv = f, dh, kv_heads
        self.batch = f.BATCH
        self.reqs = getattr(f, "REQUESTS", 1)
        self.shards = self.reqs if self.reqs > 1 else f.BATCH // TOKENS_PER_SHARD
        # tokens a K/V stream serves, and Q frames at the head of each
        self.stream_tokens = 1 if self.reqs > 1 else f.BATCH
        self.stream_frames = 1 if self.reqs > 1 else self.shards
        self.out_cols = out_cols
        self.cols, self.ring_cols = cols, ring_cols
        self.bf = f.BF16Type.get()
        self.fp = f.F32Type.get()
        self.i32 = f.IntegerType.get_signless(32)
        self.l1 = f.IntegerAttr.get(f.T.i32(), f.MemorySpace.L1)
        self.l2 = f.IntegerAttr.get(f.T.i32(), f.MemorySpace.L2)
        self.rw = kv_heads * dh  # one KV row
        self.frame = 8 * dh  # eight keys of one head, or one shard's Q
        for st in range(self.reqs):
            f.channel_decl(self.stream("inK", st), size=[1])
            f.channel_decl(self.stream("inV", st), size=[1])
        for h in range(kv_heads):
            for name in ("pk", "pv"):
                if self.reqs > 1:
                    f.channel_decl(f"{name}{h}", size=[1, self.reqs])
                else:
                    f.Channel(
                        f"{name}{h}", size=[1, 1], broadcast_shape=[1, self.shards]
                    )
            # circuits: a memory tile's packet BDs take packets in arrival
            # order, not by source, and four shards' outputs then stall
            f.channel_decl(f"po{h}", size=[1, self.shards])
            f.channel_decl(f"oj{h}", size=[1])

    def stream(self, name, request):
        return name if self.reqs == 1 else f"{name}{request}"

    def mem(self, n, dtype=None, space=None):
        return self.f.MemRefType.get(
            [n], dtype or self.bf, memory_space=space or self.l1
        )

    def ix(self, n):
        return self.f.arith.ConstantOp.create_index(n)

    def ci(self, n):
        return self.f.arith.ConstantOp(self.f.IntegerAttr.get(self.i32, n), None).result

    def blocks(self, length):
        """Eight-key blocks a stream's last token sees: length + tokens - 1
        keys."""
        f = self.f
        return f.arith.index_cast(
            f.IndexType.get(),
            f.arith.divui(
                f.arith.addi(length, self.ci(self.stream_tokens - 1 + 7)),
                self.ci(8),
            ),
        )

    def gate(self, arm, body):
        f = self.f

        def decode():
            body()
            f.yield_([])

        f.index_switch(
            [],
            f.arith.index_cast(f.IndexType.get(), arm),
            [0],
            case_body_builder=lambda op, i, cv: f.yield_([]),
            default_body_builder=lambda op: decode(),
        )

    # ---- launch side: shim transfers ----

    def put_query(self, buf, offset):
        """The Q frames, in frame order at `offset` of `buf`. Several
        requests: request r's frame starts at its token's rows, so its second
        half is the next token's (or padding) and is ignored."""
        f = self.f
        if self.reqs == 1:
            f.ChannelPut(
                "inK",
                buf,
                offsets=[offset],
                sizes=[self.ix(self.shards * 2 * self.frame)],
                strides=[self.ix(1)],
            )
            return
        for st in range(self.reqs):
            f.ChannelPut(
                self.stream("inK", st),
                buf,
                offsets=[f.arith.addi(offset, self.ix(st * Q_PER_KV * self.rw))],
                sizes=[self.ix(2 * self.frame)],
                strides=[self.ix(1)],
            )

    def first_block(self, length, window):
        """The first eight-key block any token of the block sees: the first
        token (position length - 1) sees keys from length - window on."""
        f = self.f
        idx_t = f.IndexType.get()
        first = f.arith.subi(length, window)
        first = f.arith.select(
            f.arith.andi(
                f.arith.cmpi(f.arith.CmpIPredicate.ne, window, self.ci(0)),
                f.arith.cmpi(f.arith.CmpIPredicate.sgt, first, self.ci(0)),
            ),
            first,
            self.ci(0),
        )
        return f.arith.index_cast(idx_t, f.arith.divui(first, self.ci(8)))

    def put_kv(self, kv, k_offset, v_offset, length, window, request=0):
        """Whole KV rows of the blocks [first_block, blocks): K after the Q
        frames, and V, on `request`'s streams. window: i32 as in emit."""
        f = self.f
        b0 = self.first_block(length, window)
        nb = f.arith.subi(self.blocks(length), b0)
        skip = f.arith.muli(b0, self.ix(8 * self.rw))
        for name, off in (("inK", k_offset), ("inV", v_offset)):
            f.ChannelPut(
                self.stream(name, request),
                kv,
                offsets=[self.ix(0), f.arith.addi(off, skip)],
                sizes=[nb, self.ix(8 * self.rw)],
                strides=[self.ix(8 * self.rw), self.ix(1)],
            )

    # ---- segment side ----

    def emit(self, lengths, arm, window):
        """lengths: one i32 per request. window: i32, the keys a token sees
        back from itself, 0 for all."""
        f, ix, ci = self.f, self.ix, self.ci
        if not isinstance(lengths, (list, tuple)):
            lengths = [lengths]

        def rings():
            for st in range(self.reqs):
                cols = self.ring_cols[st]
                for name, col in (("K", cols[0]), ("V", cols[1])):
                    ring(st, name, col)

        def ring(st, name, col):
            for _ in f.for_(ix(0), ix(2), ix(1)):
                buf = f.AllocOp(self.mem(8 * self.rw, space=self.l2), [], [])
                buf.operation.attributes["air.memtile_col"] = f.IntegerAttr.get(
                    self.i32, col
                )
                f.ChannelGet(self.stream(f"in{name}", st), buf)
                for h in range(self.kv):
                    f.ChannelPut(
                        f"p{name.lower()}{h}",
                        buf,
                        indices=[ix(0), ix(st)],
                        offsets=[ix(0), ix(0), ix(h * self.dh)],
                        sizes=[ix(self.dh // 8), ix(8), ix(8)],
                        strides=[ix(8), ix(self.rw), ix(1)],
                    )
                f.DeallocOp(buf)
                f.yield_([])

        self.gate(arm, rings)

        for h in range(self.kv):
            hd = air_api.herd(
                [range(1), range(self.shards)],
                name=f"attn_h{h}",
                shape=(1, self.shards),
                at=(self.cols[h], 2),
                rounding_mode="to_nearest_even",
                params=[air_api.rtp(n) for n in lengths]
                + [air_api.rtp(arm), air_api.rtp(window)],
            )
            self.shard(hd, h)

    def shard(self, hd, h):
        """KV head h's shards: each keeps its Q frame, takes the K and V
        blocks its tokens see, and sends its rows' outputs."""
        f, ix = self.f, self.ix
        from air.api._index import coerce_index, materialize_index
        import attention_ops

        @hd.body
        def _(tx, ty):
            *Ls, A, W = (p.value for p in hd.params)
            scope = hd.private()

            def buf(n, dtype=bf16, vector=32):
                return air_api.alloc([n], dtype, scope=scope, vector=vector)

            n = self.frame
            kb, vb, qs = buf(n), buf(n), buf(n)
            y = buf(n, f32)
            m, ls = buf(16, f32, 16), buf(16, f32, 16)
            sc = attention_ops.Scratch(scope)
            tx_v, ty_v = materialize_index(tx), materialize_index(ty)

            def run():
                if self.reqs > 1:
                    # this shard's request: its own length
                    L = Ls[0]
                    for st in range(1, self.reqs):
                        L = f.arith.select(
                            f.arith.cmpi(f.arith.CmpIPredicate.eq, ty_v, ix(st)),
                            Ls[st],
                            L,
                        )
                    visible = coerce_index(f.arith.index_cast(f.IndexType.get(), L))
                else:
                    (L,) = Ls
                    visible = coerce_index(hd.params[0]) + ty * 2
                window = coerce_index(hd.params[-1])
                nq = self.stream_frames
                # one get on K's channel for every frame: a runtime trip
                # count cannot share the channel with another
                b0 = self.first_block(L, W)
                frames = f.arith.addi(f.arith.subi(self.blocks(L), b0), ix(nq))
                for fr in f.for_(ix(0), frames, ix(1)):
                    f.ChannelGet(f"pk{h}", kb.value, indices=[tx_v, ty_v])
                    frame = coerce_index(fr)
                    with ops.branch(frame < nq) as is_q:
                        # a stream of its own carries one frame, this shard's
                        with ops.branch(frame == (0 if self.reqs > 1 else ty)):
                            attention_ops.start(kb, qs, y, m, ls, sc)
                    with is_q.otherwise():
                        f.ChannelGet(f"pv{h}", vb.value, indices=[tx_v, ty_v])
                        block = frame - nq + coerce_index(b0)
                        attention_ops.block(
                            qs, kb, vb, y, m, ls, block, visible, window, sc
                        )
                    f.yield_([])
                attention_ops.finish(y, ls, kb, sc)
                if self.reqs > 1:
                    # the token's four heads; the frame's other half is
                    # padding
                    f.ChannelPut(
                        f"po{h}",
                        kb.value,
                        indices=[tx_v, ty_v],
                        offsets=[ix(0)],
                        sizes=[ix(Q_PER_KV * self.dh)],
                        strides=[ix(1)],
                    )
                else:
                    f.ChannelPut(f"po{h}", kb.value, indices=[tx_v, ty_v])

            self.gate(A, run)
            for b in (ls, m, y, qs, vb, kb):
                air_api.dealloc(b)

    def gather(self, slab, qrow):
        """Every shard's output into slab, [token][half][q head][DH / 2]:
        each head's shards into a memory tile of its own (a tile's six
        inbound channels do not take all eight), then both into slab."""
        f, ix = self.f, self.ix
        rows = self.batch * Q_PER_KV * self.dh
        for h in range(self.kv):
            ob = f.AllocOp(self.mem(rows, space=self.l2), [], [])
            ob.operation.attributes["air.memtile_col"] = f.IntegerAttr.get(
                self.i32, self.out_cols[h]
            )
            # a shard's tokens, four heads each
            span = (self.batch // self.shards) * Q_PER_KV * self.dh
            for s in range(self.shards):
                f.ChannelGet(
                    f"po{h}",
                    ob,
                    indices=[ix(0), ix(s)],
                    offsets=[ix(s * span)],
                    sizes=[ix(span)],
                    strides=[ix(1)],
                )
            f.ChannelPut(f"oj{h}", ob)
            f.DeallocOp(ob)
        # half-major columns, [half][q head][dh / 2]: a sliding layer's o
        # projection reads only the first half of each head (its v is at the
        # front of the slot), so its weighted x blocks come first
        half = self.dh // 2
        for h in range(self.kv):
            f.ChannelGet(
                f"oj{h}",
                slab,
                offsets=[ix(0), ix(0), ix(0), ix(h * Q_PER_KV * half)],
                sizes=[ix(self.batch), ix(Q_PER_KV), ix(2), ix(half)],
                strides=[ix(qrow), ix(half), ix(qrow // 2), ix(1)],
            )

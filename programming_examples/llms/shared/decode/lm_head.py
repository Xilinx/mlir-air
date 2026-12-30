# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# The final RMS norm and the vocabulary projection, as FastFlowLM's Qwen3.5
# LM head runs them: a run of its own after the layers. The weights are Q8_0
# blocks (q8.py), or Q4_K blocks (q4k.py, block=q4k).
#
# 8 columns x 4 rows of cores. Every core takes x and the norm weight by
# broadcast, normalises x, then one 32-row block per round: round r, column c,
# row i is row block 32 r + 4 c + i. A column's weights arrive on its two shim
# channels into its memtile, each channel feeding two of its cores one k-block
# each per slot; the four cores' rows of a round meet in the memtile and go
# out on the column's shim.
#
# rows=2 takes two tokens' x and dequantizes each weight block once for both;
# a core's output is its row block for token 0, then for token 1. A vocab
# below the model's takes the first rows only. The cores' work is air.api
# ops; they round down, as FastFlowLM's kernel leaves the core.
import numpy as np

from air import api as air
from air.api import bf16, f32, i32, ops, ui8
from air.api._trace import current_herd
from air.backend.xrt import XRTBackend

from . import q4k, q8

NCOL, NROW, RB = 8, 4, 32
BB = q8.BLOCK_BYTES  # a Q8_0 block: 32 rows x 256 columns


def rms_norm(xw, d, rows, eps):
    """xw = [x_0 .. x_{rows-1} | w]: each x <- x / rms(x) * w in place, as
    FastFlowLM's LM head kernel: the squares summed 16 lanes wide, the lanes
    then added as reduce_add adds them; rms^-1 by the fast inverse square
    root with two Newton steps in scalar f32."""
    p = current_herd().private()
    sq = air.alloc([16], f32, scope=p, vector=16)
    v = air.alloc([1], f32, scope=p)
    u = air.alloc([1], i32, scope=p)
    r = air.alloc([1], f32, scope=p)
    inv_d = float(np.float32(1.0) / np.float32(d))
    w = rows * d
    for t in range(rows):
        x = t * d
        sq[:] = 0.0
        for i in air.sequential(0, d // 16):
            xi = ops.cast(xw[x + 16 * i : x + 16 * i + 16], f32)
            sq[:] = ops.fma(xi, xi, sq[:])
        v[:] = ops.reduce_add(sq[:])
        v[:] = v[:] * inv_d + eps
        u[:] = 0x5F3759DF - (ops.bitcast(v[:], i32) >> 1)
        r[:] = ops.bitcast(u[:], f32)
        for _ in range(2):
            r[:] = r[:] * (1.5 - v[:] * 0.5 * r[:] * r[:])
        for i in air.sequential(0, d // 16):
            xi = xw[x + 16 * i : x + 16 * i + 16]
            wi = xw[w + 16 * i : w + 16 * i + 16]
            xw[x + 16 * i : x + 16 * i + 16] = ops.cast(
                ops.cast(xi, f32) * ops.cast(wi, f32) * r[0:1], bf16
            )


def rounds(vocab):
    """Rounds of NCOL x NROW row blocks for the first `vocab` rows."""
    return -(-vocab // (NCOL * NROW * RB))


def build_module(d, vocab, rows=1, eps=1e-6, block=q8):
    """`eps`: the final norm's, added to the mean square. `block`: the
    weights' block format, q8 or q4k (one row only)."""
    assert rows in (1, 2), f"{rows} rows: the LM head takes 1 or 2"
    assert rows == 1 or block is q8, "two rows take Q8_0 blocks"
    kb, bb = d // 256, block.BLOCK_BYTES
    ob = rows * RB  # a core's output per round
    nrd = rounds(vocab)

    X = air.tensor([rows * d], bf16)
    NW = air.tensor([d], bf16)
    # [column][shim channel][round][k-block][core of the pair][block]
    WL = air.tensor([NCOL, 2, nrd, kb, 2, bb], ui8)
    Y = air.tensor([NCOL, nrd, NROW * ob], bf16)

    ch = air.channel
    # x shares a shim channel with one weight stream, as in FLM: both packet
    pkt = dict(channel_type="npu_dma_packet")
    xb = ch("XB", size=[1, 1], broadcast_shape=[NCOL, NROW], **pkt)
    wl = ch("WL", size=[NCOL, 2], **pkt)
    wc = ch("WC", size=[NCOL, NROW])
    yc = ch("YC", size=[NCOL, NROW])
    yo = ch("YO", size=[NCOL])

    with air.launch(name="lm_head") as launch:

        @launch.body
        def _():
            xb.put(X)
            xb.put(NW)
            for c in range(NCOL):
                for h in range(2):
                    wl.put(WL[c, h, :, :, :, :], indices=[c, h])
                yo.get(Y[c, :, :], indices=[c])
            with air.segment(name="seg") as seg:

                @seg.body
                def _():
                    def l2(shape, col, dt=bf16):
                        return air.alloc(shape, dt, scope=seg.private(), column=col)

                    for c in range(NCOL):
                        for h in range(2):
                            for _r in air.sequential(0, nrd * kb):
                                slot = l2([2, bb], c, ui8)
                                wl.get(slot, indices=[c, h])
                                for s in range(2):
                                    wc.put(slot[s, :], indices=[c, 2 * h + s])
                                air.dealloc(slot)
                        for _r in air.sequential(0, nrd):
                            yb = l2([NROW * ob], c)
                            for i in range(NROW):
                                yc.get(yb[i * ob : (i + 1) * ob], indices=[c, i])
                            yo.put(yb, indices=[c])
                            air.dealloc(yb)

                    with air.herd(
                        [range(NCOL), range(NROW)],
                        name="lm",
                        shape=(NCOL, NROW),
                        at=(0, 2),
                        rounding_mode="downward",
                    ) as h:

                        @h.body
                        def _(tx, ty):
                            p = h.private()
                            xw = air.alloc([(rows + 1) * d], bf16, scope=p, vector=16)
                            words = bb * 8 // block.BLOCK_DTYPE.bits
                            wb = [
                                air.alloc(
                                    [words], block.BLOCK_DTYPE, scope=p, vector=32
                                )
                                for _ in range(2)
                            ]
                            acc = air.alloc([2 * RB], f32, scope=p, vector=32)
                            y = air.alloc([16 + ob], bf16, scope=p, vector=16)
                            sc = block.Scratch(p, rows)
                            xb.get(xw[0 : rows * d], indices=[tx, ty])
                            xb.get(xw[rows * d : (rows + 1) * d], indices=[tx, ty])
                            rms_norm(xw, d, rows, eps)
                            for _r in air.sequential(0, nrd):
                                # two weight buffers, filled alternately
                                for k2 in air.sequential(0, kb // 2):
                                    for half in range(2):
                                        wc.get(wb[half], indices=[tx, ty])
                                        cb = 2 * k2 + half
                                        if rows == 1:
                                            block.step(
                                                xw, wb[half], acc, cb, scratch=sc
                                            )
                                        else:
                                            q8.step2(
                                                xw, wb[half], acc, cb, d, scratch=sc
                                            )
                                if rows == 1:
                                    block.flush(acc, y)
                                else:
                                    q8.flush2(acc, y)
                                yc.put(y[16 : 16 + ob], indices=[tx, ty])

    return launch.build(target="npu2")


def pack_weights(raw, d, vocab, block=q8):
    """Row blocks (block's format) of the first `vocab` rows ->
    [column][channel][round][k-block][core][block]."""
    kb, nrd, bb = d // 256, rounds(vocab), block.BLOCK_BYTES
    raw = np.asarray(raw).view(np.uint8).reshape(-1, kb, bb)[: nrd * NCOL * NROW]
    pad = np.zeros((nrd * NCOL * NROW - raw.shape[0], kb, bb), np.uint8)
    rb = np.concatenate([raw, pad]).reshape(nrd, NCOL, 2, 2, kb, bb)
    return np.ascontiguousarray(rb.transpose(1, 2, 0, 4, 3, 5))


def unpack_logits(y, vocab, rows=1):
    """[column][round][core][row][32] -> logits[vocab], or [rows][vocab]."""
    y = np.asarray(y).reshape(NCOL, rounds(vocab), NROW, rows, RB)
    y = y.transpose(3, 1, 0, 2, 4).reshape(rows, -1)[:, :vocab]
    return y[0] if rows == 1 else y


def compile_lm_head(d, vocab, rows=1, eps=1e-6, block=q8):
    # x is queued ahead of the weights on the shim channel they share
    be = XRTBackend(
        instance_name="lm_head", output_format="elf", allow_deadlock_prone_routing=True
    )
    return be.compile(build_module(d, vocab, rows, eps, block))

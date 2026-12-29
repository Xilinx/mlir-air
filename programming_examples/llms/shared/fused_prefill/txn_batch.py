# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Many row-split GEMM jobs in one run, as FastFlowLM's gen_dq_seq: the
cores only count rounds, so the jobs' shim tasks follow each other in one
runtime sequence, without the per-run command cost and without draining the
array between jobs.

A row-split op's sequence (device._gemm_rs, one job) is
  core RTPs (each core's params, then nrs and nas), each core's "go" lock
  per shim channel one task: BD (blockwrite), its address (DDR patch of
      argument 0 A, 1 B or 2 C), the channel's control, its queue push
  a TCT wait per task
Batch(words, rounds) takes that apart once. build(groups) writes one sequence
for groups of jobs, a group per op (mg): its RTP block with nrs = jobs x
rounds and the go, then per job its tasks with the job's A, B and C byte
offsets added to the patches, the BD ids alternating between two sets, so a
job's tasks go out while the job before it runs. Tokens only on C. A job's
input tasks go first; each of its C tasks k (an op can have several on one
channel: a C drain AIR splits per round) waits first for the job before's C
task k, so a channel's queue never holds more than that op's own C tasks of
it (at most _QUEUE): the command processor must not block on a full queue
while the tokens it would take pile up behind it.
"""

import numpy as np

_BD_SET = 8  # the second BD set: ids + 8
_BD_REGS = 0x20  # a shim BD's registers
_MM2S_QUEUES = (0x1D214, 0x1D21C)
_TOKEN = 1 << 31
_GO = 0x1F000  # a core's lock 0 value: the run's go
_REG = (1 << 20) - 1
_S2MM_QUEUES = (0x1D204, 0x1D20C)  # channel 0, 1
_QUEUE = 4  # a shim DMA channel's task queue


class Batch:
    def __init__(self, words, rounds):
        # here, not at the top: aie.utils imports the XRT runtime, which an
        # engine imported without a device (the format tests) has no use for
        from aie.utils.txn_trace import decode

        w = np.asarray(words, np.uint32)
        ops = decode(w)[1:]
        self.header = w[:4].copy()
        # the core writes, then the shim's
        first = next(i for i, o in enumerate(ops) if o.kind != "write32" or not _row(o))
        assert first, "no core RTPs"
        rtp = ops[:first]
        tasks = [o for o in ops[first:] if o.kind != "tct"]
        waits = [o for o in ops[first:] if o.kind == "tct"]
        assert ops[first + len(tasks) :] == waits, "tasks, then the waits"
        assert not any(_row(o) for o in tasks), "tasks are shim ops"
        # the RTP block: per core its writes, the go last; nrs is the
        # second-last RTP of each core (device._gemm_rs params + [nrs, nas])
        self.rtp = np.concatenate([np.asarray(o.words, np.uint32) for o in rtp])
        per_core, off = {}, 0
        for o in rtp:
            if o.addr & _REG != _GO:
                per_core.setdefault((o.addr >> 20) & 0x3FF, []).append(off + 4)
            off += len(o.words)
        self.nrs = np.array([v[-2] for v in per_core.values()])
        assert (self.rtp[self.nrs] == rounds).all(), "nrs is not the op's rounds"
        assert (self.rtp[[v[-1] for v in per_core.values()]] == 0).all(), "nas"
        self.rounds = rounds
        self.n_rtp = len(rtp)
        # the tasks, in both BD sets; patches' arg_plus words per argument
        t = np.concatenate([np.asarray(o.words, np.uint32) for o in tasks])
        alt = t.copy()
        plus = []  # (word, argument) of every patch's arg_plus
        cut, pos = [0], 0  # task boundaries: a task ends with its queue push
        c_tasks = []  # (task index, column, channel) of the C (S2MM) tasks
        for o in tasks:
            reg = o.addr & _REG
            if o.kind == "blockwrite":
                assert 0x1D000 <= reg < 0x1D000 + 8 * _BD_REGS, hex(reg)
                alt[pos + 2] += _BD_SET * _BD_REGS
            elif o.kind == "patch":
                alt[pos + 6] += _BD_SET * _BD_REGS
                plus.append((pos + 10, o.data[0]))
            elif o.kind == "write32":
                assert reg in _S2MM_QUEUES + _MM2S_QUEUES, hex(reg)
                assert t[pos + 4] & 0xF < _BD_SET
                alt[pos + 4] += _BD_SET
                if reg in _MM2S_QUEUES:  # no token: only C is waited on
                    t[pos + 4] &= ~np.uint32(_TOKEN)
                    alt[pos + 4] &= ~np.uint32(_TOKEN)
                else:
                    c_tasks.append(
                        (len(cut) - 1, (o.addr >> 25) & 0x7F, _S2MM_QUEUES.index(reg))
                    )
            else:
                assert o.kind == "maskwrite32", o.kind
            pos += len(o.words)
            if o.kind == "write32":
                cut.append(pos)
        assert cut[-1] == pos, "tasks end with their queue push"
        # the C waits (S2MM: direction 0 in the TCT's third word), one per C task, matched by column and channel
        cw = [o for o in waits if o.words[2] & 0xFF == 0]
        assert len(cw) == len(c_tasks), "a C wait per C task"
        pending = {}
        for o in cw:
            pending.setdefault(
                ((o.words[2] >> 16) & 0xFF, (o.words[3] >> 24) & 0xFF), []
            ).append(o)
        wait_of = [pending[(c, ch)].pop(0) for _, c, ch in c_tasks]
        per_channel = {}
        for _, c, ch in c_tasks:
            per_channel[(c, ch)] = per_channel.get((c, ch), 0) + 1
        assert max(per_channel.values(), default=0) <= _QUEUE, (
            "C tasks on a channel",
            per_channel,
        )
        is_c = {k for k, _, _ in c_tasks}
        # one job's words, per BD set and with or without the waits for the job before's C: the input tasks, then per
        # C task its wait and the task; and the patches' arg_plus positions in that order
        order = [k for k in range(len(cut) - 1) if k not in is_c] + [
            k for k, _, _ in c_tasks
        ]
        self.tmpl, self.plus_at = {}, {}
        for waited in (False, True):
            parts, at, off = [[], []], [], 0
            for k in order:
                if waited and k in is_c:
                    wv = np.asarray(
                        wait_of[[x for x, _, _ in c_tasks].index(k)].words, np.uint32
                    )
                    for p in (0, 1):
                        parts[p].append(wv)
                    off += len(wv)
                for wpos, arg in plus:
                    if cut[k] <= wpos < cut[k + 1]:
                        at.append((off + wpos - cut[k], arg))
                for p, src in enumerate((t, alt)):
                    parts[p].append(src[cut[k] : cut[k + 1]])
                off += cut[k + 1] - cut[k]
            self.tmpl[waited] = [np.concatenate(x) for x in parts]
            self.plus_at[waited] = (
                np.array([a for a, _ in at], np.int64),
                np.array([g for _, g in at], np.int64),
            )
        self.n_tasks = len(tasks)
        self.final = np.concatenate(
            [np.asarray(o.words, np.uint32) for o in wait_of]
        )  # the last job's C waits
        self.n_waits = len(wait_of)


def _row(o):
    return (o.addr >> 20) & 0x1F


def _job(b, i, off):
    """Job i's words of batch b, off its (A, B, C) byte offsets."""
    w = b.tmpl[i > 0][i % 2].copy()
    at, arg = b.plus_at[i > 0]
    v = (w[at + 1].astype(np.uint64) << np.uint64(32) | w[at]) + off[arg].astype(
        np.uint64
    )
    w[at] = (v & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    w[at + 1] = (v >> np.uint64(32)).astype(np.uint32)
    return w


def build(groups, out=None):
    """One sequence (TXN words) for groups [(batch, offsets)], offsets int64
    [jobs, 3]: each job's byte offsets into arguments 0 (A), 1 (B) and 2 (C),
    added to the op's own. Written into out (uint32, at least size(groups)
    words) when given; returns the words."""
    groups = [(b, off) for b, off in groups if len(off)]
    n = size(groups)
    words = np.empty(n, np.uint32) if out is None else out[:n]
    words[:4] = groups[0][0].header
    pos, n_ops = 4, 0
    for b, off in groups:
        j = len(off)
        r = len(b.rtp)
        words[pos : pos + r] = b.rtp
        words[pos + b.nrs] = j * b.rounds
        pos += r
        for i in range(j):
            w = _job(b, i, np.asarray(off[i], np.int64))
            words[pos : pos + len(w)] = w
            pos += len(w)
        words[pos : pos + len(b.final)] = b.final
        pos += len(b.final)
        n_ops += b.n_rtp + j * b.n_tasks + j * b.n_waits
    assert pos == n, (pos, n)
    words[2], words[3] = n_ops, 4 * n
    return words


def size(groups):
    """Words of build(groups)."""
    return 4 + sum(
        len(b.rtp)
        + len(b.tmpl[False][0])
        + (len(off) - 1) * len(b.tmpl[True][0])
        + len(b.final)
        for b, off in groups
        if len(off)
    )

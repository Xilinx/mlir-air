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
job's tasks go out while the job before it runs; tokens only on C, at most
two jobs in flight (a job's tasks wait for the C of the job two back).
"""

import numpy as np

_BD_SET = 8  # the second BD set: ids + 8
_BD_REGS = 0x20  # a shim BD's registers
_MM2S_QUEUES = (0x1D214, 0x1D21C)
_TOKEN = 1 << 31
_GO = 0x1F000  # a core's lock 0 value: the run's go
_REG = (1 << 20) - 1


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
        self.plus = {0: [], 1: [], 2: []}
        pos = 0
        for o in tasks:
            reg = o.addr & _REG
            if o.kind == "blockwrite":
                assert 0x1D000 <= reg < 0x1D000 + 8 * _BD_REGS, hex(reg)
                alt[pos + 2] += _BD_SET * _BD_REGS
            elif o.kind == "patch":
                alt[pos + 6] += _BD_SET * _BD_REGS
                self.plus[o.data[0]].append(pos + 10)
            elif o.kind == "write32":
                assert reg in (0x1D204, 0x1D20C) + _MM2S_QUEUES, hex(reg)
                assert t[pos + 4] & 0xF < _BD_SET
                alt[pos + 4] += _BD_SET
                if reg in _MM2S_QUEUES:  # no token: only C is waited on
                    t[pos + 4] &= ~np.uint32(_TOKEN)
                    alt[pos + 4] &= ~np.uint32(_TOKEN)
            else:
                assert o.kind == "maskwrite32", o.kind
            pos += len(o.words)
        self.tasks = np.stack([t, alt])
        self.n_tasks = len(tasks)
        self.plus = {a: np.array(v, np.int64) for a, v in self.plus.items()}
        # every patch's arg_plus word and its argument, for hostops.txn_jobs
        self.pos = np.concatenate([self.plus[a] for a in range(3)]).astype(np.int64)
        self.parg = np.concatenate(
            [np.full(len(self.plus[a]), a, np.int32) for a in range(3)]
        )
        # the C waits: S2MM (direction 0 in the TCT's third word)
        cw = [o for o in waits if o.words[2] & 0xFFFF == 0]
        assert len(cw) == len(self.plus[2]), "a C wait per C task"
        self.waits = np.concatenate([np.asarray(o.words, np.uint32) for o in cw])
        self.n_waits = len(cw)


def _row(o):
    return (o.addr >> 20) & 0x1F


def build(groups, out=None):
    """One sequence (TXN words) for groups [(batch, offsets)], offsets int64
    [jobs, 3]: each job's byte offsets into arguments 0 (A), 1 (B) and 2 (C),
    added to the op's own. Written into out (uint32, at least size(groups)
    words) when given; returns the words."""
    from . import hostops as H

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
        m = j * (b.tasks.shape[1] + len(b.waits))
        H.txn_jobs(words[pos : pos + m], b.tasks, b.waits, b.pos, b.parg, off)
        pos += m
        n_ops += b.n_rtp + j * (b.n_tasks + b.n_waits)
    words[2], words[3] = n_ops, 4 * n
    return words


def size(groups):
    """Words of build(groups)."""
    return 4 + sum(
        len(b.rtp) + len(off) * (b.tasks.shape[1] + len(b.waits))
        for b, off in groups
        if len(off)
    )

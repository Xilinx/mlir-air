# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The MoE half of a decode layer on FastFlowLM's GEMV array.

Three cores next to the array, as FLM places them in its GPT-OSS layer:

  router master   the router GEMV, into logits it shares with the slave
  router slave    sorts the logits and starts the top-k experts' weight
                  transfers itself: ``W[idx[i], ...]`` is an L3 slice whose
                  offset the core chose. Gate/up go first, then the softmax;
                  the down transfers wait for the GLU core. It then combines
                  the experts' down rows.
  GLU             gate/up rounds in, activated rows back to the array

Expert rank i runs on array column i, so top_k equals the array's columns.
An expert's weights are ``[row group, col block, row block, bytes]``: the
gate/up row groups (interleaved), then the down ones.

The router is GPT-OSS's (router_gptoss); the GLU kernel is the model's.
"""

from dataclasses import dataclass

from air import api as air
from air.api import bf16, f32, i32

from . import router_gptoss as R


@dataclass
class MoeShape:
    n_experts: int
    top_k: int
    d_pad: int  # the input width the router and experts read
    router_blocks: int  # router GEMV blocks of n_experts x 64
    rg_gu: int  # gate/up row groups of an expert
    rg_dn: int  # down row groups of an expert
    col_block: int  # combine width: one row block of every expert

    @property
    def rg(self):
        return self.rg_gu + self.rg_dn


def _herd(name, at, params=(), rounding_mode=None):
    return air.herd(
        [range(1)],
        name=name,
        shape=(1,),
        at=at,
        params=list(params),
        rounding_mode=rounding_mode,
    )


class Moe:
    def __init__(self, shape, array, router_col=6):
        assert shape.top_k == array.cols, "expert rank i runs on array column i"
        assert (shape.n_experts, shape.top_k) == (R.E, R.TOP_K)
        self.s, self.a = shape, array
        self.col = router_col

    def shared_buffers(self, seg):
        """The logits (master to slave) and the GLU's done signal (to the
        slave). Each side touches each one in a single whole-buffer access."""
        self.logits = air.alloc([self.s.n_experts], bf16, scope=seg.shared())
        self.glu_done = air.alloc([32], bf16, scope=seg.shared())
        # (empty, full) each: the writer holds empty -> full around its
        # access, the reader full -> empty around its own.
        self.logits_tok = (
            air.counting_token(self.logits, init=1),
            air.counting_token(self.logits),
        )
        self.glu_done_tok = (
            air.counting_token(self.glu_done, init=1),
            air.counting_token(self.glu_done),
        )

    def master(self, x_get, wr):
        """Router GEMV: ``x_get(x)`` receives the normed input, ``wr`` brings
        the bias block, then the weight blocks."""
        s = self.s
        # the kernels never set a rounding mode
        with _herd("router_master", (self.col, 4), rounding_mode="downward") as h:

            @h.body
            def _(tx):
                p = h.private()
                x = air.alloc([s.d_pad], bf16, scope=p)
                w = air.alloc([s.n_experts * 64], bf16, scope=p)
                acc = air.alloc([s.n_experts], f32, scope=p, vector=16)
                sc = R.Scratch(p, "master")
                x_get(x)
                wr.get(w)
                R.bias_init(w, acc)
                for j in air.sequential(0, s.router_blocks):
                    wr.get(w)
                    R.mvm(w, x, acc, j, sc)
                self.logits_tok[0].acquire()
                R.flush(acc, self.logits)
                self.logits_tok[1].release()

    def slave(self, W, ebase, dest, out):
        """Top-k, the experts' transfers, and the combine of the ``dest``
        rounds into ``out``. ``ebase`` offsets the expert ids into W's
        leading dimension (e.g. a layer's first expert): an int, or a run-time
        value the herd takes as a parameter."""
        s, a = self.s, self.a

        def fetch(rg0, rg1, idx):
            a.put_weights(lambda i, h: [W[idx[i], rg0:rg1, :, 2 * h : 2 * h + 2, :]])

        params = [] if isinstance(ebase, int) else [ebase]
        with _herd(
            "router_slave", (self.col, 3), params=params, rounding_mode="downward"
        ) as h:

            @h.body
            def _(tx):
                p = h.private()
                idx = air.alloc([s.n_experts], i32, scope=p)
                topw = air.alloc([16], bf16, scope=p, vector=16)
                srt = air.alloc([s.n_experts], bf16, scope=p)
                tok = air.alloc([32], bf16, scope=p)
                d = air.alloc([a.round], bf16, scope=p)
                o = air.alloc([s.col_block], bf16, scope=p)
                sc = R.Scratch(p, "slave")
                # a single read of each shared buffer
                self.logits_tok[1].acquire()
                srt[:] = self.logits[:]
                self.logits_tok[0].release()
                R.select(srt, idx, ebase, sc)
                # FLM issues the gate/up fetches before the softmax
                fetch(0, s.rg_gu, idx)
                R.softmax(topw, sc)
                # and the down fetches once the GLU core is done
                self.glu_done_tok[1].acquire()
                tok[:] = self.glu_done[:]
                self.glu_done_tok[0].release()
                fetch(s.rg_gu, s.rg, idx)
                for rg in air.sequential(0, s.rg_dn):
                    a.out_y.get(d, indices=[0, dest])
                    R.combine(d, topw, o)
                    out.put(o)

    def glu(self, glu_kernel, dest, out, params=(), tail=None, rounding_mode=None):
        """Gate/up rounds (two per slice) through ``glu_kernel`` to ``out``.
        ``tail(u)`` runs after, on the same core (e.g. forwarding the LM
        head's rounds)."""
        a = self.a
        with _herd(
            "glu", (self.col, 2), params=params, rounding_mode=rounding_mode
        ) as h:

            @h.body
            def _(tx):
                p = h.private()
                u = air.alloc([2 * a.round], bf16, scope=p)
                hh = air.alloc([a.round], bf16, scope=p)
                if tail is not None:
                    tail_buf = air.alloc([2 * a.round], bf16, scope=p)
                for sl in air.sequential(0, self.s.rg_gu // 2):
                    a.out_y.get(u[0 : a.round], indices=[0, dest])
                    a.out_y.get(u[a.round : 2 * a.round], indices=[0, dest])
                    glu_kernel(u, hh)
                    out.put(hh)
                self.glu_done_tok[0].acquire()
                self.glu_done[:] = hh[0:32]
                self.glu_done_tok[1].release()
                if tail is not None:
                    tail(u, tail_buf)

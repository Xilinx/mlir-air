# ./python/air/api/_loop.py -*- Python -*-
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A sequential loop inside a herd body.

    for k in air.sequential(0, K, tile_k):
        air.ops.load(a_buf, A[row : row + tm, k : k + tile_k])
        air.ops.dot(a_buf, b_buf, acc=acc)

This emits one ``scf.for`` and hands the body an induction *variable*. The
distinction from a plain Python ``for k in range(...)`` is the whole point:
Python's loop runs at trace time and unrolls, emitting one straight-line copy of
the body per trip against the same L1 buffers. The AIE core that comes out has no
loop in it, so the objectFifo acquire/release pairs that the pipeline would place
inside the loop end up stranded between the unrolled copies, and the kernel
computes with stale operands. A reduction that reuses a buffer across trips --
which is to say, every reduction -- has to reach the compiler as a loop.

This always emits ``scf.for`` -- there is one loop op here and no other. What
varies is the *bound operand*. A bound whose value is known while tracing (a
Python integer, an ``air.symbol``) becomes a constant operand, and the trip
count can be checked here: that the step tiles the extent exactly, that the
range does not run backwards. A bound that is only known at run time becomes an
SSA operand instead, computed by the ops immediately above the loop, and those
checks are skipped because there is nothing yet to check::

    %2 = arith.index_cast %arg : i32 to index    # an air.rtp parameter
    %3 = affine.apply #map()[%2]
    scf.for %i = %c0 to %3 step %c1 { ... }

Three things produce such a bound: an enclosing loop's induction variable, an
``ops.switch`` (which emits an ``scf.index_switch`` yielding an index), and an
``air.rtp`` parameter (an i32 the instruction stream writes per dispatch). All
three arrive as an :class:`IndexExpr` and are told apart from a constant by
``as_const()``.

A bound built from a *tile coordinate* is refused, and that is not the same
question. The herd body is traced once and stands for every core, so a
coordinate-dependent trip count would give each core a different one, and
anything with a channel operation in it would deadlock on the cores that run
fewer trips. A loop variable is uniform across cores and is allowed.
"""

from ._index import IndexExpr

__all__ = [
    "sequential",
    "parallel",
    "aborted_regions",
    "enter_region",
    "exit_region",
]

# Names of the regions whose body exited early (break / return / an exception
# the caller swallowed). Emission still closes the region so the IR stays well
# formed, but the body is short of what was written and the herd would compute
# a partial result, so this is checked once the herd body is finished.
#
# It records the *construct*, not just a count, because ops.branch shares this
# machinery with air.sequential and the two need different advice: a truncated
# loop is fixed by restructuring the bounds, a truncated branch is not a loop
# problem at all. A single counter reported both as "left a loop early".
_ABORTED = []


def aborted_regions():
    return tuple(_ABORTED)


def enter_region():
    """Open one ``ops.branch`` arm, for early-exit bookkeeping."""


def exit_region(aborted, what):
    """Close it, recording ``what`` if its body did not run to the end.

    ``what`` is required rather than defaulted. The two constructs are reported
    differently on purpose -- a loop left early is fixed by restructuring its
    bounds, a truncated branch arm is not a loop problem at all -- so a caller
    that forgot to say which one it was would silently mislabel the diagnostic,
    which is the failure this pair was split up to prevent.
    """
    if aborted:
        _ABORTED.append(what)


def sequential(start, stop=None, step=None, name=None, share_pointers=False):
    """A sequential ``scf.for`` over ``[start, stop)`` in strides of ``step``.

    Yields the induction variable as an :class:`IndexExpr`, so it composes with
    tile coordinates and tensor slices exactly like a herd coordinate does.

    ``share_pointers=True`` lets aiecc address the loop's transfers on one
    buffer, a constant apart, from one pointer, as a hand-written kernel does;
    by default each transfer gets its own. It pays where a pointer each would
    exceed the core's eight pointer registers.
    """
    global _ABORTED

    if stop is None:
        start, stop = 0, start
    if step is None:
        step = 1

    from ._index import IndexExpr as _IndexExpr, coerce_index as _coerce
    from ._trace import RuntimeParam
    from .ops import _Switch

    # A bound decided at runtime -- picked by ops.switch, or read from an
    # air.rtp parameter -- is an index like any other; coerce it here so the
    # dynamic path below sees an IndexExpr rather than refusing a type it has no
    # opinion about. Both, not just the switch: coerce_index handles the two
    # together, and a bound is exactly where a runtime parameter turns up. A
    # per-dispatch context length driving a herd's block loop is the case --
    # fused_decode's attention cores loop ceil(L/16) times, with L an i32 RTP
    # the instruction stream writes.
    # A raw SSA index joins them: coerce_index takes one as a leaf, and a bound
    # a body computed with the raw bindings is exactly where one turns up.
    def _runtime(v):
        return isinstance(v, (_Switch, RuntimeParam)) or (
            str(getattr(v, "type", "")) == "index"
        )

    start, stop, step = (_coerce(v) if _runtime(v) else v for v in (start, stop, step))

    # A bound may be an index expression -- a coordinate, or an enclosing loop's
    # variable. scf.for takes SSA bounds, so nothing here has to fold: what it
    # costs is that the trip count is no longer known at trace time, which only
    # the checks below wanted. flash_attention's temporal-causal variant is the
    # case: its inner loop runs the round's causal prefix, (lx + 1) * NQ blocks,
    # and folding the round axis is what keeps the core inside program memory.
    #
    # as_const() rather than materialize(): asking whether the bound is a
    # constant must not *emit* anything. materialize() writes an affine.apply
    # into the block, which is one op leaked on the constant path (a second
    # apply follows in _dynamic_sequential) and, worse, an op left behind in
    # the block when the spatial-coordinate check below then raises.
    if isinstance(stop, _IndexExpr):
        folded = stop.as_const()
        if folded is not None:
            stop = folded
    dynamic = isinstance(stop, _IndexExpr)
    if dynamic and any(leaf.spatial for leaf in stop.terms):
        # A tile coordinate differs between cores, so a bound built from one
        # gives each core a different trip count. The body is traced once and
        # stands for all of them, and anything with a channel operation in it
        # would then deadlock on the cores that run fewer trips. A loop variable
        # is uniform and is allowed.
        raise TypeError(
            "air.sequential(stop=...) takes a Python integer, an air.symbol, or "
            "an enclosing loop's variable; this bound is built from a tile "
            "coordinate, which differs between cores and would give each a "
            "different trip count"
        )
    if dynamic:
        lo = _as_bound(start, "start")
        st = _as_bound(step, "step")
        if st <= 0:
            raise ValueError(f"air.sequential needs a positive step, got {st}")
        yield from _dynamic_sequential(lo, stop, st, name, share_pointers)
        return

    lo, hi, st = (
        _as_bound(v, n) for v, n in ((start, "start"), (stop, "stop"), (step, "step"))
    )
    if st <= 0:
        raise ValueError(f"air.sequential needs a positive step, got {st}")
    if hi < lo:
        raise ValueError(
            f"air.sequential({lo}, {hi}) counts backwards; stop must be >= start"
        )
    if (hi - lo) % st:
        raise ValueError(
            f"air.sequential({lo}, {hi}, {st}) does not tile its extent exactly: "
            f"{(hi - lo) // st} steps of {st} span {((hi - lo) // st) * st}, past "
            f"the extent of {hi - lo}. air.api has no partial trips, so the last "
            "one would run off the end of whatever it indexes."
        )

    from air.dialects.scf import for_ as scf_for, yield_

    for iv in scf_for(lo, hi, st):
        _mark_shared_pointers(iv, share_pointers)
        completed = False
        try:
            yield IndexExpr.leaf(iv, name or "k")
            completed = True
        finally:
            if not completed:
                _ABORTED.append("air.sequential")
            # Terminate the region either way: leaving a block without a
            # terminator turns a diagnosable "you broke out of a loop" into an
            # MLIR verifier crash somewhere else entirely.
            yield_([])


def _mark_shared_pointers(iv, share_pointers):
    """Let aiecc address this loop's transfers on one buffer from one pointer."""
    if share_pointers:
        from air.ir import UnitAttr

        iv.owner.owner.attributes["aie.share_pointers"] = UnitAttr.get()


def _dynamic_sequential(lo, stop, st, name, share_pointers=False):
    """An air.sequential whose upper bound is only known at run time."""
    from air.dialects import arith
    from air.dialects.scf import for_ as scf_for, yield_
    from air.ir import IndexType

    global _ABORTED

    hi = stop.materialize()
    lo_v = arith.ConstantOp(IndexType.get(), lo)
    st_v = arith.ConstantOp(IndexType.get(), st)
    for iv in scf_for(lo_v, hi, st_v):
        _mark_shared_pointers(iv, share_pointers)
        completed = False
        try:
            yield IndexExpr.leaf(iv, name or "k")
            completed = True
        finally:
            if not completed:
                _ABORTED.append("air.sequential")
            yield_([])


def parallel(start, stop=None, step=None, name=None):
    """An unordered ``scf.forall`` over ``[start, stop)`` in strides of ``step``.

    The counterpart of :func:`sequential`, and not interchangeable with it. Two
    things follow from the trips being unordered rather than merely unrolled,
    and both are load-bearing where staging fans a memtile buffer out to a row
    of cores:

    * **The induction variable may index a channel bundle.** A bundled put is
      one slot of a spatial fan-out, so the index has to name a destination, not
      a point in time; ``air-place-herds`` refuses a temporal one outright --
      *"channel bundle indices must not be temporal scf.for induction
      variables"*.
    * **The trips share one set of buffer descriptors.** Writing the same
      transfers out as a Python ``for`` unrolls them into that many independent
      DMAs, which is not the same design: herd_dataflow's four per-column L3
      reads fit on npu1 inside this loop and do not fit unrolled -- *"no
      ShimNOCTile has sufficient DMA capacity"*.

    Emitted as ``scf.forall``; the pipeline's ``scf-forall-to-parallel`` turns
    it into the ``scf.parallel`` that the hand-written examples spell directly.

    A **grid** -- ``air.parallel([range(nrows), range(2)])`` -- makes one
    ``scf.forall`` with that many induction variables, and yields them as a
    tuple. It is one loop, not nested ones: a spatial fan-out whose destinations
    are a 2-D arrangement of tiles is a single unordered iteration space, and
    nesting two would give the inner one a bundle index derived from the outer's
    variable rather than its own. flash_attention's output gather is the case --
    a 4-way gather over (row, column-within-block).
    """
    global _ABORTED

    if _is_grid(start):
        if stop is not None or step is not None:
            raise TypeError(
                "air.parallel takes either a grid or start/stop/step, not both"
            )
        yield from _parallel_grid(start, name)
        return

    if stop is None:
        start, stop = 0, start
    if step is None:
        step = 1

    lo, hi, st = (
        _as_bound(v, n, "parallel")
        for v, n in ((start, "start"), (stop, "stop"), (step, "step"))
    )
    if st <= 0:
        raise ValueError(f"air.parallel needs a positive step, got {st}")
    if hi < lo:
        raise ValueError(
            f"air.parallel({lo}, {hi}) counts backwards; stop must be >= start"
        )
    if (hi - lo) % st:
        raise ValueError(
            f"air.parallel({lo}, {hi}, {st}) does not tile its extent exactly: "
            f"{(hi - lo) // st} steps of {st} span {((hi - lo) // st) * st}, past "
            f"the extent of {hi - lo}. air.api has no partial trips, so the last "
            "one would run off the end of whatever it indexes."
        )

    from air.ir import InsertionPoint
    from air.dialects.scf import ForallOp, InParallelOp

    op = ForallOp(lower_bounds=[lo], upper_bounds=[hi], steps=[st])
    completed = False
    try:
        with InsertionPoint(op.body):
            yield IndexExpr.leaf(op.induction_variables[0], name or "p")
            completed = True
            # scf.forall's terminator, emitted inside the body region.
            InParallelOp()
    finally:
        if not completed:
            _ABORTED.append("air.parallel")
            with InsertionPoint(op.body):
                InParallelOp()


def _is_grid(value):
    """Is this a list of ranges rather than a single bound?"""
    return isinstance(value, (list, tuple))


def _parallel_grid(grid, name):
    """A multi-dimensional air.parallel: one scf.forall, one IV per axis."""
    from air.ir import InsertionPoint
    from air.dialects.scf import ForallOp, InParallelOp

    global _ABORTED

    bounds = []
    for axis, r in enumerate(grid):
        if not isinstance(r, range):
            raise TypeError(
                f"air.parallel(grid) takes a list of ranges, and axis {axis} is "
                f"{type(r).__name__} {r!r}"
            )
        if r.step <= 0 or r.start > r.stop or (r.stop - r.start) % r.step:
            raise ValueError(
                f"air.parallel axis {axis} is {r!r}, which does not tile its "
                "extent exactly with a positive step"
            )
        bounds.append((r.start, r.stop, r.step))

    op = ForallOp(
        lower_bounds=[b[0] for b in bounds],
        upper_bounds=[b[1] for b in bounds],
        steps=[b[2] for b in bounds],
    )
    completed = False
    try:
        with InsertionPoint(op.body):
            base = name or "p"
            yield tuple(
                IndexExpr.leaf(iv, f"{base}{axis}")
                for axis, iv in enumerate(op.induction_variables)
            )
            completed = True
            InParallelOp()
    finally:
        if not completed:
            _ABORTED.append("air.parallel")
            with InsertionPoint(op.body):
                InParallelOp()


def _as_bound(value, which, what="sequential"):
    if isinstance(value, bool) or not hasattr(value, "__index__"):
        # Say what was rejected, not why it might have been built. This used to
        # assert "a bound computed from a tile coordinate is not supported" for
        # every type it turned away, which named a cause that is usually not the
        # one -- and is not even a general truth any more: air.sequential does
        # take a runtime bound, and only a *spatial* coordinate is refused, by
        # the check that can actually tell.
        extra = ""
        if what == "parallel":
            extra = (
                " air.parallel's bounds are resolved at trace time even where "
                "air.sequential's are not: its index is a channel bundle slot, "
                "which air-to-aie unrolls spatially and cannot do for a count "
                "it does not know."
            )
        raise TypeError(
            f"air.{what}({which}=...) takes a Python integer (or an air.symbol), "
            f"got {type(value).__name__} {value!r}." + extra
        )
    return int(value)

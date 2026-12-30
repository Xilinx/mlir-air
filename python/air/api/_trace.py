# ./python/air/api/_trace.py -*- Python -*-
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Trace-time state, the herd context, and the declarations that feed them.

Nothing here emits IR until a herd body is registered. A DSL program looks like::

    A = air.tensor([M, N], bf16)          # declares a func argument
    with air.launch() as launch:
        @launch.body
        def _():
            with air.herd([range(...), range(...)]) as h:
                @h.body
                def _(tx, ty):
                    ...

Tensors declared before a ``launch`` become that launch's interface, in
declaration order; the launch itself lives in ``_compile.py``, which replays the
recorded body inside an MLIR context once the function signature is known.

Herd grids larger than the physical array are strip-mined: a logical grid of
``G`` tiles on a physical array of ``P`` cores emits ``air.herd sizes=[P...]``
wrapped in an ``scf.for`` nest of ``G // P`` iterations, with the user's ``tx``
bound to ``tx_phys * (G // P) + i`` so each core owns a contiguous block of
tiles. This is the same decomposition the hand-written eltwise kernel performs
manually with its ``chunk_size`` arithmetic.
"""

import functools
import inspect
import itertools
import re

from ._index import IndexExpr, Leaf
from ._value import Buffer, Tensor, Token

__all__ = [
    "Symbol",
    "HerdContext",
    "SegmentContext",
    "Scope",
    "herd",
    "segment",
    "alloc",
    "dealloc",
    "tensor",
    "symbol",
    "wait",
    "current_herd",
    "current_segment",
    "current_launch",
    "set_launch",
    "LaunchState",
    "open_launch_region",
]


# ---------------------------------------------------------------------------
# Trace-time state
# ---------------------------------------------------------------------------

# Tensors and symbols declared since the last launch was opened; air.launch()
# claims them as its interface.
PENDING_TENSORS = []
PENDING_SYMBOLS = []

# The herd currently being traced, and the launch currently being traced.
_CURRENT_HERD = None
_CURRENT_SEGMENT = None
_CURRENT_LAUNCH = None
_ACTIVE_TRACE = None

# The device being traced for. A herd resolves its physical shape when it is
# constructed, which happens while the launch body runs -- so the launch has to
# publish its target here first, otherwise every herd would size itself for the
# default device and then fail placement on the real one.
_CURRENT_TARGET = None

# Default physical herd shape per target, indexed by the rank of the logical
# grid. These are core *counts*, and they are bounded by shim DMA capacity, not
# by how many compute tiles exist: a herd whose cores each stream their operands
# straight from L3 needs a shim channel per core per tensor. Measured against
# this package's three-tensor elementwise kernel, npu1 routes 4 cores and npu2
# routes 8; 16 cores fails placement with "no ShimNOCTile has sufficient DMA
# capacity". A kernel with fewer L3 operands, or one that stages through L2, can
# go wider -- pass shape= to air.herd() to ask for it.
#
# npu3 is the case that shows these are (columns, rows) and not merely a count:
# its entry (None here, see physical_herd) is the device's columns, from the
# target model, by two rows, the most of this kernel that places.
#
# A power-of-two grid cannot use a column count that does not divide it, since
# _resolve_physical only strip-mines exactly; those land on (2, 2). The npu3
# entry is there for grids it divides.
PHYSICAL_HERD = {
    "npu1": {1: (4,), 2: (1, 4)},
    "npu2": {1: (8,), 2: (2, 4)},
    "npu3": None,
}


def physical_herd(target):
    """PHYSICAL_HERD's entry for `target`, by rank of the logical grid."""
    by_rank = PHYSICAL_HERD[target]
    if by_rank is None:
        cols = device_columns(target)
        by_rank = {1: (cols,), 2: (cols, 2)}
    return by_rank


# Resolved against the installed NPU rather than pinned, so one traced program
# runs on whichever generation is present. npu2 is only the answer when there is
# no device to ask (compile-only on a host without XRT).
DEFAULT_TARGET = "auto"
NO_DEVICE_TARGET = "npu2"


# Memory sizes and the column count come from mlir-aie's target model for the
# target, so no generation's figures are written down here; a target the model
# does not know raises at the lookup rather than borrowing another's.
#
# L2 is charged device-wide, every memtile together, not per memtile.
# Charging everything to one memtile is wrong in the harmful direction: it
# rejects designs that run. matrix_multiplication/bf16 at herd 4x4 with an f32
# output stages 608 KB across four memtiles, a configuration CI exercises on
# npu2, and a one-memtile cap refuses it.
#
# The herds do not exist when the L2 allocs run -- the allocs come first -- so
# the column span is not yet known and the check uses the whole device's L2.
# That makes it a test for "certainly impossible" rather than a placement
# prediction, which is all it was ever able to be: the AIE placer owns the real
# answer and reports it accurately.


@functools.lru_cache(maxsize=None)
def _target_model(target):
    from aie.dialects.aie import AIEDevice, get_target_model

    device = getattr(AIEDevice, target, None)
    if device is None:
        raise KeyError(f"no AIE device {target!r}")
    return get_target_model(device)


def l1_bytes(target=None):
    """L1 per compute tile on `target`, defaulting to the one being traced."""
    return _target_model(target or current_target()).get_local_memory_size()


def memtile_bytes(target=None):
    """L2 of one memtile on `target`."""
    return _target_model(target or current_target()).get_mem_tile_size()


def device_columns(target=None):
    return _target_model(target or current_target()).columns()


def core_rows(target=None):
    """Compute-tile rows in each column of `target`."""
    tm = _target_model(target or current_target())
    return sum(tm.is_core_tile(0, r) for r in range(tm.rows()))


def l2_bytes(target=None):
    """L2 across every memtile on `target` -- see the note above on why the
    budget is device-wide rather than per-memtile."""
    tm = _target_model(target or current_target())
    rows = sum(tm.is_mem_tile(0, r) for r in range(tm.rows()))
    return tm.get_mem_tile_size() * rows * tm.columns()


class Trace:
    """Per-build state: the tensors bound to the function being traced."""

    def __init__(self, tensors, module=None):
        self.tensors = tensors
        # The enclosing builtin.module, so that air.extern can place its private
        # func.func declarations at module scope from deep inside a herd body.
        self.module = module
        # Peak declared L1 bytes across the trace, used to explain an
        # out-of-memory failure from the AIE placer in DSL terms.
        self.l1_peak = 0
        # Runtime parameters (air.rtp): scalars computed once and carried into
        # IsolatedFromAbove regions. Threaded into every herd, referenced or
        # not, then dropped by prune_unused_operands -- the same policy as
        # tensors and staged L2 buffers, and for the same reason.
        self.rtps = []


def set_active_trace(trace):
    """Install (or clear) the active trace; returns the previous one."""
    global _ACTIVE_TRACE
    previous, _ACTIVE_TRACE = _ACTIVE_TRACE, trace
    if trace is not None:
        # Channel declarations are placed by construction order, and the map
        # from symbol name to that order describes one module. Two builds in
        # one process (the llms model drivers do several) would otherwise have
        # the second read the first's indices back off same-named channels.
        from ._channel import _reset_declaration_order

        _reset_declaration_order()
    return previous


def set_target(target):
    """Install (or clear) the target being traced for; returns the previous one."""
    global _CURRENT_TARGET
    previous, _CURRENT_TARGET = _CURRENT_TARGET, target
    return previous


def current_target():
    return _CURRENT_TARGET or resolve_target(DEFAULT_TARGET)


def resolve_target(target):
    """Map None/"auto" onto the NPU generation actually installed.

    The herd sizes itself from this (PHYSICAL_HERD) and the backend compiles for
    it, so both have to agree: a design sized for one generation and compiled
    for the other places wrong, and a design compiled for a generation that is
    not plugged in loads without error and computes nothing.
    """
    if target not in (None, "auto"):
        if target not in PHYSICAL_HERD:
            raise ValueError(
                f"unknown target {target!r}; expected 'auto' or one of "
                f"{sorted(PHYSICAL_HERD)}"
            )
        return target
    from air.backend.xrt import detect_target_device

    return detect_target_device(default=NO_DEVICE_TARGET)


def active_trace():
    if _ACTIVE_TRACE is None:
        raise RuntimeError(
            "air.herd(...) must be used inside a launch body; did you forget the "
            "@launch.body decorator?"
        )
    return _ACTIVE_TRACE


def current_herd(required=True):
    if _CURRENT_HERD is None and required:
        raise RuntimeError(
            "this operation must be used inside a herd body (@herd.body)"
        )
    return _CURRENT_HERD


def current_segment(required=True):
    if _CURRENT_SEGMENT is None and required:
        raise RuntimeError(
            "this operation must be used inside a segment body (@segment.body)"
        )
    return _CURRENT_SEGMENT


class LaunchState:
    """The air.launch region being emitted, and whether it is open yet.

    air.launch, air.segment and air.herd each own an iteration space, and each
    is written on the op that has it. A launch with a grid opens its region
    itself, before the body runs. A launch without one opens nothing until a
    segment needs somewhere to sit -- which keeps a kernel that stages nothing
    at the plain `func` + `air.herd` shape its hand-written predecessors have.
    """

    __slots__ = ("ctx", "opened", "coords", "leaves", "reentry", "wave")

    def __init__(self, ctx):
        self.ctx = ctx
        self.opened = False
        # Where to put work traced *after* the region closed, for a gridless
        # launch. Such a launch is opened lazily around the first thing that
        # needs it, so everything after that -- a second segment, a channel get
        # draining the result -- would otherwise be emitted at func scope, as a
        # sibling of the launch instead of a child.
        # (block, tensor block-argument values); None while the region is open,
        # and for a launch with a grid, which stays open for the whole body.
        self.reentry = None
        # This launch's coordinates, as expressions handed to the body, plus the
        # leaves behind them. A nested IsolatedFromAbove region rebinds each
        # leaf's .value to its own block argument.
        self.coords = []
        self.leaves = []
        # The dispatch index of a repeated launch: an scf.for around air.launch,
        # its induction variable threaded in as the last launch operand. Not
        # spatial -- every core of every segment sees the same wave -- which is
        # what makes it usable as a loop bound and as an ops.switch key, where a
        # tile coordinate is refused.
        self.wave = None


class RuntimeParam:
    """A scalar computed once and carried into IsolatedFromAbove regions.

    ``air.rtp(wave < n)`` evaluates the condition where it is written and hands
    the result to every herd as an **i32** operand, to be read back inside with
    ``ops.switch``. i32 rather than index is the whole point:
    ``cloneL2AndL3MemcpysToDeviceOp`` pins INDEX-typed segment arguments to the
    constant 0, so an index-typed parameter folds to one arm and every other
    branch is erased -- in cores as much as in memtiles. An i32 operand is left
    alone and survives as a real per-dispatch parameter.

    Threaded into every herd whether referenced or not, then dropped by
    ``prune_unused_operands``: the tracer cannot know what a body touches until
    it has run it, which is the policy tensors and L2 buffers already follow.
    """

    __slots__ = ("value", "_name")

    def __init__(self, value, name):
        self.value = value
        self._name = name

    def rebind(self, value):
        self.value = value

    def __repr__(self):
        return f"air.rtp({self._name})"

    def as_index(self):
        """Read the parameter back as an index, in the current region."""
        from air.dialects import arith
        from air.ir import IndexType

        return IndexExpr.leaf(arith.index_cast(IndexType.get(), self.value), "rtp")


def rtp(source):
    """A runtime parameter: evaluate ``source`` here, read it inside a herd.

        arm = air.rtp(wave < n_decode)     # once, at segment scope
        with air.herd(...) as h:
            @h.body
            def _(tx, ty):
                with ops.switch(arm):      # the i32 crosses the boundary
                    ...

    ``source`` is a comparison between index expressions, or an index. A
    comparison becomes 1 or 0; an index is cast. Either way the value that
    crosses a region boundary is i32 -- see :class:`RuntimeParam` for why that
    is not incidental.
    """
    from air.dialects import arith
    from air.ir import IntegerType
    from ._cond import Condition, ValueCondition, _as_condition
    from ._index import coerce_index, materialize_index

    i32 = IntegerType.get_signless(32)
    # Already an i32 SSA value: that IS the thing this builds, so take it as
    # given rather than rebuilding it. A body still written against the raw
    # bindings arrives here -- fused_decode's hybrid layer-type arm is an
    # arith.select over the wave index, computed before air.rtp sees it.
    if hasattr(source, "type") and str(getattr(source, "type", "")) == "i32":
        param = RuntimeParam(source, "i32")
        active_trace().rtps.append(param)
        return param
    source = _as_condition(source)
    if isinstance(source, (Condition, ValueCondition)):
        one = arith.ConstantOp(i32, 1).result
        zero = arith.ConstantOp(i32, 0).result
        value = arith.select(source.materialize(), one, zero)
    else:
        index = materialize_index(coerce_index(source))
        if isinstance(index, int):
            value = arith.ConstantOp(i32, index).result
        else:
            value = arith.index_cast(i32, index)
    param = RuntimeParam(value, repr(source))
    active_trace().rtps.append(param)
    return param


def set_launch(state):
    global _CURRENT_LAUNCH
    previous, _CURRENT_LAUNCH = _CURRENT_LAUNCH, state
    return previous


def current_launch():
    if _CURRENT_LAUNCH is None:
        raise RuntimeError(
            "this operation must be used inside a launch body (@launch.body)"
        )
    return _CURRENT_LAUNCH


def open_launch_region(launch, tensors, counts, body, repeat=None, attrs=None):
    """Emit air.launch with ``counts`` as its sizes and run ``body`` inside.

    Block arguments are ids + sizes + operands, so the operands start after two
    entries per axis -- four for the 2-D launch that was the only kind when this
    was written, six for a 3-D one.

    ``repeat`` is ``(lo, hi, step)``: an ``scf.for`` **around** air.launch, its
    induction variable threaded in as the last launch operand. A launch is not
    obliged to be the outermost op -- ``scf.for { air.launch }`` is ordinary AIR
    and is how a per-wave dispatch is written, one device driven N times. That
    is not a grid, which is spatial: every grid point carries its own segment,
    multiplying segment symbols, locks and packet ids, and the 5-bit ``dma_bd``
    Packet ID field caps that at about four launches. The DSL treated the launch
    as the top level because nothing had needed otherwise, not because the
    dialect says so.
    """
    closed = []
    operands = [t.value for t in tensors]

    if repeat is None:
        _emit_launch(launch, tensors, counts, body, operands, attrs, closed)
    else:
        from air.dialects import arith
        from air.dialects.scf import for_ as scf_for, yield_

        from ._index import coerce_index, materialize_index

        # A run-time count is a rank-0 tensor: the func argument itself, at
        # this scope.
        bounds = [materialize_index(coerce_index(v)) for v in repeat]
        bounds = [
            arith.ConstantOp.create_index(b).result if isinstance(b, int) else b
            for b in bounds
        ]
        for _iv in scf_for(*bounds):
            _emit_launch(launch, tensors, counts, body, operands + [_iv], attrs, closed)
            yield_([])

    if closed:
        launch.reentry = closed[0]


def _emit_launch(launch, tensors, counts, body, operands, attrs, closed):
    """One air.launch, with ``operands`` bound into its region."""
    from air.dialects.air import launch as launch_region
    from air.ir import InsertionPoint, UnitAttr

    attributes = {name: UnitAttr.get() for name in (attrs or ())}

    @launch_region(sizes=counts, operands=operands, attributes=attributes)
    def launch_body(*largs):
        launch.opened = True
        launch.leaves = [
            Leaf(largs[axis], f"l{axis}", spatial=True)
            for axis in range(len(launch.ctx.grid))
        ]
        launch.coords = [IndexExpr({leaf: 1}, 0) for leaf in launch.leaves]
        first_operand = 2 * len(counts)
        bound = largs[first_operand : first_operand + len(tensors)]
        extra = largs[first_operand + len(tensors) :]
        launch.wave = IndexExpr.leaf(extra[0], "w") if extra else None
        saved = [t.value for t in tensors]
        for t, v in zip(tensors, bound):
            t.value = v
        # Captured here, published only once this region closes: while it is
        # open the ordinary insertion point is already right, and the block has
        # no terminator to insert ahead of yet.
        closed.append((InsertionPoint.current.block, list(bound)))
        try:
            body()
        finally:
            for t, v in zip(tensors, saved):
                t.value = v


def in_launch_body(emit):
    """Run ``emit()`` inside air.launch's region, opening or re-entering it.

    Everything that has to live inside the launch goes through here: a segment,
    and an L3 channel endpoint, which needs the shim DMA allocation the launch
    brings. Three cases, and the third is the one that used to be missing:

    * the launch carries a grid, so its region is open for the whole body and
      the current insertion point is already right;
    * it is gridless and nothing has needed it yet, so open it now, lazily --
      which is what keeps a kernel that stages nothing at the plain ``func`` +
      ``air.herd`` shape its hand-written predecessors have;
    * it is gridless and was already opened *and closed* around something
      earlier, so step back into its block, ahead of the terminator, with the
      tensors rebound to its block arguments.
    """
    launch = current_launch()
    if not launch.opened:
        # One point, 2-D as air.launch requires.
        open_launch_region(launch, active_trace().tensors, [1, 1], emit)
        return
    if launch.reentry is None:
        emit()
        return

    from air.ir import InsertionPoint

    block, arg_values = launch.reentry
    terminator = block.operations[len(block.operations) - 1]
    tensors = active_trace().tensors
    saved = [t.value for t in tensors]
    for t, v in zip(tensors, arg_values):
        t.value = v
    try:
        with InsertionPoint(terminator):
            emit()
    finally:
        for t, v in zip(tensors, saved):
            t.value = v


def infer_name(fallback, depth=2):
    """Recover ``tile_m`` from the source line ``tile_m = air.symbol()``.

    Cosmetic only: it affects how ``launch.search_space`` and error messages
    read back, never what is emitted.
    """
    try:
        frame = inspect.stack()[depth]
        line = (frame.code_context or [""])[0]
        match = re.match(r"\s*([A-Za-z_]\w*)\s*=", line)
        if match:
            return match.group(1)
    except Exception:
        pass
    return fallback


# ---------------------------------------------------------------------------
# Symbol
# ---------------------------------------------------------------------------


class Symbol:
    """A compile-time integer the DSL leaves open.

    v1 *resolves* symbols rather than searching over them: the value is the
    ``hint`` if given, else the first of ``choices``, else ``default``. The
    resolved binding is recorded in ``launch.search_space`` so a program can
    report what it was compiled with. Autotuning is not implemented -- a symbol
    is a named constant with a recorded provenance, nothing more.
    """

    _counter = itertools.count()

    def __init__(self, choices=None, hint=None, default=64, name=None):
        # `hint` is a single value and `choices` is the candidate list. Getting
        # these the wrong way round otherwise fails deep inside int(), with a
        # message that says nothing about which argument was wrong.
        if hint is not None and not isinstance(hint, int):
            raise TypeError(
                f"air.symbol(hint=...) takes a single integer, got "
                f"{type(hint).__name__} {hint!r}"
                + (
                    "; pass a list of candidates as choices= instead"
                    if isinstance(hint, (list, tuple, set, range))
                    else ""
                )
            )
        if choices is not None:
            if isinstance(choices, int):
                raise TypeError(
                    f"air.symbol(choices=...) takes a sequence of integers, got "
                    f"the single value {choices!r}; did you mean hint={choices!r}?"
                )
            choices = list(choices)
            bad = [c for c in choices if not isinstance(c, int)]
            if bad:
                raise TypeError(
                    f"air.symbol(choices=...) must contain integers; got {bad!r}"
                )
            if not choices:
                raise ValueError("air.symbol(choices=[]) has no candidates")
            if hint is not None and hint not in choices:
                raise ValueError(
                    f"air.symbol(hint={hint}) is not one of choices={choices}"
                )
        self.choices = choices
        self.hint = hint
        self.name = name or infer_name(f"sym{next(Symbol._counter)}", depth=3)
        if hint is not None:
            self.value = int(hint)
        elif self.choices:
            self.value = int(self.choices[0])
        else:
            self.value = int(default)
        PENDING_SYMBOLS.append(self)

    def __index__(self):
        return self.value

    def __int__(self):
        return self.value

    def __repr__(self):
        return f"air.api.symbol({self.name}={self.value})"

    # Comparisons do NOT fold, unlike the arithmetic below. The two have
    # opposite requirements and both are honest: a symbol used as a tile size
    # has to be a Python int, because it sizes a memref; a symbol used as a
    # branch condition has to stay a value, because folding it would delete the
    # scf.if. Which is the whole point of a symbol -- the prototype defines one
    # as "known at dispatch time rather than compile time", and v1 resolving it
    # early is an implementation detail, not licence to compile the branch away.
    # `Condition.materialize()` emits arith.constant + arith.cmpi even when both
    # sides are constant, and air-to-aie's SpecializeScfIfPattern folds it once
    # the herd is unrolled -- so the branch costs nothing and still exists in
    # the IR the compiler is handed.
    def _compare(self, other, predicate, symbol):
        from ._index import coerce_index

        return coerce_index(self)._compare(other, predicate, symbol)

    def __eq__(self, o):
        return self._compare(o, "eq", "==")

    def __ne__(self, o):
        return self._compare(o, "ne", "!=")

    def __lt__(self, o):
        return self._compare(o, "slt", "<")

    def __le__(self, o):
        return self._compare(o, "sle", "<=")

    def __gt__(self, o):
        return self._compare(o, "sgt", ">")

    def __ge__(self, o):
        return self._compare(o, "sge", ">=")

    # Defining __eq__ would otherwise drop the default hash, and a Symbol is
    # kept in PENDING_SYMBOLS and looked up by identity.
    __hash__ = object.__hash__

    # Arithmetic yields plain ints: a resolved symbol is just a constant.
    def __add__(self, o):
        return self.value + int(o)

    __radd__ = __add__

    def __sub__(self, o):
        return self.value - int(o)

    def __rsub__(self, o):
        return int(o) - self.value

    def __mul__(self, o):
        return self.value * int(o)

    __rmul__ = __mul__

    def __floordiv__(self, o):
        return self.value // int(o)

    def __rfloordiv__(self, o):
        return int(o) // self.value

    def __mod__(self, o):
        return self.value % int(o)

    def __eq__(self, o):
        return self.value == int(o)

    def __hash__(self):
        return hash(self.value)


class Scope:
    """A memory scope handle produced by ``herd.private()``."""

    __slots__ = ("kind", "owner")

    def __init__(self, kind, owner):
        self.kind = kind
        self.owner = owner

    def __repr__(self):
        return f"{type(self.owner).__name__}.{self.kind}()"


# ---------------------------------------------------------------------------
# Grid parsing
# ---------------------------------------------------------------------------


class _Dim:
    """One dimension of an iteration space: ``count`` tiles of size ``step``.

    There is no ``start``: the space must begin at 0, enforced below.
    """

    __slots__ = ("step", "count")

    def __init__(self, step, count):
        self.step = step
        self.count = count


def _reject_nonzero_start(start, what):
    """A herd body gets tile *indices*, so a non-zero start cannot survive."""
    if start:
        raise NotImplementedError(
            f"air.api requires a herd iteration space starting at 0; got {what}"
            f" (start={start}). A body receives tile indices and a slice built "
            "from them offsets by index * tile_size, so a non-zero start would "
            "be dropped and the kernel would read the wrong window. Index from "
            "0 and add the start inside the body."
        )


def _dim_from_range(r):
    if len(r) == 0:
        raise ValueError(f"empty iteration range {r}")
    _reject_nonzero_start(r.start, f"range({r.start}, {r.stop}, {r.step})")
    if (r.stop - r.start) % r.step:
        raise ValueError(
            f"iteration range range({r.start}, {r.stop}, {r.step}) does not "
            f"tile its extent exactly: {len(r)} steps of {r.step} span "
            f"{len(r) * r.step}, past the extent of {r.stop - r.start}. "
            "air.api has no partial tiles, so the last tile would read and "
            f"write {len(r) * r.step - (r.stop - r.start)} elements past the "
            "end of the tensor. Use a step that divides the extent."
        )
    return _Dim(r.step, len(r))


def parse_grid(iterable):
    """Parse a range / list of ranges into per-dimension :class:`_Dim`s."""
    if isinstance(iterable, range):
        return [_dim_from_range(iterable)]

    if isinstance(iterable, itertools.product):
        # A product does not expose its input ranges (Python 3.14 removed the
        # __reduce__ that used to return them), so their steps are gone.
        raise TypeError(
            "air.api cannot read the ranges back out of an itertools.product; "
            "pass the grid as a list of ranges instead -- air.herd([range(0, "
            "M, tm), range(0, N, tn)])"
        )

    if isinstance(iterable, (list, tuple)) and all(
        isinstance(r, range) for r in iterable
    ):
        return [_dim_from_range(r) for r in iterable]

    raise TypeError(
        f"cannot use {type(iterable).__name__} as a herd iteration space; "
        "air.api accepts range(...) or a list of ranges [range(...), ...]"
    )


def _largest_divisor_at_most(n, cap):
    for d in range(min(n, cap), 0, -1):
        if n % d == 0:
            return d
    return 1


def _positional_arity(fn):
    sig = inspect.signature(fn)
    return sum(
        1
        for p in sig.parameters.values()
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    )


def _block_position(block, op):
    for i, other in enumerate(block.operations):
        if other.operation == op:
            return i
    raise AssertionError("operation is not in the block it reports as its parent")


def _lift_into(op, ops_in_home):
    """The index in ``ops_in_home`` of ``op``'s ancestor there, or None.

    An index rather than the op itself because the caller is comparing
    positions -- it wants the latest use, and ``ops_in_home`` is in block
    order, so the larger index wins.

    Walks outward by parent rather than by block, which matters: ``.block`` on
    a top-level operation does not return None, it trips an assertion inside
    MLIR and takes the process with it. Anything that walks past the op it was
    looking for therefore has to notice by running out of parents, not by
    asking each one where it lives.
    """
    while op is not None:
        for i, other in enumerate(ops_in_home):
            if other == op:
                return i
        try:
            op = op.parent
        except (ValueError, IndexError):
            return None
    return None


def _last_use_anchor(value, ignore=None):
    """The op in ``value``'s own block after which ``value`` is no longer read.

    A use nested inside a loop keeps the buffer live until the loop as a whole
    is finished, so each use is walked out to the ancestor that sits directly
    in the block the alloc was emitted into. ``ignore`` drops one op from the
    scan, so that a dealloc can ask where the last *other* use was.

    A use that is *not* under that block has no such ancestor, and this is
    where that has to be caught. The buffer would be read where its allocation
    does not reach -- a loop or a branch arm it was declared in has closed --
    and the walk would otherwise run off the top of the IR and abort. Both
    known instances were real: an L2 buffer allocated in a staging loop and
    handed to a later herd, and an L1 buffer allocated in one arm of an
    ops.branch and read after the branch.
    """
    home = value.owner.operation.block
    ops_in_home = [o.operation for o in home.operations]
    anchor = value.owner.operation
    best = _block_position(home, anchor)
    for use in (u for v in _views(value) for u in v.uses):
        op = use.owner.operation
        if ignore is not None and op == ignore:
            continue
        position = _lift_into(op, ops_in_home)
        if position is None:
            raise RuntimeError(
                f"a buffer is used outside the region it was allocated in: the "
                f"allocation sits in a {_region_name(home)} that has already "
                f"closed by the time {op.name} uses it, so it does not reach "
                "that far. Allocate it in the scope where it is read -- above "
                "the loop or the ops.branch rather than inside one."
            )
        if position > best:
            anchor, best = ops_in_home[position], position
    return home, anchor


def _region_name(block):
    """Name the construct owning ``block``, for a diagnostic."""
    owner = block.owner
    return owner.name if owner is not None else "region"


def prune_unused_operands(op):
    """Drop the kernel operands ``op``'s body turned out not to touch.

    ``air.segment`` and ``air.herd`` are IsolatedFromAbove, so anything the
    body reaches has to arrive as an operand -- and the operand list is fixed
    when the op is created, which is *before* the body runs. The tracer
    therefore cannot know what the body will touch at the one moment it has to
    decide, and over-approximates: every tensor, every enclosing coordinate,
    every L2 buffer still in scope. This is the same bind any builder of these
    ops is in, which is why ``canonicalizeHierarchyOpArgs`` exists in
    AIRDialect.cpp to clean up after it.

    Leaving the cleanup to that canonicalization is too late. It runs at PASS
    014, and ``air-dependency`` runs at 008 -- so the dead operands have
    already been read as data dependencies by the time they are removed, and
    the async edges they produced outlive them. In a segment whose herds share
    L1 accumulators, that serialises herds the predecessor leaves
    independent; a loop body with three impure ops instead
    of one fails ``hasNImpureOps(body, 1)`` in
    ``HoistAIRHerdsToSharedRegionPattern``, so the herds never hoist out of
    the loop, never merge, and their L1 accumulators are still herd operands
    when ``air-verify-hierarchy-locality`` rejects them at 043.

    So the over-approximation is undone here, while the body is fresh and its
    uses are visible, rather than left for a pass that runs after the damage.
    The op is rebuilt because an operand list is not resizable in place; the
    traced block moves across unchanged.

    ``air.launch`` is deliberately not pruned: its operands are the kernel
    interface, and ``LaunchState.reentry`` holds its block arguments so a
    later segment can step back into the region.
    """
    from air.ir import DenseI32ArrayAttr, InsertionPoint, Operation

    op = op.operation if hasattr(op, "operation") else op
    segments = op.attributes["operandSegmentSizes"]
    n_async, n_sizes = segments[0], segments[1]
    # Block arguments are ids + sizes + operands, so the operands start after
    # twice the number of size operands.
    ctrl = 2 * n_sizes
    block = op.regions[0].blocks[0]
    dead = [
        i
        for i in range(ctrl, len(block.arguments))
        if not list(block.arguments[i].uses)
    ]
    if not dead:
        return op

    kept = [j for j in range(len(block.arguments) - ctrl) if j + ctrl not in dead]
    base = n_async + n_sizes
    operands = list(op.operands[:base]) + [op.operands[base + j] for j in kept]
    attributes = {name: op.attributes[name] for name in op.attributes}
    attributes["operandSegmentSizes"] = DenseI32ArrayAttr.get(
        [n_async, n_sizes, len(kept)]
    )
    new = Operation.create(
        op.name,
        results=[r.type for r in op.results],
        operands=operands,
        attributes=attributes,
        regions=1,
        ip=InsertionPoint(op),
        loc=op.location,
    )
    # Highest index first: erasing shifts everything after it down.
    for i in reversed(dead):
        block.erase_argument(i)
    block.append_to(new.regions[0])
    for old_result, new_result in zip(op.results, new.results):
        old_result.replace_all_uses_with(new_result)
    op.erase()
    return new


def view_as(base, dtype, shape, at=0, vector=None):
    """See :meth:`Buffer.view_as`."""
    from .types import BlockDType, i8

    shape = [shape] if isinstance(shape, int) else [int(n) for n in shape]
    if (
        not isinstance(base, Buffer)
        or base.dtype is not i8
        or base.space != "L1"
        or len(base.shape) != 1
        or getattr(base, "view_of", None) is not None
    ):
        raise TypeError(
            "view_as reads the bytes of a 1-D i8 L1 buffer from air.alloc, got "
            + (
                f"{base.space} {base.dtype.name} {list(base.shape)}"
                if isinstance(base, Buffer)
                else type(base).__name__
            )
        )
    if not isinstance(at, int) or at < 0 or at % 64:
        raise ValueError(f"view_as: at is a byte offset, a multiple of 64; got {at}")
    count = 1
    for n in shape:
        count *= n
    nbytes = count * (
        dtype.block_bytes if isinstance(dtype, BlockDType) else dtype.itemsize
    )
    if at + nbytes > base.shape[0]:
        raise ValueError(
            f"view_as: {count} {dtype.name} from byte {at} need bytes up to "
            f"{at + nbytes}, past the buffer's {base.shape[0]}"
        )
    if isinstance(dtype, BlockDType):
        if vector is not None:
            raise ValueError(
                f"view_as: a {dtype.name} view is moved, not computed on; it "
                "takes no vector="
            )
        from ._value import Blocks

        region = base._region((slice(at, at + nbytes),), "buffer")
        return Blocks(region.reshape(*shape, dtype.block_bytes), dtype)

    if vector is not None and int(vector) < 0:
        raise ValueError(
            f"view_as: vector width must be >= 0, got {vector} (0 selects the "
            "scalar path)"
        )
    # A memref.view needs its source's identity layout and SSA value in the
    # herd that computes on it: a segment buffer is rebound at the herd's
    # boundary and a per-core one is a strided slab, so neither qualifies.
    scope = getattr(base, "scope", None)
    herd = current_herd(required=False)
    if not (
        herd is not None
        and isinstance(scope, Scope)
        and scope.kind == "private"
        and scope.owner is herd
    ):
        raise TypeError(
            f"view_as: a {dtype.name} view is made in the herd body that "
            "allocates its buffer from <herd>.private(); got a buffer of "
            f"{scope!r}"
        )
    from air.dialects import arith
    from air.dialects.memref import ViewOp
    from air.ir import IndexType, IntegerAttr, MemRefType

    space = MemRefType(base.value.type).memory_space
    view = ViewOp(
        MemRefType.get(shape, dtype.mlir(), memory_space=space),
        base.value,
        arith.ConstantOp(IndexType.get(), IntegerAttr.get(IndexType.get(), at)).result,
        [],
    ).result
    out = Buffer(
        shape,
        dtype,
        scope=base.scope,
        vector_width=(
            dtype.vector_width(current_target()) if vector is None else int(vector)
        ),
        vector_width_explicit=vector is not None,
        target=current_target(),
        value=view,
        space=base.space,
    )
    out.view_of = base
    return out


def _views(value):
    """``value`` and every memref derived from it through view-like ops."""
    out, stack = [], [value]
    while stack:
        v = stack.pop()
        out.append(v)
        for use in v.uses:
            op = use.owner.operation
            if op.name in _VIEW_OPS and op.operands[0] == v:
                stack.extend(op.results)
    return out


# Ops whose result is another name for their first operand's memory.
_VIEW_OPS = (
    "memref.view",
    "memref.subview",
    "memref.collapse_shape",
    "memref.expand_shape",
    "memref.cast",
    "memref.reinterpret_cast",
)


def free_buffers(buffers):
    """End the life of every buffer that ``air.dealloc`` did not already end.

    A buffer's lifetime is a logical property the tracer can see: it ends at
    the last op that reads or writes it. Emitting every dealloc at the end of
    the body instead overstates that lifetime, and the overstatement is not
    free -- it tells the compiler a value is still needed when it is not, so
    the schedule it builds has to keep the buffer available for longer than the
    program requires. In a design where each worker hands its tile to a
    neighbour, that is enough to serialise the hand-off into a cycle and hang
    the herd (``channel_examples/worker_to_worker``).

    Inference is the default rather than the only option: ``air.dealloc``
    exists for a program that wants to say where a buffer dies. This also
    checks those explicit calls, which is the one thing inference cannot get
    wrong and a hand-placed release can.

    Every anchor is computed before any dealloc is emitted, so the deallocs
    this adds cannot themselves count as uses.
    """
    from air.dialects.memref import DeallocOp
    from air.ir import InsertionPoint

    pending = []
    for buf in buffers:
        if buf.released is not None:
            _check_released(buf)
        else:
            pending.append((buf, *_last_use_anchor(buf.value)))

    for buf, home, anchor in pending:
        successor, seen = None, False
        for op in home.operations:
            if seen:
                successor = op.operation
                break
            seen = op.operation == anchor
        # No successor means the anchor is currently last in the block; the
        # region's terminator has not been appended yet, so the end is right.
        with InsertionPoint(successor) if successor else InsertionPoint(home):
            DeallocOp(buf.value)


def _check_released(buf):
    """Reject an air.dealloc that a later use contradicts."""
    release = buf.released
    home, anchor = _last_use_anchor(buf.value, ignore=release)
    if release.block != home:
        raise ValueError(
            "air.dealloc released a buffer from a different region than the "
            "one it was allocated in; release it in the body that allocated "
            "it, so the dealloc is dominated by its alloc"
        )
    if _block_position(home, anchor) > _block_position(home, release):
        raise ValueError(
            f"air.dealloc released this buffer before its last use "
            f"({anchor.name}): a released buffer cannot be read or written "
            "again. Move the air.dealloc after the last op that touches it, "
            "or drop it and let air.api place it there."
        )


def dealloc(buffer):
    """End a buffer's life here, rather than letting the tracer infer it.

    The counterpart to :func:`alloc`. Without it the tracer places the release
    after the last use it observes, which is what a program that does not care
    wants; call this when the program has something to say about the point
    itself -- and on a target with a real allocator behind ``memref.dealloc``,
    that point is a free rather than a scheduling hint.

    Using the buffer afterwards is an error, reported when the body is finished
    rather than at this call: the tracer has to see the rest of the body before
    it can know whether a later use exists.
    """
    from air.dialects.memref import DeallocOp
    from ._value import storage_of

    buffer = storage_of(buffer)
    if getattr(buffer, "view_of", None) is not None:
        raise TypeError(
            "air.dealloc: this is a view_as view, which ends with the buffer it "
            "views; release that buffer instead"
        )
    if not isinstance(buffer, Buffer):
        raise TypeError(
            f"air.dealloc takes a buffer from air.alloc, got "
            f"{type(buffer).__name__}"
        )
    if buffer.released is not None:
        raise ValueError("air.dealloc: this buffer has already been released")
    buffer.released = DeallocOp(buffer.value).operation


# ---------------------------------------------------------------------------
# Segment
# ---------------------------------------------------------------------------


class SegmentContext:
    """A device segment: memtile (L2) scope, with herds nested inside it.

    A segment stages data between L3 and L1 so that a herd's cores read their
    operands from a memtile rather than each streaming from L3 over its own shim
    channel. That is what the hand-written matmul examples all do, and it is the
    reason a wide herd is worth having.

    ``air.launch``, ``air.segment`` and ``air.herd`` are independent ops, and a
    kernel that does not need staging keeps the plain ``func`` + ``air.herd``
    shape. A segment, though, is emitted **inside an ``air.launch``**, because
    the pipeline will not supply one: ``air-insert-launch-around-herd`` wraps a
    *bare* herd in a launch and a segment, and skips a herd that is already
    inside a segment. A segment with no launch above it compiles, and silently
    computes zeros for anything beyond a plain copy -- verified on npu1, and the
    reason every hand-written staging example in the tree nests the two.
    """

    _what = "air.segment"

    def __init__(self, grid=None, name=None, params=None):
        # Runtime parameters this segment takes as operands, the same concept
        # air.herd(params=...) names and for the same reason: their order is
        # part of the region's interface, so it is stated rather than inferred
        # from which ones happen to be live. A segment reads one when the value
        # has to be computed at LAUNCH scope and survive into the segment --
        # fused_decode's hybrid layer-type arm is the case, because deriving it
        # inside the segment instead lets cloneL2AndL3MemcpysToDeviceOp fold it
        # to the wave-0 arm. Left off, a segment takes the launch's coordinates
        # and the tensors, as before.
        self.params = _parse_herd_params(params, name or "seg", "air.segment")
        # A grid here is this segment's *own* iteration space -- air.segment's
        # `sizes`, which the dialect prints as `unroll(...)`. air.launch,
        # air.segment and air.herd each carry one and they are not the same
        # thing: a launch point is a repetition of the whole segment, while a
        # segment point is a spatial copy of the segment body, which air-to-aie
        # lays out across columns or devices. Writing a grid here used to set
        # the *launch's* sizes, which conflated the two and made air.segment's
        # own iteration space unreachable.
        self.dims = parse_grid(grid) if grid is not None else ()
        if len(self.dims) > 2:
            raise NotImplementedError(
                f"an air.segment iteration space is 1-D or 2-D; got "
                f"{len(self.dims)}-D"
            )
        self.grid = tuple(d.count for d in self.dims)
        self.tile_sizes = tuple(d.step for d in self.dims)
        self.name = name or "segment_0"
        self._buffers = []
        # Counting tokens allocated here, passed into nested herds like the
        # buffers they are bound to -- see counting_token.
        self._tokens = []
        self._registered = False
        # This segment's own coordinates, as Leaf objects, bound while the body
        # is traced. A nested herd needs them threaded in as operands, because
        # air.herd is IsolatedFromAbove -- the same reason the segment itself
        # takes the launch's coordinates as operands. Empty for a gridless
        # segment, which is what keeps every existing example's operand list
        # byte-identical.
        self.leaves = []
        # The segment body's own block, bound while the body is traced. It is
        # the top of the scope a nested herd is emitted into, and so the place
        # a walk up the block chain has to stop -- see _staged_in_scope.
        self._entry_block = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, tb):
        # A body that was never registered is the one way to leave this block
        # having emitted nothing at all -- the `with` is pure bookkeeping and
        # every op comes from the decorator. Silently emitting nothing is the
        # worst available outcome: the enclosing ops vanish, the kernel still
        # builds, and on a small grid it still runs and still passes, so
        # neither a hardware test nor an op-count diff notices.
        #
        # Not raised while another exception is propagating: the body itself
        # failing is far more interesting than the body being absent, and
        # replacing it here would bury the real error.
        if exc_type is None and not self._registered:
            raise RuntimeError(
                f"{self._what} was opened but its body was never registered, so "
                "nothing was emitted for this scope and the ops inside it were "
                "traced into the enclosing one. The body is a function decorated "
                "inside the `with`, which means the scope needs a name to "
                f"decorate:\n\n    with {self._what}(...) as scope:\n"
                "        @scope.body\n        def _():\n            ...\n\n"
                "`as scope` is easy to leave off, and without it there is no "
                "variable to hang the decorator on."
            )
        return False

    def private(self):
        """L2 (memtile) scope, shared by every core in the segment."""
        return Scope("private", self)

    def shared(self):
        """L1 scope, but allocated *here* rather than in the herd body.

        A buffer in a herd body lives and dies with one entry into the herd. An
        accumulator cannot: it is zeroed once, added into across every trip of a
        reduction loop that sits at segment scope -- so the herd is entered once
        per trip -- and drained at the end. Allocating it here gives it the
        lifetime of the segment, and the nested herd receives it as an operand
        like any other segment buffer.

        It is still L1, so it is still charged against the 64 KB core budget, and
        each core addresses its own slab of it -- which is why such a buffer is
        allocated with leading herd dimensions and subscripted by tile
        coordinate.
        """
        return Scope("shared", self)

    def per_core(self):
        """L1 allocated here, and every core gets its own copy of the shape.

        The sibling of :meth:`shared`, and the distinction is who addresses the
        slabs. A ``shared()`` buffer is declared with a leading dimension per
        herd axis and the body picks the slab itself. A ``per_core()`` buffer is
        declared in the shape one core uses: the herd that first takes it adds
        the leading dimensions, and every core is handed its own slab, so no
        core can see another's. (An L1 buffer allocated at segment scope is one
        buffer the herd's cores share, so a copy per core has to be spelled out
        this way rather than left for the compiler to infer.)

        What the two have in common is the lifetime, which is the reason to
        allocate at segment scope at all. A buffer in a herd body dies when that
        body ends, so state that has to survive from one herd to the next cannot
        live there. An online softmax split across herds carries its running
        maximum, running sum and running output this way; every herd that uses
        the buffer must have the same grid.

        A kernel reached through air.extern receives the slab whole. It is
        charged against the 64 KB core budget at full size, because that is what
        each core spends on it.
        """
        return Scope("per_core", self)

    def register_buffer(self, buf):
        self._buffers.append(buf)

    @property
    def body(self):
        def decorator(fn):
            if self._registered:
                raise RuntimeError("segment body registered twice")
            self._registered = True
            self._emit(fn)
            return fn

        return decorator

    def _emit(self, fn):
        trace = active_trace()
        n_expected = len(self.dims)
        if _positional_arity(fn) != n_expected:
            raise TypeError(
                f"segment body takes {_positional_arity(fn)} coordinate "
                f"argument(s) but the segment iteration space is "
                f"{n_expected}-D"
                + (
                    "; a segment with no grid is a single instance and its body "
                    "takes no arguments. Outer tiling belongs on air.launch, "
                    "whose coordinates arrive in the launch body"
                    if n_expected == 0
                    else ""
                )
            )

        # A gridless launch still has to exist for a segment to sit in:
        # air-insert-launch-around-herd only wraps a *bare* herd, and skips one
        # already inside a segment, so a segment with no launch above it
        # compiles and silently computes zeros.
        in_launch_body(lambda: self._emit_segment(fn, trace))

    def _emit_segment(self, fn, trace):
        """Emit air.segment inside the already-open air.launch."""
        global _CURRENT_SEGMENT

        from air.dialects.air import segment as segment_region

        tensors = trace.tensors
        segment_self = self
        launch = current_launch()

        # air.segment is IsolatedFromAbove, so a launch coordinate used in this
        # body cannot simply be referenced -- it is threaded in as an operand
        # ahead of the tensors, and rebound to the block argument inside.
        # The launch's grid coordinates, and -- for a repeated launch -- its
        # dispatch index, which is a leaf of the same kind and has to cross the
        # IsolatedFromAbove boundary the same way. Without it, a body that gates
        # on the wave would reference a value from outside the region.
        outer_leaves = list(launch.leaves)
        if launch.wave is not None:
            outer_leaves += [leaf for leaf in launch.wave.leaves()]
        rtps = list(self.params or ())
        operands = (
            [leaf.value for leaf in outer_leaves]
            + [r.value for r in rtps]
            + [t.value for t in tensors]
        )
        sizes = list(self.grid) + [1] * (2 - len(self.grid)) if self.grid else []

        @segment_region(name=self.name, operands=operands, sizes=sizes)
        def segment_body(*args):
            global _CURRENT_SEGMENT

            # Block arguments are ids + sizes + operands, so a segment with an
            # iteration space of its own offsets the operands by 2 * its rank.
            # That rank is the *padded* one -- air.segment's sizes are 2-D like
            # air.launch's -- but the body only ever sees as many coordinates as
            # it declared, so a 1-D grid yields one. This is the same split the
            # launch makes; keeping them symmetric is the point of #1868.
            n = len(sizes)
            declared = len(segment_self.dims)
            segment_self.leaves = [
                Leaf(v, f"u{axis}", spatial=True)
                for axis, v in enumerate(args[:declared])
            ]
            coords = [IndexExpr({leaf: 1}, 0) for leaf in segment_self.leaves]
            bound = args[2 * n :]
            saved_outer = [leaf.value for leaf in outer_leaves]
            for leaf, v in zip(outer_leaves, bound[: len(outer_leaves)]):
                leaf.value = v
            # Rebound in the order the operands were built: outer leaves, then
            # the named runtime parameters, then the tensors. A parameter read
            # inside has to name the block argument, not the launch-scope value
            # it was computed from -- air.segment is IsolatedFromAbove.
            base = len(outer_leaves)
            saved_rtps = [r.value for r in rtps]
            for r, v in zip(rtps, bound[base : base + len(rtps)]):
                r.rebind(v)
            saved = [t.value for t in tensors]
            for t, v in zip(tensors, bound[base + len(rtps) :]):
                t.value = v
            previous, _CURRENT_SEGMENT = _CURRENT_SEGMENT, segment_self
            segment_self._entry_block = args[0].owner
            try:
                fn(*coords)
                free_buffers(segment_self._buffers)
            finally:
                segment_self._buffers.clear()
                for t, v in zip(tensors, saved):
                    t.value = v
                for r, v in zip(rtps, saved_rtps):
                    r.rebind(v)
                for leaf, v in zip(outer_leaves, saved_outer):
                    leaf.value = v
                _CURRENT_SEGMENT = previous

        # The body has run, so what it touched is finally knowable. Herds
        # nested inside pruned themselves as they closed, which is what makes
        # an operand only they had a candidate here too.
        prune_unused_operands(segment_body)


def segment(grid=None, name=None, params=None):
    """A device segment with L2 scope; nest herds inside its body.

    ``params=`` names air.rtp values this segment takes as operands, in order,
    exactly as ``air.herd(params=...)`` does.
    """
    return SegmentContext(grid=grid, name=name, params=params)


# ---------------------------------------------------------------------------
# Herd
# ---------------------------------------------------------------------------


def _staged_in_scope(segment):
    """The segment's L2 buffers that are still live where a herd is going.

    ``air.herd`` is IsolatedFromAbove, so an L2 buffer the body reaches has to
    be passed in as an operand, and the tracer cannot know which ones the body
    touches until it has run it -- so it passes every one it can, and drops the
    unused ones afterwards (``prune_unused_operands``).

    "Can" is the point. A buffer allocated inside an ``air.sequential`` at
    segment scope dies with that loop: by the time a *later* herd is emitted,
    its ``memref.alloc`` sits in a region that has already been closed, and
    naming it as an operand is not merely wasteful but ill-formed -- it does not
    dominate the use. The staging loop in the int4 GEMV is exactly this shape:
    an L2 tile allocated per trip, filled from L3 and forwarded to L1 over a
    channel, with a herd beside it that never touches the buffer at all.

    Left unfiltered that operand reaches ``free_buffers``, which walks the
    buffer's uses out to the block its alloc lives in, finds an ``air.herd``
    that is not under that block, and walks off the top of the IR -- aborting
    the process inside MLIR rather than raising. So the filter is what the
    surrounding comment always claimed: only the ones in scope here.
    """
    if segment is None:
        return []
    return _live_here(segment, segment._buffers)


def _live_here(segment, values):
    """The ones of ``values`` (each with a ``.value``) defined in a block
    visible from the current insertion point, up to ``segment``'s body."""
    from air.ir import InsertionPoint

    top = segment._entry_block
    if top is None:
        return list(values)
    # The blocks whose values are visible here: this one and its ancestors, up
    # to the segment body. The walk stops there rather than running to the
    # module, because `block.owner.operation.block` on the top-level block
    # aborts the process instead of returning None.
    # Ancestry, not dominance -- and those are only the same thing because the
    # tracer appends. A buffer is in segment._buffers here only if its alloc has
    # already been emitted, and a herd is created at the end of its block or
    # ahead of the terminator, so anything sitting in an ancestor block also
    # precedes this point. Checked against an exact dominance test over all 72
    # converted examples: they agree on every buffer. A construct that stepped
    # back into a closed region to allocate would break that, and this check
    # would have to compare positions (Operation.is_before_in_block) rather than
    # just block membership.
    visible, block = set(), InsertionPoint.current.block
    while True:
        visible.add(block)
        if block == top:
            break
        owner = block.owner
        if owner is None:
            break
        block = owner.operation.block
    return [b for b in values if b.value.owner.operation.block in visible]


def _tokens_in_scope(segment):
    """The segment's counting tokens still live where a herd is going, by the
    same rule as its buffers -- see ``_staged_in_scope``."""
    if segment is None:
        return []
    return _live_here(segment, segment._tokens)


class HerdContext:
    """A herd of compute cores over a (possibly strip-mined) tile grid."""

    _what = "air.herd"

    def __init__(
        self,
        iterable,
        name=None,
        shape=None,
        target=None,
        link_with=None,
        at=None,
        params=None,
        rounding_mode=None,
        stack_size=None,
    ):
        self.dims = parse_grid(iterable)
        if len(self.dims) > 2:
            raise NotImplementedError(
                f"air.api supports 1-D and 2-D herd grids; got {len(self.dims)}-D"
            )
        self.name = name or "herd_0"
        self.at = _parse_herd_anchor(at)
        self.rounding_mode = _parse_rounding_mode(rounding_mode, name)
        self.stack_size = _parse_stack_size(stack_size, name)
        self.params = _parse_herd_params(params, self.name)
        self.target = resolve_target(target) if target else current_target()
        self.grid = tuple(d.count for d in self.dims)
        self.tile_sizes = tuple(d.step for d in self.dims)
        self.physical = self._resolve_physical(shape)
        self.repeats = tuple(g // p for g, p in zip(self.grid, self.physical))
        self._buffers = []
        # the largest private L1 total any alloc in the body saw; checked with
        # the segment's L1 buffers the body uses once the body has run
        self._l1_private_peak = 0
        self._registered = False
        # Object files this herd links against: either called through
        # air.extern, or named by link_with= for a lowering that emits the call
        # itself (see require_object).
        self._objects = {}
        # The core's position in the herd, bound while the body is traced.
        self._coords = []
        # Reduction scratch buffers, one per (dtype, lanes), allocated at the
        # top of the body and reused by every reduction under it. See scratch().
        self._scratch = {}
        self._entry_block = None
        if link_with is not None:
            if not isinstance(link_with, str) or not link_with:
                raise TypeError(
                    "air.herd(link_with=...) takes the name of a compiled "
                    'object file, e.g. link_with="extern_func.o"'
                )
            self.require_object(link_with, None)

    def require_object(self, obj, kernel):
        """Record that this herd links against ``obj``.

        ``kernel`` names the symbol an air.extern call reaches for, or is None
        when ``air.herd(link_with=...)`` declared the dependency directly. The
        second form exists because not every reference to an object file is a
        call the DSL emits: ``ops.exp`` on bf16 becomes ``math.exp``, and it is
        the AIE lowering, several passes later, that turns that into a call to
        ``getExpBf16`` in the example's ``extern_func.o``. Nothing at trace time
        writes a func.call, so air.extern -- which exists to emit one -- cannot
        express it, but link_with is needed all the same.

        Several are allowed. A core's link set is exactly that -- a set:
        aie-assign-core-link-files walks the call edges out of each core to the
        func.func declarations carrying link_with and collects a de-duplicated
        list into the core's link_files / link_merge_files. The per-declaration
        attribute is what drives it, and air.extern puts one on every kernel it
        declares. The single string on the herd is the *deprecated* core-level
        spelling, which that pass now merely migrates into the same set, so
        stamping it is only how a link_with= declaration with no call of its own
        reaches the core.

        This used to refuse the second object, on the reading that a herd links
        one file because the attribute holds one name. fused_decode's hybrid is
        the counter-example: its conv herd stages a ShortConv layer and runs
        rope on the same tile, which is two objects by construction.
        """
        # An air.extern call names the symbol it wants; keep that over a bare
        # link_with= declaration of the same file, since it is the more specific
        # of the two in a diagnostic.
        if kernel is not None or obj not in self._objects:
            self._objects[obj] = kernel

    def _resolve_physical(self, shape):
        by_rank = physical_herd(self.target)
        default = by_rank.get(len(self.grid))
        if default is None:
            raise NotImplementedError(
                f"no default herd shape for a {len(self.grid)}-D grid on "
                f"{self.target}; pass shape= to air.herd()"
            )
        if shape is not None:
            shape = tuple(int(s) for s in shape)
            if len(shape) != len(self.grid):
                raise ValueError(
                    f"explicit herd shape {shape} has rank {len(shape)} but the "
                    f"iteration space is {len(self.grid)}-D"
                )
            for g, p in zip(self.grid, shape):
                if p <= 0 or g % p:
                    raise ValueError(
                        f"herd shape {shape} does not evenly divide the logical "
                        f"grid {self.grid}; each dimension must strip-mine exactly"
                    )
            return shape
        # Largest divisor of the logical grid that fits the array: strip-mining
        # is then always exact, so no tile is silently dropped.
        return tuple(
            _largest_divisor_at_most(g, cap) for g, cap in zip(self.grid, default)
        )

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, tb):
        # A body that was never registered is the one way to leave this block
        # having emitted nothing at all -- the `with` is pure bookkeeping and
        # every op comes from the decorator. Silently emitting nothing is the
        # worst available outcome: the enclosing ops vanish, the kernel still
        # builds, and on a small grid it still runs and still passes, so
        # neither a hardware test nor an op-count diff notices.
        #
        # Not raised while another exception is propagating: the body itself
        # failing is far more interesting than the body being absent, and
        # replacing it here would bury the real error.
        if exc_type is None and not self._registered:
            raise RuntimeError(
                f"{self._what} was opened but its body was never registered, so "
                "nothing was emitted for this scope and the ops inside it were "
                "traced into the enclosing one. The body is a function decorated "
                "inside the `with`, which means the scope needs a name to "
                f"decorate:\n\n    with {self._what}(...) as scope:\n"
                "        @scope.body\n        def _():\n            ...\n\n"
                "`as scope` is easy to leave off, and without it there is no "
                "variable to hang the decorator on."
            )
        return False

    def private(self):
        return Scope("private", self)

    def shared(self):
        raise NotImplementedError(
            "air.api has no <herd>.shared(): a buffer allocated in a herd body "
            "is core-local, and it dies when the body ends. For a buffer the "
            "herd's cores share -- an accumulator carried across a reduction "
            "loop at segment scope, say -- use <segment>.shared(), which "
            "allocates L1 with the segment's lifetime and passes it into the "
            "herd as an operand."
        )

    @property
    def body(self):
        def decorator(fn):
            if self._registered:
                raise RuntimeError("herd body registered twice")
            self._registered = True
            self._emit(fn)
            return fn

        return decorator

    def register_buffer(self, buf):
        self._buffers.append(buf)

    def scratch(self, dtype, lanes):
        """An L1 vector the emitter accumulates a long reduction through.

        A reduction longer than one vector has to accumulate across steps, and
        the accumulator cannot be a loop-carried SSA vector: LLVM splits one
        into sub-512-bit pieces the AIE2 backend will not legalize, which is the
        failure ``ops.dot`` documents. Every hand-written kernel this models --
        rms_norm, layer_norm, weighted_rms_norm -- round-trips its partial sums
        through a small L1 buffer instead, so that is what this provides.

        Allocated **at the top of the herd body**, not where the reduction is
        written. A reduction normally sits inside a row loop, and allocating
        there would emit one alloc per trip and leave the dealloc outside the
        region that dominates it. One buffer per (dtype, lanes) serves every
        reduction in the body, which is what the predecessors do by hand.
        """
        from air.ir import InsertionPoint

        _refuse_in_function("a reduction longer than one vector")
        key = (dtype, int(lanes))
        if key in self._scratch:
            return self._scratch[key]
        if self._entry_block is None:
            raise RuntimeError(
                "a reduction scratch buffer was requested outside a herd body"
            )
        with InsertionPoint.at_block_begin(self._entry_block):
            buf = alloc([int(lanes)], dtype, scope=self.private(), _hoisted=True)
        # Kept out of _buffers, which is freed at the end of every strip-mined
        # run. A scratch buffer outlives those: it is allocated once above the
        # strip loop and reused by every trip, so a dealloc inside the loop
        # would free it after the first trip and leave the rest reading a dead
        # buffer. It is freed once, after the strip nest, by _free_scratch.
        self._buffers.remove(buf)
        self._scratch[key] = buf
        return buf

    def _free_scratch(self):
        """Dealloc the reduction scratch, once, after the strip-mined runs."""
        free_buffers(list(self._scratch.values()))
        self._scratch.clear()

    # -- emission -----------------------------------------------------------

    def _emit(self, fn):
        trace = active_trace()
        n_expected = len(self.grid)
        n_actual = _positional_arity(fn)
        if n_actual != n_expected:
            raise TypeError(
                f"herd body takes {n_actual} coordinate argument(s) but the "
                f"iteration space is {n_expected}-D"
            )

        from air.dialects.air import herd as herd_region
        from air.dialects.scf import for_ as range_, yield_

        from ._loop import aborted_regions

        aborted_before = len(aborted_regions())

        tensors = trace.tensors
        # air.herd is IsolatedFromAbove, so an L2 buffer allocated in the
        # enclosing segment has to be passed in explicitly. Every live one is
        # passed, referenced or not -- the same policy already applied to
        # tensors, and the tracer cannot know what the body will touch until it
        # has run it.
        enclosing = current_segment(required=False)
        staged = _staged_in_scope(enclosing)
        # Counting tokens go in on the same terms as the buffers they guard.
        tokens = _tokens_in_scope(enclosing)
        # Every coordinate in scope, threaded in for the same reason the L2
        # buffers are: air.herd is IsolatedFromAbove, so a body that offsets a
        # transfer by an enclosing coordinate cannot simply reference it.
        #
        # Both the launch's and the enclosing segment's, and in that order --
        # outermost first, matching how air.segment already receives the
        # launch's. Passing only the segment's used to be enough by accident:
        # the launch's coordinates were reachable from segment scope, so an
        # example whose outer tiling stayed there worked, and one that carried
        # a launch coordinate *into* the herd emitted an affine.apply on a value
        # defined outside the region and failed verification.
        #
        # Every live one is passed, referenced or not, which is the policy
        # already applied to tensors and to L2 buffers: the tracer cannot know
        # what the body will touch until it has run it. The ones it turns out
        # not to touch are dropped once it has -- see prune_unused_operands,
        # and note that leaving them in place is not merely untidy: they reach
        # air-dependency as data dependencies and serialise herds that have
        # nothing to do with each other.
        outer = list(current_launch().leaves)
        outer += list(enclosing.leaves) if enclosing is not None else []
        # Runtime parameters, unlike tensors and L2 buffers, are NOT safe to
        # thread wholesale. They are the one operand kind whose *order* is part
        # of the herd's interface, and a design with several of them wants a
        # different subset in each herd -- fused_decode's attention herd reads
        # the context length and the layer-type arm, its rope herd only the arm.
        # Passing every live one to every herd would put the wrong value in the
        # wrong position. So: one live parameter threads implicitly (the common
        # case, and unambiguous), and more than one has to be named.
        if self.params is not None:
            rtps = list(self.params)
        elif len(trace.rtps) > 1:
            raise RuntimeError(
                f"air.herd {self.name!r}: {len(trace.rtps)} air.rtp parameters "
                "are live, so which ones this herd reads -- and in what order "
                "-- is ambiguous. Name them: "
                "air.herd(..., params=[length, arm]). They become herd "
                "operands in the order given."
            )
        else:
            rtps = list(trace.rtps)
        # air.herd is always 2-D. A 1-D grid is laid out along x -- [P, 1], the
        # orientation the hand-written eltwise_add kernel uses for its 8-core
        # npu2 config. [1, P] does not place.
        two_d = len(self.physical) == 2
        sizes = list(self.physical) if two_d else [self.physical[0], 1]
        operands = (
            [leaf.value for leaf in outer]
            + [t.value for t in tensors]
            + [b.value for b in staged]
            + [t.value for t in tokens]
            + [r.value for r in rtps]
        )

        herd_self = self

        @herd_region(name=self.name, sizes=sizes, operands=operands)
        def herd_body(*args):
            global _CURRENT_HERD

            coords = list(args[:2])
            inner = args[4:]

            # Inside the herd, tensors and staged L2 buffers resolve to the
            # herd's block arguments, in the order they were passed as operands.
            saved = [t.value for t in tensors]
            saved_staged = [b.value for b in staged]
            saved_tokens = [t.value for t in tokens]
            saved_outer = [leaf.value for leaf in outer]
            saved_rtps = [r.value for r in rtps]
            n_outer = len(outer)
            n_staged = len(staged)
            for leaf, v in zip(outer, inner[:n_outer]):
                leaf.value = v
            base = n_outer + len(tensors)
            for t, v in zip(tensors, inner[n_outer:base]):
                t.value = v
            for i, (b, v) in enumerate(zip(staged, inner[base : base + n_staged])):
                b.value = v
                if getattr(b.scope, "kind", None) == "per_core":
                    # Built on first use, so a herd that never touches the
                    # buffer neither fixes its grid nor keeps its operand.
                    b._materialize = functools.partial(
                        _core_slab,
                        b,
                        v,
                        coords,
                        sizes,
                        herd_self.name,
                        saved_staged,
                        i,
                    )
            base += n_staged
            for t, v in zip(tokens, inner[base : base + len(tokens)]):
                t.value = v
            for r, v in zip(rtps, inner[base + len(tokens) :]):
                r.rebind(v)
            previous, _CURRENT_HERD = _CURRENT_HERD, herd_self

            phys_coords = coords if two_d else coords[:1]
            # The core's own position in the herd, as opposed to the logical
            # tile id the body is handed (which folds in strip-mining). A
            # herd-shared buffer is indexed by this: it has one slab per core,
            # not one per logical tile.
            herd_self._coords = [
                IndexExpr.leaf(c, f"c{axis}", spatial=True)
                for axis, c in enumerate(phys_coords)
            ]
            # Where a reduction's scratch accumulator is allocated, whatever
            # loop or branch the reduction itself sits in. See scratch().
            herd_self._entry_block = args[0].owner
            herd_self._scratch.clear()

            def run(strip_ivs):
                tile_ids = []
                for axis, phys in enumerate(phys_coords):
                    tile = (
                        IndexExpr.leaf(phys, f"t{axis}", spatial=True)
                        * herd_self.repeats[axis]
                    )
                    if herd_self.repeats[axis] > 1:
                        tile = tile + IndexExpr.leaf(strip_ivs[axis], f"i{axis}")
                    tile_ids.append(tile)
                fn(*tile_ids)
                # Each dealloc lands in the block its alloc was emitted into,
                # which under strip-mining is the innermost scf.for body: a
                # dealloc hoisted above that would not be dominated by its
                # alloc.
                free_buffers(herd_self._buffers)
                herd_self._buffers.clear()

            try:
                run_strip_mined(run, herd_self.repeats, range_, yield_)
                # After the strip nest, not inside it: one alloc above the loop
                # needs one dealloc below it.
                herd_self._free_scratch()
            finally:
                herd_self._buffers.clear()
                herd_self._scratch.clear()
                for t, v in zip(tensors, saved):
                    t.value = v
                for b, v in zip(staged, saved_staged):
                    b.value = v
                for t, v in zip(tokens, saved_tokens):
                    t.value = v
                for r, v in zip(rtps, saved_rtps):
                    r.rebind(v)
                for leaf, v in zip(outer, saved_outer):
                    leaf.value = v
                _CURRENT_HERD = previous

        # The deprecated core-level attribute, which holds ONE name.
        # aie-assign-core-link-files builds each core's link set from the
        # per-declaration link_with that air.extern already stamps, and merely
        # migrates this one into the same set -- so it is redundant when every
        # kernel is reached by a call, and cannot express two objects at all.
        # Stamped when there is exactly one, because that is what the
        # hand-written herds emit and matching them keeps the IR identical.
        #
        # With several, only a *declared* one -- an object named by
        # link_with= whose call the DSL never emits, so no func.func carries it
        # and this attribute is its only route to the core (ops.exp on bf16 is
        # the case: it becomes math.exp, and the AIE lowering turns that into a
        # call to getExpBf16 several passes later). Objects reached by an
        # air.extern call need nothing here; their declarations carry
        # link_with and aie-assign-core-link-files traces the call edge.
        # fused_decode's hybrid conv herd is that shape and stamps nothing.
        _declared = [o for o, kern in herd_self._objects.items() if kern is None]
        if len(herd_self._objects) == 1:
            _stamp = next(iter(herd_self._objects))
        elif len(_declared) == 1:
            _stamp = _declared[0]
        elif _declared:
            raise ValueError(
                f"herd '{herd_self.name}' declares link_with for "
                f"{', '.join(sorted(_declared))}. A declared object reaches the "
                "core only through the core-level attribute, which holds one "
                "name; a kernel called through air.extern carries its own and "
                "does not need it."
            )
        else:
            _stamp = None
        if _stamp is not None:
            from air.ir import StringAttr

            herd_body.attributes["link_with"] = StringAttr.get(_stamp)

        # at=(col, row) pins the herd's origin, as air-place-herds reads it.
        if herd_self.at is not None:
            from air.ir import IntegerAttr
            from air.dialects.air import T as _T

            col, row = herd_self.at
            herd_body.attributes["x_loc"] = IntegerAttr.get(_T.i64(), col)
            herd_body.attributes["y_loc"] = IntegerAttr.get(_T.i64(), row)

        # stack_size sizes the herd's cores in air-to-aie, instead of the
        # pass option's size for the whole design.
        if herd_self.stack_size is not None:
            from air.ir import IntegerAttr
            from air.dialects.air import T as _T

            herd_body.attributes["stack_size"] = IntegerAttr.get(
                _T.i32(), herd_self.stack_size
            )

        # The herd is the first thing that knows how many of a shared buffer's
        # leading dimensions are cores, and once its body has run, which of the
        # segment's L1 buffers it touches: those are what its cores hold.
        # Before pruning, while the staged buffers' block arguments still line
        # up with `staged`.
        block = herd_body.regions[0].blocks[0]
        # block arguments: the two tile ids and two sizes, then the operands
        first = 4 + len(outer) + len(tensors)
        used = {
            id(b) for i, b in enumerate(staged) if list(block.arguments[first + i].uses)
        }
        _charge_shared_l1(
            enclosing, len(self.grid), self.name, used, self._l1_private_peak
        )

        # After link_with, because pruning rebuilds the op and carries its
        # attributes across.
        prune_unused_operands(herd_body)

        aborted = aborted_regions()[aborted_before:]
        if aborted:
            # Name the construct that was abandoned. ops.branch shares the
            # region bookkeeping with air.sequential, and reporting a truncated
            # branch as "left a loop early" sends the reader to the wrong line.
            loops = [a for a in aborted if a in ("air.sequential", "air.parallel")]
            if loops:
                raise RuntimeError(
                    f"a body left an {loops[0]} loop early (break, return, or a "
                    "swallowed exception). An air.sequential body is traced once and "
                    "stands for every trip, so an early exit does not shorten the "
                    "loop -- it truncates the body of all of them, and the kernel "
                    "computes a partial result. Restructure the loop bounds instead."
                )
            raise RuntimeError(
                "a body left an ops.branch region early (break, return, or a "
                "swallowed exception). The region is emitted either way, so the "
                "ops written after the exit are simply missing from it, and the "
                "cores that take that branch compute a partial result. Let the "
                "`with` block run to its end."
            )


def run_strip_mined(run, repeats, range_, yield_):
    """Call ``run(ivs)`` inside an scf.for nest over the non-unit repeat factors."""
    axes = [axis for axis, r in enumerate(repeats) if r > 1]

    def rec(level, ivs):
        if level == len(axes):
            full = [None] * len(repeats)
            for axis, iv in zip(axes, ivs):
                full[axis] = iv
            run(full)
            return
        for iv in range_(0, repeats[axes[level]], 1):
            rec(level + 1, ivs + [iv])
            yield_([])

    rec(0, [])


# ---------------------------------------------------------------------------
# Declarations
# ---------------------------------------------------------------------------


def _parse_herd_params(params, name, what="air.herd"):
    """Validate ``params=[...]`` into a tuple of RuntimeParams, or None.

    Shared by air.herd and air.segment; ``what`` names the one that is being
    built, so a bad element is reported against the construct the caller wrote.

    ``None`` means "thread whatever single parameter is live", which is what a
    design with one of them wants and what every herd got before this existed.
    An empty list is not the same thing: it says this herd reads none.
    """
    if params is None:
        return None
    if isinstance(params, RuntimeParam):
        params = [params]
    out = []
    for p in params:
        if not isinstance(p, RuntimeParam):
            raise TypeError(
                f"{what} {name!r}: params= takes values from air.rtp(), got "
                f"{p!r} ({type(p).__name__}). An operand that is a buffer is "
                "passed by using it in the body; params= is only for the "
                "scalars air.rtp builds."
            )
        out.append(p)
    return tuple(out)


def _parse_herd_anchor(at):
    """Validate ``air.herd(at=(col, row))`` into a pair of ints, or None.

    Only the shape of the argument is checked here. Whether the herd actually
    *fits* on the array from that origin is the compiler's to answer -- it knows
    the device's column count and what else is already placed, and it says so
    ("column index (8) must be less than the number of columns in the device").
    Duplicating that check here would mean keeping a second, staler copy of the
    device table.
    """
    if at is None:
        return None
    if isinstance(at, (str, bytes)) or not hasattr(at, "__len__"):
        raise TypeError(
            f"air.herd(at=...) takes a (column, row) pair, got "
            f"{type(at).__name__} {at!r}"
        )
    if len(at) != 2:
        raise ValueError(
            f"air.herd(at=...) takes a (column, row) pair; got {len(at)} "
            f"value(s), {tuple(at)!r}. The anchor is always 2-D even for a 1-D "
            "herd, because the array is."
        )
    out = []
    for value, which in zip(at, ("column", "row")):
        if isinstance(value, bool) or not hasattr(value, "__index__"):
            raise TypeError(
                f"air.herd(at=...) {which} must be a Python integer, got "
                f"{type(value).__name__} {value!r}. Placement is resolved at "
                "trace time; it cannot depend on a coordinate."
            )
        value = int(value)
        if value < 0:
            raise ValueError(f"air.herd(at=...) {which} must be >= 0, got {value}")
        out.append(value)
    return tuple(out)


def herd(
    iterable,
    name=None,
    shape=None,
    target=None,
    link_with=None,
    at=None,
    params=None,
    rounding_mode=None,
    stack_size=None,
):
    """A herd of cores over ``iterable``, strip-mined onto the physical array.

    ``link_with=`` names the object file to stamp on the herd, for a lowering
    that emits its own call into it -- ``ops.exp`` and ``ops.rsqrt`` on bf16 are
    the cases in this tree. It is spelled as the attribute it sets, and as the
    raw ``@herd`` decorator already spells it. For a call the DSL emits itself,
    use air.extern, which sets link_with from the kernel's own declaration.

    ``at=(column, row)`` pins the herd's origin on the array instead of letting
    ``air-place-herds`` choose, by setting the ``x_loc``/``y_loc`` the pass
    reads. Placement is normally the compiler's business and leaving it off is
    the right default, but a design whose herds talk over **cascade** channels
    has no such freedom: a cascade is a physical link between neighbouring
    cores, so a W->E chain only exists if the chain's herds are actually laid
    out W to E on one row.

    ``rounding_mode=`` is how the herd's vector results round to bf16, by its
    ``arith`` rounding mode name ("downward", "to_nearest_even", ...): each
    such op carries it as its ``roundingmode``. Absent, the compiler chooses.
    A herd standing in for a C++ kernel passes the mode that kernel runs in.

    ``stack_size=`` is the stack, in bytes, of each of the herd's cores. Absent,
    the cores take the stack the compile gives the whole design, which has to
    fit the deepest frame of any herd; a herd that needs less can give the
    difference back to its buffers.
    """
    return HerdContext(
        iterable,
        name=name,
        shape=shape,
        target=target,
        link_with=link_with,
        at=at,
        params=params,
        rounding_mode=rounding_mode,
        stack_size=stack_size,
    )


# arith::RoundingMode, by name, in its encoding.
_ROUNDING_MODES = {
    "to_nearest_even": 0,
    "downward": 1,
    "upward": 2,
    "toward_zero": 3,
    "to_nearest_away": 4,
}


# arith::RoundingMode's encoding -> aie::rounding_mode's, as the core's crRnd
# takes it (mlir-aie's aieRoundingMode)
_AIE_ROUNDING = {0: 12, 1: 0, 2: 1, 3: 2, 4: 11}


def _parse_rounding_mode(mode, herd_name):
    if mode is None:
        return None
    if mode not in _ROUNDING_MODES:
        raise ValueError(
            f"herd '{herd_name or 'herd_0'}': rounding_mode={mode!r} is not an "
            f"arith rounding mode; use one of {sorted(_ROUNDING_MODES)}"
        )
    return _ROUNDING_MODES[mode]


def _parse_stack_size(size, herd_name):
    if size is None:
        return None
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise ValueError(
            f"herd '{herd_name or 'herd_0'}': stack_size={size!r} is not a "
            "positive number of bytes"
        )
    # The attribute is an i32; a larger value would be truncated.
    if size >= 2**31:
        raise ValueError(
            f"herd '{herd_name or 'herd_0'}': stack_size={size} does not fit "
            "the i32 stack_size attribute"
        )
    return size


def _require_allocatable(dtype, what):
    """Refuse an element type no buffer can hold. Only i4 is such a type."""
    if getattr(dtype, "allocatable", True):
        return
    raise TypeError(
        f"{what} cannot have element type {dtype}: a DMA moves whole bytes and "
        f"the L1 budget is counted in them, so there is no buffer of half-bytes "
        f"to allocate. {dtype} names what packed *bytes* contain -- read them "
        f"as a byte buffer and reinterpret with air.api.ops.bitcast"
    )


def tensor(shape, dtype, name=None, inout=False):
    """Declare a host-visible L3 array; becomes a kernel argument.

    ``inout=True`` marks a buffer the kernel both reads and writes in place. It
    is exempt from the inputs-then-outputs ordering rule, which exists because
    the XRT invocation passes inputs first and then outputs -- a distinction an
    in-place buffer does not have. It also does not, on its own, satisfy the
    requirement that a kernel write *some* output.
    """
    _require_allocatable(dtype, "air.tensor")
    from .types import BlockDType

    if isinstance(dtype, BlockDType):
        from ._value import Blocks

        shape = [shape] if isinstance(shape, int) else list(shape)
        return Blocks(
            tensor(shape + [dtype.block_bytes], dtype.storage, name, inout), dtype
        )
    t = Tensor(shape, dtype, name=name or infer_name(f"t{len(PENDING_TENSORS)}"))
    t.inout = inout
    PENDING_TENSORS.append(t)
    return t


def _peak_bytes(entries):
    """The most memory live at once, given which branch arm each buffer is in.

    ``entries`` is (arm path, bytes) per buffer, where an arm path is one
    (branch, index) pair per enclosing ops.branch. Buffers in different arms of
    the *same* branch never coexist, so they cost the larger of the two rather
    than both; buffers under different branches are sequential and are summed,
    which is the conservative reading.

    Summing everything, which this did first, rejects designs that fit:
    flash_attention's cascade merge allocates a full accumulator tile in each of
    its two arms, and at dk=dv=128 counting both put a 56 KB body over the 64 KB
    line. The predecessor compiles and runs that configuration.
    """
    here = sum(nbytes for path, nbytes in entries if not path)
    branches = {}
    for path, nbytes in entries:
        if path:
            branches.setdefault(path[0][0], {}).setdefault(path[0][1], []).append(
                (path[1:], nbytes)
            )
    for arms in branches.values():
        here += max(_peak_bytes(rest) for rest in arms.values())
    return here


def _refuse_in_function(what):
    """An air.function's body is a func of its own, which cannot use a buffer
    the herd allocates, and allocates none of its own."""
    herd = current_herd(required=False)
    name = getattr(herd, "_in_function", None)
    if name is not None:
        raise TypeError(
            f"{what} needs a buffer allocated in the herd body, which the body "
            f"of air.function {name!r} cannot reach: allocate it in the herd and "
            "pass it in, or keep the reduction to one vector"
        )


def alloc(
    shape,
    dtype,
    scope=None,
    vector=None,
    column=None,
    split=True,
    mem_bank=None,
    _hoisted=False,
):
    """Allocate a tile: L1 in a herd body, or L2 in a segment body.

    ``mem_bank`` places a core's L1 buffer in that data memory bank. Putting
    a buffer the kernel reads and one a DMA writes at the same time in
    different banks avoids bank conflicts between them.

    ``column`` pins an L2 buffer to one memtile column and ``split=False`` keeps
    it whole. Both are placement, not semantics -- the kernel computes the same
    thing either way -- but on a design that fills the array they decide whether
    it routes at all. flash_attention's temporal-causal variant is the worked
    case: its K/V broadcast buffer sits alone on a central column so its
    switchbox carries nothing else, its four Q relays pin to the even columns so
    place-tiles spreads them instead of piling 32 buffer descriptors on one
    MM2S, and those relays are unsplit because ``air-split-l2-memref`` would
    otherwise partition each into per-tile slices and overflow the shim.
    """
    _require_allocatable(dtype, "air.alloc")
    _refuse_in_function("air.alloc")
    from .types import BlockDType

    if isinstance(dtype, BlockDType):
        from ._value import Blocks

        shape = [shape] if isinstance(shape, int) else list(shape)
        return Blocks(
            alloc(
                shape + [dtype.block_bytes],
                dtype.storage,
                scope=scope,
                vector=vector,
                column=column,
                split=split,
                mem_bank=mem_bank,
                _hoisted=_hoisted,
            ),
            dtype,
        )
    from ._cond import current_arm_path

    arm_path = current_arm_path()
    from air.ir import IntegerAttr, MemRefType
    from air.dialects.air import MemorySpace
    from air.dialects.memref import AllocOp
    from air.extras import types as T

    if scope is None:
        raise ValueError(
            "air.alloc requires scope=<herd>.private() (L1) or "
            "scope=<segment>.private() (L2)"
        )
    if not isinstance(scope, Scope) or scope.kind not in (
        "private",
        "shared",
        "per_core",
    ):
        raise NotImplementedError(
            f"air.api can only allocate in a private, shared or per_core scope, "
            f"got {scope!r}"
        )

    owner = scope.owner
    if isinstance(owner, HerdContext):
        if scope.kind != "private":
            raise NotImplementedError(
                "air.api has no <herd>.shared(); a buffer allocated in a herd "
                "body is core-local. For a buffer the herd's cores share, use "
                "<segment>.shared(), which allocates it at segment scope."
            )
        space, memory_space, capacity, where = (
            "L1",
            MemorySpace.L1,
            l1_bytes(),
            "a herd",
        )
        holder = current_herd()
    elif isinstance(owner, SegmentContext):
        # private() is the memtile; shared() is core L1 with segment lifetime.
        if scope.kind in ("shared", "per_core"):
            space, memory_space, capacity = "L1", MemorySpace.L1, l1_bytes()
        else:
            space, memory_space, capacity = "L2", MemorySpace.L2, l2_bytes()
        where = "a segment"
        holder = current_segment()
    else:
        raise NotImplementedError(
            f"air.api cannot allocate in {scope!r}; use <herd>.private() for L1 "
            "or <segment>.private() for L2"
        )
    if holder is not owner:
        raise RuntimeError(
            f"air.alloc(scope=...) names {where} that is not the one currently "
            "being traced; allocate inside the body of the scope you are asking "
            "for"
        )
    # _hoisted: the caller has already moved the insertion point to the top of
    # the herd body, so the alloc does not land in the loop the caller is
    # standing in and the dominance argument below does not apply. Only
    # HerdContext.scratch sets it, and it is not part of the public signature.
    #
    # A loop body used to be refused here too, on the grounds that the herd
    # frees its buffers after the loop has closed. That was not so:
    # free_buffers anchors each dealloc in the block the *alloc* lives in, so a
    # buffer allocated in a loop is already released inside that loop, which is
    # both dominated and what the hand-written kernels write. The refusal cost
    # real IR -- hoisting the int4 GEMV's per-trip L1 tiles above their loop
    # gives the pipeline one buffer to rotate instead of a fresh one per trip,
    # which is the ping-pong the kernel is built around.
    #
    # A branch arm allocates on the same terms. The arm is a region like the
    # loop body is, and placement treats it the same way: the dealloc lands in
    # the arm beside its alloc, so a tile that only one kind of core needs is
    # written where it is needed rather than hoisted above the branch and paid
    # for by every core.
    #
    # What used to make this unsafe was not the allocation but the diagnosis: a
    # buffer read *after* the arm closed walked off the top of the IR and
    # aborted the process. _last_use_anchor now reports that as an error naming
    # the region, so the bad case is caught and the good case is allowed.
    # 0 is meaningful -- it selects the scalar path. Negative is not, and it
    # would otherwise pass a caller's own `tile % width` guard unnoticed, since
    # Python's modulo is 0 for any divisor of the tile regardless of sign.
    if vector is not None and int(vector) < 0:
        raise ValueError(
            f"air.alloc vector width must be >= 0, got {vector} "
            "(0 selects the scalar path)"
        )

    memref_ty = MemRefType.get(
        [int(s) for s in shape],
        dtype.mlir(),
        memory_space=IntegerAttr.get(T.i32(), memory_space),
    )
    # Reject what is certainly impossible before the AIE placer has to. Note
    # that for L1 the pipeline may additionally ping-pong these, so fitting here
    # is necessary but not sufficient (see the hint on placement failures).
    nbytes = 1
    for extent in shape:
        nbytes *= int(extent)
    nbytes *= dtype.itemsize
    if scope.kind in ("shared", "per_core"):
        # A herd-shared buffer is declared once with one leading dimension per
        # herd axis, and each core addresses exactly one slab of it. Charging
        # the whole thing against one core's 64 KB would reject configurations
        # that fit comfortably -- a 4x4 herd of 16 KB slabs is 256 KB in total
        # and 16 KB per core. How many leading dimensions are the herd is the
        # herd's business, and no herd has been entered yet: this is segment
        # scope. So the charge is deferred to the herd -- see _charge_shared_l1.
        #
        # A per_core buffer has no such ambiguity -- every core spends the whole
        # of it -- but it is deferred alongside, because the two kinds compete
        # for the same 64 KB and only a combined total means anything.
        pass
    else:
        # A segment holds L2 memtile buffers and herd-shared L1 buffers at once,
        # so each budget only counts its own space.
        #
        # Already released buffers are not live, so they are not counted. The
        # tracer's own inferred releases are placed after the body has run and
        # cannot be known here, so this only sees the ones air.dealloc named --
        # which is exactly when a body has something to say about reuse.
        # fused_decode's rms core is the case: it allocates eight K-element
        # tiles but frees each as it finishes, so the peak is half the sum, and
        # charging the sum rejects llama-3.1-8b at 68 KB against a 64 KB tile.
        live = _peak_bytes(
            [
                (getattr(b, "arm_path", ()), _buffer_bytes(b))
                for b in holder._buffers
                if b.space == space and b.released is None
            ]
            + [(arm_path, nbytes)]
        )
        if space == "L1" and isinstance(owner, HerdContext):
            # A core's 64 KB also holds its slab of the segment's L1 buffers
            # the herd uses, and the two are one budget: checked apart, a design
            # that overflows only once they are added up would surface later
            # as a placement failure. Which buffers the herd uses is known once
            # the body has run, so they are checked together then
            # (_charge_shared_l1), against the largest private total seen here.
            owner._l1_private_peak = max(owner._l1_private_peak, live)
        if space == "L1":
            unit, verb = "a compute tile", "has"
        else:
            cols = device_columns()
            unit, verb = f"this device's {cols} memtiles", "have"
        if nbytes > capacity:
            raise ValueError(
                f"air.alloc({list(shape)}, {dtype}) needs {nbytes / 1024:.1f} KB "
                f"but {unit} {verb} {capacity / 1024:.0f} KB of {space}; use a "
                "smaller tile"
            )
        if live > capacity:
            raise ValueError(
                f"{space} budget exceeded: this {where.split()[-1]} body has "
                f"{live / 1024:.1f} KB of live buffers but {unit} {verb} "
                f"{capacity / 1024:.0f} KB; use a smaller tile"
            )

    op = AllocOp(memref_ty, [], [])
    buf = Buffer(
        shape,
        dtype,
        scope=scope,
        # Resolved here rather than inside Buffer: the width depends on the
        # target, and _value.py is deliberately independent of the tracer, which
        # is what knows the target.
        vector_width=(
            dtype.vector_width(current_target()) if vector is None else int(vector)
        ),
        vector_width_explicit=vector is not None,
        target=current_target(),
        value=op.result,
        space=space,
    )
    # Which branch arm this was allocated in, for _peak_bytes above. Set as an
    # attribute rather than a Buffer field: it concerns the budget only, and
    # nothing that reads a Buffer elsewhere should have to know about it.
    if column is not None or not split:
        from air.ir import IntegerAttr, UnitAttr
        from air.extras import types as T2

        if space != "L2":
            raise ValueError(
                f"air.alloc(column=/split=) place a memtile buffer, and this is "
                f"an {space} allocation. Only <segment>.private() buffers live "
                "in a memtile"
            )
        if column is not None:
            if not isinstance(column, int) or column < 0:
                raise TypeError(
                    f"air.alloc(column=...) takes a memtile column index, got "
                    f"{column!r}"
                )
            op.operation.attributes["air.memtile_col"] = IntegerAttr.get(
                T2.i32(), column
            )
        if not split:
            op.operation.attributes["air.no_split"] = UnitAttr.get()
    if mem_bank is not None:
        from air.ir import IntegerAttr
        from air.extras import types as T2

        if space != "L1" or scope.kind != "private":
            raise ValueError(
                "air.alloc(mem_bank=...) applies only to L1 buffers allocated "
                f"with scope=<herd>.private(); this is an {space} allocation "
                f"in a {scope.kind} scope"
            )
        if (
            isinstance(mem_bank, bool)
            or not isinstance(mem_bank, int)
            or not 0 <= mem_bank < 2**31
        ):
            raise TypeError(
                "air.alloc(mem_bank=...) takes a non-negative i32 bank index, "
                f"got {mem_bank!r}"
            )
        op.operation.attributes["aie.mem_bank"] = IntegerAttr.get(T2.i32(), mem_bank)

    buf.arm_path = arm_path if space in ("L1", "L2") else ()
    holder.register_buffer(buf)
    if space == "L1" and scope.kind not in ("shared", "per_core"):
        trace = active_trace()
        trace.l1_peak = max(trace.l1_peak, live)
    return buf


class CountingToken:
    """An ``!air.token``: a count bound to one buffer (``air.token.alloc``).

    ``acquire(n)`` waits until the count is at least ``n`` and takes ``n``;
    ``release(n)`` adds ``n``. Whatever a core did before a release is ordered
    before whatever another core does after the acquire it lets through. This
    is how cores that share an L1 buffer hand it to each other: a writer takes
    the "empty" token and gives the "full" one, a reader the other way round.
    """

    __slots__ = ("value", "buffer")

    def __init__(self, value, buffer):
        self.value = value
        self.buffer = buffer

    def acquire(self, amount=1):
        from air.dialects.air import TokenAcquireOp

        TokenAcquireOp(None, [], self.value, amount=_token_count(amount, "acquire"))

    def release(self, amount=1):
        from air.dialects.air import TokenReleaseOp

        TokenReleaseOp(None, [], self.value, amount=_token_count(amount, "release"))


def _token_count(n, what):
    if not isinstance(n, int) or n < 1:
        raise ValueError(f"a token {what} takes a positive count, got {n!r}")
    # Only a core's acquires and releases become locks; one outside a herd
    # body would be dropped, and whatever waits for it would wait forever.
    if current_herd(required=False) is None:
        raise RuntimeError(
            f"a token {what} belongs in a herd body: only a core's acquires and "
            "releases become locks"
        )
    # 1 is the op's default, left off so the IR reads as written by hand.
    return None if n == 1 else n


def counting_token(buf, init=0):
    """A counting token bound to ``buf``, starting at ``init``.

    ``buf`` is an L1 buffer allocated with ``<segment>.shared()``, and the token
    is allocated beside it, at segment scope, so every herd in scope receives it
    as an operand the way it receives the buffer.
    """
    from air.dialects.air import TokenAllocOp
    from air.ir import Type

    segment = current_segment(required=False)
    if segment is None or current_herd(required=False) is not None:
        raise RuntimeError(
            "air.counting_token is allocated at segment scope, beside the "
            "<segment>.shared() buffer it guards"
        )
    if (
        getattr(buf, "space", None) != "L1"
        or getattr(buf.scope, "kind", None) != "shared"
    ):
        raise TypeError(
            "air.counting_token binds an L1 buffer allocated with "
            f"<segment>.shared(), got {buf!r}"
        )
    if not isinstance(init, int) or init < 0:
        raise ValueError(f"a token's initial count must be >= 0, got {init!r}")
    op = TokenAllocOp(Type.parse("!air.token"), buf.value, init=init or None)
    token = CountingToken(op.result, buf)
    segment._tokens.append(token)
    return token


def _core_slab(buf, arg, coords, sizes, herd_name, outer, index):
    """The calling core's slab of a per_core buffer, built on its first use.

    An L1 buffer allocated at segment scope is one buffer the herd's cores
    share. A per_core buffer is meant as one copy per core, so it is allocated
    as exactly that: a leading dimension per herd axis, and each core addresses
    its own slab at its coordinates. The first herd whose body uses the buffer
    fixes those dimensions: the alloc is re-emitted with them, and that herd's
    operand and block argument take the new type. Every later herd that uses
    the buffer must have the same grid.

    ``arg`` is the herd's block argument for the buffer, and ``outer[index]``
    the value the segment sees, updated when the alloc is re-emitted.
    """
    from air.ir import InsertionPoint, MemRefType, ShapedType, StridedLayoutAttr
    from air.dialects.memref import AllocOp, SubViewOp

    grid = getattr(buf, "core_grid", None)
    if grid is None:
        old_value = outer[index]
        old = old_value.owner
        herd = arg.owner.owner
        herd_uses = [u for u in old_value.uses if u.owner == herd]
        if len(list(old_value.uses)) != len(herd_uses):
            raise RuntimeError(
                "a per_core buffer is used outside a herd; each core has its "
                "own copy, so it can only be used inside one"
            )
        old_ty = MemRefType(old_value.type)
        new_ty = MemRefType.get(
            list(sizes) + list(old_ty.shape),
            old_ty.element_type,
            memory_space=old_ty.memory_space,
        )
        with InsertionPoint(old):
            new = AllocOp(new_ty, [], [])
        for name in list(old.attributes):
            new.operation.attributes[name] = old.attributes[name]
        for use in herd_uses:
            herd.operands[use.operand_number] = new.result
        arg.set_type(new_ty)
        old.erase()
        outer[index] = new.result
        buf.core_grid = list(sizes)
    elif list(grid) != list(sizes):
        raise ValueError(
            f"herd {herd_name!r} is {sizes[0]}x{sizes[1]} but a per_core "
            f"buffer it uses already has one slab per core of a "
            f"{grid[0]}x{grid[1]} herd; herds sharing per_core buffers must "
            "have the same grid"
        )

    ty = MemRefType(arg.type)
    full = list(ty.shape)
    strides = [1] * len(full)
    for i in range(len(full) - 2, -1, -1):
        strides[i] = strides[i + 1] * full[i + 1]
    dyn = ShapedType.get_dynamic_stride_or_offset()
    result = MemRefType.get(
        list(buf.shape),
        ty.element_type,
        layout=StridedLayoutAttr.get(dyn, strides[2:]),
        memory_space=ty.memory_space,
    )
    # At the top of the body, so the slab dominates every use.
    with InsertionPoint.at_block_begin(arg.owner):
        return SubViewOp(
            result,
            arg,
            list(coords[:2]),
            [],
            [],
            [dyn, dyn] + [0] * len(buf.shape),
            [1, 1] + list(buf.shape),
            [1] * len(full),
        ).result


def _buffer_bytes(buf, nlead=0):
    n = buf.dtype.itemsize
    for extent in buf.shape:
        n *= extent
    # A herd-shared buffer is charged per core: its first `nlead` dimensions are
    # the herd, and a core touches one slab.
    for extent in buf.shape[:nlead]:
        n //= int(extent)
    return n


def _charge_shared_l1(segment, nlead, herd_name, used, private_peak=0):
    """Gate a herd's L1 budget: its private buffers' peak and its slab of each
    of the segment's L1 buffers its body uses (ids in ``used``).

    ``<segment>.shared()`` allocates at segment scope, where nothing yet says
    how many of the buffer's leading dimensions are cores rather than tile, or
    which herds touch it. The herd says both once its body has run, so the
    check waits until then; every shared buffer that is used reaches it, since
    only a herd can use one. A herd that does not touch a buffer holds none of
    it: a segment of single-core herds, each sharing buffers with one
    neighbour, fits only if each herd is charged for its own.

    ``per_core()`` buffers are counted here too. Their own charge needs no herd
    -- a core spends the whole of one -- but they share the 64 KB with the
    shared slabs, so only the combined figure is worth checking.
    """
    if segment is None:
        return
    kinds = {}
    for b in segment._buffers:
        kind = getattr(b.scope, "kind", None)
        # A released buffer is not live, here as in alloc().
        if (
            b.space == "L1"
            and kind in ("shared", "per_core")
            and b.released is None
            and id(b) in used
        ):
            kinds.setdefault(kind, []).append(b)
    shared = kinds.get("shared", [])
    per_core = kinds.get("per_core", [])
    if not shared and not per_core:
        return

    # Two sharing models, and the RANK says which.
    #
    # At least one dimension per herd axis is the declared form: the leading
    # dimensions are the cores and what remains is the slab each one owns, so
    # the slab is what it is charged. Exactly nlead is that form with nothing
    # left for the tile, which is a mistake and still raises below.
    #
    # Fewer than nlead cannot be the declared form at all, so it is the other
    # model: a flat buffer whose sharing topology the compiler infers.
    # fused_decode's proj pairs are the case -- each of its eight y tiles is
    # shared across two vertically adjacent cores, which air-to-aie derives
    # from the cross-core RAW and which is not any slab of the 2x4 herd. There
    # is then no slab to charge, so the whole buffer is counted against every
    # core: conservative, and it can only reject a design the declared form
    # would have accepted, never admit an overflow.
    def _shared_lead(b):
        return nlead if len(b.shape) > nlead else 0

    # There is deliberately no error for a shape that leaves no per-core tile.
    # It cannot be decided here: a segment may hold herds of different rank
    # that use the same buffer -- fused_decode's are 1-D and 2-D at once -- so
    # it is rank-equal to one herd and rank-short of another. Sizing stays the
    # check that matters, and it is sound either way because the inferred
    # reading is the conservative one.

    segment_l1 = sum(_buffer_bytes(b, _shared_lead(b)) for b in shared) + sum(
        _buffer_bytes(b) for b in per_core
    )
    live = segment_l1 + private_peak
    budget = l1_bytes()
    if live > budget:
        detail = ", ".join(
            f"{list(b.shape)} {b.dtype} "
            f"({_buffer_bytes(b, lead(b)) / 1024:.1f} KB per core)"
            for group, lead in ((shared, _shared_lead), (per_core, lambda _b: 0))
            for b in group
        )
        raise ValueError(
            f"L1 budget exceeded: the buffers shared across herd {herd_name!r} "
            f"come to {segment_l1 / 1024:.1f} KB per core, {live / 1024:.1f} KB "
            f"with its private ones, but a compute tile has "
            f"{budget / 1024:.0f} KB -- {detail}; use a smaller tile"
        )
    trace = active_trace()
    trace.l1_peak = max(trace.l1_peak, live)


def symbol(choices=None, hint=None, default=64, name=None):
    """A compile-time integer, resolved now and reported in ``search_space``.

    ``name`` overrides the name inferred from the assigning source line, which
    matters when symbols are built in a loop or comprehension and there is no
    ``tile_m = air.symbol()`` line to read.
    """
    return Symbol(choices=choices, hint=hint, default=default, name=name)


def wait(*tokens):
    """Join tokens. AIR builds the real dependency graph from program order."""
    for t in tokens:
        if not isinstance(t, Token):
            raise TypeError(f"air.wait expects tokens, got {type(t).__name__}")
    return Token()

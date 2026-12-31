# ./python/air/api/ops.py -*- Python -*-
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Memory transfers and elementwise compute.

Re-exported by :mod:`air.api`, so importing the package is enough::

    from air import api as air

    air.ops.load(buf, A[window])

The transfer ops (``load``, ``store``) return a :class:`~air.api._value.Token`.
AIR builds its real asynchronous dependency graph from program order in the
``air-dependency`` pass, so a v1 token carries no SSA value -- it exists so that
``dependency=`` can be type-checked instead of silently ignored.

Elementwise compute ops (``maximum``, ``minimum``, ``relu``, ``tanh``, ``exp``,
``exp2``, ``rsqrt``, and the ``sigmoid``/``silu``/``gelu`` compositions built
on them) build lazy expression nodes instead, and return a
:class:`~air.api._value.BufferExpr`.

``reduce_add`` and ``reduce_max`` build such a node too, but it is the one whose
shape differs from its operand's: it collapses the innermost axis. That is why a
reduction has to be the whole right-hand side rather than nesting inside a
larger expression.

``dot`` is a statement rather than an expression: it accumulates into a buffer
and returns a Token, matching the signature the API proposal specified. On rank-6
operands it becomes the blocked contraction the AIE2 matmul intrinsic wants,
whose block layout the caller builds with ``reshape``/``transpose`` on the DMA.

The remaining compute ops from the wider API proposal (``stack``, ``dequant``,
``atomic_add``) are not implemented. They raise rather than returning a
plausible-looking placeholder: a DSL that accepts an op it cannot lower
produces a kernel that runs and is silently wrong.
"""

from ._cond import (
    Branch,
    Condition,
    SwitchRegion,
    branch,
    switch_region,
)  # noqa: F401,E501
from ._value import (
    Blocks,
    Buffer,
    BufferExpr,
    BufferSlice,
    Tensor,
    TensorSlice,
    Token,
    require_movable,
    storage_of,
)
from .types import require_computable, require_signless

__all__ = [
    "branch",
    "load",
    "store",
    "copy",
    "fill",
    "cast",
    "bitcast",
    "maximum",
    "minimum",
    # equal/not_equal/select were added with the comparison operators and were
    # never listed here, so `from air.api.ops import *` silently omitted them.
    # Corrected while adding fma rather than left as a trap for the next entry.
    "equal",
    "not_equal",
    "select",
    "fma",
    "reduce_add",
    "reduce_max",
    "argmax",
    "switch",
    "relu",
    "tanh",
    "erf",
    "exp",
    "exp2",
    "rsqrt",
    "Lut",
    "linear_approx",
    "lookup",
    "sigmoid",
    "silu",
    "gelu",
    "dot",
    "encode_bfp16",
]


def _check_dependency(dependency):
    if dependency is None:
        return
    deps = dependency if isinstance(dependency, (list, tuple)) else [dependency]
    for d in deps:
        if not isinstance(d, Token):
            raise TypeError(
                f"dependency= expects a Token (or list of them), got "
                f"{type(d).__name__}"
            )


def _padding(src, src_ep, pad_before, pad_after, direction):
    """Check pad_before/pad_after and return them as two lists of ints.

    There is one entry per axis of the source region, as dma_memcpy_nd takes
    them; the zeros are added on the read side. Only a memtile can read with
    padding, so the source has to be an L2 buffer. An omitted list means no
    padding on that side.
    """
    if pad_before is None and pad_after is None:
        return None
    if not isinstance(src, (Buffer, BufferSlice)) or _space(src) != "L2":
        raise ValueError(
            f"air.api.ops.{direction}: padding needs an L2 source, since only "
            f"the memtile DMA can add zeros on the read; the source is "
            f"{src_ep.what} in {_space(src) or 'L3'}"
        )
    rank = len(src_ep.pattern[1]) if src_ep.pattern is not None else len(src_ep.sizes)
    pads = []
    for name, pad in (("pad_before", pad_before), ("pad_after", pad_after)):
        pad = [0] * rank if pad is None else list(pad)
        if len(pad) != rank:
            raise ValueError(
                f"air.api.ops.{direction}: {name} has {len(pad)} entries but "
                f"the source region has {rank} axes"
            )
        for p in pad:
            if isinstance(p, bool) or not isinstance(p, int) or not 0 <= p <= 65535:
                raise ValueError(
                    f"air.api.ops.{direction}: {name} entries must be integers "
                    f"in [0, 65535], got {pad}"
                )
        pads.append(pad)
    return pads


def _space(obj):
    if isinstance(obj, BufferSlice):
        return obj.buffer.space
    return getattr(obj, "space", None)


def _padded(src_ep, pads):
    """The source endpoint as the destination sees it, padding included."""
    if pads is None:
        return src_ep
    before, after = pads
    if src_ep.pattern is None:
        # A whole buffer: spell out its row-major walk so the padding has
        # sizes to attach to.
        strides, run = [], 1
        for n in reversed(src_ep.sizes):
            strides.insert(0, run)
            run *= n
        src_ep.pattern = ([0] * len(src_ep.sizes), list(src_ep.sizes), strides)
    sizes = src_ep.pattern[1]
    padded = tuple(int(n) + b + a for n, b, a in zip(sizes, before, after))
    # A micro-tiled source is walked at a different rank than its logical
    # shape, so only the element count can be compared.
    is_view = src_ep.is_view or len(sizes) != len(src_ep.sizes)
    return _Endpoint(
        src_ep.value,
        src_ep.dtype,
        padded,
        src_ep.pattern,
        tensor=src_ep.tensor,
        what=f"padded {src_ep.what}",
        is_view=is_view,
    )


# A transfer endpoint is a whole buffer, a region of one, or a region of a
# global tensor. `Endpoint` normalises the three into (value, dtype, sizes,
# access pattern) so load and store can be written once for every level of the
# memory hierarchy -- L3 to L2, L2 to L1, L1 to L2, L2 to L3.
class _Endpoint:
    __slots__ = ("value", "dtype", "sizes", "pattern", "tensor", "what", "is_view")

    def __init__(
        self, value, dtype, sizes, pattern, tensor=None, what="buffer", is_view=False
    ):
        self.value = value
        self.dtype = dtype
        self.sizes = sizes
        # None means "the whole memref": dma_memcpy_nd prints that as [] [] [].
        self.pattern = pattern
        self.tensor = tensor
        self.what = what
        # True when `sizes` describes a reshaped or transposed view, whose rank
        # and axis order need not match the other endpoint's. See _check_pair.
        self.is_view = is_view


def _endpoint(obj, direction, role):
    obj = storage_of(obj)
    require_movable(obj, direction)
    sizes = getattr(obj, "sizes", None)
    if (
        sizes is not None
        and not direction.startswith("channel.")
        and not all(isinstance(s, int) for s in sizes)
    ):
        raise ValueError(
            f"{direction}: this region's sizes {list(sizes)} are known only at "
            "run time, which only a channel put or get can carry"
        )
    if getattr(obj, "readonly", False) and (
        role == "destination" or direction == "channel.get"
    ):
        raise ValueError(
            f"{direction}: a broadcast_to view is read-only (it repeats elements "
            "with stride 0), so it cannot be written; it is a source only"
        )
    if isinstance(obj, Buffer):
        if obj.value is None:
            raise RuntimeError("buffer used before allocation")
        return _Endpoint(obj.value, obj.dtype, obj.shape, None, what="buffer")
    if isinstance(obj, BufferSlice):
        if obj.value is None:
            raise RuntimeError("buffer used before allocation")
        return _Endpoint(
            obj.value,
            obj.dtype,
            tuple(obj.logical_sizes),
            (obj.materialize_offsets(), list(obj.sizes), list(obj.strides)),
            what="buffer slice",
            is_view=obj.is_view,
        )
    if isinstance(obj, TensorSlice):
        return _Endpoint(
            obj.tensor.value,
            obj.dtype,
            tuple(obj.logical_sizes),
            (obj.materialize_offsets(), list(obj.sizes), list(obj.strides)),
            tensor=obj.tensor,
            what="tensor slice",
            is_view=obj.is_view,
        )
    if isinstance(obj, Tensor):
        # A whole tensor, which channel put/get take routinely --
        # `ChannelPut("ChanIn", a)` is the commonest line in the hand-written
        # channel examples. There is no access pattern: the transfer is the
        # whole memref, which the op prints as [] [] [].
        #
        # This also widens load/store, which share this function: `ops.load(buf,
        # A)` is now the whole of A rather than an error. That is deliberate --
        # it is the same transfer as `ops.load(buf, A[:, :])` and reads better
        # -- and it stays safe because _check_pair still requires the shapes to
        # agree, and store still marks the tensor an output through
        # `_Endpoint.tensor` below.
        if obj.value is None:
            raise RuntimeError(
                "tensor used before the function was traced; air.tensor(...) "
                "declares an argument, and it is bound when the launch body runs"
            )
        return _Endpoint(
            obj.value, obj.dtype, obj.shape, None, tensor=obj, what="tensor"
        )
    raise TypeError(
        f"air.api.ops.{direction} expects its {role} to be a buffer from "
        f"air.alloc(), a region of one such as staged[tx, 0:n, :], or a tensor "
        f"slice such as A[i:i+n]; got {type(obj).__name__}"
    )


def _squeeze_units(sizes, rank):
    """Drop outer unit dimensions until ``sizes`` has rank ``rank``.

    Leading ones come from staging: an L2 tile is indexed per core, so the
    natural access pattern carries one -- ``staged[tx, j:j+m, :]`` is
    ``[1, m, k]`` into an ``[m, k]`` L1 buffer, exactly as the hand-written
    matvec kernel writes it.

    Trailing ones come from reducing. ``ops.reduce_add`` collapses the innermost
    dimension to 1, so the result of reducing an ``[m, n]`` tile is an ``[m, 1]``
    buffer -- a column of m values -- and the L3 array it belongs in is ``[m]``.
    Both spellings describe the same m contiguous elements.

    Only *unit* dimensions are dropped, and only from the ends, so a genuine
    mismatch still fails: nothing here can turn ``[m, n]`` into ``[n, m]``, or
    excuse a differing extent.
    """
    sizes = list(sizes)
    while len(sizes) > rank and sizes[0] == 1:
        sizes.pop(0)
    while len(sizes) > rank and sizes[-1] == 1:
        sizes.pop()
    return tuple(sizes)


def _elements(sizes):
    n = 1
    for e in sizes:
        n *= int(e)
    return n


def _check_pair(dst, src, direction):
    """Shapes and dtypes must agree, up to outer unit dimensions.

    When either end is a reshaped or transposed view the axis-by-axis check is
    dropped and the element count is checked instead. That is not a weakening
    to taste: re-describing a walk is exactly what those two constructors do, so
    a view's rank and axis order are deliberately not the other end's, and the
    only things both ends still have to agree on are how many elements move and
    of what type. Unviewed transfers keep the strict check, which tolerates a
    leading or trailing unit axis -- see ``_squeeze_units``.
    """
    d, s = tuple(dst.sizes), tuple(src.sizes)
    if dst.is_view or src.is_view:
        if _elements(d) != _elements(s):
            raise ValueError(
                f"transfer size mismatch in air.api.ops.{direction}: the "
                f"destination {dst.what} holds {_elements(d)} elements {d} but "
                f"the source {src.what} moves {_elements(s)} {s}"
            )
    elif d != s:
        rank = min(len(d), len(s))
        if _squeeze_units(d, rank) != _squeeze_units(s, rank):
            raise ValueError(
                f"transfer shape mismatch in air.api.ops.{direction}: the "
                f"destination {dst.what} is {d} but the source {src.what} is {s}"
            )
    if dst.dtype is not src.dtype:
        raise ValueError(
            f"transfer dtype mismatch in air.api.ops.{direction}: the "
            f"destination {dst.what} is {dst.dtype} but the source {src.what} "
            f"is {src.dtype}"
        )


def _emit_dma(dst, src, pads=None):
    from air.dialects.air import dma_memcpy_nd

    kwargs = {}
    if pads is not None:
        kwargs.update(pad_before=pads[0], pad_after=pads[1])
    if dst.pattern is not None:
        offsets, sizes, strides = dst.pattern
        kwargs.update(dst_offsets=offsets, dst_sizes=sizes, dst_strides=strides)
    if src.pattern is not None:
        offsets, sizes, strides = src.pattern
        kwargs.update(src_offsets=offsets, src_sizes=sizes, src_strides=strides)
    return dma_memcpy_nd(dst.value, src.value, **kwargs)


def load(dst, src, pad_before=None, pad_after=None, dependency=None):
    """Fill a buffer from a tensor or from a coarser buffer.

    ``load(l1, A[i:i+n])`` is L3 to L1; ``load(l1, staged[tx, 0:n, :])`` is L2 to
    L1; ``load(l2, A[i:i+n])`` is L3 to L2. The destination is always the buffer
    being filled. A bare tensor means the whole of it, so ``load(l2, A)`` and
    ``load(l2, A[:, :])`` are the same transfer.

    A *view* of a buffer is a destination too -- ``load(l1.reshape(n), A[i:i+n])``
    fills a rank-2 tile from a flat region. This is the mirror of ``store``,
    which has always drained one (``store(t.transpose(1, 0), B[:, :])`` is the
    whole of data_transfer_transpose). Filling was the direction that happened
    not to have a caller yet, and the asymmetry read as a rule rather than an
    omission: a kernel whose L1 tile is shaped for a hand-written kernel but
    whose L3 region is flat has to reshape on the way *in*.

    ``pad_before``/``pad_after`` add zeros around the source, one count per axis
    of the source region: ``load(l1, l2[0:m, 0:k], pad_after=[0, kp - k])``
    fills an ``[m, kp]`` tile from ``k`` real columns. The source must be in L2,
    because only the memtile DMA pads.
    """
    src, dst = storage_of(src), storage_of(dst)
    _check_dependency(dependency)

    if not isinstance(dst, (Buffer, BufferSlice)):
        raise TypeError(
            f"air.api.ops.load fills a buffer, so its first argument must be one "
            f"from air.alloc() or a region of one; got {type(dst).__name__}"
        )
    dst_ep = _endpoint(dst, "load", "destination")
    src_ep = _endpoint(src, "load", "source")
    pads = _padding(src, src_ep, pad_before, pad_after, "load")
    _check_pair(dst_ep, _padded(src_ep, pads), "load")
    return Token(_emit_dma(dst_ep, src_ep, pads))


def store(src, dst, pad_before=None, pad_after=None, dependency=None):
    """Drain a buffer into a tensor or into a coarser buffer.

    ``store(l1, C[i:i+n])`` is L1 to L3; ``store(l1, staged[tx, :])`` is L1 to
    L2; ``store(l2, C[i:i+n])`` is L2 to L3. The source is always the buffer
    being drained. A bare tensor destination means the whole of it.

    Padding is as for ``load``: it applies to the source, which must be in L2.
    """
    src, dst = storage_of(src), storage_of(dst)
    _check_dependency(dependency)

    if not isinstance(src, (Buffer, BufferSlice)):
        raise TypeError(
            f"air.api.ops.store drains a buffer, so its first argument must be "
            f"one from air.alloc() or a region of one; got {type(src).__name__}"
        )
    src_ep = _endpoint(src, "store", "source")
    dst_ep = _endpoint(dst, "store", "destination")
    pads = _padding(src, src_ep, pad_before, pad_after, "store")
    _check_pair(dst_ep, _padded(src_ep, pads), "store")

    # Being the destination of a store is what makes a tensor an output, which
    # in turn fixes the kernel's calling convention (inputs first, then
    # outputs). A store into L2 is staging, not an output, so it must not count.
    if dst_ep.tensor is not None:
        dst_ep.tensor.is_output = True

    return Token(_emit_dma(dst_ep, src_ep, pads))


def fill(buf, value):
    """Set every element of a buffer to a scalar.

    This is what zeroes an accumulator before a reduction loop.

    It emits the elementwise store loop, which vectorises, and falls back to
    ``linalg.fill`` only where that loop cannot go: a herd-shared accumulator,
    whose fill covers one core's slab and not the whole memref; a rank-0
    buffer, which has no ``[:]`` to write through; and an L2 buffer, which is a
    memtile with no core to run a loop on -- ``buf[:] =`` refuses one outright,
    so the fallback is what keeps an L2 fill working at all.

    It used to be ``linalg.fill`` always, on the grounds that the elementwise
    path costs "a store per element". That is what ``linalg.fill`` itself lowers
    to here -- an 8192-element bf16 fill became 8192 scalar stores, against 256
    vector stores for the same fill written by hand -- so the note described the
    branch it was recommending. Measured on the int4 decode block, where the
    scalar form is ~29 us of a 110 us regression.
    """
    from air.dialects.arith import ConstantOp
    from air.dialects.linalg import fill as linalg_fill

    if not isinstance(buf, Buffer):
        raise TypeError(
            f"air.api.ops.fill fills a buffer, so its first argument must be one "
            f"from air.alloc(); got {type(buf).__name__}"
        )
    if buf.value is None:
        raise RuntimeError("buffer used before allocation")
    # linalg.fill's value comes from an arith.constant, which has no signful form.
    require_signless(buf.dtype, "air.api.ops.fill")
    require_computable(buf.dtype, "air.api.ops.fill")
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(
            f"air.api.ops.fill takes a scalar, got {value!r}; for an elementwise "
            "expression assign it, e.g. buf[:] = a[:] + b[:]"
        )
    scalar = float(value) if buf.dtype.is_float else int(value)

    # A herd-shared accumulator is one memref spanning every core, so a core
    # must fill only its own slab -- the same subview ops.dot accumulates into.
    shared = getattr(buf.scope, "kind", None) == "shared"
    if not shared and buf.shape and buf.space == "L1":
        buf[:] = scalar
        return Token()

    cst = ConstantOp(buf.dtype.mlir(), scalar)
    out = accumulator_subview(buf) if shared else buf.value
    return Token(linalg_fill(cst, outs=[out]))


def copy(src_slice, dst_slice, pad_before=None, pad_after=None, dependency=None):
    """Tensor-to-tensor copy. Not implemented."""
    raise NotImplementedError(
        "air.api.ops.copy (tensor-to-tensor) is not implemented; use load() into "
        "an L1 buffer followed by store()"
    )


# ---------------------------------------------------------------------------
# Elementwise compute
#
# These build lazy expression nodes rather than emitting anything, exactly like
# the `+ - * /` operators on a buffer slice. Nothing reaches the IR until the
# tree is assigned into a buffer (`out[:] = ...`), so a whole expression still
# lowers as one vectorised loop.
# ---------------------------------------------------------------------------


def _elementwise(name, key, a, b):
    for operand, pos in ((a, "first"), (b, "second")):
        if not isinstance(operand, (Buffer, BufferSlice, BufferExpr, int, float)):
            raise TypeError(
                f"air.api.ops.{name} expects a buffer slice or a numeric scalar "
                f"as its {pos} argument, got {type(operand).__name__}"
            )
    a, b = BufferExpr.coerce(a), BufferExpr.coerce(b)
    if not a.leaves() and not b.leaves():
        raise ValueError(
            f"air.api.ops.{name} needs at least one buffer operand; both "
            "arguments are scalars, which the emitter cannot shape"
        )
    return BufferExpr("binary", op=key, args=(a, b))


def cast(x, dtype, signed=True):
    """Convert an elementwise expression to another element type.

        l1_out[:] = air.api.ops.cast(l1_in[:], air.api.i32)

    This is the one node whose operand has a different element type from its
    result, so everything below it is read, and computed on, in the source type:
    ``cast(a[:] * 2.0, i32)`` doubles in f32 and converts once, while
    ``cast(a[:], i32) * 2`` converts first and doubles in i32.

    Which ``arith`` op it becomes follows from the two types -- ``sitofp``,
    ``fptosi``, ``extf``, ``truncf`` or ``extsi``. Every one of those was run on
    npu1 hardware against an exact numpy reference before being allowed here,
    vectorised and scalar, because compiling is not the same claim as computing:
    of the pairs probed, four compiled cleanly and returned wrong values.

    Two results of that sweep are worth knowing before using this:

    * **f32 -> bf16 rounds to nearest even on npu2 by default.** A herd that
      leaves ``rounding_mode`` unset runs its cores, where they hold such a
      conversion, in conv_even (aie-standard-lowering), so the cast matches
      numpy bit for bit, ties included (test/xrt/69_cast_f32_bf16_rne, in
      place on two views of one buffer). ``air.herd(rounding_mode=...)``
      overrides it. The sweep this list comes from ran on npu1 before that,
      and saw rounding toward negative infinity there; npu1 has not been
      measured again.
    * **Narrowing between integer types is refused**, not supported-with-caveats.
      See ``_conversion_op`` below for the measurement.

    ``signed=False`` widens an integer by zero-filling (``arith.extui``) rather
    than by replicating the top bit (``arith.extsi``). It applies only to an
    integer widening, and it is not a property of the source type: MLIR's arith
    ops take *signless* integers, so a byte is eight bits until something widens
    it and has to decide what the top one meant. A byte holding 0xB4 widens to
    -76 signed and to 180 unsigned, and nothing about the buffer says which was
    intended -- the two examples that pack data into bytes want the second, and
    every other caller wants the first, which is why it is a per-cast argument
    with a signed default rather than a second set of element types.
    """
    from .types import DType

    if not isinstance(dtype, DType):
        raise TypeError(
            f"air.api.ops.cast needs an air.api element type as its second "
            f"argument (air.api.i32, air.api.f32, ...), got {dtype!r}"
        )
    expr = BufferExpr.coerce(x)
    if expr.kind == "compare":
        # A comparison evaluates to i1, not to an element type, so there is
        # nothing to convert *from* -- and a conversion op applied to a
        # vector<Wxi1> would be a verifier failure well downstream of the
        # mistake. Say what to do instead.
        raise TypeError(
            "air.api.ops.cast got a comparison, which is a predicate rather "
            "than a value: it evaluates to i1, not to an element type. Turn it "
            "into values first with air.api.ops.select(cond, a, b), or write "
            "the comparison against already-converted operands"
        )
    source = expr.element_dtype()
    if source is None:
        # Two different situations produce no source type, and they need
        # different messages because they need different fixes.
        if expr.leaves():
            # `cast(ops.select(a[:] > 0, 1, 2), i32)`. There *are* buffers, but
            # only in the predicate: ops.select allows that, and the values it
            # chooses between are both scalars, so the expression takes its
            # element type from whatever surrounds it. There is nothing to
            # convert from, and it cannot simply be adopted into the target
            # type either -- the predicate's own operands would then have to
            # be i32 as well, which is not what was written.
            raise TypeError(
                "air.api.ops.cast cannot convert this expression: its buffers "
                "appear only in a comparison, and the values it evaluates to "
                "are all scalars, so it has no element type of its own to "
                "convert from. Cast the operands instead -- for example "
                "ops.select(a[:] > 0, ops.cast(x[:], t), ops.cast(y[:], t))"
            )
        # `cast(1.0, i32)` -- no buffer at all, so the constant would simply be
        # built in the target type anyway. Write the constant you meant.
        raise TypeError(
            "air.api.ops.cast needs an expression containing at least one "
            f"buffer; {x!r} is a bare scalar, which is already built in "
            "whatever element type surrounds it"
        )
    if source is dtype:
        # Converting to the type it already has. numpy's astype does this too,
        # and it must not fall through to a builder: arith rejects a same-type
        # extf with "operand type and result type are cast incompatible".
        return expr
    require_signless(source, "air.api.ops.cast")
    require_signless(dtype, "air.api.ops.cast")
    if not _clamped_into(expr, dtype):
        # raises here, at the call site, not at emit
        _conversion_op(source, dtype, signed=signed)
    elif not signed:
        # _clamped_into proved a *narrowing* safe, and unsigned has no meaning
        # there: trunci keeps the low bits whatever the top one meant.
        _conversion_op(source, dtype, signed=signed)
    return BufferExpr("cast", args=(expr,), dtype=dtype, signed=signed)


def bitcast(x, dtype):
    """Reinterpret the bits of ``x`` as ``dtype``, changing no bits at all.

        scale  = air.api.ops.bitcast(bits[:], air.api.bf16)     # same width
        nibble = air.api.ops.bitcast(q[b : b + 32], air.api.i4)  # 32 -> 64 lanes

    The sibling of :func:`cast`, and the distinction is the whole of it: ``cast``
    preserves the *value* and changes the representation -- 5 becomes 5.0 --
    while ``bitcast`` preserves the representation and lets the value fall where
    it may. Reach for it when a buffer's element type is a container rather than
    a meaning: bytes holding a packed float, or holding two quantised weights.

    Two forms, told apart by the widths.

    **Same width** is a relabelling: ``i16`` bits read as ``bf16``. It applies to
    any expression, because nothing about the shape moves -- an AWQ scale
    arrives as two bytes, is assembled with a shift and an or, and is a bf16
    only once it is bitcast. This lowers to ``arith.bitcast``, or to
    ``vector.bitcast`` where the surrounding expression is vectorised.

    **Different width** re-counts the lanes: 32 bytes are 64 half-bytes. That
    changes how many elements a fixed run of memory holds, so it is allowed only
    directly on a buffer region -- ``q[b : b + 32]``, not on something computed.
    That is not a limitation so much as what the operation means: it
    reinterprets *memory*, and a computed value has no memory to reinterpret.
    The narrower type is a container's contents, so it must divide the wider one
    exactly.

    The i4 case is the reason this exists, and it has to be spelled exactly this
    way. ``mlir-aie``'s ``LowerExtUIOfBitcastI4ToUnpackPattern`` matches a
    ``vector.bitcast`` from ``vector<Nxi8>`` to ``vector<2Nxi4>`` feeding an
    ``arith.extui`` to ``vector<2Nxi8>``, with 2N of 64 or 128, and rewrites the
    pair into ``aievec.unpack`` -- one hardware instruction. Unpacking by hand
    with a mask and a shift computes the same numbers and misses it entirely, so
    the shape of this op is not a matter of taste.
    """
    from .types import DType

    if not isinstance(dtype, DType):
        raise TypeError(
            f"air.api.ops.bitcast needs an air.api element type as its second "
            f"argument (air.api.i4, air.api.bf16, ...), got {dtype!r}"
        )
    expr = BufferExpr.coerce(x)
    source = expr.element_dtype()
    if source is None:
        raise TypeError(
            "air.api.ops.bitcast needs an expression with an element type to "
            f"reinterpret; {x!r} has none. A bare scalar is already built in "
            "whatever type surrounds it"
        )
    if source is dtype:
        return expr
    require_signless(source, "air.api.ops.bitcast")
    require_signless(dtype, "air.api.ops.bitcast")

    if source.bits == dtype.bits:
        return BufferExpr("bitcast", args=(expr,), dtype=dtype)

    # Width-changing. The lane count moves, so this has to happen at the read.
    if expr.kind != "buffer":
        raise TypeError(
            f"air.api.ops.bitcast from {source} to {dtype} changes how many "
            f"elements a run of memory holds ({source.bits} bits each becoming "
            f"{dtype.bits}), so it reinterprets memory rather than a value and "
            f"has to be applied to a buffer region directly -- q[b : b + 32] -- "
            f"not to something computed from one. A same-width bitcast has no "
            f"such restriction"
        )
    wide, narrow = max(source.bits, dtype.bits), min(source.bits, dtype.bits)
    if wide % narrow:
        raise ValueError(
            f"air.api.ops.bitcast from {source} to {dtype} does not divide "
            f"evenly ({wide} bits is not a whole number of {narrow}), so a run "
            f"of one type is not a whole number of the other"
        )
    if dtype.bits > source.bits:
        raise NotImplementedError(
            f"air.api.ops.bitcast from {source} to the wider {dtype} would "
            f"*pack* elements together rather than unpack them. Only widening "
            f"the container -- reading bytes as the smaller things inside them "
            f"-- has a consumer in this tree, and packing has different "
            f"alignment rules that nothing has needed yet"
        )
    return BufferExpr("bitcast", args=(expr,), dtype=dtype)


def _int_range(dtype):
    """The inclusive [lo, hi] a signed integer dtype can represent."""
    bits = dtype.bits
    return -(2 ** (bits - 1)), 2 ** (bits - 1) - 1


def _const_operand(node):
    """The Python value of a scalar leaf, or ``None`` if it is not one."""
    if node.kind == "scalar" and isinstance(node.scalar, (int, bool)):
        return int(node.scalar)
    return None


def _clamped_into(expr, target):
    """True if *expr* is a clamp whose bounds provably fit *target*.

    This is the one narrowing int -> int cast that is allowed, and it is
    allowed because the objection to the rest does not apply to it. That
    objection -- see ``_conversion_op`` -- is that arith.trunci wraps on the
    emitter's scalar path and saturates on its vector path, so the same source
    would compute different things depending on the tile shape. The two
    disagree only on values the target cannot hold. When the operand is
    ``minimum(maximum(x, lo), hi)`` with constant lo and hi inside the target's
    range, no such value can reach the cast, both paths agree, and the result
    is a property of the program again.

    That is a structural check, not a promise from the caller: the clamp has to
    be *there*, in the expression tree, with constant bounds. ``_conversion_op``
    ends by saying in-range values agree and nothing can check it -- this is
    the case where something can.

    Deliberately narrow. Either order of the pair is accepted, since clamping
    is commutative here, but a runtime bound, a bound read from a buffer, or a
    clamp one operation further away all fall through to the refusal.
    """
    if target.is_float:
        return False
    if not (expr.kind == "binary" and expr.op in ("min", "max")):
        return False
    inner = expr.args[0] if expr.args[0].kind == "binary" else None
    outer_bound = _const_operand(expr.args[1]) if len(expr.args) == 2 else None
    if inner is None or outer_bound is None:
        return False
    if not (inner.op in ("min", "max") and inner.op != expr.op):
        return False
    inner_bound = _const_operand(inner.args[1]) if len(inner.args) == 2 else None
    if inner_bound is None:
        return False
    hi = outer_bound if expr.op == "min" else inner_bound
    lo = inner_bound if expr.op == "min" else outer_bound
    t_lo, t_hi = _int_range(target)
    return lo >= t_lo and hi <= t_hi and lo <= hi


def _conversion_op(source, target, narrowing_ok=False, signed=True):
    """The arith op converting ``source`` to ``target``, or a refusal.

    Shared by ``cast`` (so a bad pair is rejected where the user wrote it) and
    by the emitter (so it does not need a second copy of the rules).

    ``narrowing_ok`` is set only for the int -> int narrowing that
    ``_clamped_into`` has proven safe; see the comment on the refusal below.

    ``signed`` selects extsi or extui for an integer widening. It is refused
    anywhere else rather than ignored: silently accepting ``signed=False`` on a
    float conversion would read as a promise the op does not keep.
    """
    from air.dialects import arith

    if not signed and (source.is_float or target.is_float):
        raise TypeError(
            f"air.api.ops.cast(signed=False) applies to an integer widening, "
            f"but this converts {source} to {target}. Signedness is what "
            f"distinguishes arith.extsi from arith.extui; a conversion "
            f"involving a float type has no such pair"
        )
    if not signed and target.bits <= source.bits:
        raise TypeError(
            f"air.api.ops.cast(signed=False) applies to a widening, but "
            f"{target} is no wider than {source}. Narrowing keeps the low bits "
            f"whatever the top one meant, so there is nothing for signedness "
            f"to select"
        )

    if source.is_float and target.is_float:
        if target.itemsize > source.itemsize:
            return arith.ExtFOp
        if target.itemsize < source.itemsize:
            return arith.TruncFOp
        # bf16 and f16 are both 2 bytes, so neither extf nor truncf applies:
        # they have different exponent widths and MLIR has no direct op.
        raise NotImplementedError(
            f"air.api.ops.cast cannot convert {source} to {target} directly: "
            f"they are the same width, so it is neither a widening nor a "
            f"narrowing, and arith has no op for it. Convert through "
            f"air.api.f32 in two steps"
        )
    if source.is_float:
        return arith.FPToSIOp
    if target.is_float:
        return arith.SIToFPOp
    if target.bits > source.bits:
        return arith.ExtSIOp if signed else arith.ExtUIOp
    # Narrowing int -> int. Refused on evidence rather than on principle:
    # measured on npu1, arith.trunci wraps on the scalar path (matching both
    # MLIR's own semantics and numpy) and *saturates* on the vector path --
    # i32 933033 came back as 32767 rather than 15529. Which path the emitter
    # takes depends on whether the tile is a multiple of the vector width,
    # which is not something the author of the cast is thinking about, so the
    # same source would compute two different things depending on the tile
    # size. In-range values agree, and _clamped_into is the one case where
    # that can be established from the expression tree rather than assumed.
    if narrowing_ok:
        return arith.TruncIOp
    raise NotImplementedError(
        f"air.api.ops.cast will not narrow {source} to {target}: on AIE the "
        f"vectorised arith.trunci saturates while the scalar one wraps, and "
        f"the emitter picks between them based on the tile size, so the result "
        f"would depend on a tile shape rather than on the program. Mask "
        f"explicitly if wrapping is what you want"
    )


def maximum(a, b):
    """Elementwise max. Lowers to arith.maximumf (float) / arith.maxsi (int)."""
    return _elementwise("maximum", "max", a, b)


def minimum(a, b):
    """Elementwise min. Lowers to arith.minimumf (float) / arith.minsi (int)."""
    return _elementwise("minimum", "min", a, b)


def relu(x):
    """max(x, 0), the composition the hand-written relu kernel emits.

    The zero takes its Python type from the operand's dtype: an integer buffer
    lowers through ``_INT_OPS``, and building an integer ``arith.constant`` from
    a Python float fails with "expected floating point type".
    """
    expr = BufferExpr.coerce(x)
    # The expression's own element type, not the first buffer under it. Those
    # agree everywhere except across a cast, where `relu(cast(a[:], i32))` has
    # an f32 leaf and an i32 result -- and it is the result that decides which
    # zero to build.
    dtype = expr.element_dtype()
    if dtype is None:
        # No value type of its own. That is a bare scalar, which relu cannot
        # shape -- or an expression whose buffers sit only in a predicate, as
        # in `relu(ops.select(a[:] > 0, 1, 2))`, which ops.select allows and
        # which the emitter shapes from those buffers. Fall back to a leaf,
        # which is the type the surrounding region will be built in anyway,
        # since every leaf in a region is required to match it.
        leaves = expr.leaves()
        if not leaves:
            raise ValueError("air.api.ops.relu needs a buffer operand, got a scalar")
        dtype = leaves[0].dtype
    return maximum(expr, 0.0 if dtype.is_float else 0)


# ---------------------------------------------------------------------------
# Comparison and select
# ---------------------------------------------------------------------------

# Float comparisons are the *ordered* predicates (OGE, not UGE): ordered means
# the result is false when either operand is NaN, which is what C's `>=` does
# and what the hand-written vector_select kernel asked for by name.
_COMPARISONS = {"lt", "le", "gt", "ge", "eq", "ne"}


def _comparison(name, key, a, b):
    for operand, pos in ((a, "first"), (b, "second")):
        # BufferSlice belongs here: `BufferExpr.coerce` on the next line accepts
        # one, and the message below has always named it as accepted. Leaving it
        # out rejected `ops.equal(ctr[1:2], 0)` -- comparing one element of a
        # buffer -- with a diagnostic that read "expects a buffer slice ... got
        # BufferSlice".
        if isinstance(operand, bool) or not isinstance(
            operand, (Buffer, BufferExpr, BufferSlice, int, float)
        ):
            raise TypeError(
                f"air.api.ops.{name} expects a buffer slice or a numeric scalar "
                f"as its {pos} argument, got {type(operand).__name__}"
            )
    a, b = BufferExpr.coerce(a), BufferExpr.coerce(b)
    if not a.leaves() and not b.leaves():
        raise ValueError(
            f"air.api.ops.{name} needs at least one buffer operand; both "
            "arguments are scalars, which the emitter cannot shape"
        )
    return BufferExpr("compare", op=key, args=(a, b))


def equal(a, b):
    """Elementwise ==. Lowers to arith.cmpf OEQ (float) / arith.cmpi eq (int).

    Spelled as a function rather than ``==`` on purpose -- see the note on
    ``BufferExpr.__eq__`` in ``_value.py``. The ordering comparisons (``<``,
    ``<=``, ``>``, ``>=``) *are* available as operators.
    """
    return _comparison("equal", "eq", a, b)


def not_equal(a, b):
    """Elementwise !=. Lowers to arith.cmpf ONE (float) / arith.cmpi ne (int)."""
    return _comparison("not_equal", "ne", a, b)


def select(cond, a, b):
    """Elementwise ``cond ? a : b``. Lowers to arith.select.

    The *branchless* one of the DSL's two conditionals, and the distinction from
    ``ops.branch`` is worth being sure of before reaching for either: this one
    decides **per element** and evaluates **both** sides, and it is an
    expression, so its arms are values. ``ops.branch`` decides **per core**,
    runs **one** side, and its arms are statements -- which is what a channel
    put or a DMA has to be. They are the two halves of if-conversion; see
    ``_cond.py`` for the full table. Handing this one an index comparison
    (``tx == 0``) raises and names ``ops.branch``.

    ``cond`` must be a comparison -- ``x[:] >= y[:]``, or ``ops.equal(x, y)`` --
    because that is the only thing in this expression language whose result type
    is i1. The predicate is emitted as an arith.cmpf/cmpi feeding an
    arith.select, which is the pair the hand-written kernel spells out.

    Note that ``select(a >= b, a, b)`` is ``maximum(a, b)`` and lowers to two
    ops where ``ops.maximum`` lowers to one. Both spellings exist because the
    vector_select and vector_max examples exist to compare them; prefer
    ``ops.maximum`` unless the point is the select itself.
    """
    if isinstance(cond, bool):
        raise TypeError(
            "air.api.ops.select got a plain bool as its condition. `==` and "
            "`!=` on buffer expressions are Python identity comparisons, not "
            "elementwise ones, and evaluate to a bool before select ever sees "
            "them -- use air.api.ops.equal / not_equal for those, or one of "
            "the ordering operators <, <=, >, >= which do build a predicate"
        )
    if isinstance(cond, Condition):
        # The other conditional. Naming it is the whole point: the two are
        # indistinguishable from their names alone, so the one place a caller
        # can be told which they wanted is here, when they have already picked.
        raise TypeError(
            f"air.api.ops.select got {cond!r}, a comparison between *index* "
            "expressions -- that is ops.branch's condition, not select's. "
            "select decides per element and evaluates both sides, so its "
            "condition has to come from buffer data (x[:] >= y[:], or "
            "ops.equal(x[:], y[:])). A tile coordinate is the same for every "
            "element the core touches, so selecting on it per element would "
            "compute both arms to no purpose. Write `with ops.branch("
            f"{cond.lhs} {cond.symbol} {cond.rhs}):` instead, which runs one "
            "side and can hold a channel put or a DMA."
        )
    if not isinstance(cond, BufferExpr) or cond.kind != "compare":
        raise TypeError(
            "air.api.ops.select expects a comparison as its condition (for "
            f"example x[:] >= y[:], or ops.equal(x[:], y[:])), got "
            f"{type(cond).__name__}"
        )
    for operand, pos in ((a, "second"), (b, "third")):
        # BufferSlice for the same reason as in _comparison above: coerce takes
        # one, and the message names it.
        if isinstance(operand, bool) or not isinstance(
            operand, (Buffer, BufferExpr, BufferSlice, int, float)
        ):
            raise TypeError(
                f"air.api.ops.select expects a buffer slice or a numeric scalar "
                f"as its {pos} argument, got {type(operand).__name__}"
            )
    a, b = BufferExpr.coerce(a), BufferExpr.coerce(b)
    if not a.leaves() and not b.leaves() and not cond.leaves():
        raise ValueError(
            "air.api.ops.select needs at least one buffer operand; every "
            "argument is a scalar, which the emitter cannot shape"
        )
    return BufferExpr("select", op="select", args=(cond, a, b))


def fma(a, b, c):
    """Elementwise ``a * b + c`` as one operation. Lowers to vector.fma.
    Float only, and **vectorised only** -- see the constraints below.

    This is not a shorthand for ``a * b + c``: it is a different computation.
    Writing the product and the sum as two arith ops rounds twice, once when
    ``a * b`` is stored into an intermediate of the buffer's element type and
    again after the add. An fma rounds once, carrying the full-width product
    into the addition. On bf16, whose 8-bit significand loses the low half of
    nearly every product, that is a difference you can see in the output
    rather than a last-ulp curiosity.

    Two constraints, both measured rather than assumed, and both narrower than
    they first appear:

    * **There is no scalar form.** AIE2 has no scalar fma instruction, so
      math.fma reaches the backend and fails to legalize -- on npu1 and npu2,
      bf16 and f32, with and without bf16 emulation. The emitter refuses its
      own scalar fallback here rather than emitting one that cannot compile.
    * **f32 needs bf16 emulation.** ``vector.fma`` on ``vector<16xf32>`` is
      *explicitly marked illegal* by the aievec conversion, so a native f32
      kernel fails with "failed to legalize operation 'vector.fma'". Under
      ``bf16_emulation=True`` it lowers through bf16 and compiles.

    So this does **not** rescue f32 from the limitation the axpy conversion
    documents -- a chained f32 multiply-then-add does not legalize either
    (``<16 x s32> = G_FMUL``), and f32 has no vectorised route to a
    multiply-add by any spelling. What ops.fma buys is the single rounding on
    bf16, which is what the hand-written vector_fma kernel was written for.

    The third argument is the addend, matching C's ``fma(x, y, z)`` and MLIR's
    operand order; there is no operator spelling because Python has none.
    """
    for operand, pos in ((a, "first"), (b, "second"), (c, "third")):
        if not isinstance(operand, (Buffer, BufferSlice, BufferExpr, int, float)):
            raise TypeError(
                f"air.api.ops.fma expects a buffer slice or a numeric scalar "
                f"as its {pos} argument, got {type(operand).__name__}"
            )
        # A comparison is the one BufferExpr whose result is i1 rather than the
        # element type. Only ops.select can consume one; feeding it to an fma
        # would build an arith op over a predicate and fail deep in the MLIR
        # verifier, naming an SSA value rather than the argument at fault.
        if isinstance(operand, BufferExpr) and operand.kind == "compare":
            raise TypeError(
                f"air.api.ops.fma got a comparison as its {pos} argument. A "
                "comparison is a predicate (i1), not a value, so it cannot be "
                "multiplied or added -- pass it through air.api.ops.select "
                "first to choose between two values"
            )
    a, b, c = BufferExpr.coerce(a), BufferExpr.coerce(b), BufferExpr.coerce(c)
    if not a.leaves() and not b.leaves() and not c.leaves():
        raise ValueError(
            "air.api.ops.fma needs at least one buffer operand; every argument "
            "is a scalar, which the emitter cannot shape"
        )
    return BufferExpr("fma", op="fma", args=(a, b, c))


def _reduce(name, key, x):
    from ._value import BufferSlice

    if not isinstance(x, (Buffer, BufferExpr, BufferSlice)):
        raise TypeError(
            f"air.api.ops.{name} expects a buffer slice, got {type(x).__name__}"
        )
    expr = BufferExpr.coerce(x)
    if expr.kind == "compare":
        raise TypeError(
            f"air.api.ops.{name} got a comparison, which is a predicate (i1) "
            "rather than a value. Pass it through air.api.ops.select first"
        )
    if expr.kind == "reduce":
        raise NotImplementedError(
            f"air.api.ops.{name} cannot reduce a reduction: the inner one has "
            "already collapsed the innermost dimension to 1, so the outer one "
            "would be a no-op over a single element. Reducing a second axis is "
            "not supported -- store the first result and reduce that"
        )
    if not expr.leaves():
        raise ValueError(
            f"air.api.ops.{name} needs a buffer operand, got a scalar; there "
            "is no shape to reduce over"
        )
    return BufferExpr("reduce", op=key, args=(expr,))


def reduce_add(x):
    """Sum along the innermost axis. Lowers to vector.reduction <add>.

    The destination is the operand with its innermost axis collapsed, spelled
    either way -- keeping the axis as 1 (numpy's ``keepdims=True``) or
    dropping it::

        out = air.alloc([tile_m], bf16, scope=h.private())      # dropped
        out[:] = air.ops.reduce_add(a[:])                       # a is [tile_m, n]

        acc = air.alloc([tile_m, 1], bf16, scope=h.private())   # kept
        acc[:] = air.ops.reduce_add(a[:])

    Both exist because the hand-written kernels use both at once: their L1
    tile is ``[tile_m, 1]`` while their L3 output is ``[m]``.

    Prefer dropping the axis unless something downstream wants it. ``ops.store``
    squeezes *leading* unit dimensions but not trailing ones, so a kept-axis
    ``[tile_m, 1]`` tile cannot be stored into a rank-1 ``[m]`` slice -- which
    is the DMA those kernels write. Dropping it keeps the L1 tile the same rank
    as the L3 output and sidesteps that entirely.

    This is the only shape-changing operation in the expression language, so
    it has to be the whole right-hand side -- it cannot appear inside a larger
    expression, because the surrounding elementwise ops would be operating on
    two different shapes. Its *operand* may be any elementwise expression,
    which is what makes ``reduce_add(a[:] * b[:])`` a row-wise dot product.

    The whole innermost axis is read as a single vector, matching the
    predecessor kernels: there is no accumulation loop, and therefore no
    loop-carried vector accumulator, which is the construct ``ops.dot``
    documents as unlegalizable on AIE2. The cost is that the axis length has
    to be a vector width the target accepts.
    """
    return _reduce("reduce_add", "add", x)


def reduce_max(x):
    """Maximum along the innermost axis. Lowers to vector.reduction <maximumf>
    (float) or <maxsi> (signed integer). See :func:`reduce_add` for the two
    destination spellings and why the reduction must be the whole right-hand
    side.
    """
    return _reduce("reduce_max", "max", x)


def switch(index, values=None, *, cases=None):
    """Pick one of ``values`` by a runtime ``index``.

        addend = air.api.ops.switch(step, [1.0, 10.0])
        acc[:] = acc[:] + addend

    With ``values`` it is an **expression**: it yields the chosen value, the way
    a Rust ``match`` or a C# switch expression does, and not the way C's
    statement does.

    **Without them it is a region**, run unless the key is zero::

        with air.api.ops.switch(wave < n_decode):
            ops.load(staged, W[...])
            ch.put(staged)

    ``cases`` gives the region form more arms. The ``with`` body is the
    default, and ``case(v)`` fills case ``v``; ``otherwise()`` is ``case(0)``::

        with air.api.ops.switch(group, cases=[0, 1]) as arm:
            ch.get(kv2[...])
        with arm.case(0):
            ch.get(kv0[...])
        with arm.case(1):
            ch.get(kv1[...])

    One op, two forms. The region form was originally routed to ``ops.branch``,
    on the reasoning that an N-way statement is nested branches -- true of the
    control flow, but it makes the emitted op an ``scf.if``, and a region that
    has to be an ``scf.index_switch`` then has no spelling at all. Which op a
    position needs is not something the DSL can infer, so the form that names
    the op is the one that has to exist.

    Against its neighbours: ``ops.switch`` keys on an integer, ``ops.select``
    keys on a per-element mask, and ``ops.branch`` keys on a single condition
    and runs statements as an ``scf.if``. Both arms of a select are evaluated
    and one is kept; here exactly one case runs.

    The index is a coordinate or a loop variable, and the values are compile-time
    scalars: the case bodies are constants, so there is nothing to evaluate in
    the arm that does not run. An out-of-range index selects the last value,
    which is ``scf.index_switch``'s ``default`` and matches numpy's ``mode`` of
    ``clip`` only at the top end -- so keep the index in range.

    Emitted where it is written, not inside whatever elementwise loop consumes
    it: it does not depend on the loop's induction variables, and hoisting it is
    what the hand-written kernels do.
    """
    from ._cond import Condition
    from ._index import coerce_index
    from ._value import Buffer, BufferExpr, BufferSlice

    # No values: the region form. A Condition is legal here and only here --
    # the expression form keys on an integer, and says so below.
    if values is None:
        return switch_region(index, cases)
    if cases is not None:
        raise TypeError(
            "air.api.ops.switch takes cases= in its region form only; with "
            "values the cases are their positions"
        )

    # Name the neighbour rather than complaining about a type. The three are
    # told apart by what they key on, and handing one the other's key is the
    # likely mistake.
    if isinstance(index, Condition):
        raise TypeError(
            "air.api.ops.switch keys on an integer, but this is a condition. "
            "To pick a value with a condition use ops.select(cond, a, b); to "
            "run statements under one use `with ops.branch(cond):`"
        )
    if isinstance(index, (Buffer, BufferExpr, BufferSlice)):
        raise TypeError(
            "air.api.ops.switch keys on a single integer -- a coordinate or a "
            "loop variable -- but this is a buffer. A per-element choice is "
            "ops.select(mask, a, b)"
        )
    if not values:
        raise ValueError("air.api.ops.switch needs at least one value to pick from")
    if len(values) == 1:
        raise ValueError(
            "air.api.ops.switch was given one value, so there is nothing to "
            "choose: use the value itself"
        )
    for v in values:
        # A callable arm is built inside its own region, and is how a switch
        # nests: fused_decode's per-phase parameters are a switch over the
        # decode/lm-head arm whose decode side is itself a switch over the
        # phase. Only the index form takes one -- an elementwise arm has to be
        # a constant of the destination's element type.
        if callable(v):
            continue
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            raise TypeError(
                f"air.api.ops.switch takes compile-time scalars to pick from, "
                f"got {type(v).__name__}. Choosing between *buffers* would run "
                "one of two loop nests, which is ops.branch"
            )
    return _Switch(coerce_index(index), list(values))


def _dominates_here(expr):
    """Is ``expr``'s already-emitted value usable at the current insertion point?

    ``as_index`` memoises, because a switch used as a loop bound and again as an
    offset inside that loop should be one ``scf.index_switch``, not two. But a
    switch first read inside one arm of a branch and then inside a *sibling* arm
    would reuse a value that does not dominate the second use, and the module
    fails to verify with "operand #0 does not dominate this use" -- naming an
    affine.apply, several hundred lines from the switch, in a message nothing
    connects back to the DSL. Re-materialising there is correct and cheap: the
    arms are constants, so the second switch is pure and identical.
    """
    from air.ir import Block, InsertionPoint

    leaves = [leaf for leaf in expr.leaves() if leaf.value is not None]
    if not leaves:
        return True
    ip = InsertionPoint.current
    for leaf in leaves:
        owner = leaf.value.owner
        # A block argument's owner is its block; an op result's is the op.
        if isinstance(owner, Block):
            block, defn = owner, None
        else:
            defn = owner.operation
            block = defn.block
        # Walk up from the insertion point. `anchor` is where it sits in
        # `cursor`: the op it inserts before (None for the block's end), then
        # each op whose region holds it. The value dominates if its block is
        # reached and it is defined before the anchor: a region may be filled
        # after ops that follow its op, as `otherwise()` is.
        cursor, anchor, seen = ip.block, ip.ref_operation, False
        while True:
            if cursor == block:
                seen = defn is None or anchor is None or defn.is_before_in_block(anchor)
                break
            op = cursor.owner.operation
            if op.parent is None:  # top level: nothing above
                break
            cursor, anchor = op.block, op
        if not seen:
            return False
    return True


class _Switch:
    """A pending ops.switch; the dtype comes from the buffer it is used with."""

    __slots__ = ("index", "values", "_as_index")

    def __init__(self, index, values):
        self.index = index
        self.values = values
        # Memoised, because a switch used as an index is emitted where it is
        # written and read in several places after -- a loop bound and then the
        # offsets inside that loop. Re-materialising would put a second,
        # identical scf.index_switch in the block for every use.
        self._as_index = None

    # -- the index form -----------------------------------------------------

    def as_index(self):
        """This switch as an :class:`IndexExpr`, for a bound or an offset.

        The other consumer of a switch is the elementwise emitter, which asks
        for a *buffer element* type; this one is an ``index``, so it composes
        with coordinates and loop variables and can be an ``air.sequential``
        bound or a region offset. ``coerce_index`` calls this, so writing the
        switch where an index is expected is enough -- ``as_index()`` is only
        needed to do arithmetic on one.
        """
        from ._index import IndexExpr, coerce_index

        if self._as_index is not None and _dominates_here(self._as_index):
            return self._as_index
        for v in self.values:
            if callable(v):
                continue
            if isinstance(v, float) and not v.is_integer():
                raise TypeError(
                    f"air.api.ops.switch: {v} is not an integer, but this "
                    "switch is being used as an index (a loop bound, or an "
                    "offset into a buffer). Index arms have to be whole numbers"
                )
        values = [v if callable(v) else int(v) for v in self.values]

        index = self.index.materialize()
        if isinstance(index, int):
            # Same rule as the elementwise form: a constant index needs no
            # switch, and folding it leaves the IR the caller would have written.
            picked = values[min(index, len(values) - 1)]
            self._as_index = (
                coerce_index(picked())
                if callable(picked)
                else IndexExpr.constant(picked)
            )
            return self._as_index

        from air.ir import IndexType
        from air.dialects import arith
        from air.dialects.scf import index_switch, yield_

        def _arm(v):
            # A callable arm is built *inside* its own region, which is the
            # point: fused_decode's phase parameters are a switch over the
            # decode/lm-head arm whose decode side is itself a switch over the
            # phase. Written as a value that would have to exist before the
            # outer switch, it would be emitted in the enclosing block and both
            # arms would compute it.
            value = coerce_index(v()).materialize() if callable(v) else v
            if isinstance(value, int):
                value = arith.ConstantOp.create_index(value).result
            return yield_([value])

        result = index_switch(
            [IndexType.get()],
            index,
            list(range(len(values) - 1)),
            case_body_builder=lambda op, i, cv: _arm(values[i]),
            default_body_builder=lambda op: _arm(values[-1]),
        )
        result = result[0] if isinstance(result, (list, tuple)) else result
        self._as_index = IndexExpr.leaf(result, "switch")
        return self._as_index

    # Arithmetic means the index form: an element-typed switch is consumed by
    # the elementwise emitter whole, and there is nothing to add to it there.
    def __add__(self, other):
        return self.as_index() + other

    __radd__ = __add__

    def __sub__(self, other):
        return self.as_index() - other

    def __rsub__(self, other):
        return other - self.as_index()

    def __mul__(self, other):
        return self.as_index() * other

    __rmul__ = __mul__

    def _typed(self, value, dtype):
        """``value`` in the destination's element type, or a refusal.

        The values are kept exactly as written until here, because which type
        they should be built in is the *destination's* and a switch is written
        before the destination is known. Coercing at construction -- everything
        to float, as this did first -- reached arith.ConstantOp with a Python
        float for an integer type, which fails inside FloatAttr with "expected
        floating point type" and names neither the switch nor the value.
        """
        if dtype.is_float:
            return float(value)
        if isinstance(value, float):
            # A whole-number float is a harmless way to write an integer, and
            # the elementwise emitter accepts one for the same reason. Anything
            # else would silently truncate.
            if not value.is_integer():
                raise ValueError(
                    f"air.api.ops.switch: {value} is not an integer, but the "
                    f"expression it is used in has element type {dtype}. It "
                    f"would be truncated"
                )
            return int(value)
        return int(value)

    def materialize(self, dtype):
        from air.dialects import arith
        from air.dialects.scf import index_switch, yield_

        if any(callable(v) for v in self.values):
            raise TypeError(
                "air.api.ops.switch: a callable arm builds an *index* inside "
                "its own region, so this switch can be a loop bound or an "
                "offset, but not a value in an elementwise expression -- there "
                f"it has to be a constant of the destination's type ({dtype})"
            )
        values = [self._typed(v, dtype) for v in self.values]

        index = self.index.materialize()
        if isinstance(index, int):
            # A constant index needs no switch at all, and folding it leaves the
            # same IR as writing the value out by hand.
            picked = values[min(index, len(values) - 1)]
            return arith.ConstantOp(dtype.mlir(), picked).result

        result = index_switch(
            [dtype.mlir()],
            index,
            list(range(len(values) - 1)),
            case_body_builder=lambda op, i, cv: yield_(
                [arith.ConstantOp(dtype.mlir(), values[i]).result]
            ),
            default_body_builder=lambda op: yield_(
                [arith.ConstantOp(dtype.mlir(), values[-1]).result]
            ),
        )
        return result[0] if isinstance(result, (list, tuple)) else result


def argmax(x):
    """The *index* of the maximum along the innermost axis.

        out[:] = air.api.ops.argmax(logits[:])      # out is an integer buffer

    The odd one out among the reductions: `reduce_max` answers "how big" and
    this answers "which one", so its destination is an integer buffer whatever
    the operand's type is. Ties go to the lowest index, which is numpy's rule
    and the classifier convention -- the comparison is a strict `>`, so a later
    equal element does not displace an earlier one.

    Reduce only part of an axis by handing it a region: `argmax(a[:, 0:k])`
    looks at the first k columns, which is what a padded classifier output
    needs.

    Unlike the other reductions this is a scalar loop rather than a
    `vector.reduction`: the running maximum and its index have to travel
    together, and there is no vector reduction that carries an index. The pair
    rides in the loop's `iter_args`, which is fine precisely because they are
    scalars -- it is a loop-carried *vector* that AIE2 will not legalize.
    """
    return _reduce("argmax", "argmax", x)


def _unary(name, x):
    if not isinstance(x, (Buffer, BufferExpr)):
        raise TypeError(
            f"air.api.ops.{name} expects a buffer slice, got {type(x).__name__}"
        )
    expr = BufferExpr.coerce(x)
    if not expr.leaves():
        raise ValueError(f"air.api.ops.{name} needs a buffer operand, got a scalar")
    return BufferExpr("unary", op=name, args=(expr,))


def tanh(x):
    """Elementwise hyperbolic tangent. Lowers to math.tanh. Float only."""
    return _unary("tanh", x)


def erf(x):
    """Elementwise error function. Lowers to math.erf. Float only."""
    return _unary("erf", x)


# exp and rsqrt lower the same way tanh does -- one math dialect op on the
# vector -- but with one difference the caller has to know about, because it is
# not visible from the call site.
#
# On AIE2 (npu1) they are not instructions. math.exp on bf16 becomes a call to
# getExpBf16, and math.rsqrt a call to getRsqrtBf16, both of which live in a
# hand-written object file the example compiles: see the extern_func.cc beside
# vector_exp and vector_rsqrt. The herd therefore has to carry link_with, which
# is what air.herd(link_with=...) is for. Forgetting it is a link failure, not a
# wrong answer. On AIE2P (npu2) both are native and no object is needed.


def exp(x):
    """Elementwise e**x. Lowers to math.exp. Float only.

    On npu1 this needs air.herd(link_with="extern_func.o"); see above.
    """
    return _unary("exp", x)


def exp2(x):
    """Elementwise 2**x. Lowers to math.exp2. Float only; native on npu2."""
    return _unary("exp2", x)


def rsqrt(x):
    """Elementwise 1/sqrt(x). Lowers to math.rsqrt. Float only.

    On npu1 this needs air.herd(link_with="extern_func.o"); see above.
    """
    return _unary("rsqrt", x)


class Lut:
    """A piecewise-linear table for :func:`linear_approx`, or with
    ``dtype=bf16`` or ``dtype=i32`` a table of entries for :func:`lookup`.

    ``words`` are the table ``aie::lut<4, float, bfloat16>`` takes, four f32
    words per segment in its parallel-lookup layout; ``step_bits`` is the
    segment width's exponent and ``bias`` the segment of ``x = 0``. A bf16
    or i32 table's ``words`` are its entries, a power of two of them, and
    ``step_bits`` the right shift of an index. Each core that reads the table
    holds two copies of it, so that the lookup can read both at once: buffers
    of its own, placed with its others. An :func:`air.function` takes a table
    as an argument, the calling core's copies.
    """

    def __init__(self, words, step_bits, bias=0, name="lut", dtype=None):
        from .types import bf16, i32

        self.dtype = dtype
        if dtype is bf16 or dtype is i32:
            n = len(words)
            least = 16 if dtype is bf16 else 8
            if n < least or n & (n - 1):
                raise ValueError(
                    f"air.api.ops.Lut of {dtype.name} needs a power of two of "
                    f"entries, at least {least}, got {n}"
                )
            if bias:
                raise ValueError(
                    f"air.api.ops.Lut of {dtype.name} entries takes no bias"
                )
            if not 0 <= step_bits < 16:
                raise ValueError(
                    f"air.api.ops.Lut step_bits {step_bits} is not a shift of "
                    f"a 16-bit index"
                )
            self.words, self.step_bits, self.bias = tuple(words), int(step_bits), 0
            self.name = name
            self._module, self._symbols, self._bound = None, None, None
            return
        if dtype is not None:
            raise TypeError(
                f"air.api.ops.Lut holds f32 segments or bf16 or i32 entries, "
                f"got {dtype.name}"
            )
        words = tuple(float(w) for w in words)
        if not words or len(words) % 4:
            raise ValueError(
                f"air.api.ops.Lut needs four words per segment, got {len(words)}"
            )
        if not 0 <= bias < len(words) // 4:
            raise ValueError(
                f"air.api.ops.Lut bias {bias} is not a segment of the "
                f"{len(words) // 4}-segment table"
            )
        self.words, self.step_bits, self.bias = words, int(step_bits), int(bias)
        self.name = name
        self._module, self._symbols, self._bound = None, None, None

    def _globals(self):
        """The symbols of the two copies, declared in the traced module once."""
        import numpy as np
        from air.ir import (
            DenseElementsAttr,
            F32Type,
            IntegerAttr,
            IntegerType,
            MemRefType,
            RankedTensorType,
        )
        from air.dialects import memref

        from ._extern import _after_declarations
        from ._trace import active_trace

        module = active_trace().module
        if self._module is module:
            return self._symbols
        if self.dtype is None:
            elt, words = F32Type.get(), np.array(self.words, dtype=np.float32)
        elif self.dtype.name == "i32":
            # every 8 entries followed by a copy of them, as aie::lut<4>
            # lays out 32-bit entries
            e = np.array(self.words, dtype=np.int64).astype(np.uint32)
            e = e.view(np.int32).reshape(-1, 1, 8)
            elt = IntegerType.get_signless(32)
            words = np.concatenate([e, e], 1).reshape(-1)
        else:
            from air.ir import BF16Type
            from ml_dtypes import bfloat16

            # every 16 entries followed by a copy of them, as aie::lut<4>
            # lays out 16-bit entries
            e = np.array(self.words, dtype=bfloat16).reshape(-1, 1, 16)
            elt, words = BF16Type.get(), np.concatenate([e, e], 1).reshape(-1)
        n = len(words)
        ty = MemRefType.get(
            [n], elt, memory_space=IntegerAttr.get(IntegerType.get_signless(32), 2)
        )
        value = DenseElementsAttr.get(words, type=RankedTensorType.get([n], elt))
        taken = {
            op.attributes["sym_name"].value
            for op in module.body.operations
            if "sym_name" in op.attributes
        }
        symbols = []
        with _after_declarations(module):
            for copy in ("ab", "cd"):
                name, i = f"{self.name}_{copy}", 0
                while name in taken:
                    i += 1
                    name = f"{self.name}_{copy}_{i}"
                taken.add(name)
                # Aligned to a vector register, as the lookup reads it.
                memref.GlobalOp(
                    sym_name=name,
                    type_=ty,
                    sym_visibility="private",
                    initial_value=value,
                    constant=True,
                    alignment=64,
                )
                symbols.append((name, ty))
        self._module, self._symbols = module, symbols
        return symbols

    def _tables(self):
        """The two copies: the function arguments they were passed as, else
        reads of the traced module's globals."""
        from air.dialects.memref import get_global

        if self._bound is not None:
            return list(self._bound)
        return [get_global(ty, name) for name, ty in self._globals()]

    def _bind(self, ab, cd):
        """This table, read from a function's arguments ab and cd."""
        import copy

        bound = copy.copy(self)
        bound._bound = (ab, cd)
        return bound


def linear_approx(x, table, dtype=None):
    """``table``'s piecewise-linear approximation of bf16 ``x``, rounded to bf16,
    or with ``dtype=f32`` the lookup's f32 result itself.

    Computes ``aie::to_vector<T>(aie::linear_approx(table).compute(x))`` with
    ``aievec.linear_approx``: 16 lanes at a time, npu2 only.
    """
    from .types import bf16, f32

    if not isinstance(table, Lut):
        raise TypeError(
            f"air.api.ops.linear_approx needs an air.api.ops.Lut, got "
            f"{type(table).__name__}"
        )
    if table.dtype is not None:
        raise TypeError(
            "air.api.ops.linear_approx needs a table of segments; a bf16 "
            "ops.Lut is for ops.lookup"
        )
    if dtype not in (None, bf16, f32):
        raise TypeError(
            f"air.api.ops.linear_approx gives bf16 or f32, got {dtype.name}"
        )
    expr = _unary("linear_approx", BufferExpr.coerce(x))
    expr.scalar = table
    # an f32 result is an element type of its own, as a cast's is
    expr.dtype = dtype if dtype is f32 else None
    return expr


def lookup(x, table, fixed_bits=0):
    """``table``'s entry for each lane of bf16 ``x``: x scaled by
    ``2^fixed_bits`` to an integer (rounded as the herd's rounding mode),
    its low 16 bits shifted right by the table's ``step_bits``, the index
    wrapping to the table. An i16 ``x`` is that integer itself, with
    ``fixed_bits`` 0. An i8 ``x`` is an unsigned index into a table of i32
    entries, with ``fixed_bits`` 0.

    Computes ``aie::parallel_lookup<uint16, aie::lut<4, bfloat16,
    bfloat16>>`` on ``bfloat16_to_int(x, fixed_bits)`` or on x's uint16
    lanes, or ``aie::parallel_lookup<uint8, aie::lut<4, uint32>>`` on x's
    uint8 lanes, with ``aievec.parallel_lookup``: 16 lanes at a time, npu2
    only.
    """
    from .types import bf16, i8, i16, i32

    if not isinstance(table, Lut) or table.dtype not in (bf16, i32):
        raise TypeError(
            f"air.api.ops.lookup needs an air.api.ops.Lut of bf16 or i32 "
            f"entries, got {type(table).__name__}"
        )
    x = BufferExpr.coerce(x)
    if x.kind == "compare":
        raise TypeError(
            "air.api.ops.lookup got a comparison, which is a predicate (i1) "
            "rather than an index. Pass it through air.api.ops.select first"
        )
    expr = _unary("lookup", x)
    expr.scalar = (table, int(fixed_bits))
    index = x.element_dtype()
    if (index is i8) != (table.dtype is i32):
        raise TypeError(
            "air.api.ops.lookup takes an i8 index into a table of i32 entries "
            f"and other sources into bf16 ones, got {getattr(index, 'name', index)} "
            f"and {table.dtype.name}"
        )
    if index in (i8, i16):
        if fixed_bits:
            raise ValueError(
                f"air.api.ops.lookup by an {index.name} index takes no "
                f"fixed_bits, got {fixed_bits}"
            )
        # entries for integer indices: a region of its own, as a cast's is
        expr.dtype = table.dtype
    return expr


# The three activations below are compositions, not new primitives. Each is
# written the way the hand-written kernel it replaces wrote it -- in particular
# via tanh rather than exp, which keeps them clear of two AIE2 limitations at
# once: there is no vector division on bf16, and exp would need one. That reason
# survives exp becoming available: it is about the division, not about exp.


def sigmoid(x):
    """0.5 * (tanh(x/2) + 1), the logistic function without a division."""
    return 0.5 * (tanh(0.5 * BufferExpr.coerce(x)) + 1.0)


def silu(x):
    """x * sigmoid(x), also known as swish."""
    expr = BufferExpr.coerce(x)
    return expr * sigmoid(expr)


# tanh approximation of the Gaussian error linear unit: the constants are
# sqrt(2/pi) and the 0.044715 cubic term from Hendrycks & Gimpel.
GELU_SQRT_2_OVER_PI = 0.7978845608
GELU_BETA = 0.044715


def gelu(x):
    """0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x**3)))."""
    expr = BufferExpr.coerce(x)
    inner = GELU_SQRT_2_OVER_PI * (expr + GELU_BETA * (expr * expr * expr))
    return 0.5 * expr * (tanh(inner) + 1.0)


# ---------------------------------------------------------------------------
# Matrix multiply-accumulate
# ---------------------------------------------------------------------------


# Rank dispatch, following numpy.dot / tl.dot rather than linalg's naming: `dot`
# is the contraction, and which linalg op carries it depends on the operand
# ranks. The rule is uniform -- contract a's last axis against b's first, and the
# accumulator keeps what is left of each -- so all four cases fall out of one
# shape computation.
_CONTRACTIONS = {
    (1, 1): ("dot", "(k,) . (k,) -> ()"),
    (1, 2): ("vecmat", "(k,) @ (k, n) -> (n,)"),
    (2, 1): ("matvec", "(m, k) @ (k,) -> (m,)"),
    (2, 2): ("matmul", "(m, k) @ (k, n) -> (m, n)"),
}


# The blocked contraction. `linalg` has no named op for it -- the reference
# example defines it with the OpDSL, and so does this, from the same index
# expression. It is built lazily because the OpDSL decorator runs once and
# importing linalg.opdsl at module scope would pull it in for every program
# regardless of whether anything contracts.
_BLOCK_MATMUL = None


def _block_matmul_op():
    global _BLOCK_MATMUL
    if _BLOCK_MATMUL is not None:
        return _BLOCK_MATMUL

    import air.dialects.linalg.opdsl.lang as lang
    from air.dialects.linalg.opdsl.lang import (
        D,
        S,
        TensorDef,
        TypeFn,
        domain,
        linalg_structured_op,
    )

    @linalg_structured_op()
    def block_matmul(
        A=TensorDef(lang.TV.T1, S.a, S.c, S.f, S.d, S.g, S.i),
        B=TensorDef(lang.TV.T2, S.b, S.c, S.e, S.f, S.i, S.h),
        C=TensorDef(lang.TV.U, S.b, S.a, S.e, S.d, S.g, S.h, output=True),
    ):
        domain(D.a, D.b, D.c, D.d, D.e, D.f, D.g, D.h, D.i)
        C[D.b, D.a, D.e, D.d, D.g, D.h] += TypeFn.cast_signed(
            lang.TV.U, A[D.a, D.c, D.f, D.d, D.g, D.i]
        ) * TypeFn.cast_signed(lang.TV.U, B[D.b, D.c, D.e, D.f, D.i, D.h])

    _BLOCK_MATMUL = block_matmul
    return _BLOCK_MATMUL


def accumulator_subview(acc):
    """The calling core's slab of a blocked accumulator.

    A herd-shared accumulator is one memref with a leading dimension per herd
    axis, and a core may only touch its own slab -- there is no choice to make,
    so the DSL emits the ``memref.subview`` itself rather than asking for
    coordinates it could only re-check. A per-core accumulator has leading
    dimensions of 1 and needs no subview in principle; one is emitted anyway,
    because that is the op the transform script's tile sizes are stated against.
    """
    from air.dialects.memref import subview

    from ._trace import current_herd

    coords = current_herd()._coords
    # One leading axis per herd axis; the rest is the tile. The herd is what
    # says how many there are -- the accumulator cannot, since a plain shape
    # carries no mark where the core axes stop.
    nlead = len(coords)
    if len(acc.shape) <= nlead:
        raise ValueError(
            f"the accumulator is rank {len(acc.shape)} but the herd is "
            f"{nlead}-D; a herd-shared accumulator needs one leading dimension "
            "per herd axis, so that every core has its own slab, and at least "
            "one more for the tile itself"
        )
    offsets = [c.materialize() for c in coords]
    offsets += [0] * (len(acc.shape) - len(offsets))
    sizes = [1] * nlead + list(acc.shape[nlead:])
    return subview(
        acc.value, offsets=offsets, sizes=sizes, strides=[1] * len(acc.shape)
    )


def _check_blocked_operands(a, b, acc):
    """The three blocked operands have to agree on m, k, n and on their extents.

    Nothing is declared: the block shape and the logical extents are read back
    off the shapes, which are the only thing the buffers actually carry. For
    ``a = [.., K/k, M/m, m, k]``, ``b = [.., N/n, K/k, k, n]`` and
    ``c = [.., N/n, M/m, m, n]`` the last two axes are always the block,
    and one formula recovers both logical extents of each operand:
    ``shape[-3] * shape[-2]`` and ``shape[-4] * shape[-1]``.

    What this cannot check is the triple against the hardware's actual
    ``aievec.matmul`` shape -- a self-consistent but wrong (m, k, n) passes.
    Closing that needs a target-by-dtype table and is not in scope; it is no
    weaker than what it replaced.
    """
    (m_a, k_a), (k_b, n_b), (m_c, n_c) = (
        tuple(a.shape[-2:]),
        tuple(b.shape[-2:]),
        tuple(acc.shape[-2:]),
    )
    if k_a != k_b:
        raise ValueError(
            f"air.api.ops.dot block mismatch: a's trailing axes are "
            f"{m_a}x{k_a}, so it offers k={k_a}; b's are {k_b}x{n_b}, so it "
            f"offers k={k_b}. The block is the shape of the hardware intrinsic "
            "-- a is (m, k) and b is (k, n) in its last two axes -- and mixing "
            "them would silently contract the wrong elements."
        )
    if (m_c, n_c) != (m_a, n_b):
        raise ValueError(
            f"air.api.ops.dot block mismatch: a x b is {m_a}x{n_b} per "
            f"block but acc's is {m_c}x{n_c}"
        )

    def extents(shape):
        return int(shape[-3]) * int(shape[-2]), int(shape[-4]) * int(shape[-1])

    (log_m_a, log_k_a), (log_k_b, log_n_b) = extents(a.shape), extents(b.shape)
    log_m_c, log_n_c = extents(acc.shape)
    if log_k_a != log_k_b:
        raise ValueError(
            f"air.api.ops.dot shape mismatch: a is {log_m_a}x{log_k_a} and b is "
            f"{log_k_b}x{log_n_b}; the contracting extents must agree"
        )
    if (log_m_c, log_n_c) != (log_m_a, log_n_b):
        raise ValueError(
            f"air.api.ops.dot shape mismatch: a @ b is {log_m_a}x{log_n_b} but "
            f"acc is {log_m_c}x{log_n_c}"
        )


def dot(
    a,
    b,
    acc=None,
    alpha=1.0,
    transpose_b=False,
    dependency=None,
    *,
    kernel=None,
    inline=False,
    beta=None,
):
    """``acc += a @ b`` over L1 tiles. Returns a :class:`Token`.

    This is a *statement*, not an expression, and the accumulator is a buffer
    rather than a value -- the signature the API proposal specified, and the
    right one for the hardware. Accumulating into memory is what
    ``linalg.matmul``'s ``outs=`` means, and it avoids a loop-carried SSA vector
    accumulator, which LLVM splits into sub-512-bit pieces the AIE2 backend
    cannot legalize.

    What is emitted is a plain ``linalg.matmul``. That is deliberate and is what
    every matmul example in this tree does: none of them hand-writes
    ``vector.contract``. Emitting linalg is the fork point that keeps both
    lowering strategies available --
    ``transform.structured.vectorize_children_and_apply_patterns`` for direct
    codegen, or ``lower_linalg_to_func`` to call an external kernel -- and
    hand-writing the vectorised form would forfeit the second.

    Mixed precision is expected: ``a``/``b`` are typically bf16 and ``acc`` f32.

    The operand ranks pick the contraction, as ``numpy.dot`` does -- ``dot`` here
    means the contraction, not specifically a vector inner product:

    ==============  ==========================  =================
    ranks           shapes                      linalg op
    ==============  ==========================  =================
    1-D x 1-D       ``(k,) . (k,) -> ()``       ``linalg.dot``
    1-D x 2-D       ``(k,) @ (k,n) -> (n,)``    ``linalg.vecmat``
    2-D x 1-D       ``(m,k) @ (k,) -> (m,)``    ``linalg.matvec``
    2-D x 2-D       ``(m,k) @ (k,n) -> (m,n)``  ``linalg.matmul``
    ==============  ==========================  =================

    One rule covers all four: ``a``'s last axis contracts against ``b``'s first,
    and ``acc`` keeps what is left of each.

    ``transpose_b=True`` says B is stored ``[n, k]`` rather than ``[k, n]``, so
    ``a``'s last axis contracts against b's last. It is emitted as a named
    ``linalg.matmul`` carrying the transpose in its indexing maps -- not the
    deprecated ``linalg.matmul_transpose_b``, and not a ``linalg.generic``.
    Nothing downstream needs to know: ``air-to-aie`` matches no named
    contraction, and both ``lower_linalg_to_func`` and
    ``transform.structured.vectorize_children_and_apply_patterns`` go through
    the ``LinalgOp`` interface, which is indexing-map agnostic.

    Two limits worth stating. It is verified through the scalar path -- lowered
    by ``convert-linalg-to-loops`` and run on npu1 -- and *not* through the AIE2
    matmul intrinsic, which wants blocked operands whose layout the DMA access
    pattern already fixes. And under ``lower_linalg_to_func`` an external
    kernel built for ``[k, n]`` links happily against an ``[n, k]`` operand and
    computes silently wrong results, so pass ``kernel=`` to give the transposed
    form its own symbol.

    ``kernel=`` is keyword-only, and sits after ``dependency`` so that every
    existing positional binding is unchanged: inserting it earlier would have
    silently rebound a positionally-passed ``dependency`` to it. It names the
    external function this contraction should lower to
    under ``lower_linalg_to_func``, by setting linalg's ``library_call``
    attribute. Without it a blocked contraction lowers to
    ``op_has_no_registered_library_name`` -- MLIR's placeholder for an op with no
    registered name, which the OpDSL emitter never overrides and which every
    hand-written kernel here therefore exports. Sharing one symbol means a
    kernel compiled for the wrong tile dimensions still links and computes
    silently wrong results, and two differently shaped contractions cannot
    coexist in one core. Naming the kernel makes both of those link errors::

        ops.dot(a, b, acc=acc, kernel="matmul_bf16_bf16_m32k16n32")

    ``inline=True`` contracts blocked operands on the core directly, as one
    ``vector.contract`` per (m, k) x (k, n) block, instead of leaving a linalg
    op for a transform script or an external kernel. The operands may then be
    views -- ``reshape``, ``transpose``, ``broadcast_to`` -- and have the same
    rank: the last four axes are the blocked ones above, and every leading axis
    is a batch axis on which all three agree in extent. An operand that does
    not vary along a batch axis says so with ``broadcast_to``. Each batch index
    gets its own K loop, so only that index's accumulator blocks are live::

        b = w.reshape(2, 32, 8, 2, 8).transpose(0, 3, 1, 2, 4)  # [R, N/n, K/k, k, n]
        a = x.reshape(32, 1, 8, 8).broadcast_to(2, 32, 1, 8, 8)
        ops.dot(a, b, acc=c.reshape(2, 2, 1, 8, 8), inline=True)

    Every block must be contiguous, except that b's blocks along N/n may
    instead interleave into one contiguous run, as above: that run is read
    once and split with ``vector.shuffle``.

    On npu2, ``a`` may also be a ``bfp16ebs8`` buffer or view (from
    ``air.alloc(.., bfp16ebs8)``, filled by :func:`encode_bfp16`): its elements
    are the 8x8 blocks, laid out like a bf16 ``a``'s ``[.., K/k, M/m]``. Each is
    loaded as it is instead of being read as bf16 and converted, and each b
    block is converted once per K step; the products are the ones the bf16
    contraction computes, which converts both operands the same way.

    ``beta=``, with ``inline=True``, is a buffer or view of ``acc``'s shape and
    type: ``acc = beta * acc + a @ b``, each accumulator block scaled as it is
    read, before the first product joins it.
    """
    from air.dialects import linalg

    _check_dependency(dependency)
    if inline:
        if alpha != 1.0 or transpose_b or kernel is not None:
            raise ValueError(
                "air.api.ops.dot(inline=True) takes no alpha, transpose_b or "
                "kernel: lay b out as [.., N/n, K/k, k, n] with a view instead"
            )
        _dot_inline(a, b, acc, beta)
        return Token()
    if beta is not None:
        raise NotImplementedError("air.api.ops.dot: beta= needs inline=True")
    for name, buf in (("a", a), ("b", b), ("acc", acc)):
        if buf is None:
            raise TypeError(f"air.api.ops.dot requires {name}=")
        if not isinstance(buf, Buffer):
            raise TypeError(
                f"air.api.ops.dot expects {name} to be an L1 buffer from "
                f"air.alloc(), got {type(buf).__name__}"
            )
        if buf.space != "L1":
            # A contraction runs on a core, and only L1 is core-local. An L2
            # buffer reaching here would emit a contraction over memtile memory,
            # which has DMA engines and no compute -- the same rule that makes
            # an elementwise read of an L2 buffer an error.
            raise TypeError(
                f"air.api.ops.dot expects {name} to be an L1 buffer, but it is "
                f"in {buf.space}: a memtile has DMA engines and no compute "
                "core, so it cannot be contracted over. Stage the tile into L1 "
                "with air.api.ops.load first."
            )
        if buf.value is None:
            raise RuntimeError(f"air.api.ops.dot: {name} used before allocation")
        # A named linalg contraction builds its region from arith ops --
        # arith.extsi and arith.muli for an integer operand -- so an unsigned
        # element type fails verification inside the op that was just emitted,
        # several frames from the call that caused it.
        require_signless(buf.dtype, f"air.api.ops.dot's {name} operand")
        require_computable(buf.dtype, f"air.api.ops.dot's {name} operand")

    if alpha != 1.0:
        raise NotImplementedError(
            "air.api.ops.dot(alpha=...) is not implemented yet; it needs a "
            "scaled linalg.generic rather than a named contraction"
        )

    ranks = (len(a.shape), len(b.shape))
    if ranks == (6, 6):
        if transpose_b:
            raise NotImplementedError(
                "air.api.ops.dot(transpose_b=True) is not implemented for "
                "blocked operands; lay B out transposed instead"
            )
        _check_blocked_operands(a, b, acc)
        op = _block_matmul_op()(a.value, b.value, outs=[accumulator_subview(acc)])
        _set_library_call(kernel)
        return Token(op)

    if ranks not in _CONTRACTIONS:
        raise NotImplementedError(
            f"air.api.ops.dot contracts 1-D and 2-D tiles; got ranks {ranks} "
            f"(a is {a.shape}, b is {b.shape}). There is no named linalg op past "
            "one batch dimension, and a batch axis belongs in the herd grid if "
            "it is spatial or in air.sequential if it is temporal -- putting it "
            "inside the contraction hides the schedule."
        )
    op_name, signature = _CONTRACTIONS[ranks]

    if transpose_b and ranks != (2, 2):
        raise ValueError(
            f"air.api.ops.dot(transpose_b=True) is meaningless for {signature}; "
            "it transposes a matrix operand"
        )
    # a's last axis contracts against b's first -- or against b's last, when B
    # is stored transposed. acc keeps what is left of each.
    k_a = a.shape[-1]
    k_b = b.shape[-1] if transpose_b else b.shape[0]
    if k_a != k_b:
        raise ValueError(
            f"air.api.ops.dot shape mismatch for {signature}: a is {a.shape} and "
            f"b is {b.shape}; a's contracting dimension ({k_a}) must equal b's "
            f"({k_b})"
            + (" -- with transpose_b=True, b is [n, k]" if transpose_b else "")
        )
    expected = tuple(a.shape[:-1]) + (
        tuple(b.shape[:-1]) if transpose_b else tuple(b.shape[1:])
    )
    if tuple(acc.shape) != expected:
        raise ValueError(
            f"air.api.ops.dot shape mismatch for {signature}: a . b is "
            f"{expected} but acc is {tuple(acc.shape)}"
        )

    if transpose_b:
        # A named linalg.matmul carrying the transpose in its indexing maps,
        # rather than the deprecated linalg.matmul_transpose_b. Downstream this
        # is the same op: air-to-aie matches no named contraction, and both
        # `lower_linalg_to_func` and
        # transform.structured.vectorize_children_and_apply_patterns go through
        # the LinalgOp interface, which is indexing-map agnostic.
        op = linalg.matmul(
            a.value, b.value, outs=[acc.value], indexing_maps=_transpose_b_maps()
        )
    else:
        op = getattr(linalg, op_name)(a.value, b.value, outs=[acc.value])
    _set_library_call(kernel)
    return Token(op)


def _dot_operand(name, x, op="air.api.ops.dot(inline=True)"):
    """(buffer, base, sizes, strides) of an L1 buffer or a view of one, all in
    elements of the buffer."""
    buf = x.buffer if isinstance(x, BufferSlice) else x
    if not isinstance(buf, Buffer) or buf.space != "L1":
        raise TypeError(
            f"{op} expects {name} to be an L1 buffer or a view of one, got "
            f"{type(x).__name__}"
        )
    if buf.value is None:
        raise RuntimeError(f"{op}: {name} used before allocation")
    require_computable(buf.dtype, f"{op}'s {name} operand")
    if isinstance(x, Buffer):
        return buf, 0, list(buf.shape), list(buf.strides)
    if not all(isinstance(n, int) for n in x.sizes):
        raise ValueError(f"air.api.ops.dot: {name} needs static sizes")
    from ._index import coerce_index

    base = coerce_index(0)
    for off, stride in zip(x.offsets, x.strides):
        base = base + coerce_index(off) * stride
    return buf, base, list(x.sizes), list(x.strides)


def _flat_memref(buf):
    """The buffer as a 1-D memref, so that a view's strides address it."""
    from air.dialects import memref
    from air.ir import AffineMap, MemRefType

    t = MemRefType(buf.value.type)
    if len(t.shape) == 1:
        return buf.value
    if t.layout.value != AffineMap.get_identity(len(t.shape)):
        raise NotImplementedError(
            "air.api.ops.dot(inline=True) needs a buffer with the default layout"
        )
    size = 1
    for e in t.shape:
        size *= e
    flat = MemRefType.get([size], t.element_type, memory_space=t.memory_space)
    return memref.collapse_shape(flat, buf.value, [list(range(len(t.shape)))])


def _dot_inline(a, b, acc, beta=None):
    """``acc = beta * acc + a @ b`` (no beta: 1) over blocked operands with
    leading batch axes, as ``vector.contract``s in one ``scf.for`` over K/k per
    batch index."""
    import contextlib

    from air.dialects import arith, vector
    from air.dialects.scf import ForOp, yield_
    from air.ir import (
        AffineExpr,
        AffineMap,
        AffineMapAttr,
        ArrayAttr,
        Attribute,
        FloatAttr,
        FloatType,
        IndexType,
        InsertionPoint,
        IntegerAttr,
        MemRefType,
        VectorType,
    )

    ops_ = {}
    for name, x in (("a", a), ("b", b), ("acc", acc)):
        if x is None:
            raise TypeError(f"air.api.ops.dot requires {name}=")
        if isinstance(x, Blocks) and (name != "a" or not _is_bfp(x)):
            raise TypeError(
                f"air.api.ops.dot: {name} is {x.dtype.name} blocks; only a may "
                "be bfp16ebs8"
            )
        ops_[name] = _dot_operand(name, storage_of(x))
    bfp = _is_bfp(a)
    if bfp:
        from .types import bf16, f32

        if ops_["b"][0].dtype not in (bf16, f32) or ops_["acc"][0].dtype is not f32:
            raise TypeError(
                "air.api.ops.dot: with a bfp16ebs8 a, b is bf16 or f32 and acc "
                f"f32; got b {ops_['b'][0].dtype.name}, acc "
                f"{ops_['acc'][0].dtype.name}"
            )
    if bfp:
        # Each element of a is one block, read whole from its first byte. Stand
        # it in for an 8x8 block of one byte per value, so that the shape
        # checks below treat a like any other a.
        abuf, abase, asz, ast = ops_["a"]
        ops_["a"] = (
            abuf,
            abase,
            asz[:-1] + list(a.dtype.block_shape),
            ast[:-1] + [8, 1],
        )
    if getattr(acc, "readonly", False):
        raise TypeError("air.api.ops.dot: acc is a broadcast view, which is read-only")
    ranks = {len(o[2]) for o in ops_.values()}
    if len(ranks) != 1 or min(ranks) < 4:
        raise ValueError(
            "air.api.ops.dot(inline=True) takes operands of one rank, at least 4: "
            f"a is {tuple(ops_['a'][2])}, b {tuple(ops_['b'][2])}, acc "
            f"{tuple(ops_['acc'][2])}"
        )
    batch = ops_["a"][2][:-4]
    for name in ("b", "acc"):
        if ops_[name][2][:-4] != batch:
            raise ValueError(
                f"air.api.ops.dot batch axes differ: a's are {tuple(batch)}, "
                f"{name}'s are {tuple(ops_[name][2][:-4])}; broadcast_to the "
                "operand that does not vary"
            )
    _check_blocked_operands(*(_Shaped(o[2]) for o in ops_.values()))
    bop = None
    if beta is not None:
        bop = _dot_operand("beta", storage_of(beta))
        if bop[0].dtype is not ops_["acc"][0].dtype or bop[2] != ops_["acc"][2]:
            raise ValueError(
                "air.api.ops.dot: beta is acc's shape and type; got "
                f"{bop[0].dtype.name} {tuple(bop[2])}, acc "
                f"{ops_['acc'][0].dtype.name} {tuple(ops_['acc'][2])}"
            )
    kt, mt, m, k = ops_["a"][2][-4:]
    nt, n = ops_["b"][2][-4], ops_["b"][2][-1]

    def block(name, outer, inner):
        """Element offsets of one block, relative to its first element."""
        s = ops_[name][3]
        return [i * s[-2] + j * s[-1] for i in range(outer) for j in range(inner)]

    if bfp and (m, k, n) != (8, 8, 8):
        raise NotImplementedError(
            f"air.api.ops.dot: bfp16 blocks contract 8x8x8, got m, k, n = {m, k, n}"
        )
    if bop is not None and [
        i * bop[3][-2] + j * bop[3][-1] for i in range(m) for j in range(n)
    ] != list(range(m * n)):
        raise NotImplementedError(
            "air.api.ops.dot(inline=True): beta's blocks are not contiguous "
            f"(strides {tuple(bop[3])})"
        )
    if block("acc", m, n) != list(range(m * n)):
        raise NotImplementedError(
            "air.api.ops.dot(inline=True): acc's blocks are not contiguous "
            f"(strides {tuple(ops_['acc'][3])})"
        )
    # An a block that is a contiguous run in another order -- a transposed
    # block -- is read once and put in order with vector.shuffle.
    a_mask = block("a", m, k)
    if a_mask == list(range(m * k)):
        a_mask = None
    elif sorted(a_mask) != list(range(m * k)):
        raise NotImplementedError(
            "air.api.ops.dot(inline=True): a's blocks are not contiguous "
            f"(strides {tuple(ops_['a'][3])})"
        )
    if bfp and a_mask is not None:
        raise NotImplementedError(
            "air.api.ops.dot: bfp16 a blocks are whole 72-byte blocks, read in order"
        )
    sb = ops_["b"][3]
    b_tile = block("b", k, n)
    # A run of nt interleaved b blocks: read once, split per block.
    b_masks = None
    if b_tile != list(range(k * n)):
        b_masks = [[t * sb[-4] + o for o in b_tile] for t in range(nt)]
        if sorted(sum(b_masks, [])) != list(range(nt * k * n)):
            raise NotImplementedError(
                "air.api.ops.dot(inline=True): b's blocks are neither contiguous "
                f"nor interleaved into one contiguous run (strides {tuple(sb)})"
            )
    # Blocks that are each a contiguous run, only reordered: (start, order).
    b_runs = None
    if b_masks is not None and all(
        sorted(mk) == list(range(min(mk), min(mk) + k * n)) for mk in b_masks
    ):
        b_runs = [(min(mk), [o - min(mk) for o in mk]) for mk in b_masks]
    # A block stored transposed is passed as stored, with the contraction's
    # map saying so: the matrix multiply then moves data only where its
    # instruction reads the operand the other way.
    a_t = a_mask == [c * m + r for r in range(m) for c in range(k)]
    b_t = b_runs is not None and all(
        order == [c * k + r for r in range(k) for c in range(n)] for _, order in b_runs
    )

    idx = IndexType.get()
    mem = {name: _flat_memref(o[0]) for name, o in ops_.items()}
    if bop is not None:
        mem["beta"] = _flat_memref(bop[0])
    etype = {name: MemRefType(v.type).element_type for name, v in mem.items()}

    def const(v):
        return arith.ConstantOp(idx, v).result

    def zero(name):
        t = etype[name]
        attr = (
            FloatAttr.get(t, 0.0)
            if ops_[name][0].dtype.is_float
            else IntegerAttr.get(t, 0)
        )
        return arith.ConstantOp(t, attr).result

    pad = {name: zero(name) for name in ops_}
    if bop is not None:
        pad["beta"] = pad["acc"]

    def address(base, terms, extra):
        """base + sum(iv * stride) + extra, as an index value."""
        v = base.materialize() if hasattr(base, "materialize") else base
        v = const(v + extra) if isinstance(v, int) else arith.addi(v, const(extra))
        for iv, stride in terms:
            if stride:
                v = arith.addi(v, arith.muli(iv, const(stride)))
        return v

    flat1 = AffineMap.get_minor_identity(1, 1)

    def read(name, at, count, shape):
        vec = vector.transfer_read(
            VectorType.get([count], etype[name]),
            mem[name],
            [at],
            flat1,
            pad[name],
            [True],
        )
        return (
            vector.shape_cast(VectorType.get(shape, etype[name]), vec) if shape else vec
        )

    # The accumulator blocks move at the acc buffer's vector width where that
    # fills an accumulator register, so that code reading the buffer next at
    # that width takes the values from the registers the block product left
    # them in, not back from memory. Narrower moves cost more than they save.
    acc_w = ops_["acc"][0].vector_width
    acc_reg = 1024 // etype["acc"].width
    parts = (m * n) // acc_w if acc_reg <= acc_w < m * n else 1
    # (joined pairwise, so a power of two of them)
    chunk = (
        acc_w
        if parts > 1 and parts * acc_w == m * n and not parts & (parts - 1)
        else m * n
    )

    def at_plus(at, j):
        return arith.addi(at, const(j)) if j else at

    def read_acc(at, bat=None):
        parts = [
            read("acc", at_plus(at, j), chunk, None) for j in range(0, m * n, chunk)
        ]
        if bat is not None:
            # scaled at the width read: a part, not the joined block
            mul = arith.mulf if isinstance(etype["acc"], FloatType) else arith.muli
            parts = [
                mul(p, read("beta", at_plus(bat, j), chunk, None))
                for p, j in zip(parts, range(0, m * n, chunk))
            ]
        while len(parts) > 1:
            parts = [
                vector.shuffle(a, b, list(range(2 * VectorType(a.type).shape[0])))
                for a, b in zip(parts[0::2], parts[1::2])
            ]
        return vector.shape_cast(VectorType.get([m, n], etype["acc"]), parts[0])

    def write_acc(at, res):
        flat = vector.shape_cast(VectorType.get([m * n], etype["acc"]), res)
        for j in range(0, m * n, chunk):
            part = (
                flat
                if chunk == m * n
                else vector.shuffle(flat, flat, list(range(j, j + chunk)))
            )
            vector.transfer_write(
                None, part, mem["acc"], [at_plus(at, j)], flat1, [True]
            )

    d = [AffineExpr.get_dim(i) for i in range(3)]
    maps = ArrayAttr.get(
        [
            AffineMapAttr.get(AffineMap.get(3, 0, e))
            for e in (
                [d[2], d[0]] if a_t else [d[0], d[2]],
                [d[1], d[2]] if b_t else [d[2], d[1]],
                [d[0], d[1]],
            )
        ]
    )
    par = Attribute.parse("#vector.iterator_type<parallel>")
    red = Attribute.parse("#vector.iterator_type<reduction>")
    kinds = ArrayAttr.get([par, par, red])
    acc_type = VectorType.get([m, n], etype["acc"])

    sa = ops_["a"][3]
    # One scf.for per batch axis around each K loop: every batch index has
    # only its own accumulator blocks live, and the K loop is emitted once.
    nest = contextlib.ExitStack()
    with nest:
        ivs = []
        for extent in batch:
            outer = ForOp(const(0), const(extent), const(1))
            nest.enter_context(InsertionPoint(outer.body))
            nest.callback(yield_, [])
            ivs.append(outer.induction_variable)

        def batch_terms(name):
            return list(zip(ivs, ops_[name][3]))

        def offset_of(op, index):
            s = op[3][len(batch) :]
            return sum(i * st for i, st in zip(index, s))

        def offset(name, index):
            return offset_of(ops_[name], index)

        cs = [
            address(ops_["acc"][1], batch_terms("acc"), offset("acc", (t, i)))
            for t in range(nt)
            for i in range(mt)
        ]

        def make_accs():
            if bop is None:
                return [read_acc(at) for at in cs]
            bs = [
                address(bop[1], list(zip(ivs, bop[3])), offset_of(bop, (t, i)))
                for t in range(nt)
                for i in range(mt)
            ]
            return [read_acc(at, bat) for at, bat in zip(cs, bs)]

        def operands(kb):
            av = []
            for i in range(mt):
                at = address(
                    ops_["a"][1], batch_terms("a") + [(kb, sa[-4])], offset("a", (0, i))
                )
                if bfp:
                    av.append(_load_bfp16(mem["a"], at))
                elif a_mask is None:
                    av.append(read("a", at, m * k, [m, k]))
                elif a_t:
                    av.append(read("a", at, m * k, [k, m]))
                else:
                    run = read("a", at, m * k, None)
                    av.append(
                        vector.shape_cast(
                            VectorType.get([m, k], etype["a"]),
                            vector.shuffle(run, run, a_mask),
                        )
                    )
            b_at = batch_terms("b") + [(kb, sb[-3])]
            if b_masks is None:
                bv = [
                    read(
                        "b",
                        address(ops_["b"][1], b_at, offset("b", (t,))),
                        k * n,
                        [k, n],
                    )
                    for t in range(nt)
                ]
            elif b_runs:
                # each block a contiguous run in another order: read alone,
                # it is one shuffle of its own width
                bv = []
                for lo, mask in b_runs:
                    if b_t:
                        bv.append(
                            read("b", address(ops_["b"][1], b_at, lo), k * n, [n, k])
                        )
                        continue
                    blk = read("b", address(ops_["b"][1], b_at, lo), k * n, None)
                    bv.append(
                        vector.shape_cast(
                            VectorType.get([k, n], etype["b"]),
                            vector.shuffle(blk, blk, mask),
                        )
                    )
            else:
                run = read("b", address(ops_["b"][1], b_at, 0), nt * k * n, None)
                bv = [
                    vector.shape_cast(
                        VectorType.get([k, n], etype["b"]),
                        vector.shuffle(run, run, mask),
                    )
                    for mask in b_masks
                ]
            if bfp:
                # A bfp16 row shares one exponent, so b's rows must run along
                # k: an [k, n] block is converted transposed, a block read as
                # [n, k] as it is.
                bv = [_to_bfp16(v, transpose=not b_t) for v in bv]
            return av, bv

        def contract(opnds, accs):
            av, bv = opnds
            if bfp:
                bq = bv
                return [
                    _matmul_bfp16(av[i], bq[t], accs[t * mt + i])
                    for t in range(nt)
                    for i in range(mt)
                ]
            new = [
                vector.contract(
                    acc_type,
                    av[i],
                    bv[t],
                    accs[t * mt + i],
                    maps,
                    kinds,
                )
                for t in range(nt)
                for i in range(mt)
            ]
            return new

        # A K loop of two trips is unrolled: it has no steady state to
        # pipeline, and as a loop it keeps the loop around it from being the
        # innermost one.
        def step(kb, accs):
            return contract(operands(kb), accs)

        if kt <= 2 and bop is not None:
            # every step's operands first, as a scaled accumulator's chain
            # is long: their loads and conversions fill its gaps
            pre = [operands(const(kk)) for kk in range(kt)]
            results = make_accs()
            for opnds in pre:
                results = contract(opnds, results)
        elif kt <= 2:
            results = make_accs()
            for kk in range(kt):
                results = step(const(kk), results)
        else:
            accs = make_accs()
            loop = ForOp(const(0), const(kt), const(1), iter_args=accs)
            with InsertionPoint(loop.body):
                yield_(step(loop.induction_variable, loop.inner_iter_args))
            results = loop.results
        for at, res in zip(cs, results):
            write_acc(at, res)


def _is_bfp(x):
    from .types import bfp16ebs8

    return isinstance(x, Blocks) and x.dtype is bfp16ebs8


def _require_npu2(what):
    from ._trace import current_target

    if current_target() != "npu2":
        raise NotImplementedError(f"{what} is an npu2 (AIE2P) operation")


def _bfp16_types():
    from air.ir import IntegerType, VectorType

    i8 = IntegerType.get_signless(8)
    return VectorType.get([64], i8), VectorType.get([8], i8)


def _to_bfp16(tile, transpose=False):
    """aievec.to_bfp16 of an 8x8 bf16 or f32 tile: (mantissas, exponents)."""
    from air.ir import Operation, UnitAttr

    _require_npu2("bfp16ebs8 conversion")
    mant, exp = _bfp16_types()
    op = Operation.create(
        "aievec.to_bfp16",
        results=[mant, exp],
        operands=[tile],
        attributes={"transpose": UnitAttr.get()} if transpose else {},
    )
    return op.results[0], op.results[1]


def _load_bfp16(mem, at):
    """aievec.load_bfp16 of the block at byte ``at`` of the i8 memref ``mem``."""
    from air.ir import Operation

    _require_npu2("bfp16ebs8 blocks")
    mant, exp = _bfp16_types()
    op = Operation.create("aievec.load_bfp16", results=[mant, exp], operands=[mem, at])
    return op.results[0], op.results[1]


def _matmul_bfp16(lhs, rhs, acc):
    """aievec.matmul_aie2p_bfp16: acc + lhs [m, k] * transpose(rhs [n, k])."""
    from air.ir import Operation

    return Operation.create(
        "aievec.matmul_aie2p_bfp16",
        results=[acc.type],
        operands=[lhs[0], lhs[1], rhs[0], rhs[1], acc],
    ).result


def encode_bfp16(src, dst, staging=None, transpose=False):
    """``dst`` = ``src``'s 8x8 tiles as bfp16ebs8 blocks, converted as
    :func:`dot`'s bf16 contraction converts its ``a`` blocks. npu2 only.

    ``dst`` is a contiguous ``bfp16ebs8`` L1 buffer or region: one block per
    tile, in row-major order of its axes (the tile grid). ``src`` is a
    bf16 or f32 L1 region of shape ``grid + rows + (8,)``: the axes between
    the grid and the last pick a tile's 8 rows, in row-major order, and the
    last axis is a row's 8 values, contiguous. A block row depends only on its
    own 8 values, so a tile's rows may come from anywhere in ``src``.

    The conversion is ``aievec.encode_bfp16_blocks``, which reads tiles of 64
    consecutive values. When ``src``'s tiles are not that, give ``staging``,
    an L1 buffer of ``src``'s type and at least 64 values per tile: the rows
    are gathered into it first. With ``transpose``, each tile is transposed
    before it is converted (a block row is a column of the tile in ``src``).
    bf16 tiles in a buffer other than ``dst``'s are transposed in registers
    (``aievec.to_bfp16 transpose``, written through the block-vector store
    FIFO) and need no ``staging``; f32 tiles, or tiles in ``dst``'s own
    buffer, are transposed while gathered into ``staging``. Returns a
    :class:`Token`.
    """
    from air.dialects import arith, vector
    from air.dialects.scf import ForOp, yield_
    from air.ir import (
        AffineMap,
        IndexType,
        InsertionPoint,
        IntegerAttr,
        IntegerType,
        MemRefType,
        Operation,
        VectorType,
    )

    _require_npu2("air.api.ops.encode_bfp16")
    what = "air.api.ops.encode_bfp16"
    sbuf, sbase, ssz, sst = _dot_operand("src", src, what)
    from .types import bf16, bfp16ebs8, f32

    if not (isinstance(dst, Blocks) and dst.dtype is bfp16ebs8):
        raise TypeError(
            "air.api.ops.encode_bfp16 writes a bfp16ebs8 buffer or region, got "
            f"{getattr(getattr(dst, 'dtype', None), 'name', type(dst).__name__)}"
        )
    dbuf, dbase, dsz, dst_ = _dot_operand("dst", dst.storage, what)

    if sbuf.dtype not in (bf16, f32):
        raise TypeError(
            f"air.api.ops.encode_bfp16 converts bf16 or f32, got {sbuf.dtype.name}"
        )
    grid = dsz[:-1]
    rows = ssz[len(grid) : -1]
    nrows = 1
    for n in rows:
        nrows *= n
    if ssz[: len(grid)] != grid or nrows != 8 or ssz[-1] != 8 or sst[-1] != 1:
        raise ValueError(
            f"air.api.ops.encode_bfp16: src is the grid {tuple(grid)}, then axes of "
            f"8 rows, then 8 contiguous values; got sizes {tuple(ssz)} strides "
            f"{tuple(sst)}"
        )
    ntiles = 1
    for n in grid:
        ntiles *= n

    def row_major(shape, inner):
        out, run = [], inner
        for e in reversed(shape):
            out.insert(0, run)
            run *= e
        return out

    def same(strides, expect, shape):
        return [st for st, e in zip(strides, shape) if e > 1] == [
            st for st, e in zip(expect, shape) if e > 1
        ]

    if (
        not same(dst_[:-1], row_major(grid, bfp16ebs8.block_bytes), grid)
        or dst_[-1] != 1
    ):
        raise NotImplementedError(
            "air.api.ops.encode_bfp16: dst's blocks must be contiguous, in tile "
            f"order (strides {tuple(dst_)})"
        )

    idx = IndexType.get()

    def const(v):
        return arith.ConstantOp(idx, v).result

    def address(base, terms):
        v = base.materialize() if hasattr(base, "materialize") else base
        v = const(v) if isinstance(v, int) else v
        for iv, stride in terms:
            if stride:
                v = arith.addi(v, arith.muli(iv, const(stride)))
        return v

    contiguous = same(sst[:-1], row_major(grid + rows, 8), grid + rows)

    def backing(buf):  # a view_as view's memory is its base buffer's
        return getattr(buf, "view_of", None) or buf

    # aievec.to_bfp16 transposes 16-bit tiles only, and writing blocks before every row is read is safe only when
    # src and dst are different buffers; anything else is transposed while gathered into staging.
    if transpose and sbuf.dtype is bf16 and backing(sbuf) is not backing(dbuf):
        _encode_bfp16_transposed(
            sbuf, sbase, sst, grid, rows, dbuf, dbase, const, address, row_major
        )
        return Token()
    if contiguous and not transpose:
        tmem, tbase = _flat_memref(sbuf), sbase
    else:
        if staging is None:
            raise ValueError(
                "air.api.ops.encode_bfp16: "
                + (
                    "transpose= of f32 tiles, or of tiles in dst's own buffer, "
                    "gathers them"
                    if transpose
                    else "src's tiles are not 64 consecutive values each"
                )
                + "; pass staging= to gather them"
            )
        if not isinstance(staging, Buffer) or staging.space != "L1":
            raise TypeError(
                "air.api.ops.encode_bfp16: staging is a whole L1 buffer, got "
                + (
                    f"an {staging.space} buffer"
                    if isinstance(staging, Buffer)
                    else type(staging).__name__
                )
            )

        if backing(staging) is backing(sbuf):
            raise ValueError(
                "air.api.ops.encode_bfp16: staging is in src's own buffer; the "
                "gather would overwrite rows it has yet to read"
            )
        if staging.dtype is not sbuf.dtype:
            raise TypeError(
                f"air.api.ops.encode_bfp16: staging is {sbuf.dtype.name} like src, "
                f"got {staging.dtype.name}"
            )
        room = 1
        for n in staging.shape:
            room *= n
        if room < 64 * ntiles:
            raise ValueError(
                f"air.api.ops.encode_bfp16: staging holds {room} values, the "
                f"{ntiles} tiles need {64 * ntiles}"
            )
        tmem, tbase = _flat_memref(staging), 0
        ety = MemRefType(tmem.type).element_type
        smem = _flat_memref(sbuf)
        pad = arith.ConstantOp(ety, 0.0).result
        flat1 = AffineMap.get_minor_identity(1, 1)
        row_ty = VectorType.get([8], ety)
        tile_ty = VectorType.get([8, 8], ety)
        tile_strides = row_major(grid, 64)
        row_index = [
            [(r // row_major(rows, 1)[d]) % rows[d] for d in range(len(rows))]
            for r in range(8)
        ]

        def gather(level, terms, at):
            if level < len(grid):
                loop = ForOp(const(0), const(grid[level]), const(1))
                with InsertionPoint(loop.body):
                    iv = loop.induction_variable
                    gather(
                        level + 1,
                        terms + [(iv, sst[level])],
                        at + [(iv, tile_strides[level])],
                    )
                    yield_([])
                return
            tile = vector.broadcast(tile_ty, pad)
            for r, ri in enumerate(row_index):
                off = sum(i * st for i, st in zip(ri, sst[len(grid) : -1]))
                rv = vector.transfer_read(
                    row_ty,
                    smem,
                    [address(sbase, terms + [(const(1), off)])],
                    flat1,
                    pad,
                    [True],
                )
                tile = vector.insert(rv, tile, [], [r])
            if transpose:
                tile = vector.transpose(tile_ty, tile, [1, 0])
            vector.transfer_write(
                None,
                vector.shape_cast(VectorType.get([64], ety), tile),
                tmem,
                [address(0, at)],
                flat1,
                [True],
            )

        gather(0, [], [])

    i64 = IntegerType.get_signless(64)
    Operation.create(
        "aievec.encode_bfp16_blocks",
        results=[],
        operands=[tmem, address(tbase, []), _flat_memref(dbuf), address(dbase, [])],
        attributes={"blocks": IntegerAttr.get(i64, ntiles)},
    )
    return Token()


def _encode_bfp16_transposed(
    sbuf, sbase, sst, grid, rows, dbuf, dbase, const, address, row_major
):
    """encode_bfp16(transpose=True): each tile's 8 rows read into registers,
    converted transposed by aievec.to_bfp16 and written as the next block of
    a one-block store stream at its place in ``dbuf``."""
    from air.dialects import arith, vector
    from air.dialects.scf import ForOp, yield_
    from air.ir import (
        AffineMap,
        InsertionPoint,
        IntegerType,
        MemRefType,
        Operation,
        Type,
        VectorType,
    )
    from .types import bfp16ebs8

    smem, dmem = _flat_memref(sbuf), _flat_memref(dbuf)
    ety = MemRefType(smem.type).element_type
    pad = arith.ConstantOp(ety, 0.0).result
    flat1 = AffineMap.get_minor_identity(1, 1)
    row_ty, tile_ty = VectorType.get([8], ety), VectorType.get([8, 8], ety)
    ptr = Type.parse("!llvm.ptr")
    state = VectorType.get([32], IntegerType.get_signless(32))
    i32 = IntegerType.get_signless(32)
    block_strides = row_major(grid, bfp16ebs8.block_bytes)
    row_index = [
        [(r // row_major(rows, 1)[d]) % rows[d] for d in range(len(rows))]
        for r in range(8)
    ]

    def walk(level, terms, at):
        if level < len(grid):
            loop = ForOp(const(0), const(grid[level]), const(1))
            with InsertionPoint(loop.body):
                iv = loop.induction_variable
                walk(
                    level + 1,
                    terms + [(iv, sst[level])],
                    at + [(iv, block_strides[level])],
                )
                yield_([])
            return
        tile = vector.broadcast(tile_ty, pad)
        for r, ri in enumerate(row_index):
            off = sum(i * st for i, st in zip(ri, sst[len(grid) : -1]))
            rv = vector.transfer_read(
                row_ty,
                smem,
                [address(sbase, terms + [(const(1), off)])],
                flat1,
                pad,
                [True],
            )
            tile = vector.insert(rv, tile, [], [r])
        mant, exp = _to_bfp16(tile, transpose=True)
        st = Operation.create(
            "aievec.fifo_start",
            results=[ptr, state, i32],
            operands=[dmem, address(dbase, at)],
        )
        Operation.create(
            "aievec.fifo_st_push_bfp16",
            results=[ptr, state, i32],
            operands=[*st.results, mant, exp],
        )

    walk(0, [], [])


class _Shaped:
    """A bare shape, for _check_blocked_operands."""

    def __init__(self, shape):
        self.shape = tuple(shape)


def _transpose_b_maps():
    """Indexing maps for ``acc[m, n] += a[m, k] * b[n, k]``.

    Raw ``AffineMap``s, not ``AffineMapAttr``s: the linalg wrapper's type hint
    says otherwise but it wraps them itself, and pre-wrapping raises.
    """
    from air.ir import AffineDimExpr, AffineMap

    m, n, k = (AffineDimExpr.get(i) for i in range(3))
    return [
        AffineMap.get(3, 0, [m, k]),
        AffineMap.get(3, 0, [n, k]),
        AffineMap.get(3, 0, [m, n]),
    ]


def _set_library_call(kernel):
    """Stamp ``library_call`` on the contraction just emitted.

    The OpDSL emitter hardcodes ``library_call=None`` (a standing TODO in
    upstream ``linalg/opdsl/lang/emitter.py``) and returns the op's *results*,
    which is an empty list for memref semantics -- so there is no handle to set
    the attribute on. The op is the last one written into the current block,
    which is where this reaches for it.
    """
    if kernel is None:
        return
    if not isinstance(kernel, str) or not kernel:
        raise TypeError(
            f"air.api.ops.dot(kernel=...) takes the external function's symbol "
            f"name, got {type(kernel).__name__}"
        )
    from air.ir import InsertionPoint, StringAttr

    block = InsertionPoint.current.block
    block.operations[len(block.operations) - 1].attributes["library_call"] = (
        StringAttr.get(kernel)
    )


def _unimplemented(name, needs):
    def stub(*args, **kwargs):
        raise NotImplementedError(
            f"air.api.ops.{name} is not implemented yet (needs {needs})"
        )

    stub.__name__ = name
    return stub


# Named so that a program using them fails loudly at the call site rather than
# at compile time with a confusing IR error.
reduce = _unimplemented("reduce", "a reduction emitter")
stack = _unimplemented("stack", "multi-buffer concatenation")
dequant = _unimplemented("dequant", "BlockType support")
atomic_add = _unimplemented("atomic_add", "CacheDomain support")

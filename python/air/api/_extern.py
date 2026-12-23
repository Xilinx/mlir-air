# ./python/air/api/_extern.py -*- Python -*-
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Calling a hand-written AIE kernel from a traced program.

    mv = air.extern("matvec_vectorized_bf16_bf16", link_with="mv.o",
                    scalars=[i32, i32, i32])
    mv(1, K, row, a_buf, b_buf, c_buf)

Every vectorised matmul-family example in this tree computes through a ``.cc``
kernel written against the AIE intrinsics (``aie::load_v``, ``aie::mac``,
``aie::accum``), because ``ops.dot`` on its own lowers through
``convert-linalg-to-loops`` and comes out scalar. This is the escape hatch to
that kernel, and it is deliberately general: what it emits is a ``func.call``,
not a contraction, so it serves the fill and dequantisation kernels those
examples also call.

The shape is taken from what the hand-written examples actually emit::

    func.func private @matvec_vectorized_bf16_bf16(i32, i32, i32,
        memref<1x8192xbf16, 2 : i32>, memref<8192xbf16, 2 : i32>,
        memref<4xbf16, 2 : i32>)
        attributes {link_with = "mv.o", llvm.emit_c_interface}
    ...
    air.herd @herd_0 ... attributes {link_with = "mv.o"} {
      func.call @matvec_vectorized_bf16_bf16(%c1_i32, %c8192_i32, %2, ...)

Reading that IR settles the split between what is declared and what is
inferred: the declaration is *exactly* the types of the call's arguments, and
carries nothing the call site does not already have. Buffer types are therefore
derived from the :class:`Buffer` objects -- which is where all the verbosity
lives -- while scalar element types must be declared, because a Python ``0.0``
cannot distinguish the ``bf16`` a fill kernel wants from the ``f32`` it does
not, and ``1`` cannot pick between ``i32`` and ``index``. Guessing either would
be the silent-wrongness failure this package exists to avoid.
"""

from ._index import IndexExpr
from ._value import Buffer

__all__ = ["ExternKernel", "extern"]


class ExternKernel:
    """A private ``func.func`` in an object file, callable from a herd body."""

    def __init__(
        self,
        name,
        link_with=None,
        scalars=(),
        signature=None,
        emit_c_interface=True,
        link_with_mode=None,
        no_lock_acquires=False,
        spread_operands_across_banks=False,
    ):
        if not isinstance(name, str) or not name:
            raise TypeError("air.extern(name) takes the kernel's C symbol name")
        if not link_with:
            raise ValueError(
                "air.extern requires link_with=<file>, the compiled kernel aircc "
                'should link against, e.g. link_with="mv.o". It is the '
                "link_with attribute, stamped on both the declaration and the "
                "herd."
            )
        from .types import DType, require_computable, require_signless

        for s in scalars:
            if not isinstance(s, DType):
                raise TypeError(
                    f"air.extern(scalars=...) takes element types such as i32 or "
                    f"bf16, got {type(s).__name__}. Scalar types have to be "
                    "stated: a Python 0.0 does not say whether the kernel wants "
                    "bf16 or f32, and buffer types are inferred from the buffers "
                    "themselves."
                )
            # A scalar argument is materialised by arith.constant, so it has to
            # be signless even though the *buffer* arguments beside it need not
            # be. Caught at the declaration rather than at the first call, which
            # is where the constant would actually be built.
            require_signless(s, "an air.extern scalar argument")
            require_computable(s, "an air.extern scalar argument")
        self.name = name
        self.link_with = link_with
        self.scalars = list(scalars)
        self.signature = signature
        # A kernel whose C entry point is called directly, not through MLIR's
        # C-interface wrapper, carries no llvm.emit_c_interface. Every kernel
        # reached this way so far wanted the wrapper, so it stays the default.
        self.emit_c_interface = emit_c_interface
        # link_with_mode = "merge" links the kernel's LLVM IR into the core
        # module rather than linking an object beside it, which is what a .ll
        # kernel needs.
        self.link_with_mode = link_with_mode
        # The kernel acquires no lock itself, which lets the device teardown of
        # control-packet configuration drain the locks of the cores calling it.
        self.no_lock_acquires = no_lock_acquires
        # The kernel accesses its buffer arguments together: air-l1-bank-placement
        # spreads them over the L1 banks rather than packing them.
        self.spread_operands_across_banks = spread_operands_across_banks
        # The declaration, materialised at the first call from the call's own
        # argument types, and reused after that -- unless `signature` was given,
        # in which case it is emitted eagerly, below.
        self._decl = None
        self._arg_types = None
        self._calls = []
        if signature is not None:
            # A signature already states every argument type, scalars included,
            # so restating them in scalars= would be a second source of truth
            # for the same fact -- and the two disagreeing is a wrong constant
            # in a kernel call, which nothing downstream can catch.
            derived = [
                _scalar_dtype(t)
                for t in signature
                if not _is_stream_type(t) and not _is_memref_type(t)
            ]
            if scalars and [s.name for s in scalars] != [d.name for d in derived]:
                raise TypeError(
                    f"air.extern({name!r}) was given both signature= and "
                    f"scalars=, and they disagree: the signature's scalar "
                    f"arguments are {[d.name for d in derived]} but scalars= "
                    f"says {[s.name for s in scalars]}. Give one or the other."
                )
            self.scalars = derived
            self._declare_now(signature)

    def _declare_now(self, signature):
        """Emit the declaration at construction, in source order.

        The lazy path inserts each declaration with ``at_block_begin``, so the
        module lists them in *reverse* order of first call. That is settled IR
        for every kernel already written this way, so it is left alone; a caller
        that needs source order says so by giving the signature, which is also
        the only way to know the argument types before the first call.
        """
        from ._trace import active_trace

        types = [_declared_type(t) for t in signature]
        trace = active_trace()
        with _after_declarations(trace.module):
            decl = self._declare(types)
        self._decl, self._arg_types = decl, types

    def _declare(self, types):
        """The private declaration of the kernel taking `types`, at the
        current insertion point."""
        from air.ir import StringAttr, UnitAttr
        from air.dialects.func import FuncOp

        decl = FuncOp(self.name, (types, []), visibility="private")
        decl.attributes["link_with"] = StringAttr.get(self.link_with)
        if self.link_with_mode is not None:
            decl.attributes["link_with_mode"] = StringAttr.get(self.link_with_mode)
        if self.emit_c_interface:
            decl.attributes["llvm.emit_c_interface"] = UnitAttr.get()
        if self.no_lock_acquires:
            decl.attributes["aie.no_lock_acquires"] = UnitAttr.get()
        if self.spread_operands_across_banks:
            decl.attributes["air.spread_operands_across_banks"] = UnitAttr.get()
        return decl

    def __repr__(self):
        return f"air.api.extern({self.name!r}, link_with={self.link_with!r})"

    @property
    def decl(self):
        """The private ``func.func`` this kernel declares, for a raw ``CallOp``.

        Calling the kernel is what ``__call__`` is for, and it is the spelling
        to use. This exists for a design mid-conversion: a body still written
        against the raw bindings emits its own ``func.call``, and needs the
        declaration the DSL now owns. Only available once declared, which
        ``signature=`` does at construction.
        """
        if self._decl is None:
            raise RuntimeError(
                f"{self.name} has not been declared yet: air.extern declares "
                "lazily, from the argument types of the first call. Call the "
                "kernel once before reading .decl, or give it signature= at "
                "construction to declare it there and then."
            )
        return self._decl

    def __call__(self, *args):
        from air.ir import InsertionPoint
        from air.dialects import arith
        from air.dialects.func import CallOp

        from ._trace import active_trace, current_herd

        herd = current_herd()
        trace = active_trace()

        from ._channel import Stream
        from ._value import storage_of

        args = tuple(storage_of(a) for a in args)
        n_scalars = sum(
            1 for a in args if not _is_memref_arg(a) and not isinstance(a, Stream)
        )
        if n_scalars != len(self.scalars):
            raise TypeError(
                f"{self.name} was declared with {len(self.scalars)} scalar "
                f"argument type(s) but called with {n_scalars}; air.extern needs "
                "one element type per non-buffer argument, in order"
            )

        values, types, scalars = [], [], iter(self.scalars)
        for pos, arg in enumerate(args):
            if isinstance(arg, Stream):
                # The kernel gets the port number, filled in by air-to-aie.
                values.append(arg.value)
                types.append(arg.value.type)
            elif _is_memref_arg(arg):
                if arg.value is None:
                    raise RuntimeError(
                        f"{self.name}: buffer argument {pos} used before allocation"
                    )
                value = _core_slab(arg) if isinstance(arg, Buffer) else _region(arg)
                values.append(value)
                types.append(value.type)
            else:
                dtype = next(scalars)
                values.append(_scalar_value(arg, dtype, self.name, pos, arith))
                types.append(dtype.mlir())

        if self._decl is None:
            # Declarations go at the top of the module, as the hand-written
            # examples emit them, so the IR reads the same way.
            with InsertionPoint.at_block_begin(trace.module.body):
                decl = self._declare(types)
            self._decl, self._arg_types = decl, types
        elif [str(t) for t in types] != [str(t) for t in self._arg_types]:
            values, types = self._unify_layouts(values, types)
        if [str(t) for t in types] != [str(t) for t in self._arg_types]:
            raise TypeError(
                f"{self.name} is already declared as "
                f"({', '.join(str(t) for t in self._arg_types)}) but is now "
                f"called with ({', '.join(str(t) for t in types)}). A C symbol "
                "has one signature; use a second air.extern for a second "
                "kernel, or make the buffer shapes agree."
            )

        # aircc links one object per herd, so the attribute is a single string
        # -- but only for an object that is *linked*. A kernel declared
        # link_with_mode = "merge" has its LLVM IR merged into whichever core
        # calls it, per core, straight from the declaration; the herd attribute
        # plays no part. fused_decode's attention block herd is the case: eight
        # cores in one herd, attn_qk.ll on the qk rows and attn_kv.ll on the kv
        # rows, and no herd link_with at all.
        if self.link_with_mode != "merge":
            herd.require_object(self.link_with, self.name)
        call = CallOp(self._decl, values)
        self._calls.append(call)
        return call

    def _unify_layouts(self, values, types):
        """Give buffers that differ only in layout one declared type.

        A core's slab of a per_core or shared buffer has a strided layout with
        an offset only known at run time; a buffer allocated in the herd body
        has the identity layout. The same kernel takes both, and a C symbol has
        one signature, so the declared type is the strided one and an identity
        buffer is cast to it -- a cast that only forgets what is known. The
        compiler restores the static types once each core's slab is its own
        buffer.
        """
        from air.ir import InsertionPoint, MemRefType
        from air.dialects.func import FuncOp
        from air.dialects.memref import CastOp

        declared = list(self._arg_types)
        widened = False
        for i, (have, want) in enumerate(zip(types, declared)):
            if str(have) == str(want):
                continue
            if not (isinstance(have, MemRefType) and isinstance(want, MemRefType)):
                continue
            if not _same_but_layout(have, want):
                continue
            if _is_dynamic_offset(want):
                values[i] = CastOp(want, values[i]).result
                types[i] = want
            elif _is_dynamic_offset(have):
                declared[i] = have
                widened = True
        if widened:
            from air.ir import FunctionType, TypeAttr

            self._decl.attributes["function_type"] = TypeAttr.get(
                FunctionType.get(declared, [])
            )
            for call in self._calls:
                for i, (old, new) in enumerate(zip(self._arg_types, declared)):
                    if str(old) == str(new):
                        continue
                    with InsertionPoint(call):
                        cast = CastOp(new, call.operands[i])
                    call.operation.operands[i] = cast.result
            self._arg_types = declared
            for i, (have, want) in enumerate(zip(types, declared)):
                if str(have) != str(want) and isinstance(have, MemRefType):
                    if _same_but_layout(have, want) and _is_dynamic_offset(want):
                        values[i] = CastOp(want, values[i]).result
                        types[i] = want
        return values, types


def _same_but_layout(a, b):
    """Same shape, element type, memory space and strides: only the offset
    may differ, which a cast to the dynamic-offset type can forget."""
    if not (
        list(a.shape) == list(b.shape)
        and str(a.element_type) == str(b.element_type)
        and str(a.memory_space) == str(b.memory_space)
    ):
        return False
    try:
        return list(a.get_strides_and_offset()[0]) == list(
            b.get_strides_and_offset()[0]
        )
    except Exception:
        return False


def _is_dynamic_offset(t):
    from air.ir import ShapedType

    try:
        strides, offset = t.get_strides_and_offset()
    except Exception:
        return False
    return offset == ShapedType.get_dynamic_stride_or_offset()


def _is_memref_arg(arg):
    """Does ``arg`` become a memref operand rather than a scalar one?

    Rank decides, which is the same rule the rest of the DSL indexes by: an
    integer subscript drops an axis and a slice keeps it, so ``ctr[0]`` is a
    scalar and ``ctr[0:1]`` is a one-element region. A kernel wants the first as
    an ``i32`` operand and the second as a ``memref<1xi32>``, and until now both
    arrived as a memref.
    """
    from ._value import BufferSlice

    if isinstance(arg, Buffer):
        return True
    if isinstance(arg, BufferSlice):
        return arg.shape != ()
    # Anything else -- an expression such as ctr[0] + tx, an int, an IndexExpr
    # -- is a scalar. An expression has no memory of its own to pass.
    return False


def _region(region):
    """A sub-region of a buffer, as the ``memref.subview`` a kernel expects.

    ``buf[row, 0:n]`` is a DMA access pattern everywhere else in the DSL --
    ``ops.load`` and ``ops.store`` read its offsets/sizes/strides and build a
    transfer. A kernel cannot take an access pattern; it takes a memref. So
    here, and only here, the same subscript becomes a real ``memref.subview``.

    This is the third way a kernel is handed less than a whole buffer, and the
    other two are already narrower: ``ops.dot``'s shared accumulator and
    ``_core_slab`` below both emit a subview the caller does not get to choose,
    because there is exactly one slab a core may touch. Here the caller does
    choose, which is the point -- a cascade payload is a fixed-width slice of a
    wider L1 buffer, and which row it is comes from the loop.

    A *reshape* of the whole buffer is the one view that does correspond to a
    memref, and goes to :func:`_collapsed` below. A transpose, or a reshape of
    something narrower than the whole buffer, is refused: those re-describe the
    order a transfer walks memory and are not a sub-memref of anything.
    """
    from air.dialects.memref import subview

    if region.is_view:
        return _collapsed(region)
    offsets = [
        o.materialize() if hasattr(o, "materialize") else o for o in region.offsets
    ]
    return subview(
        region.value,
        offsets=offsets,
        sizes=list(region.sizes),
        strides=[1] * len(region.sizes),
    )


def _collapsed(region, _seen=None):
    """A whole buffer at a lower rank, as ``memref.collapse_shape``.

    The flash-attention kernels take their accumulator flat -- a ``[chunks, n]``
    L1 tile handed to ``zero_fill_g_bf16`` as ``[chunks * n]`` -- because the
    kernel walks it as one run and the rank only matters to the matmul that
    fills it. ``buf.reshape(n)`` is how the DSL already says "the same elements
    at a different rank", and for the whole of a contiguous buffer that is
    exactly what ``memref.collapse_shape`` names.

    Only a *grouping* of the existing axes is a collapse: each target extent has
    to be the product of a run of consecutive source axes. Splitting an axis --
    ``[4096]`` back to ``[64, 64]`` -- is ``memref.expand_shape``, a different
    op with different alignment rules, and it is refused rather than guessed at
    because nothing in this tree has wanted it.
    """
    from air.dialects.memref import collapse_shape

    buffer = region.buffer
    source = list(buffer.shape)
    target = list(region.sizes)

    def refuse(why):
        return TypeError(
            f"cannot pass this reshaped region to a kernel: {why}. A kernel "
            f"takes a memref, and the only reshape that is one is a collapse of "
            f"a whole contiguous buffer onto a grouping of its own axes -- "
            f"{source} to {target} is not that. Subscript the buffer and pass a "
            f"sub-region, or pass it whole"
        )

    if any(_as_int(o) != 0 for o in region.offsets):
        raise refuse("it starts at an offset, so it is not the whole buffer")
    if _product(source) != _product(target):
        raise refuse("it does not cover the whole buffer")
    if len(target) > len(source):
        raise refuse("it splits an axis, which is memref.expand_shape")
    # A permutation has the same extents as a collapse of the same rank, so the
    # grouping check below cannot tell the two apart -- it would accept
    # `g.transpose(1, 0)` and emit a collapse that hands the kernel the
    # *untransposed* buffer. The strides are what distinguish them: a view that
    # is still walking memory in order has row-major strides for its own sizes.
    if list(region.strides) != _row_major(target):
        raise refuse(
            "it walks the buffer in a different order (a transpose), and "
            "memref has no view that reorders elements -- only a copy does"
        )
    if target == source:
        # Nothing to collapse. Emitting the op anyway would be a no-op view of
        # the buffer, which verifies but reads as though something happened.
        return buffer.value

    # Group consecutive source axes until each product matches a target extent.
    groups, axis = [], 0
    for extent in target:
        run, acc = [], 1
        while acc < extent and axis < len(source):
            acc *= source[axis]
            run.append(axis)
            axis += 1
        if acc != extent or not run:
            raise refuse(
                f"extent {extent} is not the product of a run of consecutive "
                f"source axes"
            )
        groups.append(run)
    if axis != len(source):
        raise refuse("it leaves trailing axes unaccounted for")

    return collapse_shape(_collapsed_type(buffer, target), buffer.value, groups)


def _collapsed_type(buffer, shape):
    """The result memref type of collapsing ``buffer`` to ``shape``."""
    from air.ir import MemRefType

    memref = MemRefType(buffer.value.type)
    layout = None
    if _is_dynamic_offset(memref):
        # A core's slab of a per_core or shared buffer: contiguous, at an
        # offset known only at run time.
        from air.ir import ShapedType, StridedLayoutAttr

        layout = StridedLayoutAttr.get(
            ShapedType.get_dynamic_stride_or_offset(), _row_major(shape)
        )
    return MemRefType.get(
        shape, memref.element_type, layout=layout, memory_space=memref.memory_space
    )


def _row_major(shape):
    """Contiguous strides for ``shape``, innermost first."""
    strides, acc = [1] * len(shape), 1
    for i in range(len(shape) - 1, -1, -1):
        strides[i] = acc
        acc *= shape[i]
    return strides


def _product(extents):
    n = 1
    for e in extents:
        n *= e
    return n


def _as_int(offset):
    """An offset as a Python int, or None when it is only known at run time."""
    if isinstance(offset, int):
        return offset
    value = offset.as_const() if hasattr(offset, "as_const") else None
    return value


def _core_slab(buffer):
    """The value to pass for ``buffer``: its whole memref, or this core's slab.

    "Shared" says more than one core sees the buffer. It does NOT say the cores
    partition it, and the shape is what tells the two apart -- the same
    distinction ``_charge_shared_l1`` makes when it decides what to charge.

    With a leading dimension per herd axis the buffer is partitioned: each core
    owns one slab and may only touch that one, which is not a choice the caller
    gets to make, so the DSL narrows the argument itself rather than asking for
    coordinates it could only re-check. ``ops.fill`` and ``ops.dot`` narrow
    through the same helper, and a kernel reached by ``air.extern`` is the third
    way to write an accumulator: the two bfp16 matmuls zero it, accumulate into
    it and narrow it, all through hand-written kernels.

    With fewer dimensions than the herd has axes there is no partition and
    nothing to narrow to -- the cores genuinely alias the whole buffer, which is
    the point of it. fused_decode's proj pairs are the case: two vertically
    adjacent cores write y0/y1 of one flat tile and the lead reads both, a
    hand-off air-to-aie derives from the cross-core RAW. Narrowing there does
    not merely lose information, it has no meaning: there is no slab, and
    ``accumulator_subview`` rejects the rank outright.

    Any other buffer is passed whole.
    """
    if getattr(buffer.scope, "kind", None) != "shared":
        return buffer.value
    from ._trace import current_herd

    if len(buffer.shape) <= len(current_herd()._coords):
        return buffer.value
    from .ops import accumulator_subview

    return accumulator_subview(buffer)


def _scalar_value(arg, dtype, name, pos, arith):
    """Materialise a non-buffer argument as ``dtype``."""
    from ._value import BufferExpr, BufferSlice
    from ._trace import RuntimeParam

    if isinstance(arg, RuntimeParam):
        # Already an i32 in this region -- the herd operand air.rtp threaded in.
        # Passing it on is the point: fused_decode's rope and rms kernels take
        # the layer-type arm as their last argument, the same value ops.switch
        # gates on.
        from .types import i32

        if dtype is not i32:
            raise TypeError(
                f"{name}: argument {pos} is an air.rtp parameter, which crosses "
                f"a region boundary as i32, but the kernel declares it {dtype}"
            )
        return arg.value

    if isinstance(arg, (BufferExpr, BufferSlice)):
        # A value read out of a buffer. The counter tile the flash-attention
        # cores keep in L1 is the case: the causal mask takes its q-block index,
        # which is an element of that tile plus the tile coordinate.
        from ._emit import emit_scalar_value

        expr = BufferExpr.coerce(arg)
        source = expr.element_dtype()
        if source is not dtype:
            raise TypeError(
                f"{name}: argument {pos} reads {source} out of a buffer but was "
                f"declared {dtype}. A kernel scalar is passed as it is stored -- "
                f"convert it with air.api.ops.cast first if that is what you "
                f"meant, so the conversion is visible where it happens"
            )
        from .types import require_signless

        require_signless(dtype, "an air.extern scalar argument")
        return emit_scalar_value(expr, dtype)

    from ._cond import Condition, ValueCondition

    if isinstance(arg, (Condition, ValueCondition)):
        # A comparison as a 0/1 integer flag. Kernels take these: fused_decode's
        # cached-reduction accumulator is told to *fill* rather than accumulate
        # on the first row-block of a projection, and "first" is `v1 == 0`.
        # arith.extui, not a select of two constants -- one op, and the same
        # shape the hand-written builders emit.
        from air.dialects import arith as _arith

        if dtype.is_float:
            raise TypeError(
                f"{name}: argument {pos} is a comparison, which is a 0/1 flag, "
                f"but was declared {dtype}"
            )
        return _arith.extui(dtype.mlir(), arg.materialize())

    if isinstance(arg, IndexExpr):
        # A loop induction variable or tile coordinate. It folds to a Python int
        # when the expression is constant, and otherwise materialises as an
        # index Value that the kernel's i32 parameter needs a cast from -- which
        # is exactly what the hand-written matvec emits for its row offset.
        value = arg.materialize()
        if not isinstance(value, int):
            if dtype.is_float:
                raise TypeError(
                    f"{name}: argument {pos} is a tile coordinate or loop "
                    f"variable, which is an integer, but was declared {dtype}"
                )
            return arith.index_cast(dtype.mlir(), value)
        arg = value

    # An SSA value already of the declared type: pass it through. This is the
    # air.rtp case above reached by its value rather than by the parameter
    # object -- a body that also does its own arith on the scalar holds the
    # Value, not the RuntimeParam, and rebuilding a constant from it is not
    # possible anyway. Ahead of the float branch, which rejects anything that
    # is not a Python number and would otherwise turn away an f32 Value.
    if str(getattr(arg, "type", "")) == str(dtype.mlir()):
        return arg

    if dtype.is_float:
        if not isinstance(arg, (int, float)):
            raise TypeError(
                f"{name}: argument {pos} was declared {dtype} but got "
                f"{type(arg).__name__}"
            )
        return arith.ConstantOp(dtype.mlir(), float(arg)).result

    if isinstance(arg, float) and not float(arg).is_integer():
        raise ValueError(
            f"{name}: argument {pos} is {arg}, which is not an integer, but was "
            f"declared {dtype}"
        )
    if not hasattr(arg, "__index__") and not isinstance(arg, float):
        raise TypeError(
            f"{name}: argument {pos} was declared {dtype} but got "
            f"{type(arg).__name__}"
        )
    return arith.ConstantOp(dtype.mlir(), int(arg)).result


def extern(
    name,
    link_with=None,
    scalars=(),
    signature=None,
    emit_c_interface=True,
    link_with_mode=None,
    no_lock_acquires=False,
    spread_operands_across_banks=False,
):
    """Declare a hand-written kernel from ``link_with``; call it in a herd.

    ``signature`` states the argument types up front -- MLIR types, or air.api
    element types for scalars -- which emits the declaration here, in source
    order, rather than at the first call in reverse order of it.
    ``emit_c_interface=False`` drops ``llvm.emit_c_interface``, and
    ``link_with_mode="merge"`` links the kernel's IR into the core module.
    ``no_lock_acquires=True`` states the kernel acquires no lock itself
    (``aie.no_lock_acquires``), so the teardown of control-packet configuration
    can drain the locks of the cores calling it.
    ``spread_operands_across_banks=True`` states it accesses its buffer
    arguments together, so the L1 buffers each call passes are spread over
    different memory banks where they fit, even where that leaves gaps the
    default packing would not: worth it for a kernel that streams operands at
    a load or store per cycle (a GEMM microkernel), not for one that does
    not.
    """
    return ExternKernel(
        name,
        link_with=link_with,
        scalars=scalars,
        signature=signature,
        emit_c_interface=emit_c_interface,
        link_with_mode=link_with_mode,
        no_lock_acquires=no_lock_acquires,
        spread_operands_across_banks=spread_operands_across_banks,
    )


def _is_stream_type(t):
    """Whether a ``signature=`` entry is a core stream port: ``Stream`` or the
    MLIR type ``!air.stream``."""
    from ._channel import Stream

    return t is Stream or (not isinstance(t, type) and str(t) == "!air.stream")


def _declared_type(t):
    """An entry of ``signature=`` as an MLIR type; ``Stream`` is a core stream
    port."""
    from .types import DType
    from ._channel import Stream

    if t is Stream:
        from air.ir import Type

        return Type.parse("!air.stream")
    return t.mlir() if isinstance(t, DType) else t


def _is_memref_type(t):
    from .types import DType

    if isinstance(t, DType):
        return False
    from air.ir import MemRefType

    return isinstance(t, MemRefType) or str(t).startswith("memref<")


def _scalar_dtype(t):
    """A scalar entry of ``signature=`` as one of this package's element types.

    The declaration only needs the MLIR type, but the *call* needs the DType:
    that is what turns a Python ``1`` at the call site into an ``i32`` constant
    rather than a guess.
    """
    from .types import DType, SCALAR_TYPES

    if isinstance(t, DType):
        return t
    for dtype in SCALAR_TYPES:
        if str(dtype.mlir()) == str(t):
            return dtype
    raise TypeError(
        f"air.extern(signature=...) has a scalar argument of type {t}, which "
        f"air.api has no element type for. Declare it as one of "
        f"{', '.join(d.name for d in SCALAR_TYPES)}."
    )


def _after_declarations(module):
    """Insert point after the private declarations already in ``module``."""
    from air.ir import InsertionPoint
    from air.dialects.func import FuncOp

    last = None
    for op in module.body.operations:
        if isinstance(op, FuncOp) or op.operation.name == "func.func":
            if "sym_visibility" in op.operation.attributes:
                last = op
    if last is None:
        return InsertionPoint.at_block_begin(module.body)
    ops = list(module.body.operations)
    nxt = ops.index(last) + 1
    # Before whatever follows the last declaration, or at the end of the module
    # if nothing does -- InsertionPoint(block) appends.
    return InsertionPoint(ops[nxt]) if nxt < len(ops) else InsertionPoint(module.body)

# ./python/air/api/_function.py -*- Python -*-
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A function written with air.api ops and called from herd bodies.

    @air.function
    def unit(x, w, acc, i):
        ...                      # air.api ops on x, w, acc; i is an index

    unit(x, wb, acc, 2 * k + half)

What a hand-written kernel reached by ``air.extern`` gives a core, without the
kernel: one body however many places call it, its arguments values at run
time. A region a core repeats is shared by air-to-aie only while the copies
are the same computation, and a call site's constants -- a column block known
there, an offset -- are folded into its copy before that, so each such site
grows a body of its own. A function's arguments are not folded into it.

Buffer arguments are whole L1 buffers, passed as memrefs (a shared buffer as
the calling core's slab); an ``ops.Lut`` argument is the calling core's two
copies of the table; every other argument is an ``index``, a Python int
included. The function is emitted once per distinct list of argument types
and rounding mode of the caller, at its first call with them. Its body allocates nothing, a reduction's
scratch vector included, so working buffers are passed in like the rest.

``@air.function(minsize=True)`` builds the body for size, for a core short
of program memory: never inlined, since inlined it would take the calling
core's optimization.

``@air.function(rounding_mode=...)`` runs the body in its own rounding mode,
as a kernel that calls ``aie::swap_rounding`` does: the core's mode is saved
and set on entry, and restored on return. Its ops carry no mode of their own,
so they leave the herd's to the rest of the core. Never inlined: the backend
keeps a mode set at a call boundary, but not one set and restored inside a
loop.
"""

from ._index import coerce_index, materialize_index
from ._value import Buffer

__all__ = ["Function", "function"]


class Function:
    """A private ``func.func`` traced from a Python function, callable from a
    herd."""

    def __init__(self, body, name, minsize=False, rounding_mode=None):
        from ._trace import _parse_rounding_mode

        self.body = body
        self.name = name
        self.minsize = minsize
        self.rounding_mode = _parse_rounding_mode(rounding_mode, name)
        # per trace: the declarations made so far, by argument types, and
        # each one's call sites per herd
        self._trace = None
        self._specs = {}
        self._sites = {}

    def __repr__(self):
        return f"air.api.function({self.name!r})"

    def __call__(self, *args):
        from air.dialects import arith
        from air.dialects.func import CallOp
        from air.ir import IndexType, IntegerAttr

        from ._extern import _core_slab
        from ._trace import active_trace, current_herd

        herd = current_herd()
        trace = active_trace()
        if self._trace is not trace:
            self._trace, self._specs, self._sites = trace, {}, {}

        from .ops import Lut

        values, buffers, tables = [], [], []
        for pos, arg in enumerate(args):
            if isinstance(arg, Lut):
                # the body bakes in how it indexes the table
                tables.append((pos, arg.step_bits, arg.bias))
                for table in arg._tables():
                    values.append(table.result if hasattr(table, "result") else table)
                    buffers.append(arg)
                continue
            if isinstance(arg, Buffer):
                if arg.space != "L1" or arg.value is None:
                    raise TypeError(
                        f"{self.name}: argument {pos} is {arg!r}; a function "
                        "takes L1 buffers that have been allocated"
                    )
                values.append(_core_slab(arg))
                buffers.append(arg)
                continue
            index = materialize_index(arg)
            if isinstance(index, int):
                index = arith.ConstantOp(
                    IndexType.get(), IntegerAttr.get(IndexType.get(), index)
                ).result
            values.append(index)
            buffers.append(None)

        # the body's ops take the caller's rounding mode, so a caller in
        # another mode gets a body of its own
        key = (*(str(v.type) for v in values), *tables, herd.rounding_mode)
        decl = self._specs.get(key)
        if decl is None:
            decl = self._specs[key] = self._define(trace, values, buffers)
        self._inline(decl, key, herd)
        return CallOp(decl, values)

    def _inline(self, decl, key, herd):
        """One body for a core that calls it from two places or more, which
        is the point; inlined where a core calls it once, which costs no code
        and keeps the call's values in the caller's registers."""
        from air.ir import UnitAttr

        sites = self._sites.setdefault(key, {})
        sites[id(herd)] = sites.get(id(herd), 0) + 1
        repeated = (
            self.minsize or self.rounding_mode is not None or max(sites.values()) > 1
        )
        for attr in ("llvm.always_inline", "llvm.no_inline"):
            if attr in decl.attributes:
                del decl.attributes[attr]
        decl.attributes["llvm.no_inline" if repeated else "llvm.always_inline"] = (
            UnitAttr.get()
        )

    def _define(self, trace, values, buffers):
        from air.dialects.func import FuncOp, ReturnOp

        from ._trace import current_herd
        from air.ir import (
            ArrayAttr,
            Attribute,
            DictAttr,
            InsertionPoint,
            MemRefType,
            UnitAttr,
        )

        names = {
            str(op.attributes["sym_name"]).strip('"')
            for op in trace.module.body.operations
            if "sym_name" in op.attributes
        }
        name, n = self.name, 0
        while name in names:
            n += 1
            name = f"{self.name}_{n}"
        with InsertionPoint(trace.module.body):
            func = FuncOp(name, ([v.type for v in values], []), visibility="private")
            entry = func.add_entry_block()
        # Internal, so the backend may bind an argument every call passes the
        # same buffer to that buffer, as it does a kernel object's.
        func.attributes["llvm.linkage"] = Attribute.parse("#llvm.linkage<internal>")
        if self.minsize:
            func.attributes["llvm.passthrough"] = Attribute.parse(
                '["minsize", "optsize"]'
            )
        # Each buffer argument is taken to be its own memory, as a herd's
        # allocations are; air-to-aie drops the claim for an argument a call
        # passes alongside the same buffer.
        func.arg_attrs = ArrayAttr.get(
            [
                DictAttr.get({"llvm.noalias": UnitAttr.get()} if b is not None else {})
                for b in buffers
            ]
        )
        from .ops import Lut

        herd = current_herd()
        params = []
        args = iter(zip(entry.arguments, buffers))
        for arg, buffer in args:
            if buffer is None:
                params.append(coerce_index(arg))
                continue
            if isinstance(buffer, Lut):
                # its two copies, consecutive arguments
                params.append(buffer._bind(arg, next(args)[0]))
                continue
            # the call passed this core's slab, so in here it is the core's own
            params.append(
                Buffer(
                    list(MemRefType(arg.type).shape),
                    buffer.dtype,
                    scope=herd.private(),
                    vector_width=buffer.vector_width,
                    value=arg,
                    space="L1",
                    vector_width_explicit=buffer.vector_width_explicit,
                    target=buffer.target,
                )
            )
        outer, herd._in_function = getattr(herd, "_in_function", None), self.name
        herd_mode = herd.rounding_mode
        if self.rounding_mode is not None:
            herd.rounding_mode = None
        try:
            with InsertionPoint(entry):
                restore = self._enter_mode(trace, herd)
                self.body(*params)
                if restore is not None:
                    restore()
                ReturnOp([])
        except BaseException:
            # a half-traced body is no function at all
            func.operation.erase()
            raise
        finally:
            herd._in_function = outer
            herd.rounding_mode = herd_mode
        return func

    def _enter_mode(self, trace, herd):
        """Save the core's rounding mode and set this function's; returns
        what restores it, or None without a mode of its own."""
        if self.rounding_mode is None:
            return None
        from air.dialects import arith
        from air.dialects.func import CallOp, FuncOp
        from air.ir import InsertionPoint, IntegerAttr, IntegerType

        from ._trace import _AIE_ROUNDING

        # crRnd's index, per generation
        prefix, reg = {"npu1": ("llvm.aie2", 6), "npu2": ("llvm.aie2p", 1)}.get(
            herd.target, (None, None)
        )
        if prefix is None:
            raise NotImplementedError(
                f"{self.name}: rounding_mode= has no lowering for {herd.target}"
            )
        i32 = IntegerType.get_signless(32)

        def decl(name, inputs, results):
            for op in trace.module.body.operations:
                if "sym_name" in op.attributes and (
                    str(op.attributes["sym_name"]).strip('"') == name
                ):
                    return op
            with InsertionPoint.at_block_begin(trace.module.body):
                return FuncOp(name, (inputs, results), visibility="private")

        get = decl(f"{prefix}.get.ctrl.reg", [i32], [i32])
        set_ = decl(f"{prefix}.set.ctrl.reg", [i32, i32], [])

        def const(v):
            return arith.ConstantOp(i32, IntegerAttr.get(i32, v)).result

        saved = CallOp(get, [const(reg)]).result
        CallOp(set_, [const(reg), const(_AIE_ROUNDING[self.rounding_mode])])
        return lambda: CallOp(set_, [const(reg), saved])


def function(body=None, *, name=None, minsize=False, rounding_mode=None):
    """Decorate a Python function as an air.api function; ``name`` is its
    symbol, the Python name by default; ``minsize`` builds it for size;
    ``rounding_mode`` (air.herd's names) is the mode its body runs in."""

    def wrap(fn):
        return Function(fn, name or fn.__name__, minsize, rounding_mode)

    return wrap(body) if body is not None else wrap

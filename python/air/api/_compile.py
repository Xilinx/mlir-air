# ./python/air/api/_compile.py -*- Python -*-
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The launch context: replays a traced body into MLIR, then compiles it.

The body is not executed when ``@launch.body`` runs -- it is recorded, and
replayed later by :meth:`LaunchContext.build` from inside an MLIR context. The
deferral matters: the function signature is built from the tensors the launch
claimed, and the body (which references those tensors) can only run once its
block arguments exist.

Compilation goes through the existing ``XRTBackend``, so an ``air.api`` kernel
takes exactly the same pipeline as a hand-written module built with
``@module_builder``.
"""

import os
import tempfile

import numpy as np

from ._trace import (
    DEFAULT_TARGET,
    PENDING_SYMBOLS,
    PENDING_TENSORS,
    LaunchState,
    Trace,
    _positional_arity,
    open_launch_region,
    parse_grid,
    resolve_target,
    set_active_trace,
    set_launch,
    set_target,
)

__all__ = ["LaunchContext", "CompiledKernel", "launch", "compile"]


class LaunchContext:
    """A traced kernel: an interface, a body, and a compiler entry point."""

    def __init__(self, grid=None, name="kernel", target=None, repeat=None, attrs=None):
        # This launch's own iteration space -- air.launch's `sizes`. One point
        # is one replay of everything inside, so outer tiling belongs here:
        # a segment's L2 staging is refilled per point. air.segment and
        # air.herd each own a separate one; see LaunchState.
        # No rank cap: air.launch's sizes are Variadic<Index>, so the op takes
        # as many axes as it is given. This carried a limit of two, then of
        # three, and both were the DSL inventing a constraint the dialect does
        # not have.
        self.dims = parse_grid(grid) if grid is not None else ()
        self.grid = tuple(d.count for d in self.dims)
        self.tile_sizes = tuple(d.step for d in self.dims)
        # An scf.for around air.launch: this launch is *dispatched* `repeat`
        # times, its index handed to the body after the grid coordinates. int n
        # means range(n); a range carries its own start and step.
        self.repeat = _parse_repeat(repeat)
        # Unit attributes on air.launch. air.preserve_shim_dma_order is the one
        # in use: it opts out of air-opt-shim-dma-bds' per-channel BD
        # regrouping, which a design whose weight feeds are coupled by an X
        # broadcast multicast needs, since round-major put order is load-bearing.
        self.attrs = tuple(attrs or ())
        self.name = name
        self.target = target or DEFAULT_TARGET
        self.tensors = list(PENDING_TENSORS)
        PENDING_TENSORS.clear()
        self.symbols = list(PENDING_SYMBOLS)
        PENDING_SYMBOLS.clear()
        self._bodies = []
        self._module = None
        self._l1_peak = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    @property
    def body(self):
        """Register the launch body. A second body is a second air.launch in the
        same kernel, run after the first and on the same tensors: what one
        stage writes, the next reads, with one dispatch for all of them."""

        def decorator(fn):
            if self._module is not None:
                raise RuntimeError(
                    f"launch '{self.name}' is already built; register every "
                    "body before mlir() or compile()"
                )
            self._bodies.append(fn)
            return fn

        return decorator

    @property
    def search_space(self):
        """The resolved value of every symbol this launch captured."""
        return {s.name: s.value for s in self.symbols}

    @property
    def inputs(self):
        return [t for t in self.tensors if not t.is_output]

    @property
    def outputs(self):
        return [t for t in self.tensors if t.is_output]

    # -- building -----------------------------------------------------------

    def build(self, target=None):
        """Trace the body into an MLIR module (cached after the first call)."""
        if self._module is not None:
            return self._module
        if not self._bodies:
            raise RuntimeError(
                "launch has no body; decorate one with @launch.body before "
                "calling mlir() or compile()"
            )
        if not self.tensors:
            raise RuntimeError(
                "launch has no interface; declare air.tensor(...) values before "
                "opening the launch"
            )

        # Resolved here rather than in __init__ so that declaring a launch does
        # not shell out to xrt-smi; `target` is a concrete generation from this
        # point on, and `self.target` is what the backend must compile for.
        self.target = resolve_target(target or self.target)

        from air.ir import Context, InsertionPoint, Location, MemRefType, Module
        from air.dialects.func import FuncOp

        with Context(), Location.unknown():
            module = Module.create()
            with InsertionPoint(module.body):
                # A rank-0 tensor is a *scalar* kernel argument, so it takes the
                # bare element type rather than memref<i32>. The two are not
                # interchangeable at the host boundary: a memref is bound as a
                # buffer object, an i32 is passed immediately. air.tensor is
                # already "the value that becomes a func.func argument", and
                # numpy spells a scalar as the shape-() case of the same thing,
                # so this completes that concept rather than adding one.
                # fused_decode's DYNSEQ build is the case -- the context length
                # arrives as a trailing i32 and every per-token dispatch sets it.
                arg_types = [
                    (
                        t.dtype.mlir()
                        if not t.shape
                        else MemRefType.get(list(t.shape), t.dtype.mlir())
                    )
                    for t in self.tensors
                ]

                @FuncOp.from_py_func(*arg_types, name=self.name)
                def _kernel(*args):
                    for t, v in zip(self.tensors, args):
                        t.value = v
                    trace = Trace(self.tensors, module=module)
                    previous = set_active_trace(trace)
                    previous_target = set_target(self.target)
                    previous_launch = set_launch(None)
                    try:
                        for body in self._bodies:
                            # A parameter is a value in its own launch's region.
                            trace.rtps.clear()
                            state = LaunchState(self)
                            set_launch(state)
                            self._run_body(state, body)
                    finally:
                        set_launch(previous_launch)
                        self._l1_peak = trace.l1_peak
                        set_target(previous_target)
                        set_active_trace(previous)
                        for t in self.tensors:
                            t.value = None

        self._module = module
        self._verify(module)
        return module

    @staticmethod
    def _verify(module):
        """Fail here rather than emitting IR that only aircc will reject.

        Nothing else in this package checks that what the tracer built is
        *valid* MLIR, and printing does not check either: `str(module)` on an
        invalid module prints happily, in the generic form, which is easy to
        read past. That gap hid a real defect -- a segment coordinate referenced
        inside an air.herd body, which is IsolatedFromAbove, emitted an
        affine.apply over an SSA value from outside the region and said nothing
        until an explicit verify(). A DSL whose whole premise is that misuse
        raises should not hand back IR it has never checked.
        """
        try:
            module.operation.verify()
        except Exception as e:
            raise RuntimeError(
                f"air.api emitted invalid IR -- this is a bug in the DSL, not "
                f"in the kernel:\n{e}"
            ) from e

    def _run_body(self, state, body):
        """Run the launch body, opening air.launch first if this launch has a grid.

        With no grid there is nothing for air.launch to say, so nothing is
        emitted until a segment needs a launch to sit inside -- which keeps a
        kernel that stages nothing at the plain `func` + `air.herd` shape its
        hand-written predecessor had.
        """
        n_expected = len(self.dims) + (1 if self.repeat is not None else 0)
        if _positional_arity(body) != n_expected:
            raise TypeError(
                f"launch body takes {_positional_arity(body)} coordinate "
                f"argument(s) but the launch iteration space is {n_expected}-D"
                + (
                    "; a launch with no grid runs once and its body takes no "
                    "arguments"
                    if n_expected == 0
                    else ""
                )
                + (
                    " plus the dispatch index of repeat="
                    f"{self.repeat[0]}:{self.repeat[1]}:{self.repeat[2]}"
                    if self.repeat is not None
                    else ""
                )
            )
        if not self.dims and self.repeat is None:
            body()
            return
        # air.launch takes as many sizes as it is given, and a 1-D grid pads to
        # two so that it emits what it always has. Three occurs: the attention
        # kernels split the value dimension across a third axis when dv exceeds
        # one tile, and the whole grid is one iteration space, so it is one
        # launch rather than a loop around a 2-D one.
        counts = list(self.grid) + [1] * max(0, 2 - len(self.grid))
        open_launch_region(
            state,
            self.tensors,
            counts,
            lambda: body(*state.coords, *([state.wave] if state.wave else [])),
            repeat=self.repeat,
            attrs=self.attrs,
        )

    def _check_interface(self):
        """Check what ``CompiledKernel.__call__`` assumes about the interface.

        Checked at ``compile()`` rather than ``build()`` because that is where
        the assumption enters. Both halves below read ``self.outputs``, and
        ``inputs``/``outputs`` are read in exactly one other place --
        ``__call__``, which marshals positionally as ``fn(*args, *outputs)`` and
        allocates the result arrays itself. So "declares an output" is really
        "``__call__`` has something to return", and "inputs before outputs" is
        really "that positional split is the one XRT is given".

        A design that takes the module from ``mlir()``/``build()`` and drives
        XRT with its own host bindings has neither question. Its outputs are
        whatever those bindings read back -- ``is_output`` is inferred from
        ``ops.store``/``Channel.get``, which a body still written against the
        raw bindings never reaches -- and its argument order is fixed by an ABI
        they already implement. fused_decode's is x, w, rms, y, kv, then the
        split weight groups and the DYNSEQ length, which puts inputs after
        outputs and is not free to be rearranged. Running either check at
        build() was refusing to *emit* IR over a convention only air.api's own
        invocation path needs.
        """
        # A rank-0 tensor is a bare scalar kernel argument, which this path
        # cannot marshal: __call__ hands every tensor to XRTBackend.load, which
        # allocates a BO for it and passes the BO, not an integer. Emitting one
        # is fine -- fused_decode's DYNSEQ context length is exactly that, and
        # it takes the module from mlir() and binds its own arguments -- so the
        # restriction belongs here, with the rest of what __call__ assumes,
        # rather than at the declaration.
        scalars = [t for t in self.tensors if not t.shape]
        if scalars:
            raise RuntimeError(
                f"kernel argument(s) {', '.join(t.name for t in scalars)} are "
                "rank-0, i.e. scalars, and CompiledKernel.__call__ marshals "
                "every argument as a buffer. Take the module from mlir() and "
                "bind the arguments yourself, or give the value a shape."
            )
        outputs = [t for t in self.outputs if not t.inout]
        if not outputs:
            raise RuntimeError(
                "kernel writes no output; at least one air.api.ops.store(...) "
                "into a tensor is required"
            )
        first_output = self.tensors.index(outputs[0])
        if any(not t.is_output and not t.inout for t in self.tensors[first_output:]):
            raise RuntimeError(
                "output tensors must be declared after all input tensors; the "
                "interface order is "
                f"{[(t.name, 'out' if t.is_output else 'in') for t in self.tensors]} "
                "and the XRT invocation passes inputs first, then outputs"
            )

    def mlir(self, target=None):
        """The traced module as text, built for `target` (see build()).

        Left None, the target is the installed device, so a test that checks
        target-dependent output such as vector widths should name one.
        """
        return str(self.build(target=target))

    # -- compilation --------------------------------------------------------

    def compile(self, target=None, verbose=False, output_format=None, **kwargs):
        """Compile through the XRT backend, returning a callable kernel."""
        module = self.build(target=target)
        self._check_interface()

        from air.backend.xrt import XRTBackend, _is_aie4

        # None is the target's own format, which only AIE4 makes an ELF.
        fmt = output_format or ("elf" if _is_aie4(self.target) else "xclbin")
        if len(self._bodies) > 1 and fmt != "elf":
            raise ValueError(
                f"launch '{self.name}' has {len(self._bodies)} bodies, which run "
                "as one dispatch only from an ELF: compile it with "
                "output_format='elf'"
            )

        backend = XRTBackend(
            verbose=verbose,
            omit_while_true_loop=False,
            output_format=output_format,
            instance_name=kwargs.pop("instance_name", self.name),
            target_device=self.target,
            runtime_loop_tiling_sizes=kwargs.pop("runtime_loop_tiling_sizes", [4, 4]),
            **kwargs,
        )
        try:
            compiled = backend.compile(module)
        except Exception as e:
            if "exceeded available memory" in str(e):
                raise _annotate_l1_failure(e, self._l1_peak, self.target) from e
            raise _annotate_placement_failure(e) from e
        return CompiledKernel(self, backend, compiled)


def _annotate_l1_failure(error, l1_peak, target):
    """Explain an AIE out-of-memory failure in terms of the DSL's tile size.

    The declared buffers can fit in L1 and the design still not place, because
    the pipeline ping-pongs L1 buffers -- so the figure that has to fit is
    roughly twice what air.alloc asked for. Say that, with the numbers.
    """
    from ._trace import l1_bytes

    return type(error)(
        f"{str(error)}\n\n"
        f"air.api hint: this herd declares {l1_peak / 1024:.1f} KB of L1 buffers "
        f"per core, against {l1_bytes(target) / 1024:.0f} KB available. The pipeline "
        "ping-pongs L1 buffers, so budget for roughly twice the declared "
        f"figure ({2 * l1_peak / 1024:.1f} KB here). Reduce the tile size."
    )


def _annotate_placement_failure(error):
    """Turn a shim-capacity placement failure into an actionable message.

    A herd whose cores each stream operands straight from L3 needs a shim DMA
    channel per core per tensor, so widening the herd eventually fails deep in
    the AIE placer with an error that says nothing about the DSL. Point at the
    knob that fixes it.
    """
    text = str(error)
    if "ShimNOCTile" in text or "No valid placement found" in text:
        return type(error)(
            f"{text}\n\n"
            "air.api hint: this usually means the herd is too wide for the "
            "number of L3 tensors it streams -- each core needs a shim DMA "
            "channel per tensor. Pass a smaller shape= to air.herd(), e.g. "
            "shape=(1, 2)."
        )
    return error


class CompiledKernel:
    """A compiled kernel; calling it runs on the device."""

    def __init__(self, launch_ctx, backend, compiled):
        self.launch = launch_ctx
        self.backend = backend
        self.compiled = compiled
        self.search_space = launch_ctx.search_space

    def __call__(self, *args):
        import filelock

        expected = self.launch.inputs
        if len(args) != len(expected):
            raise TypeError(f"kernel takes {len(expected)} input(s), got {len(args)}")
        for arr, t in zip(args, expected):
            if tuple(arr.shape) != t.shape:
                raise ValueError(
                    f"input '{t.name}' has shape {t.shape} but got {tuple(arr.shape)}"
                )
            if arr.dtype != np.dtype(t.dtype.np_dtype):
                raise ValueError(
                    f"input '{t.name}' has dtype {np.dtype(t.dtype.np_dtype)} but "
                    f"got {arr.dtype}"
                )

        outputs = [
            np.zeros(t.shape, dtype=t.dtype.np_dtype) for t in self.launch.outputs
        ]
        with filelock.FileLock(os.path.join(tempfile.gettempdir(), "npu.lock")):
            fn = self.backend.load(self.compiled)
            results = fn(*args, *outputs)
        # XRT hands buffers back flat; restore the declared tensor shape so the
        # caller gets the array it asked for rather than a 1-D view of it.
        results = [
            np.asarray(r).reshape(t.shape)
            for r, t in zip(list(results)[len(args) :], self.launch.outputs)
        ]
        return results[0] if len(results) == 1 else tuple(results)

    def unload(self):
        self.backend.unload()


def launch(grid=None, name="kernel", target=None, repeat=None, attrs=None):
    """Open a launch; claims every tensor declared since the last launch.

    `grid` is the launch's own iteration space -- one point is one replay of
    everything inside, with a segment's L2 staging refilled each time, so outer
    tiling goes here. `air.segment` and `air.herd` each take their own.

    `repeat` dispatches this launch that many times: an `scf.for` **around**
    `air.launch`, with the dispatch index handed to the body after the grid
    coordinates. It is not a grid. A grid is spatial, so every point carries its
    own segment -- multiplying segment symbols, locks and packet ids, which the
    5-bit `dma_bd` Packet ID field caps at about four launches. `repeat` is
    temporal: one device, driven N times, which is how a per-wave decode
    dispatch is written. Pass an int for `range(n)`, a `range`, or a rank-0
    integer tensor for a count known only at dispatch.

    `attrs` are unit attributes on `air.launch`.

    `target` names an NPU generation, or "auto"/None to use the installed one.
    """
    return LaunchContext(
        grid=grid, name=name, target=target, repeat=repeat, attrs=attrs
    )


def _parse_repeat(repeat):
    """Normalise `repeat` to (lo, hi, step), or None."""
    if repeat is None:
        return None
    from ._value import Tensor

    if isinstance(repeat, Tensor):
        # A run-time count: a rank-0 integer argument, read at dispatch. The
        # scf.for around air.launch keeps it as its bound, and the runtime
        # sequence keeps the loop rolled.
        if repeat.shape or repeat.dtype.is_float:
            raise TypeError(
                "air.launch(repeat=...) takes a rank-0 integer tensor as a "
                f"run-time count, got {repeat!r}"
            )
        return (0, repeat, 1)
    if isinstance(repeat, range):
        lo, hi, step = repeat.start, repeat.stop, repeat.step
    elif isinstance(repeat, int) and not isinstance(repeat, bool):
        lo, hi, step = 0, repeat, 1
    else:
        raise TypeError(
            f"air.launch(repeat=...) takes an int, a range or a rank-0 integer "
            f"tensor, got {repeat!r} ({type(repeat).__name__})"
        )
    if step <= 0:
        raise ValueError(f"air.launch(repeat=...) needs a positive step, got {step}")
    if hi <= lo:
        raise ValueError(
            f"air.launch(repeat=range({lo}, {hi})) dispatches nothing; a launch "
            "that never runs is a kernel with no body"
        )
    return (lo, hi, step)


def compile(launch_ctx, **kwargs):
    """Functional form of ``launch.compile(...)``."""
    return launch_ctx.compile(**kwargs)

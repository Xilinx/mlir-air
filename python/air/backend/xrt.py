# ./python/air/backend/xrt_backend.py -*- Python -*-
#
# Copyright (C) 2024, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import air.ir
import air.passmanager

from .abc import AirBackend, AirBackendError

import air.compiler.util

# Register the AIR dialect so air.ir.Context() can parse AIR ops.
# This was previously done as a side effect of importing aircc.main.
from air.dialects import air as _air_dialect  # noqa: F401

import functools
import numpy as np
import os
import re
import shutil
import subprocess
import time

from air.tools import resolve_tool

from . import compile_cache

from ml_dtypes import bfloat16

# Device name mappings aligned with mlir-aie (hostruntime.py, lit_config_helpers.py)
# Maps generation name to list of model strings that may appear in xrt-smi.
NPU_MODELS = {
    "npu1": ["npu1", "Phoenix"],
    "npu2": [
        "npu4",
        "Strix",
        "npu5",
        "Strix Halo",
        "npu6",
        "Krackan",
        "Gorgon Point",
    ],
    "npu3": ["npu3", "npu9"],
}


def _is_aie4(target_device):
    """Whether mlir-aie's target model for `target_device` is an AIE4 one
    (whole-device only, full-ELF flow only)."""
    from aie.dialects.aie import AIEArch, AIEDevice, get_target_model

    device = getattr(AIEDevice, target_device, None)
    aie4 = getattr(AIEArch, "AIE4", None)
    if device is None or aie4 is None:
        return False
    return get_target_model(device).get_target_arch() == int(aie4)


def _device_columns(target_device):
    """The whole device's column count, from mlir-aie's target model (8 for a
    device it does not name). Used for num_device_cols validation."""
    from aie.dialects.aie import AIEDevice, get_target_model

    device = getattr(AIEDevice, target_device, None)
    return get_target_model(device).columns() if device is not None else 8


def _xrt_smi_fallback():
    """Where xrt-smi lives when it is not on PATH.

    The NPU driver installs it under %SystemRoot%\\System32\\AMD on Windows and
    the XRT package puts it in /opt/xilinx/xrt/bin on Linux.
    """
    if os.name == "nt":
        return os.path.join(
            os.environ.get("SystemRoot", r"C:\Windows"), "System32", "AMD", "xrt-smi"
        )
    return "/opt/xilinx/xrt/bin/xrt-smi"


def _warn_undetected(reason, default):
    """Announce that the target device is a guess, and how to stop guessing.

    Always printed rather than gated behind `verbose`: a design built for the
    wrong generation loads and computes nothing, with no later diagnostic, so a
    silent fallback turns a missing tool into a wrong numerical result.
    """
    print(
        f"WARNING: could not detect the NPU generation ({reason}); "
        f"falling back to '{default}'. If that is not this machine's NPU, the "
        f"design will build and run but produce wrong results. Pass "
        f"target_device= explicitly, or put xrt-smi on PATH."
    )


def detect_target_device(verbose=False, default="npu1"):
    """Return the NPU generation xrt-smi reports, or `default` if it can't tell.

    Callers that have to size a design before handing it to the backend need the
    same answer compile() reaches, so this is the one place that maps xrt-smi
    output onto NPU_MODELS. Compiling for a generation that is not the one
    installed is not diagnosed anywhere downstream -- an aie.device(npu1) binary
    loads on npu2 without error and computes nothing -- so guessing is worse
    than asking.

    AIR_TARGET_DEVICE short-circuits the probe. It exists for callers that
    already know the answer and would otherwise pay for it once per process:
    the lit configs resolve the generation when the suite is configured and
    pass it down, rather than having every test shell out to xrt-smi again.
    An explicit target_device= argument still takes precedence over both.
    """
    override = os.environ.get("AIR_TARGET_DEVICE", "").strip()
    if override:
        if override not in NPU_MODELS:
            raise ValueError(
                f"AIR_TARGET_DEVICE={override!r} is not a known NPU "
                f"generation; expected one of {sorted(NPU_MODELS)}"
            )
        if verbose:
            print(f"Target device from AIR_TARGET_DEVICE: {override}")
        return override

    try:
        xrtsmi = shutil.which("xrt-smi") or _xrt_smi_fallback()
        result = subprocess.run(
            [xrtsmi, "examine"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=10,
        )
    except Exception as e:
        _warn_undetected(f"could not run xrt-smi ({e})", default)
        return default

    if result.returncode != 0:
        stderr = result.stderr.decode("utf-8").strip()
        _warn_undetected(
            f"xrt-smi exited with code {result.returncode}"
            + (f": {stderr}" if stderr else ""),
            default,
        )
        return default

    # Case-insensitive substring matching against NPU_MODELS, aligned with
    # mlir-aie's hostruntime.py approach.
    output_lc = result.stdout.decode("utf-8").lower()
    for version, keywords in NPU_MODELS.items():
        if any(kw.lower() in output_lc for kw in keywords):
            if verbose:
                print(f"Detected NPU device: {version}")
            return version

    _warn_undetected(
        f"xrt-smi did not report a recognized NPU model "
        f"(supported: {dict(NPU_MODELS)})",
        default,
    )
    return default


def _find_peano_install_dir():
    """Return the installed llvm-aie (Peano) directory, or "" if there is none.

    The llvm-aie wheel unpacks to a top-level `llvm-aie` data directory. That is
    not a legal module name, so it cannot be imported -- ask the distribution
    where it landed instead, and fall back to scanning the site dirs for
    installs whose metadata is missing or non-standard.
    """
    try:
        import importlib.metadata

        candidate = importlib.metadata.distribution("llvm-aie").locate_file("llvm-aie")
        if os.path.isdir(candidate):
            return os.path.abspath(candidate)
    except Exception:
        pass

    import site, glob

    site_dirs = list(site.getsitepackages())
    try:
        site_dirs.append(site.getusersitepackages())
    except Exception:
        pass
    for site_dir in site_dirs:
        for match in glob.glob(os.path.join(site_dir, "llvm-aie")):
            if os.path.isdir(match):
                return os.path.abspath(match)
    return ""


_shared_devices = {}


def get_shared_device(index: int = 0):
    """A process-wide pyxrt.device for the given index, opened on first use.

    A buffer object belongs to the device it was allocated against rather than
    to the hardware context, so releasing a context to stay under the device's
    limit keeps the buffers only while that device lives. Pass this to
    XRTBackend(device=...) so the device outlives any one backend.
    """
    import pyxrt as xrt

    device = _shared_devices.get(index)
    if device is None:
        device = xrt.device(index)
        _shared_devices[index] = device
    return device


class _HostSide:
    """What a dispatch passes besides the caller's buffers.

    A sequence that patches descriptors at run time takes a table of control
    packets as its last buffer (air_ctrl_table.bin). Its runtime scalars reach
    the device as scratchpad parameters (ELF) or in the instruction stream
    (xclbin); a caller passes them as Python ints, in argument order.
    """

    # AIR names an address, length or repeat parameter after the sequence
    # argument it is affine in, with the coefficients as a suffix.
    _ARG = re.compile(r"_arg(off|len|rep)_(\d+)(?:_x(-?\d+)_([mp])(\d+))?$")

    def __init__(self, host_dir):
        self.table = None
        self.sources = {}
        self.bounds = []
        if not host_dir:
            return
        table = os.path.join(host_dir, "air_ctrl_table.bin")
        if os.path.isfile(table):
            self.table = np.fromfile(table, dtype=np.int32)
        bounds = os.path.join(host_dir, "air_ctrl_bounds.txt")
        if os.path.isfile(bounds):
            with open(bounds) as f:
                self.bounds = [tuple(map(int, ln.split())) for ln in f if ln.split()]
        sources = os.path.join(host_dir, "air_params.txt")
        if os.path.isfile(sources):
            with open(sources) as f:
                for line in f:
                    if line.split():
                        # arg scale addend [pre div]: scale * ((arg + pre) // div) + addend
                        name, *rule = line.split()
                        self.sources[name] = tuple(map(int, rule))

    def split(self, args):
        """(buffers to bind in order, {argument index: scalar})."""
        buffers = [a for a in args if isinstance(a, np.ndarray)]
        scalars = {
            i: int(a) for i, a in enumerate(args) if not isinstance(a, np.ndarray)
        }
        # A length the table has no entry for, or a count past the runs a
        # descriptor holds, moves the wrong data.
        for arg, scale, addend, most in self.bounds:
            if arg not in scalars:
                raise AirBackendError(
                    f"argument {arg} sets a transfer size and must be an int"
                )
            length = scale * scalars[arg] + addend
            if not 1 <= length <= most:
                raise AirBackendError(
                    f"argument {arg} = {scalars[arg]} sets a transfer size of "
                    f"{length}; it must be between 1 and {most}"
                )
        if self.table is not None:
            buffers.append(self.table)
        return buffers, scalars

    def rules(self, params_txt):
        """(name, argument, scale, addend, pre, div) of every scratchpad
        parameter of the ELF: it holds scale * ((argument + pre) // div) +
        addend."""
        with open(params_txt) as f:
            lines = [ln.split() for ln in f if ln.split()]
        rules = []
        for line in lines[1 : 1 + int(lines[0][0])]:
            name = line[0]
            pre, div = 0, 1
            if name in self.sources:
                arg, scale, addend, *floor = self.sources[name]
                if floor:
                    pre, div = floor
            else:
                m = self._ARG.search(name)
                if not m:
                    raise AirBackendError(f"no rule for scratchpad parameter {name}")
                arg = int(m.group(2))
                scale = int(m.group(3) or 1)
                addend = int(m.group(5) or 0) * (-1 if m.group(4) == "m" else 1)
            rules.append((name, arg, scale, addend, pre, div))
        return rules

    def parameters(self, params_txt, scalars):
        """(name, value) for every scratchpad parameter of the ELF."""
        values = []
        for name, arg, scale, addend, pre, div in self.rules(params_txt):
            if arg not in scalars:
                raise AirBackendError(
                    f"scratchpad parameter {name} is set from argument {arg}, "
                    "which was not passed as an int"
                )
            values.append((name, scale * ((scalars[arg] + pre) // div) + addend))
        return values

    @staticmethod
    def results(args, outputs):
        """The caller's arguments with each buffer replaced by its result."""
        it = iter(outputs)
        return tuple(next(it) if isinstance(a, np.ndarray) else a for a in args)


class XRTCompileArtifact:
    """A class encompassing information on the artifacts produced by compilation for the NPU/XRT"""

    def __init__(
        self,
        output_binary,
        kernel,
        insts,
        txn_header=None,
        host_dir=None,
    ):
        """
        Constructor for an XRTCompileArtifact

        Args:
            output_binary: output binary file name/path (.xclbin, .elf, or .txn)
            kernel: kernel name
            insts: instruction file name/path
            txn_header: path to the C++ TXN builder, when emit_txn_cpp was set.
                A runtime-valued access pattern cannot be frozen into insts, so
                the stream is assembled per dispatch from this header instead
                (see air.backend.txn_builder.TxnBuilder).
        """
        self.output_binary = output_binary
        self.kernel = kernel
        self.insts = insts
        self.txn_header = txn_header
        # Files the host needs besides the binary, read now: a later build
        # rewrites the directory.
        self.host_dir = host_dir
        self.host = _HostSide(host_dir)


@functools.lru_cache(maxsize=1)
def _ert_completed_state():
    """The `ERT_CMD_STATE_COMPLETED` enumerator, or None if unavailable.

    pyxrt is imported lazily -- it is needed for load(), not for compile() -- so
    this cannot be resolved at module scope. Cached because `_check_run_state`
    runs inside the timed region of a perf-iteration loop.
    """
    try:
        import pyxrt

        return getattr(pyxrt.ert_cmd_state, "ERT_CMD_STATE_COMPLETED", None)
    except ImportError:
        return None


def _check_run_state(state):
    """Raise unless the kernel run completed.

    `wait2()` and `wait()` return an ert_cmd_state rather than raising, so a run
    the driver timed out or aborted is otherwise indistinguishable from a
    successful one: the output BOs get synced back and returned, and the caller
    sees a partially written buffer with no indication anything went wrong. A
    device-side deadlock then reads as a numerical failure (Xilinx/mlir-air#1822).
    """
    # Older bindings return None from wait(); treat an unavailable status as "no
    # status" rather than inventing a failure.
    completed = _ert_completed_state()
    if state is None or completed is None or state == completed:
        return
    raise AirBackendError(f"NPU kernel run did not complete: {state}")


def _top_level_func_names(air_module, module_str):
    """Symbol names of the func.func ops directly in the module, other than
    private declarations (the external kernels)."""

    def names(ops):
        out = []
        for op in ops:
            op = op.operation
            if op.name != "func.func":
                continue
            attrs = op.attributes
            if "sym_visibility" in attrs and (
                air.ir.StringAttr(attrs["sym_visibility"]).value == "private"
            ):
                continue
            out.append(air.ir.StringAttr(attrs["sym_name"]).value)
        return out

    if isinstance(air_module, air.ir.Module):
        with air_module.context:
            return names(air_module.body.operations)
    if isinstance(air_module, air.ir.Operation):
        with air_module.context:
            return names(air_module.regions[0].blocks[0].operations)
    with air.ir.Context() as ctx:
        ctx.allow_unregistered_dialects = True
        return names(air.ir.Module.parse(module_str).body.operations)


class XRTBackend(AirBackend):
    """Main entry-point for the xrt based AIR backend."""

    def __init__(
        self,
        verbose: bool = False,
        target_device: str = None,
        omit_while_true_loop: bool = False,
        omit_pingpong: str = "",
        lower_linalg_to_func: str = None,
        derive_library_call: bool = False,
        air_loop_fusion: bool = False,
        fuse_sequential_loops: bool = False,
        runtime_loop_tiling_sizes: list[int] = [],
        omit_auto_broadcast: bool = False,
        channel_multiplexing: list[str] = [],
        use_lock_race_condition_fix: bool = False,
        use_lock_race_condition_fix_v2: bool = False,
        use_lock_race_condition_fix_auto: bool | None = None,
        coalesce_shim_dma: bool = False,
        enable_aie4_vectorization: bool = None,
        trace_offset: int = 0,
        trace_size: int = 0,
        output_format: str = None,
        kernel_name: str = "",
        instance_name: str = "",
        kernel_id: str = "",
        xclbin_input: str = "",
        num_device_cols: int = 0,
        debug_ir: bool = False,
        emit_txn_cpp: bool = False,
        bf16_emulation: bool = False,
        stack_size: int = 2048,
        n_perf_iters: int = 0,
        n_warmup_iters: int = 10,
        device=None,
        allow_deadlock_prone_routing: bool = False,
        ctrl_pkt_configure: bool = False,
    ):
        """Constructor for XRTBackend

        Args:
            verbose: verbose output
            target_device: specify target device explicitly ("npu1", "npu2", etc.). If None, will attempt auto-detection via xrt-smi. This parameter is useful when compiling without XRT installed.
            omit_while_true_loop: configure aircc to omit the while true loop it traditionally emits.
            omit_pingpong: configure aircc to omit the generation of ping-pong buffering for specific memory levels. Supported values: "", "L1", "L2", "all". Empty string means no omission (default).
            lower_linalg_to_func: configure aircc to lower linalg.generic to function calls, or loops.
            derive_library_call: with lower_linalg_to_func, name the callee after the op and its operand types rather than MLIR's "op_has_no_registered_library_name" placeholder. The kernel object must export the derived name.
            air_loop_fusion: configure aircc to add air-loop-fusion experimental pass.
            fuse_sequential_loops: configure aircc to let loops that run one after the other and stream equal transfers between the same places share their channels (aircc --fuse-sequential-loops).
            runtime_loop_tiling_sizes: tile sizes forwarded to aircc as --air-runtime-loop-tiling-sizes, which the shim DMA BD optimization pass (air-opt-shim-dma-bds) consumes as shim-dma-tile-sizes. Omit or pass an empty list to skip tiling.
            omit_auto_broadcast: configure aircc to omit the detection and lowering of broadcast data movements.
            channel_multiplexing: configure aircc to perform air channel multiplexing on specified memroy spaces.
            use_lock_race_condition_fix: configure aircc to enable a fix for lock race condition which protects against race condition.
            use_lock_race_condition_fix_auto: pick a lock race fix per shared L2 buffer (see aircc --use-lock-race-condition-fix-auto). None (default) leaves the choice to aircc; True or False sets it.
            coalesce_shim_dma: configure aircc to coalesce consecutive contiguous shim DMA transfers on the same channel (marked air.preserve_shim_dma_order) into a single wide transfer, reducing host-issued DMA task triplets. Opt-in: only enable for feeds verified numerically equivalent when coalesced.
            enable_aie4_vectorization: run mlir-aie's Vector->AIEVec lowering for AIE4 (npu3). None (default) leaves it to aircc, which runs it on npu3; False turns it off for a design that compiles only without it.
            trace_offset: configure aircc to stream out profiling traces at outputs, starting from the specified offset.
            trace_size: configure aircc to stream out profiling traces at outputs, with specified trace data size.
            output_format: configure aircc to produce output binary in to one of the following formats: [xclbin, txn, elf]. If left as None, defaults to "xclbin" on npu1/npu2 and "elf" on npu3 (AIE4 only supports the full-ELF flow).
            kernel_name: configure aircc to package the kernel with the specified name.
            instance_name: configure aircc to package the kernel with specified instance name in xclbin metadata.
            kernel_id: configure aircc to package the kernel with specified kernel id in xclbin file.
            xclbin_input: configure aircc to package the kernel into an existing xclbin with specified xclbin file name.
            num_device_cols: number of device columns to confine the design within (0 means entire device, default).
                For npu1 (4 columns total): valid values are 0 (entire device), 1, 2, 3
                For npu2 (8 columns total): valid values are 0 (entire device), 1, 2, 3, 4, 5, 6, 7
                For npu3: must be 0 (this backend uses an AIE4 device whole).
            debug_ir: enable debug mode to emit IR after each individual pass for fine-grained inspection.
                IRs are saved to <tmpdir>/debug_ir/ with sequence numbers.
            emit_txn_cpp: also emit a C++ TXN builder that assembles the instruction
                stream at dispatch from the runtime sequence's scalar arguments. Set
                this when an access pattern has a runtime-valued extent, which a
                frozen insts.bin cannot represent. The path lands on the returned
                artifact's txn_header.
            bf16_emulation: emulate f32 vector arithmetic using bf16 operations.
            stack_size: stack size in bytes per AIE core (default: 2048). Increase when
                kernels have deep call chains (e.g., scalar fdiv needs ~1152 bytes).
            n_perf_iters: when > 0, the loaded invoker times the kernel over this many
                iterations (after n_warmup_iters warmup runs) and stores the average
                wall-clock latency in microseconds on self.last_latency_us. Only the
                kernel invocation + wait is timed (buffer sync is excluded). Default 0
                disables timing, preserving the original single-shot behavior.
            n_warmup_iters: warmup iterations excluded from timing when n_perf_iters > 0.
            device: an existing pyxrt.device to load onto. Default opens one per
                backend. Pass air.backend.xrt.get_shared_device() when several
                backends must coexist, so unload() releases only this backend's
                hardware context and leaves buffers allocated against the
                shared device valid.
            allow_deadlock_prone_routing: route flows aiecc's static check cannot prove drain; for designs whose transfer order rules the cycle out.
            ctrl_pkt_configure: with output_format="elf" on npu2, configure the devices by control packets instead of PDI loads (aircc --ctrl-pkt-configure).
        """
        super().__init__()
        self.verbose = verbose
        self.target_device = target_device
        self.omit_while_true_loop = omit_while_true_loop
        # Support backward compatibility: convert True to "all", False to ""
        if isinstance(omit_pingpong, bool):
            self.omit_pingpong = "all" if omit_pingpong else ""
        else:
            self.omit_pingpong = omit_pingpong
        self.lower_linalg_to_func = lower_linalg_to_func
        self.derive_library_call = derive_library_call
        self.air_loop_fusion = air_loop_fusion
        self.fuse_sequential_loops = fuse_sequential_loops
        self.runtime_loop_tiling_sizes = runtime_loop_tiling_sizes
        self.omit_auto_broadcast = omit_auto_broadcast
        self.channel_multiplexing = channel_multiplexing
        if (
            int(bool(use_lock_race_condition_fix))
            + int(bool(use_lock_race_condition_fix_v2))
            + int(bool(use_lock_race_condition_fix_auto))
            > 1
        ):
            raise AirBackendError(
                "use_lock_race_condition_fix, use_lock_race_condition_fix_v2 and "
                "use_lock_race_condition_fix_auto are mutually exclusive; enable "
                "at most one"
            )
        self.use_lock_race_condition_fix = use_lock_race_condition_fix
        self.use_lock_race_condition_fix_v2 = use_lock_race_condition_fix_v2
        self.use_lock_race_condition_fix_auto = use_lock_race_condition_fix_auto
        self.coalesce_shim_dma = coalesce_shim_dma
        self.enable_aie4_vectorization = enable_aie4_vectorization
        self.allow_deadlock_prone_routing = allow_deadlock_prone_routing
        self.ctrl_pkt_configure = ctrl_pkt_configure
        self.trace_offset = trace_offset
        self.trace_size = trace_size
        self.currently_loaded = False
        self.output_format = output_format
        # What the caller asked for; None is resolved again on every compile,
        # since the target can differ between compiles.
        self._requested_output_format = output_format
        self.kernel_name = kernel_name
        self.instance_name = instance_name
        self.kernel_id = kernel_id
        self.xclbin_input = xclbin_input
        self.num_device_cols = num_device_cols
        self.debug_ir = debug_ir
        self.emit_txn_cpp = emit_txn_cpp
        self.bf16_emulation = bf16_emulation
        if not isinstance(n_perf_iters, int) or n_perf_iters < 0:
            raise ValueError("`n_perf_iters` must be a non-negative integer")
        if not isinstance(n_warmup_iters, int) or n_warmup_iters < 0:
            raise ValueError("`n_warmup_iters` must be a non-negative integer")
        self.n_perf_iters = n_perf_iters
        self.n_warmup_iters = n_warmup_iters
        self.borrowed_device = device
        self.last_latency_us = None
        if not isinstance(stack_size, int) or stack_size <= 0:
            raise ValueError("`stack_size` must be a positive integer")
        self.stack_size = stack_size

    def __del__(self):
        self.unload()

    def compile(
        self,
        air_module: air.ir.Module,
        output_binary_name="air",
        kernel="MLIR_AIE",
        insts="air.insts.bin",
    ):
        """Compiles an AIR module for the NPU / XRT Runtime with aircc.

        The module is expected to be AIR dialect IR. The input IR is passed directly to aircc.

        Args:
            air_module: The MLIR module consisting of funcs in the AIR dialect.
            output_binary_name: base name for the output binary (without extension).
                Extension is determined by output_format: .xclbin, .elf, or .txn
            kernel: kernel name to use
            insts: instruction filename to use
        Returns:
            An XRTCompileArtifact object
        """
        if self.currently_loaded:
            raise AirBackendError(
                "Cannot use XRTBackend to compile while the artifact is currently loaded. Call unload() first."
            )

        # The module is written out with str() further down, so anything at all
        # is accepted by Python and rejected by aircc's parser two passes later,
        # as "air.mlir:1:1: expected operation name in quotes" -- a diagnostic
        # that names neither the caller nor the type it passed. Check here
        # instead, where the argument still has a name. The common slip is an
        # air.api LaunchContext, which is one .build() away from a module, so
        # say that rather than only naming the type.
        if not isinstance(air_module, (air.ir.Module, air.ir.Operation, str)):
            hint = (
                " Call .build(target=...) on it first."
                if hasattr(air_module, "build")
                else ""
            )
            # Quote the type name: it is dotted, so a bare sentence-ending
            # period reads as another component of it.
            raise AirBackendError(
                f"XRTBackend.compile expects an MLIR module, got "
                f"'{type(air_module).__module__}.{type(air_module).__name__}'."
                f"{hint}"
            )

        # Determine target device: use explicit parameter if provided, otherwise auto-detect
        if self.target_device is not None:
            target_device = self.target_device
            if self.verbose:
                print(f"Using explicitly specified target device: {target_device}")
        else:
            target_device = detect_target_device(verbose=self.verbose)

        # Resolve output_format. None means "use the device default":
        # ELF for an AIE4 device (it only supports the full-ELF flow),
        # xclbin for everything else.
        aie4 = _is_aie4(target_device)
        self.output_format = self._requested_output_format
        if self.output_format is None:
            if aie4:
                self.output_format = "elf"
                if self.verbose:
                    print(
                        f"Auto-selecting output_format='elf' for {target_device} "
                        "(AIE4 only supports the full-ELF flow)."
                    )
            else:
                self.output_format = "xclbin"

        # Validate output_format compatibility with target device.
        # Full ELF requires aiebu-asm aie2_config which targets npu2/AIE2P only.
        # PDI output works on all NPU generations.
        if self.output_format == "elf" and "npu1" in target_device:
            raise AirBackendError(
                f"output_format='elf' is not supported for {target_device} target. "
                "ELF output format is only supported on npu2 and later devices. "
                "Use output_format='pdi' for a raw PDI alongside the NPU instruction sequence."
            )
        if aie4 and self.output_format != "elf":
            raise AirBackendError(
                f"output_format='{self.output_format}' is not supported for "
                f"{target_device} target. AIE4 / npu3 only supports the "
                "full-ELF flow (output_format='elf')."
            )

        # Apply user-specified device column configuration if provided.
        if self.num_device_cols > 0:
            if aie4:
                # An AIE4 device is used whole: reject sub-column requests.
                raise AirBackendError(
                    f"num_device_cols is not supported for {target_device}: "
                    "AIE4 / npu3 is whole-device only."
                )
            # Validate column count based on detected device.
            max_cols = _device_columns(target_device)
            if self.num_device_cols > max_cols - 1:
                raise AirBackendError(
                    f"Invalid num_device_cols value: {self.num_device_cols}. "
                    f"For {target_device}, valid values are 0 (entire device) or 1-{max_cols-1}"
                )
            base_device = target_device
            target_device = f"{target_device}_{self.num_device_cols}col"
            if self.verbose:
                print(
                    f"Confining design to {self.num_device_cols} column(s) of {base_device} device: {target_device}"
                )

        # Resolve the Peano (llvm-aie) install: an explicit PEANO_INSTALL_DIR wins,
        # otherwise use the llvm-aie package, which the AIE backend installs as a
        # dependency. Chess is only reached when neither is available.
        peano_package_dir = os.environ.get("PEANO_INSTALL_DIR", "")

        if peano_package_dir and not os.path.isdir(peano_package_dir):
            print(
                "XRTBackend: PEANO_INSTALL_DIR is not a directory, ignoring it:",
                peano_package_dir,
            )
            peano_package_dir = ""

        if peano_package_dir:
            print(
                "XRTBackend: llvm-aie package detected via PEANO_INSTALL_DIR:",
                peano_package_dir,
            )
        else:
            peano_package_dir = _find_peano_install_dir()
            if peano_package_dir:
                print(
                    "XRTBackend: llvm-aie package detected in site-packages:",
                    peano_package_dir,
                )

        # Determine output file extension based on output_format
        if self.output_format == "elf":
            output_binary = f"{output_binary_name}.elf"
        elif self.output_format == "txn":
            output_binary = f"{output_binary_name}.txn"
        elif self.output_format == "pdi":
            output_binary = f"{output_binary_name}.pdi"
        else:  # xclbin (default)
            output_binary = f"{output_binary_name}.xclbin"

        with air.ir.Context():

            if self.verbose:
                print("AIR Module:")
                print(air_module)

            aircc_options = [
                "--device",
                target_device,
                "air.mlir",
            ]

            # Add output file options based on format
            if self.output_format == "elf":
                aircc_options += ["--elf-name", output_binary]
                # Note: ELF mode features (main device wrapper, load_pdi) are
                # automatically enabled by --output-format=elf in aircc
            elif self.output_format == "pdi":
                aircc_options += ["--pdi-name", output_binary]
                aircc_options += ["-i", insts]
            else:
                aircc_options += ["-o", output_binary]
                aircc_options += ["-i", insts]

            for s in self.runtime_loop_tiling_sizes:
                aircc_options += [f"--air-runtime-loop-tiling-sizes={s}"]

            if self.verbose:
                aircc_options = aircc_options + ["-v"]

            if self.omit_while_true_loop:
                aircc_options += ["--omit-while-true-loop"]

            if self.allow_deadlock_prone_routing:
                aircc_options += ["--allow-deadlock-prone-routing"]
            if self.ctrl_pkt_configure:
                aircc_options += ["--ctrl-pkt-configure"]

            if self.omit_pingpong:
                # Handle both bool (True -> "all") and string ("L1", "L2", "all")
                pp_val = (
                    "all" if self.omit_pingpong is True else str(self.omit_pingpong)
                )
                aircc_options += [f"--omit-ping-pong-transform={pp_val}"]

            if self.lower_linalg_to_func:
                aircc_options += ["--lower-linalg-to-func"]
                aircc_options += [self.lower_linalg_to_func]
                if self.derive_library_call:
                    aircc_options += ["--derive-library-call"]

            if self.air_loop_fusion:
                aircc_options += ["--air-loop-fusion"]
            if self.fuse_sequential_loops:
                aircc_options += ["--fuse-sequential-loops"]

            if self.omit_auto_broadcast:
                aircc_options += ["--omit-auto-broadcast"]

            if len(self.channel_multiplexing) != 0:
                for ch in self.channel_multiplexing:
                    aircc_options += [f"--air-channel-multiplexing={ch}"]

            if self.use_lock_race_condition_fix:
                aircc_options += ["--use-lock-race-condition-fix"]

            if self.use_lock_race_condition_fix_v2:
                aircc_options += ["--use-lock-race-condition-fix-v2"]

            if self.use_lock_race_condition_fix_auto is not None:
                aircc_options += [
                    "--use-lock-race-condition-fix-auto="
                    + ("true" if self.use_lock_race_condition_fix_auto else "false")
                ]

            if self.coalesce_shim_dma:
                aircc_options += ["--coalesce-shim-dma"]

            if self.enable_aie4_vectorization is not None:
                aircc_options += [
                    "--enable-aie4-vectorization="
                    + ("true" if self.enable_aie4_vectorization else "false")
                ]

            if self.trace_size != 0:
                aircc_options += ["-trace-size"]
                aircc_options += [str(self.trace_size)]
                aircc_options += ["-trace-offset"]
                aircc_options += [str(self.trace_offset)]

            if self.output_format != "":
                aircc_options += ["--output-format"]
                aircc_options += [self.output_format]
            if self.kernel_name != "":
                aircc_options += ["--xclbin-kernel-name"]
                aircc_options += [self.kernel_name]
            if self.instance_name != "":
                aircc_options += ["--xclbin-instance-name"]
                aircc_options += [self.instance_name]
            if self.kernel_id != "":
                aircc_options += ["--xclbin-kernel-id"]
                aircc_options += [self.kernel_id]
            if self.xclbin_input != "":
                aircc_options += ["--xclbin-input"]
                aircc_options += [self.xclbin_input]
            if peano_package_dir != "":
                aircc_options += ["--peano"]
                aircc_options += [peano_package_dir]
                aircc_options += ["--no-xchesscc"]
                aircc_options += ["--no-xbridge"]
            else:
                print(
                    "XRTBackend: no llvm-aie (Peano) install found; falling back to "
                    "the Chess toolchain, which needs Vitis AIE Essentials. Set "
                    "PEANO_INSTALL_DIR or `pip install llvm-aie` to use Peano."
                )
                aircc_options += ["--xchesscc"]
                aircc_options += ["--xbridge"]

            if self.debug_ir:
                aircc_options += ["--debug-ir"]

            if self.emit_txn_cpp:
                aircc_options += ["--emit-txn-cpp"]

            if self.bf16_emulation:
                aircc_options += ["--bf16-emulation"]

            if self.stack_size != 2048:
                aircc_options += ["--stack-size", str(self.stack_size)]

            if self.verbose:
                print("Running aircc with options:", " ".join(aircc_options))

            # Write the in-memory module to the input file expected by aircc
            module_str = str(air_module)
            with open("air.mlir", "w") as f:
                f.write(module_str)

            # Invoke the C++ aircc binary. Prefer the tool bundled in the wheel.
            try:
                aircc_exe = resolve_tool("aircc")
            except RuntimeError as exc:
                raise AirBackendError(str(exc)) from exc

            # The files callers read back after a build. Trace and debug-IR
            # builds leave other files for a person to inspect, so they are
            # always rebuilt. So are Chess builds: TOOLCHAIN does not cover
            # Chess.
            # What the host passes besides the user's buffers. Cleared first so
            # a build without it does not pick up a previous one's.
            host_dir = os.path.join("air_project", "host")
            shutil.rmtree(host_dir, ignore_errors=True)
            outputs = [output_binary]
            if self.emit_txn_cpp:
                outputs.append(os.path.join("air_project", "npu.air.txn.h"))
            elif self.output_format in ("xclbin", "pdi"):
                outputs.append(insts)
            if self.output_format == "elf":
                outputs.append("params.txt")
            cached = compile_cache.entry_for(
                module_str,
                aircc_options,
                aircc_exe,
                peano_package_dir,
                outputs,
                optional_dirs=[os.path.join("air_project", "cdo_seg"), host_dir],
                cacheable=self.output_format in ("xclbin", "elf", "pdi")
                and peano_package_dir != ""
                and not self.debug_ir
                and self.trace_size == 0,
            )
            if cached is None or not cached.restore():
                # Every Peano build shares compiled cores and linker commands
                # through aiecc's device cache, including those the cache cannot
                # keep whole. Left out of the key: it changes how fast a build
                # is, not what it produces.
                devices = compile_cache.devices_dir()
                device_cache = (
                    [f"--device-cache={devices}"]
                    if devices and peano_package_dir != ""
                    else []
                )
                with compile_cache.devices_lock():
                    result = subprocess.run(
                        [str(aircc_exe)] + aircc_options + device_cache,
                        capture_output=True,
                        text=True,
                    )
                if result.returncode != 0:
                    error_msg = result.stderr if result.stderr else result.stdout
                    raise AirBackendError(f"aircc compilation failed:\n{error_msg}")
                if cached is not None:
                    cached.store()

        # For ELF mode, the kernel identifier is "main:instance_name"
        # This is used when loading the ELF via xrt.ext.kernel()
        elf_kernel = kernel
        if self.output_format == "elf":
            # For ELF output, instance_name must match the
            # @FuncOp.from_py_func function name: the ELF exposes a
            # kernel named "main" with one instance per runtime
            # sequence, and airrt-to-npu names that sequence after the
            # top-level function.
            func_names = _top_level_func_names(air_module, module_str)
            instance_name = self.instance_name
            if not instance_name and len(func_names) == 1:
                # Derive it rather than falling through to the default
                # kernel name, which is not a valid ELF kernel id and
                # fails to load.
                instance_name = func_names[0]
                if self.verbose:
                    print(
                        f"Deriving ELF instance_name='{instance_name}' from the "
                        "module's only func.func."
                    )
            if instance_name:
                if func_names and instance_name not in func_names:
                    import warnings

                    warnings.warn(
                        f"instance_name='{instance_name}' does not match any "
                        f"function in the module (available: {func_names}). "
                        f"For ELF output, instance_name must match the "
                        f"@FuncOp.from_py_func function name. "
                        f"Using the wrong name may cause ERT_CMD_STATE_TIMEOUT or a runtime deadlock.",
                        stacklevel=2,
                    )
                elf_kernel = f"main:{instance_name}"
            elif self.verbose:
                print(
                    "output_format='elf' but instance_name is unset and the "
                    f"module has {len(func_names)} functions; falling back to "
                    f"kernel='{kernel}'. Set instance_name explicitly."
                )

        txn_header = None
        if self.emit_txn_cpp:
            # aircc names it after the input it was handed, in its tmpdir.
            txn_header = os.path.join("air_project", "npu.air.txn.h")
            if not os.path.exists(txn_header):
                raise AirBackendError(
                    f"emit_txn_cpp was set but aircc produced no {txn_header}"
                )
            # There is no insts.bin to name: a sequence holding a runtime scalar
            # cannot be frozen into one, which is the whole point of the builder.
            # Say so in the artifact rather than hand back a path that cannot
            # exist.
            insts = None

        return XRTCompileArtifact(
            output_binary,
            elf_kernel,
            insts,
            txn_header,
            host_dir=os.path.join("air_project", "host"),
        )

    def compile_from_torch_mlir(
        self,
        imported_module,
        pipeline=None,
        verbose=False,
    ):
        import torch_mlir
        import torch_mlir.passmanager

        if type(imported_module) is torch_mlir.ir.Module:
            with imported_module.operation.context:
                pm = torch_mlir.passmanager.PassManager.parse(
                    "builtin.module(refback-mlprogram-bufferize)"
                )
                pm.run(imported_module.operation)

        with air.ir.Context():
            linalg_module = air.ir.Module.parse(str(imported_module))
            pm = air.passmanager.PassManager.parse(
                air.compiler.util.LINALG_TENSOR_TO_MEMREF_PIPELINE
            )
            if verbose:
                print(
                    "Running MLIR pass pipeline: ",
                    air.compiler.util.LINALG_TENSOR_TO_MEMREF_PIPELINE,
                )
            pm.run(linalg_module.operation)

            if verbose:
                print("Linalg Module:")
                print(linalg_module)

            DEFAULT_PIPELINE = (
                "builtin.module("
                + ",".join(
                    [
                        "buffer-results-to-out-params",
                        "air-linalg-codegen",
                        "air-par-to-herd{depth=-1}",
                        "air-par-to-launch{has-air-segment=true}",
                        "air-copy-to-dma",
                        "canonicalize",
                        "cse",
                    ]
                )
                + ")"
            )
            if pipeline is None:
                pipeline = DEFAULT_PIPELINE

            if callable(pipeline):
                air_module = pipeline(linalg_module)
            else:
                pm = air.passmanager.PassManager.parse(pipeline)
                pm.run(linalg_module.operation)
                air_module = linalg_module

            if verbose:
                print("Air Module:")
                print(air_module)

        return self.compile(air_module)

    def load(self, artifact: XRTCompileArtifact):
        """Load a compiled artifact into the air runtime.

        Args:
            artifact: The result of calling compile with XRTBackend on an MLIR-AIR module.
                Supports both xclbin and ELF formats.

        Returns: A callable that can be used to invoke the loaded module.
            The callable takes a list of numpy arrays. Each numpy array is
            assumed to be an input/output tensor. The callable also returns a
            list of numpy arrays, one for each tensor.
        """
        # Try to import pyxrt - it's only needed for load(), not compile()
        try:
            import pyxrt as xrt
        except ImportError:
            raise AirBackendError(
                "XRT runtime (pyxrt) is not available. "
                "The compile() method can generate artifacts without XRT, "
                "but load() requires XRT to be installed for hardware execution. "
                "To compile without XRT, use compile() and specify target_device parameter. "
                "Install XRT to use load() for hardware execution."
            )

        if self.currently_loaded:
            raise AirBackendError(
                "Cannot use XRTBackend to compile while the artifact is currently loaded. Call unload() first."
            )

        if not os.path.isfile(artifact.output_binary):
            raise AirBackendError(
                f"Cannot load XRTCompileArtifact because {artifact.output_binary} file does not exist"
            )

        # PDI artifacts are intended for alternative (non-XRT) runtimes and
        # cannot be loaded via this XRT-based load() path.
        if artifact.output_binary.endswith(".pdi"):
            raise AirBackendError(
                "output_format='pdi' produces artifacts for alternative runtimes "
                "and cannot be loaded via XRTBackend.load(). Pass the .pdi file "
                "and accompanying .insts.bin to your target runtime directly."
            )

        # Determine the loading mode based on file extension
        is_elf = artifact.output_binary.endswith(".elf")

        # create the device
        self.device = (
            self.borrowed_device if self.borrowed_device is not None else xrt.device(0)
        )

        if is_elf:
            # ELF loading path - uses experimental APIs
            # No instruction file needed for ELF (instructions embedded in ELF)
            try:
                self.elf = xrt.elf(artifact.output_binary)
                self.context = xrt.hw_context(self.device, self.elf)
                self.kernel = xrt.ext.kernel(self.context, artifact.kernel)
            except Exception as e:
                raise AirBackendError(
                    f"Failed to load ELF kernel for XRT from '{artifact.output_binary}' "
                    f"with kernel name '{artifact.kernel}'. "
                    "Ensure this file is a valid ELF binary compiled for the target device "
                    "and that it contains a kernel symbol matching the provided name."
                ) from e
            self.bo_instr = None  # Not needed for ELF
            self.instr_v = None

            host = artifact.host

            def invoker(*caller_args):
                args, scalars = host.split(caller_args)
                sizes_in_bytes = [a.size * a.itemsize for a in args]
                # Use xrt.ext.bo for ELF mode (simpler, no group_id needed)
                bos = [xrt.ext.bo(self.device, s) for s in sizes_in_bytes]

                # Map each BO once and keep the mapped numpy array alive. All
                # host<->device data movement goes through these mapped arrays +
                # bo.sync(); bo.write()/bo.read() are avoided because they
                # misbehave under numpy 2.x with older pyxrt.
                bo_maps = [
                    np.frombuffer(bos[i].map(), dtype=np.uint8)
                    for i in range(len(args))
                ]

                for i, a in enumerate(args):
                    if a.dtype == bfloat16:
                        a = a.view(np.int16)
                    bo_maps[i][: sizes_in_bytes[i]] = np.frombuffer(
                        np.ascontiguousarray(a).tobytes(), dtype=np.uint8
                    )
                    bos[i].sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)

                # Use xrt.run for ELF mode
                run = xrt.run(self.kernel)
                for i, bo in enumerate(bos):
                    run.set_arg(i, bo)
                if scalars:
                    from aie.utils.hostruntime.xrtruntime.parameter_scratchpad import (
                        ParameterScratchpad,
                    )

                    params = ParameterScratchpad(run, "params.txt")
                    for name, value in host.parameters("params.txt", scalars):
                        params.write(name, np.int32(value))
                    params.sync()
                if self.n_perf_iters > 0:
                    # Time only run.start()+wait2(), averaged over n_perf_iters
                    # after n_warmup_iters warmup runs (buffer sync excluded).
                    for _ in range(self.n_warmup_iters):
                        run.start()
                        _check_run_state(run.wait2())
                    t0 = time.perf_counter()
                    for _ in range(self.n_perf_iters):
                        run.start()
                        _check_run_state(run.wait2())
                    t1 = time.perf_counter()
                    self.last_latency_us = (t1 - t0) / self.n_perf_iters * 1e6
                else:
                    run.start()
                    _check_run_state(run.wait2())

                for i in range(len(args)):
                    bos[i].sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
                return host.results(
                    caller_args,
                    [
                        np.frombuffer(bo_maps[i].tobytes(), dtype=args[i].dtype)
                        for i in range(len(args))
                    ],
                )

        elif artifact.insts is None and artifact.txn_header:
            # The instruction stream is assembled per dispatch from the scalars.
            from .txn_builder import TxnBuilder

            self.xclbin = xrt.xclbin(artifact.output_binary)
            self.device.register_xclbin(self.xclbin)
            self.context = xrt.hw_context(self.device, self.xclbin.get_uuid())
            kernels = self.xclbin.get_kernels()
            try:
                xkernel = [k for k in kernels if artifact.kernel in k.get_name()][0]
            except IndexError:
                raise AirBackendError(
                    f"Kernel '{artifact.kernel}' not found in '{artifact.output_binary}'"
                )
            self.kernel = xrt.kernel(self.context, xkernel.get_name())
            txn = TxnBuilder(artifact.txn_header)
            if len(txn.function_names) != 1:
                raise AirBackendError(
                    f"{artifact.txn_header} builds {txn.function_names}; expected one"
                )
            host = artifact.host

            def invoker(*caller_args):
                args, scalars = host.split(caller_args)
                words = txn(
                    txn.function_names[0], *[scalars[i] for i in sorted(scalars)]
                )
                bo_instr = xrt.bo(
                    self.device, words.nbytes, xrt.bo.cacheable, self.kernel.group_id(1)
                )
                np.frombuffer(bo_instr.map(), dtype=np.uint32)[:] = words
                bo_instr.sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
                bos = []
                for i, a in enumerate(args):
                    if a.dtype == bfloat16:
                        a = a.view(np.int16)
                    bo = xrt.bo(
                        self.device,
                        a.nbytes,
                        xrt.bo.host_only,
                        self.kernel.group_id(i + 3),
                    )
                    np.frombuffer(bo.map(), dtype=np.uint8)[:] = np.frombuffer(
                        np.ascontiguousarray(a).tobytes(), dtype=np.uint8
                    )
                    bo.sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
                    bos.append(bo)

                def dispatch():
                    _check_run_state(self.kernel(3, bo_instr, len(words), *bos).wait())

                if self.n_perf_iters > 0:
                    for _ in range(self.n_warmup_iters):
                        dispatch()
                    t0 = time.perf_counter()
                    for _ in range(self.n_perf_iters):
                        dispatch()
                    t1 = time.perf_counter()
                    self.last_latency_us = (t1 - t0) / self.n_perf_iters * 1e6
                else:
                    dispatch()
                outputs = []
                for a, bo in zip(args, bos):
                    bo.sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
                    outputs.append(
                        np.frombuffer(bytes(bo.map())[: a.nbytes], dtype=a.dtype)
                    )
                return host.results(caller_args, outputs)

        else:
            # xclbin loading path - original implementation
            if not artifact.insts or not os.path.isfile(artifact.insts):
                raise AirBackendError(
                    f"Cannot load XRTCompileArtifact because {artifact.insts} insts file does not exist"
                )

            self.xclbin = xrt.xclbin(artifact.output_binary)
            self.device.register_xclbin(self.xclbin)
            self.context = xrt.hw_context(self.device, self.xclbin.get_uuid())

            # find and load the kernel
            kernels = self.xclbin.get_kernels()
            try:
                xkernel = [k for k in kernels if artifact.kernel in k.get_name()][0]
            except:
                raise AirBackendError(
                    f"Kernel '{artifact.kernel}' not found in '{artifact.output_binary}'"
                )
            self.kernel = xrt.kernel(self.context, xkernel.get_name())

            # load the instructions as a numpy array
            with open(artifact.insts, "rb") as f:
                instr_data = f.read()
                self.instr_v = np.frombuffer(instr_data, dtype=np.uint32).copy()

            self.bo_instr = xrt.bo(
                self.device,
                len(self.instr_v) * 4,
                xrt.bo.cacheable,
                self.kernel.group_id(1),
            )
            self.bo_instr.write(self.instr_v.tobytes(), 0)

            def invoker(*args):
                # limit arg length to 5
                if len(args) > 5:
                    raise ValueError("Too many arguments")
                sizes_in_bytes = [a.size * a.itemsize for a in args]
                bos = [
                    xrt.bo(
                        self.device, s, xrt.bo.host_only, self.kernel.group_id(i + 3)
                    )
                    for i, s in enumerate(sizes_in_bytes)
                ]

                # Map each host_only BO once and keep the mapped numpy array
                # alive. All host<->device data movement goes through these
                # mapped arrays + bo.sync(); bo.write()/bo.read() are avoided
                # because they misbehave under numpy 2.x with older pyxrt.
                # This mirrors mlir-aie's XRTTensor implementation.
                bo_maps = [
                    np.frombuffer(bos[i].map(), dtype=np.uint8)
                    for i in range(len(args))
                ]

                self.bo_instr.sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
                for i, a in enumerate(args):
                    if a.dtype == bfloat16:
                        # store bfloat16 in binary as int16
                        a = a.view(np.int16)
                    bo_maps[i][: sizes_in_bytes[i]] = np.frombuffer(
                        np.ascontiguousarray(a).tobytes(), dtype=np.uint8
                    )
                    bos[i].sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)

                if self.n_perf_iters > 0:
                    # Time only the kernel invocation + wait, averaged over
                    # n_perf_iters after n_warmup_iters warmup runs (buffer sync
                    # excluded — matches the C++ test-harness timing range).
                    for _ in range(self.n_warmup_iters):
                        _check_run_state(
                            self.kernel(
                                3, self.bo_instr, len(self.instr_v), *bos
                            ).wait()
                        )
                    t0 = time.perf_counter()
                    for _ in range(self.n_perf_iters):
                        _check_run_state(
                            self.kernel(
                                3, self.bo_instr, len(self.instr_v), *bos
                            ).wait()
                        )
                    t1 = time.perf_counter()
                    self.last_latency_us = (t1 - t0) / self.n_perf_iters * 1e6
                else:
                    h = self.kernel(3, self.bo_instr, len(self.instr_v), *bos)
                    _check_run_state(h.wait())

                for i in range(len(args)):
                    bos[i].sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
                return tuple(
                    [
                        np.frombuffer(bo_maps[i].tobytes(), dtype=args[i].dtype)
                        for i in range(len(args))
                    ]
                )

        self.currently_loaded = True
        return invoker

    def compile_and_load(self, module):
        """
        Compile and load a module in one step.

        Args:
            air_module: The MLIR module consisting of funcs in the AIR dialect.

        Returns: A callable that can be used to invoke the loaded module.
            The callable takes a list of numpy arrays. Each numpy array is
            assumed to be an input/output tensor. The callable also returns a
            list of numpy arrays, one for each tensor.
        """
        c = self.compile(module)
        return self.load(c)

    def unload(self):
        """Unload any loaded module and shutdown the air runtime."""
        # Release in reverse dependency order: every BO is allocated against
        # the device, so dropping the device first leaves bo_instr holding a
        # dangling handle. Linux XRT tolerates that; Windows XRT faults.
        # A borrowed device is dereferenced here, never closed: its owner
        # keeps it, and with it any BO allocated against it. borrowed_device
        # itself survives because load() may run again, and clearing it would
        # quietly open a private device the second time.
        self.bo_instr = None
        self.instr_v = None
        self.kernel = None
        self.context = None
        self.xclbin = None
        self.elf = None
        self.device = None
        self.currently_loaded = False

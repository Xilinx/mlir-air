# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Kernel compilation cache, profiling, and air_project utilities."""

import contextlib
import hashlib
import json
import os
import shutil
import threading
import time
import weakref
from collections import OrderedDict
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16


import types

import sys

# programming_examples/ is published as the air_examples package rather than put
# on sys.path: every directory under it would otherwise become a top-level
# module name and shadow any installed package that shares it.
sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(Path(__file__).resolve().parents[3])
]


def _wait_for_run(run, xrt, poll_s=50e-6):
    """Wait for an ELF run by polling its state every `poll_s`: a host blocked in
    run.wait2() can wake a good part of a millisecond after the run ends, a poll
    within about one interval. A run that ends other than completed raises, as a
    timed-out run would otherwise pass for one."""
    s = xrt.ert_cmd_state
    pending = {
        getattr(s, n)
        for n in (
            "ERT_CMD_STATE_NEW",
            "ERT_CMD_STATE_QUEUED",
            "ERT_CMD_STATE_RUNNING",
            "ERT_CMD_STATE_SUBMITTED",
        )
        if hasattr(s, n)
    }
    state = run.state()
    while state in pending:
        time.sleep(poll_s)
        state = run.state()
    if state != s.ERT_CMD_STATE_COMPLETED:
        raise RuntimeError(f"NPU kernel run did not complete: {state}")


NPU_LOCK = "/tmp/npu.lock"


# this process's threads, one at a time on the device (npu_lock)
_thread_lock = threading.RLock()
# the descriptor of NPU_LOCK this process was last found to hold it through
_held_fd = None


def _held_here(path):
    """Whether this process holds a flock on `path`: one of its descriptors of the file shows the lock in its
    fdinfo (the last one found is checked first)."""
    global _held_fd

    def holds(fd):
        try:
            if os.readlink(f"/proc/self/fd/{fd}") != path:
                return False
            with open(f"/proc/self/fdinfo/{fd}") as f:
                return any(" FLOCK " in line for line in f if line.startswith("lock:"))
        except OSError:
            return False

    if _held_fd is not None and holds(_held_fd):
        return True
    _held_fd = next((fd for fd in os.listdir("/proc/self/fd") if holds(fd)), None)
    return _held_fd is not None


@contextlib.contextmanager
def npu_lock():
    """The device lock (NPU_LOCK), unless this process holds it already: many examples hold it from their first
    context to their last dispatch, and a second lock of the file in the same process would wait for the first
    (flock locks belong to the open file, not to the process)."""
    import filelock

    with (
        _thread_lock
    ):  # the threads of this process one at a time, whoever holds the file
        lock = filelock.FileLock(NPU_LOCK)
        try:
            lock.acquire(timeout=0)
        except filelock.Timeout:
            if _held_here(NPU_LOCK):
                yield
                return
            lock.acquire()
        try:
            yield
        finally:
            lock.release()


def bfp16_sources_digest():
    """A digest of the sources the bfp16 kernels are built from (shared/builders, the bfp16 GEMM's design and
    the microkernel generators, air.generators)."""
    import air.generators
    from air_examples.matrix_multiplication.bfp16_generated_asm import gemm as bg

    llms = Path(__file__).resolve().parents[2]
    h = hashlib.sha256()
    for d in (
        llms / "shared/builders",
        Path(air.generators.__file__).parent,
        Path(bg.__file__).parent,
    ):
        for p in sorted(d.rglob("*")):
            if p.is_file() and p.suffix in (".py", ".cc", ".h", ".s"):
                h.update(p.name.encode() + p.read_bytes())
    return h.hexdigest()


def prepare_air_project():
    """Clean and prepare the air_project/ directory for a fresh compilation.

    aircc defaults to 'air_project/' as its working directory. Sequential
    compilations leave stale artifacts that corrupt subsequent kernels.
    This method wipes the directory, compiles all external C++ kernels from
    source, and copies them to air_project/.
    """
    air_proj = Path("air_project")
    if air_proj.exists():
        shutil.rmtree(air_proj)
    air_proj.mkdir(parents=True, exist_ok=True)

    # Compile external kernels from source (not stale .o copies)
    from air_examples.llms.shared.infra.external_kernels import (
        compile_all_external_kernels,
    )

    compile_all_external_kernels()

    # Copy compiled .o files to air_project/ for aiecc to find. Must include
    # every external symbol referenced by `link_with` in the kernel modules:
    # - attn.o          : flash attention (prefill, when --cpu-attn=False)
    # - attn_npu2.o     : flash attention NPU2 variant alias
    obj_names = [
        "attn.o",
        "attn_npu2.o",
        "attn_decode_npu2.o",
        # external GEMM microkernel variants (prefill o_ffn / rms_gemms_rope):
        # bare mm.o (legacy f32-out / single-variant) + suffixed _m32 (drain,
        # tile_m=32) / _m64 (fused-cast, tile_m=64) so mixed-method ELFs link.
        "mm.o",
        "mm_m32.o",
        "mm_m64.o",
        "scaled_residual.o",
    ]
    for obj_name in obj_names:
        src = Path(obj_name)
        if src.exists():
            shutil.copy2(src, air_proj / obj_name)


class Profiler:
    """Tracks per-kernel and per-layer execution times."""

    def __init__(self, enabled=False):
        self.enabled = enabled
        self.compile_times = {}  # name -> seconds
        self.kernel_times = {}  # NPU XRT call: name -> list of seconds
        self.cpu_times = {}  # CPU op: name -> list of seconds
        self.layer_times = []  # list of (layer_idx, seconds)
        self.kernel_breakdowns = (
            {}
        )  # name -> list of {write_ms, kernel_ms, read_ms, ...}

    def record_compile(self, name, duration):
        if self.enabled:
            self.compile_times[name] = duration

    def record_kernel(self, name, duration):
        if self.enabled:
            self.kernel_times.setdefault(name, []).append(duration)

    def record_cpu(self, name, duration):
        """Record a CPU host-side operation's wall time. Use for things like
        embed lookup, KV-cache extract, CPU attention fallback, final RMSNorm
        — anything that is not an `xrt.run()` but consumes inference wall
        time. Reported in a separate section from NPU XRT calls so the two
        are easy to compare."""
        if self.enabled:
            self.cpu_times.setdefault(name, []).append(duration)

    def record_breakdown(
        self, name, write_ms, kernel_ms, read_ms, n_written, bytes_written, n_readback
    ):
        if self.enabled:
            self.kernel_breakdowns.setdefault(name, []).append(
                {
                    "write_ms": write_ms,
                    "kernel_ms": kernel_ms,
                    "read_ms": read_ms,
                    "n_written": n_written,
                    "bytes_written": bytes_written,
                    "n_readback": n_readback,
                }
            )

    def start_layer(self):
        if self.enabled:
            return time.perf_counter()
        return None

    def end_layer(self, layer_idx, t0):
        if self.enabled and t0 is not None:
            self.layer_times.append((layer_idx, time.perf_counter() - t0))

    def time_cpu(self, name):
        """Context manager: `with prof.time_cpu("embed_lookup"): ...`
        Records the elapsed wall time as a CPU op named `name`. Safe to
        use whether enabled or disabled (zero overhead when disabled)."""
        prof = self

        class _Ctx:
            def __enter__(self_inner):
                self_inner.t0 = time.perf_counter() if prof.enabled else None
                return self_inner

            def __exit__(self_inner, *exc):
                if self_inner.t0 is not None:
                    prof.record_cpu(name, time.perf_counter() - self_inner.t0)
                return False

        return _Ctx()

    def per_token_walls_ms(self, n_layers):
        """Sum every consecutive `n_layers` layer-time entries into one
        per-token wall (in ms). Returns [] if not enabled or no data.
        Used by the dataflow summary to expose decode slowdown trends."""
        if not self.enabled or not self.layer_times:
            return []
        if len(self.layer_times) % n_layers != 0:
            # Shouldn't happen in a clean run; bail rather than mis-bucket.
            return []
        out = []
        for tok_start in range(0, len(self.layer_times), n_layers):
            chunk = self.layer_times[tok_start : tok_start + n_layers]
            out.append(sum(t for _, t in chunk) * 1000.0)
        return out

    def report(self):
        if not self.enabled:
            return

        print(f"\n{'='*60}")
        print("PROFILING REPORT")
        print(f"{'='*60}")

        # Top-level phase summary: total wall time attributed to NPU XRT
        # calls vs CPU host ops vs the layer envelope. Sums won't add up
        # exactly (layer envelope is the wall budget; NPU + CPU are the
        # accounted-for parts inside it; remainder is python scheduling /
        # numpy view setup / loop overhead). Useful as a sanity check.
        if self.kernel_times or self.cpu_times or self.layer_times:
            npu_total_ms = sum(t * 1000 for v in self.kernel_times.values() for t in v)
            cpu_total_ms = sum(t * 1000 for v in self.cpu_times.values() for t in v)
            layer_total_ms = sum(t * 1000 for _, t in self.layer_times)
            npu_count = sum(len(v) for v in self.kernel_times.values())
            cpu_count = sum(len(v) for v in self.cpu_times.values())
            print(f"\n--- Wall-Time Attribution ---")
            if npu_count:
                print(
                    f"  NPU XRT calls         {npu_total_ms:9.2f}ms  ({npu_count} calls)"
                )
            if cpu_count:
                print(
                    f"  CPU host ops          {cpu_total_ms:9.2f}ms  ({cpu_count} calls)"
                )
            if self.layer_times:
                accounted = npu_total_ms + cpu_total_ms
                # CPU ops happen both inside and outside the layer envelope;
                # so layer_total_ms is the inside-layer wall budget, and the
                # remainder vs (NPU+CPU) inside layers is python overhead.
                print(
                    f"  Layer-loop wall       {layer_total_ms:9.2f}ms  "
                    f"({len(self.layer_times)} layer-invocations)"
                )

        if self.compile_times:
            print(f"\n--- Compilation Phase ---")
            total_compile = 0
            for name, t in sorted(self.compile_times.items()):
                print(f"  {name:40s} {t:8.1f}s")
                total_compile += t
            print(
                f"  {'Total compilation':40s} {total_compile:8.1f}s ({len(self.compile_times)} kernels)"
            )

        if self.layer_times:
            # Group by layer_idx. Prefill: each idx appears once -> one row per
            # layer. Decode: each idx appears once per token -> aggregate with
            # avg / min / max / count.
            from collections import defaultdict

            grouped = defaultdict(list)
            for idx, t in self.layer_times:
                grouped[idx].append(t * 1000.0)  # ms
            multi_invocation = any(len(v) > 1 for v in grouped.values())
            print(f"\n--- Per-Layer Execution ---")
            if multi_invocation:
                for idx in sorted(grouped):
                    ts = grouped[idx]
                    print(
                        f"  Layer {idx:3d}: avg={sum(ts)/len(ts):7.2f}ms  "
                        f"min={min(ts):7.2f}ms  max={max(ts):7.2f}ms  (x{len(ts)})"
                    )
            else:
                for idx in sorted(grouped):
                    print(f"  Layer {idx:3d}: {grouped[idx][0]:7.2f}ms")
            total_ms = sum(t * 1000.0 for _, t in self.layer_times)
            print(f"  {'Total layer-time':40s} {total_ms:8.2f}ms")

        if self.kernel_times:
            print(f"\n--- NPU XRT Call Breakdown (avg per invocation) ---")
            total_avg = 0
            for name, times in sorted(self.kernel_times.items()):
                times_ms = [t * 1000.0 for t in times]
                avg = sum(times_ms) / len(times_ms)
                total_avg += avg * len(times_ms)
                count = len(times_ms)
                print(
                    f"  {name:40s} avg={avg:7.2f}ms  "
                    f"min={min(times_ms):7.2f}ms  max={max(times_ms):7.2f}ms  (x{count})"
                )
            if self.layer_times:
                n_layers = len(self.layer_times)
                print(f"  {'Total kernel time':40s} {total_avg:8.2f}ms")
                print(
                    f"  {'Avg per layer (kernel time)':40s} {total_avg/n_layers:8.2f}ms"
                )

        if self.cpu_times:
            print(f"\n--- CPU Op Breakdown (avg per invocation) ---")
            total_cpu_ms = 0
            for name, times in sorted(self.cpu_times.items()):
                times_ms = [t * 1000.0 for t in times]
                avg = sum(times_ms) / len(times_ms)
                total_cpu_ms += avg * len(times_ms)
                count = len(times_ms)
                print(
                    f"  {name:40s} avg={avg:7.2f}ms  "
                    f"min={min(times_ms):7.2f}ms  max={max(times_ms):7.2f}ms  (x{count})"
                )
            print(f"  {'Total CPU op time':40s} {total_cpu_ms:8.2f}ms")

        if self.kernel_breakdowns:
            print(f"\n--- Fine-Grained NPU Breakdown (avg per invocation) ---")
            print(
                f"  Three-segment timing of each XRT call:\n"
                f"    BO Write = host→DDR memcpy of dynamic inputs (weights\n"
                f"               pre-loaded once via static_input_indices)\n"
                f"    NPU Run  = xrt.run.start() + wait() — actual NPU exec\n"
                f"    BO Read  = numpy view construction (zero-copy, ~0)"
            )
            print(
                f"  {'Kernel':20s} {'BO Write':>10s} {'NPU Run':>10s} {'BO Read':>10s} {'Total':>10s}  {'Written':>8s} {'Read':>6s}"
            )
            print(f"  {'─'*20} {'─'*10} {'─'*10} {'─'*10} {'─'*10}  {'─'*8} {'─'*6}")
            total_write = total_kernel = total_read = 0
            for name in sorted(self.kernel_breakdowns.keys()):
                entries = self.kernel_breakdowns[name]
                n = len(entries)
                avg_w = sum(e["write_ms"] for e in entries) / n
                avg_k = sum(e["kernel_ms"] for e in entries) / n
                avg_r = sum(e["read_ms"] for e in entries) / n
                avg_total = avg_w + avg_k + avg_r
                avg_bytes = sum(e["bytes_written"] for e in entries) / n
                avg_nw = sum(e["n_written"] for e in entries) / n
                avg_nr = sum(e["n_readback"] for e in entries) / n
                total_write += avg_w * n
                total_kernel += avg_k * n
                total_read += avg_r * n
                mb = avg_bytes / 1024 / 1024
                print(
                    f"  {name:20s} {avg_w:8.2f}ms {avg_k:8.2f}ms {avg_r:8.2f}ms {avg_total:8.2f}ms"
                    f"  {mb:6.1f}MB {avg_nr:4.0f}bo  (x{n})"
                )
            grand_total = total_write + total_kernel + total_read
            print(f"  {'─'*20} {'─'*10} {'─'*10} {'─'*10} {'─'*10}")
            print(
                f"  {'TOTAL':20s} {total_write:8.1f}ms {total_kernel:8.1f}ms {total_read:8.1f}ms {grand_total:8.1f}ms"
            )
            if grand_total > 0:
                print(
                    f"  {'%':20s} {total_write/grand_total*100:7.0f}%  {total_kernel/grand_total*100:7.0f}%  {total_read/grand_total*100:7.0f}%"
                )


class KernelCache:
    """Pre-compiles unique kernel binaries and caches them for reuse.

    The key insight: XRTCompileArtifact is a simple dataclass with
    (output_binary, kernel, insts) paths. backend.load(artifact) reads from
    these paths -- no compilation context needed. So we compile each unique
    kernel once, save the binary to a cache directory, and construct artifacts
    from saved paths at runtime.
    """

    # Manifest file stores artifact metadata for --run-only mode
    MANIFEST_FILE = "manifest.json"

    # (cache uid, kernel name) -> (weakref to cache, kernel name),
    # least-recently-used first. Shared across caches because a hardware
    # context is a device-wide resource: a process holding a prefill and a
    # decode cache must be able to evict from either. Weak so a discarded
    # cache, and its buffers, are not pinned here.
    _contexts = OrderedDict()
    _next_uid = 0
    # With max_contexts=0 a miss at the device limit fails a load before it
    # evicts, so print the note explaining the evictions once per process.
    _reported_load_failure = False

    def __init__(self, cache_dir=None, verbose=False, profiler=None, max_contexts=None):
        if cache_dir is None:
            cache_dir = Path(__file__).resolve().parent / "kernel_cache"
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.verbose = verbose
        self.profiler = profiler or Profiler()
        self.artifacts = {}  # name -> XRTCompileArtifact
        # name -> backend, holding one hardware context each. A device
        # allows only a few, so a model with more kernels than that cannot
        # hold them all; _contexts orders them for eviction.
        self._loaded = {}
        self._uid = KernelCache._next_uid
        KernelCache._next_uid += 1
        if max_contexts is None:
            env = os.environ.get("AIR_MAX_HW_CONTEXTS", "").strip()
            try:
                max_contexts = int(env) if env else 0
            except ValueError:
                raise ValueError(
                    f"AIR_MAX_HW_CONTEXTS must be a non-negative integer, got {env!r}"
                ) from None
        if not isinstance(max_contexts, int) or max_contexts < 0:
            raise ValueError(
                f"max_contexts must be a non-negative integer, got {max_contexts!r}"
            )
        # 0 lets the device decide: hold contexts until one fails to open,
        # then evict. A positive value caps them up front, for a device that
        # signals exhaustion some way other than by raising.
        self.max_contexts = max_contexts
        self._cached_bos = {}  # name -> list of xrt.bo for BO reuse
        # Pool of BOs shared across bo_keys (see shared_nonstatic in
        # load_and_run). Keyed by (name, arg_index, size_bytes) so every
        # per-layer bo_key of a kernel reuses ONE transient buffer instead of
        # allocating its own — collapses the prefill activation-scratch
        # footprint from N_layers copies to 1.
        self._shared_bos = {}

    def _log(self, msg):
        if self.verbose:
            print(f"  [KernelCache] {msg}")

    def drop_bos(self, pred):
        """Free the cached BO sets whose bo_key satisfies pred(bo_key), for
        buffers that will not be reused (a later call rebuilds them)."""
        for key in [k for k in self._cached_bos if pred(k)]:
            del self._cached_bos[key]

    def close(self):
        """Release this cache's buffers and contexts, retaining compiled artifacts."""
        self._cached_bos.clear()
        self._shared_bos.clear()
        self.unload()

    def adopt(self, name, device, kernel):
        """Run kernel `name` as `kernel`, an ELF kernel of a hardware context the caller holds (an ELF of several
        designs), instead of loading its cached ELF: load_and_run then allocates and reuses its buffers as for a loaded
        kernel, and the caller's context is the only one open. unload() drops it."""
        import types

        self._loaded[name] = types.SimpleNamespace(
            device=device,
            kernel=kernel,
            bo_instr=None,
            instr_v=None,
            unload=lambda: None,
        )

    def unload(self):
        """Release this cache's hardware contexts; its buffers stay, and its next call of a kernel reloads it
        without rewriting the kernel's static inputs."""
        for name, backend in list(self._loaded.items()):
            backend.unload()
            KernelCache._contexts.pop((self._uid, name), None)
        self._loaded.clear()

    def _toolchain_id(self):
        """Identity of the toolchain that produced the cached ELFs.

        Entries are keyed on kernel name alone, so without this a cache built by
        a different mlir-air or Peano is served silently -- the failure mode is a
        run that "passes" on binaries nobody rebuilt.
        """
        ids = {}
        for dist in ("llvm-aie", "mlir_aie"):
            try:
                from importlib.metadata import version

                ids[dist] = version(dist)
            except Exception:
                ids[dist] = "?"
        # Peano and mlir-air are routinely used from a path rather than a wheel
        # (local builds, extracted nightlies), where the dist version says
        # nothing. Stamp the binaries themselves. An unset root is "unset", not a
        # relative "bin/clang" -- that would stat whatever sits under the caller's
        # cwd and make the fingerprint depend on where the run started.
        for key, root_var, rel in (
            ("peano_clang", "PEANO_INSTALL_DIR", "bin/clang"),
            ("aie_opt", "MLIR_AIE_INSTALL_DIR", "bin/aie-opt"),
        ):
            root = os.environ.get(root_var, "")
            if not root:
                ids[key] = "unset"
                continue
            try:
                st = (Path(root) / rel).stat()
                ids[key] = f"{st.st_size}:{int(st.st_mtime)}"
            except OSError:
                ids[key] = "missing"
        # `air` is a namespace package, so __file__ is None -- go through
        # __path__. The compiled extension is what the passes live in, and it is
        # the piece that moves on an mlir-air rebuild.
        try:
            import air

            roots = [Path(p) / "_mlir_libs" for p in air.__path__]
            libs = sorted(lib for r in roots for lib in r.glob("_air*.so"))
            if not libs:
                raise FileNotFoundError("no _air*.so under air/_mlir_libs")
            # One stat per file: two calls could straddle a rebuild and pair a
            # stale size with a fresh mtime, giving a stamp that matches neither.
            stamps = []
            for lib in libs:
                st = lib.stat()
                stamps.append(f"{lib.name}:{st.st_size}:{int(st.st_mtime)}")
            ids["air_lib"] = ";".join(stamps)
        except Exception as e:
            ids["air_lib"] = f"?({type(e).__name__})"
        # The kernel registry picks each kernel's method and tiles, and with them
        # the objects an ELF links and the args it takes.
        registry = Path(__file__).resolve().parents[3] / "kernel_registry" / "details"
        digest = hashlib.sha256()
        for f in sorted(registry.glob("*.json")):
            digest.update(f.name.encode())
            digest.update(f.read_bytes())
        ids["kernel_registry"] = digest.hexdigest()[:16]
        # The bfp16 kernels' builders and generator lay out the args the host packs (flash attention's q head
        # order, for one): an ELF of other sources takes them in another layout without failing.
        try:
            ids["bfp16_sources"] = bfp16_sources_digest()[:16]
        except Exception as e:
            ids["bfp16_sources"] = f"?({type(e).__name__})"
        return ids

    def _save_manifest(self):
        """Save artifact metadata so --run-only can reconstruct artifacts."""
        entries = {}
        for name, art in self.artifacts.items():
            entries[name] = {
                "output_binary": str(art.output_binary),
                "kernel": art.kernel,
                "insts": str(art.insts) if art.insts else None,
            }
        manifest = {"_toolchain": self._toolchain_id(), "entries": entries}
        manifest_path = self.cache_dir / self.MANIFEST_FILE
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)
        self._log(f"Saved manifest with {len(entries)} entries")

    def load_manifest(self):
        """Load artifact metadata from a previous compilation.

        Returns True if manifest was loaded successfully, False otherwise.
        """
        from air.backend.xrt import XRTCompileArtifact

        manifest_path = self.cache_dir / self.MANIFEST_FILE
        if not manifest_path.exists():
            return False

        with open(manifest_path) as f:
            manifest = json.load(f)

        # A pre-_toolchain manifest cannot be shown to match, so treat it as cold
        # rather than trusting it.
        if manifest.get("_toolchain") != self._toolchain_id():
            print(
                "  [KernelCache] toolchain or kernel registry changed since this cache "
                "was built; "
                "recompiling (delete the cache dir to silence this)"
            )
            return False

        for name, info in manifest["entries"].items():
            binary_path = info["output_binary"]
            if not Path(binary_path).exists():
                print(f"  WARNING: cached binary not found: {binary_path}")
                return False
            self.artifacts[name] = XRTCompileArtifact(
                binary_path, info["kernel"], info["insts"]
            )

        self._log(f"Loaded manifest with {len(self.artifacts)} entries")
        return True

    def compile_and_cache(
        self, name, mlir_module, backend_kwargs, output_binary_name="air"
    ):
        """Compile kernel and save binary to cache.

        Args:
            name: Unique name for this kernel config
            mlir_module: MLIR module to compile
            backend_kwargs: Dict of kwargs for XRTBackend constructor
            output_binary_name: Base name for output binary
        """
        from air.backend.xrt import XRTBackend

        self._log(f"Compiling {name}...")
        prepare_air_project()
        backend = XRTBackend(**backend_kwargs)

        t0 = time.time()
        artifact = backend.compile(mlir_module, output_binary_name=output_binary_name)
        compile_time = time.time() - t0
        self.profiler.record_compile(name, compile_time)

        # Copy binary to cache with unique name
        src_binary = Path(artifact.output_binary)
        ext = src_binary.suffix  # .xclbin, .elf, or .txn
        cached_binary = self.cache_dir / f"{name}{ext}"
        shutil.copy2(src_binary, cached_binary)

        # Copy instructions file if present (xclbin mode)
        cached_insts = None
        if artifact.insts and Path(artifact.insts).exists():
            cached_insts = str(self.cache_dir / f"{name}.insts.bin")
            shutil.copy2(artifact.insts, cached_insts)

        from air.backend.xrt import XRTCompileArtifact

        self.artifacts[name] = XRTCompileArtifact(
            str(cached_binary), artifact.kernel, cached_insts
        )
        backend.unload()

        print(f"  Compiled {name}: {compile_time:.1f}s -> {cached_binary.name}")

    @classmethod
    def _release_lru_context(cls):
        """Unload the least-recently-used kernel in the process.

        True if a context was released, False if there was nothing to release.
        Buffers in _cached_bos belong to the shared device rather than to the
        context, so they outlive this call and the kernel reloads without
        rewriting its weights.

        Only safe because load_and_run re-reads backend.kernel per call:
        unload() sets that attribute to None, so nothing may hold the backend,
        or the invoker XRTBackend.load() returned, across a call that can
        evict.
        """
        freed = False
        while cls._contexts:
            ref, name = cls._contexts.popitem(last=False)[1]
            cache = ref()
            if cache is None:
                # Reached only if the weakref callback in _load_backend has
                # not run yet. The collected cache took its backends with it,
                # so this counts as room freed.
                freed = True
                continue
            backend = cache._loaded.pop(name, None)
            if backend is None:
                continue
            backend.unload()
            cache._log(f"Unloaded {name} to free a hardware context")
            return True
        return freed

    def _load_backend(self, name, backend_kwargs):
        """Open a hardware context for `name`, evicting others if need be."""
        import pyxrt as xrt
        from air.backend.xrt import XRTBackend, get_shared_device

        artifact = self.artifacts[name]
        kwargs = dict(backend_kwargs)
        if "device" not in kwargs:
            kwargs["device"] = get_shared_device()
        while self.max_contexts and len(KernelCache._contexts) >= self.max_contexts:
            if not self._release_lru_context():
                break
        while True:
            backend = XRTBackend(**kwargs)
            try:
                # Lock path note: this is intentionally distinct from the
                # /tmp/mlir-air-npu.lock file used by the project's outer
                # `flock` convention. Both layers use BSD flock(2), so on the
                # same inode the inner Python lock would self-deadlock against
                # an outer `flock /tmp/mlir-air-npu.lock make run`. Keep them
                # on separate files so the layers compose cleanly.
                with npu_lock():
                    backend.load(artifact)
                    # Synced per context, not per bo_key: a reload builds a
                    # fresh instruction BO. None in ELF mode.
                    if backend.bo_instr is not None:
                        backend.bo_instr.sync(
                            xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE
                        )
                break
            except Exception as e:
                # Exhaustion and a broken artifact are indistinguishable
                # here: each driver words exhaustion differently, so matching
                # the text would not port. Evict and retry, and raise once
                # nothing is left. Reported because a broken artifact drains
                # every context on the way to surfacing.
                backend.unload()
                if not KernelCache._contexts:
                    raise
                if not KernelCache._reported_load_failure:
                    # XRTBackend.load() rewrites any ELF-path failure into a
                    # corrupt-binary message, which misdescribes exhaustion.
                    # Unwrap to what the driver said.
                    why = e
                    while why.__cause__ is not None:
                        why = why.__cause__
                    print(
                        f"  [KernelCache] {name} failed to load, evicting to make "
                        f"room (said once per process). Cause: {str(why).strip()}"
                    )
                    KernelCache._reported_load_failure = True
                self._release_lru_context()
        self._loaded[name] = backend
        # Purge on collection, or a stale key inflates len(_contexts), which
        # is what max_contexts caps. The callback binds the key and the map by
        # default argument: binding self would defeat the weakref, and binding
        # KernelCache would break once shutdown rebinds it to None.
        key = (self._uid, name)
        KernelCache._contexts[key] = (
            weakref.ref(
                self, lambda _r, k=key, m=KernelCache._contexts: m.pop(k, None)
            ),
            name,
        )
        self._log(f"Loaded {name} ({len(KernelCache._contexts)} contexts open)")

    def load_and_run(
        self,
        name,
        backend_kwargs,
        *inputs,
        output_indices=None,
        static_input_indices=None,
        intermediate_indices=None,
        bo_key=None,
        shared_nonstatic=False,
        shared_alias=None,
        resident_alias=False,
    ):
        """Load cached kernel and execute with BO reuse.

        Three levels of caching to minimize per-invocation overhead:
        1. XRT context (device, xclbin, kernel) -- cached per kernel name, and
           evicted least-recently-used once the device runs out of contexts
        2. Buffer Objects -- cached per kernel name, reused across calls, and
           unaffected by eviction
        3. Instruction BO sync -- done once per context

        Args:
            name: Kernel name (must have been compiled first)
            backend_kwargs: Dict of kwargs for XRTBackend constructor
            *inputs: numpy arrays to pass to the kernel
            output_indices: Optional list of buffer indices to read back from
                device. If None, only the last buffer is read back (default).
                Use for multi-output kernels (e.g. attn_gemms: [2, 4, 6]).
            static_input_indices: Optional set of buffer indices that are static
                (e.g. weights, LUTs). On the first call for a given bo_key the BO is
                written; on subsequent calls the host->device sync is skipped because
                the kernel reads from the already-resident BO.
            intermediate_indices: Optional set of buffer indices that are
                intermediate (overwritten by kernel). Skips host->device sync.
            bo_key: Optional cache key for BO reuse. Calls sharing a bo_key reuse
                the same xrt.bo objects, which combined with static_input_indices
                enables write-once-read-many for weights. Default uses the kernel
                name (one BO set shared across all calls to that kernel).
            shared_nonstatic: When True, every arg index NOT in
                static_input_indices draws its BO from a process-wide pool
                (self._shared_bos) keyed by (name, arg_index, size) instead of
                the per-bo_key set. Static weight BOs stay per-layer (must
                persist); transient buffers (dynamic inputs, intermediates,
                outputs) are consumed within a single sequential kernel launch,
                so one shared buffer per arg suffices across all layers. Used by
                prefill to avoid holding N_layers copies of the seq_len-sized
                activation scratch.
            shared_alias: Optional {arg_index: pool_name}. Those args draw
                their BO from the process-wide pool under `pool_name` instead of
                the default per-(kernel, arg) key, so a producer's output buffer
                and its consumer's input buffer can be the SAME device buffer.
                Combined with listing the consumer's index in
                intermediate_indices, the value never round-trips through the
                host: the prefill's FFN chain (o_norm -> gate/up -> gelu ->
                down) passes its whole activation this way. Only safe when the
                producer's dispatch is guaranteed to have completed and to have
                written the whole buffer, which sequential load_and_run calls
                are. Aliased pool entries are still keyed by size, so distinct
                names never collide. Raises ValueError on an alias that targets
                a static index, an out-of-range index, or an empty pool name.
                resident_alias: When True, an input that is both aliased and listed
                in intermediate_indices is never written by the host, not even on
                the first call for its bo_key (the default writes every non-static
                input once on the first call). Use it when the producer's output
                is already resident in the pool and the caller only passes a
                size/dtype placeholder, so that first-call write would clobber it.
                CONTRACT/FOOTGUN: returned outputs for shared (non-static) indices
                are zero-copy views into the shared BO and are OVERWRITTEN by the
                next load_and_run call that reuses that arg's shared buffer. Safe
                only for callers that consume each output before the next call
                (the prefill layer loop does). Any caller that PERSISTS outputs
                across calls (e.g. per-layer diagnosis capture) must copy them, or
                must not pass shared_nonstatic=True.

        Returns:
            Tuple of numpy arrays (all kernel outputs). With shared_nonstatic=True
            the non-static entries are views into shared BOs — see the footgun
            note above; copy them if you need to keep them past the next call.
        """
        import pyxrt as xrt

        if name not in self.artifacts:
            raise RuntimeError(
                f"Kernel '{name}' not found in cache. "
                f"Available: {list(self.artifacts.keys())}"
            )

        # Validate shared_alias before touching XRT: these are programming errors,
        # and the static-index case in particular corrupts silently. A static BO is
        # per-bo_key so each layer keeps its own weights, while an alias pools ONE
        # buffer across every bo_key -- aliasing a static index would make every
        # layer read the first layer's weights, with no write to give it away
        # (static writes are skipped after the first call).
        if shared_alias:
            _static = set(static_input_indices or [])
            clash = sorted(set(shared_alias) & _static)
            if clash:
                raise ValueError(
                    f"shared_alias must not target static_input_indices {clash}: "
                    f"static BOs are per-bo_key, aliases are process-wide"
                )
            oob = sorted(i for i in shared_alias if not 0 <= i < len(inputs))
            if oob:
                raise ValueError(
                    f"shared_alias indices {oob} out of range for {len(inputs)} args"
                )
            unnamed = sorted(
                i for i, n in shared_alias.items() if not isinstance(n, str) or not n
            )
            if unnamed:
                raise ValueError(
                    f"shared_alias pool names must be non-empty strings; "
                    f"bad at arg indices {unnamed}"
                )

        # Level 1: Load backend on first call (XRT context reuse)
        if name in self._loaded:
            if (self._uid, name) in KernelCache._contexts:  # not an adopted one
                KernelCache._contexts.move_to_end((self._uid, name))
        else:
            self._load_backend(name, backend_kwargs)

        backend = self._loaded[name]

        # Level 2: Allocate BOs on first call, reuse on subsequent calls
        # bo_key allows separate BO sets for the same kernel (e.g., per-layer weights)
        _bo_key = bo_key if bo_key is not None else name
        sizes_in_bytes = [a.size * a.itemsize for a in inputs]
        is_elf = self.artifacts[name].output_binary.endswith(".elf")
        static_indices = set(static_input_indices or [])
        intermediate_set = set(intermediate_indices or [])

        shared_idx = (
            set(range(len(inputs))) - static_indices if shared_nonstatic else set()
        )
        shared_alias = shared_alias or {}
        shared_idx |= set(shared_alias)

        def _pool_key(i, size):
            alias = shared_alias.get(i)
            return ("__alias__", alias, size) if alias is not None else (name, i, size)

        def _alloc_bo(i, s):
            if is_elf:
                return xrt.ext.bo(backend.device, s)
            return xrt.bo(
                backend.device, s, xrt.bo.host_only, backend.kernel.group_id(i + 3)
            )

        first_call = _bo_key not in self._cached_bos
        if first_call:
            bos = []
            for i, s in enumerate(sizes_in_bytes):
                if i in shared_idx:
                    sk = _pool_key(i, s)
                    bo = self._shared_bos.get(sk)
                    if bo is None:
                        bo = _alloc_bo(i, s)
                        self._shared_bos[sk] = bo
                    bos.append(bo)
                else:
                    bos.append(_alloc_bo(i, s))
            self._cached_bos[_bo_key] = bos
            self._log(f"Allocated {len(bos)} BOs for {_bo_key}")

        # The shared buffers follow this call's sizes, so kernels of different lengths can share a bo_key (its
        # static buffers) while drawing their activations from pools of their own sizes.
        bos = list(self._cached_bos[_bo_key])
        for i in shared_idx:
            sk = _pool_key(i, sizes_in_bytes[i])
            if sk not in self._shared_bos:
                self._shared_bos[sk] = _alloc_bo(i, sizes_in_bytes[i])
            bos[i] = self._shared_bos[sk]

        # Write input data to cached BOs.
        # Static inputs (e.g. weights) are written on first call only,
        # then skipped on subsequent calls since BO data is unchanged.
        t0 = time.time()
        with npu_lock():
            # Phase 1: Write inputs using bo.map() (zero-copy into BO memory)
            t_write = time.perf_counter()
            n_written = 0
            bytes_written = 0
            for i, a in enumerate(inputs):
                if i in static_indices and not first_call:
                    continue  # Already written on first call
                if i in intermediate_set and (
                    not first_call or (resident_alias and i in shared_alias)
                ):
                    # Intermediate buffer, kernel overwrites it. With resident_alias an
                    # aliased intermediate input is also already resident (the producer
                    # wrote the shared BO), and writing the caller's placeholder on the
                    # first call would clobber it.
                    continue
                if a.dtype == bfloat16:
                    a = a.view(np.int16)
                mv = bos[i].map()
                src = np.frombuffer(a, dtype=np.uint8)
                dst = np.frombuffer(mv, dtype=np.uint8, count=len(src))
                np.copyto(dst, src, casting="no")
                bos[i].sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
                n_written += 1
                bytes_written += len(src)
            t_write_ms = (time.perf_counter() - t_write) * 1000

            # Phase 2: Launch kernel
            t_kernel = time.perf_counter()
            if is_elf:
                run = xrt.run(backend.kernel)
                for i, bo in enumerate(bos):
                    run.set_arg(i, bo)
                run.start()
                _wait_for_run(run, xrt)
            else:
                h = backend.kernel(3, backend.bo_instr, len(backend.instr_v), *bos)
                h.wait()
            t_kernel_ms = (time.perf_counter() - t_kernel) * 1000

            # Phase 3: Read back output buffers using bo.map() (zero-copy view).
            t_read = time.perf_counter()
            if output_indices is None:
                readback_set = {len(inputs) - 1}
            else:
                readback_set = set(output_indices)
            for idx in readback_set:
                bos[idx].sync(xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
            results = tuple(
                (
                    np.frombuffer(
                        bos[i].map(),
                        dtype=inputs[i].dtype,
                        count=inputs[i].size,
                    )  # Zero-copy view into BO memory (like IRON's read_buffer)
                    if i in readback_set
                    else np.empty(0, dtype=inputs[i].dtype)
                )
                for i, s in enumerate(sizes_in_bytes)
            )
            t_read_ms = (time.perf_counter() - t_read) * 1000

        duration = time.time() - t0
        self.profiler.record_kernel(name, duration)
        self.profiler.record_breakdown(
            name,
            t_write_ms,
            t_kernel_ms,
            t_read_ms,
            n_written,
            bytes_written,
            len(readback_set),
        )
        return results

    def alloc_bos(self, name, backend_kwargs, *inputs, bo_key=None):
        """Allocate (without dispatching) the BOs `load_and_run`'s first call
        for `bo_key` would allocate, sized from `inputs`. For a caller that
        needs to patch a BO -- e.g. alias one kernel's input onto another
        kernel's output buffer -- before the first real dispatch, so that
        dispatch runs the intended computation instead of a throwaway one
        used only to populate the cache. A no-op if `bo_key` is already
        cached.
        """
        import pyxrt as xrt

        if name not in self.artifacts:
            raise RuntimeError(
                f"Kernel '{name}' not found in cache. "
                f"Available: {list(self.artifacts.keys())}"
            )
        if name in self._loaded:
            if (self._uid, name) in KernelCache._contexts:  # not an adopted one
                KernelCache._contexts.move_to_end((self._uid, name))
        else:
            self._load_backend(name, backend_kwargs)
        backend = self._loaded[name]
        _bo_key = bo_key if bo_key is not None else name
        if _bo_key in self._cached_bos:
            return self._cached_bos[_bo_key]
        is_elf = self.artifacts[name].output_binary.endswith(".elf")

        def _alloc_bo(i, s):
            if is_elf:
                return xrt.ext.bo(backend.device, s)
            return xrt.bo(
                backend.device, s, xrt.bo.host_only, backend.kernel.group_id(i + 3)
            )

        bos = [_alloc_bo(i, a.size * a.itemsize) for i, a in enumerate(inputs)]
        self._cached_bos[_bo_key] = bos
        self._log(f"Allocated {len(bos)} BOs for {_bo_key}")
        return bos

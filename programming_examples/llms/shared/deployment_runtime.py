# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Load compiled prefill caches and BF16 arrays for affine-Q4 sessions."""

import json
from pathlib import Path
import numpy as np
from ml_dtypes import bfloat16


def read_bf16(path):
    return np.load(path, mmap_mode="r", allow_pickle=False).view(bfloat16)


def load_cache(path, *, resident=False):
    from .infra.cache import KernelCache
    from air.backend.xrt import XRTCompileArtifact

    class PrefillCache(KernelCache):
        def load_and_run(self, name, backend_kwargs, *inputs, **kwargs):
            if resident:
                aliases = {
                    "rms_gemms_rope": {0: "hidden", 8: "v", 11: "q", 12: "k"},
                    "flash_attn": {0: "q", 1: "k", 2: "v", 3: "attention"},
                    "o_ffn": {0: "attention", 3: "hidden", 14: "hidden"},
                }
                if name in aliases:
                    inter = set(kwargs.get("intermediate_indices") or ())
                    if name == "rms_gemms_rope":
                        # Only layer zero receives new request embeddings from
                        # the host. Every later input is the preceding FFN output.
                        if kwargs.get("bo_key") != "rms_gemms_rope_L0":
                            inter.add(0)
                    elif name == "flash_attn":
                        inter.update((0, 1, 2, 3))
                    else:
                        inter.update((0, 3, 14))
                    kwargs.update(
                        shared_alias=aliases[name],
                        intermediate_indices=inter,
                        shared_nonstatic=True,
                    )
            return super().load_and_run(name, backend_kwargs, *inputs, **kwargs)

    cache = PrefillCache(cache_dir=str(path))
    info = json.loads((path / cache.MANIFEST_FILE).read_text())
    if info["_toolchain"] != cache._toolchain_id():
        raise RuntimeError(f"build toolchain changed: {path}")
    for name, entry in info["entries"].items():
        binary = path / Path(entry["output_binary"]).name
        insts = path / Path(entry["insts"]).name if entry["insts"] else None
        if not binary.is_file():
            raise FileNotFoundError(binary)
        if insts is not None and not insts.is_file():
            raise FileNotFoundError(insts)
        kernel = entry["kernel"]
        if kernel == "MLIR_AIE" and binary.suffix == ".elf":
            # Legacy manifests did not store the outer runtime symbol.
            import re

            (symbol,) = re.findall(
                r"func\.func @(\w+)\(", (path.parent / f"{name}.mlir").read_text()
            )
            kernel = "main:" + symbol
        cache.artifacts[name] = XRTCompileArtifact(
            str(binary), kernel, str(insts) if insts else None
        )
    return cache


def fused_prefill_model(model):
    """Whether `model` prefills on the shared fused prefill (fused_prefill/affine.py)."""
    from .deployment import spec

    return spec(model).get("prefill") == "fused"


def _fused_prefill_key(model):
    """Identity of a fused prefill build: its sources, model shape and toolchain."""
    import hashlib
    import os

    from .fused_prefill.models import MODELS

    here = Path(__file__).resolve().parent / "fused_prefill"
    ex = here.parents[2]
    mm = ex / "matrix_multiplication/bf16_in_fp32_out/mm_aie2p.cc"
    # the bfp16 layer kernel's and the run-time shape GEMM prefill's builders
    # and kernel generators
    deps = [
        ex / "llms/shared/builders",
        ex / "matrix_multiplication/bfp16_generated_asm",
        ex / "matrix_multiplication/bfp16_runtime_shape",
    ]
    h = hashlib.sha256(repr(MODELS[model]).encode())
    files = sorted(here.rglob("*")) + [mm]
    files += [p for d in deps for p in sorted(d.rglob("*"))]
    for p in files:
        if p.is_file() and p.suffix in (".py", ".cc", ".c", ".h"):
            h.update(str(p.relative_to(here.parents[2])).encode() + p.read_bytes())
    import air.generators

    gen = Path(air.generators.__file__).resolve().parent
    for p in sorted(gen.rglob("*.py")):
        h.update(str(p.relative_to(gen)).encode() + p.read_bytes())
    # The toolchain by identity, not location: an in-place rebuild or upgrade
    # changes the key.
    import importlib.metadata
    import shutil

    import air

    for dist in ("mlir_aie", "llvm-aie"):
        try:
            h.update(f"{dist}={importlib.metadata.version(dist)}".encode())
        except importlib.metadata.PackageNotFoundError:
            h.update(f"{dist}=none".encode())
    tools = [shutil.which("aircc"), shutil.which("aiecc.py")]
    peano = os.environ.get("PEANO_INSTALL_DIR", "")
    if peano:
        tools += [Path(peano) / "bin" / name for name in ("clang", "llc", "opt")]
    tools += sorted(Path(air.__path__[0]).resolve().rglob("*.so"))
    for t in tools:
        if t and Path(t).is_file():
            st = Path(t).resolve().stat()
            h.update(f"{Path(t).resolve()}:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()


def build_fused_prefill(model, out, jobs=4):
    """Build `model`'s fused prefill into `out` once: an existing build of the
    same sources, shape and toolchain is kept."""
    from .decode_build import run
    from .deployment import save_json

    out = Path(out).resolve()
    key = _fused_prefill_key(model)
    stamp = out / "build.json"
    if (out / "manifest.json").is_file() and stamp.is_file():
        if json.loads(stamp.read_text()).get("key") == key:
            print(f"fused prefill up to date: {out}", flush=True)
            return
    out.mkdir(parents=True, exist_ok=True)
    stamp.unlink(missing_ok=True)
    main = Path(__file__).resolve().parent / "fused_prefill/dense_main.py"
    record = run(
        ["python3", main, "build", model, out, "-j", str(jobs)],
        out,
        out / "build.log",
    )
    save_json(stamp, dict(key=key, build=record))


class RegionKV:
    """The KV cache of a fused decode (DecodeInstsGen's layout): one host-only
    buffer, bos[4], of `layers` layers, each 2 * NGRP regions (K's column
    groups, then V's) of [capacity][REGION_W] bf16. A subclass sets layers and
    has fd, capacity, bos and the sync directions to / fr."""

    layers = 0

    def seed_kv(self, keys, values, length):
        """keys / values [layers, rows, kv_dim] (rows [0, length) taken)."""
        fd = self.fd
        rw, ng = fd.REGION_W, fd.NGRP
        stride = self.capacity * rw
        kv = np.zeros((self.layers, self.capacity * fd.KVSZ_TOK), bfloat16)
        for layer in range(self.layers):
            for group in range(ng):
                kv[layer, group * stride : group * stride + length * rw] = keys[
                    layer, :length, group * rw : (group + 1) * rw
                ].ravel()
                kv[
                    layer, (ng + group) * stride : (ng + group) * stride + length * rw
                ] = values[layer, :length, group * rw : (group + 1) * rw].ravel()
        self.bos[4].write(kv.view(np.int16).ravel(), 0)
        self.bos[4].sync(self.to)

    def kv_rows(self, r0, r1):
        """Every layer's K and V rows [r0, r1) as [r1 - r0, kv_dim] bf16
        (seed_kv's keys / values layout)."""
        ng, rw = self.fd.NGRP, self.fd.REGION_W
        # only the rows asked for: one range per layer and region
        for region in range(self.layers * 2 * ng):
            start = (region * self.capacity + r0) * rw * 2
            self.bos[4].sync(self.fr, (r1 - r0) * rw * 2, start)
        kv = np.frombuffer(
            self.bos[4].map(),
            dtype=bfloat16,
            count=self.layers * self.capacity * self.fd.KVSZ_TOK,
        ).reshape(self.layers, 2 * ng, self.capacity, rw)
        keys = [
            kv[layer, :ng, r0:r1].transpose(1, 0, 2).reshape(r1 - r0, -1).copy()
            for layer in range(self.layers)
        ]
        values = [
            kv[layer, ng:, r0:r1].transpose(1, 0, 2).reshape(r1 - r0, -1).copy()
            for layer in range(self.layers)
        ]
        return keys, values


class _ChunkRows:
    """[layers, rows, cols] of per-layer lists of row chunks, as seed_kv
    indexes it: [layer, :n, c0:c1] copies only that column block."""

    def __init__(self, chunks):
        self.chunks = chunks

    def __getitem__(self, key):
        layer, rows, cols = key
        return np.concatenate([c[:, cols] for c in self.chunks[layer]])[rows]


class FusedPrefillSession:
    """The prefill of an affine-Q4 session on the shared fused prefill. The
    session provides self.decode (seed_kv), self.capacity, self.vocab and
    decode_logits(token, pos), and calls open_prefill() while loading.

    A prompt that begins with the tokens whose keys and values the decode
    holds (the last prompt, then the tokens decoded after it) continues that
    context when the prefill can (its `continues_from`): it runs from the rows it
    still has, taking the decoded tokens' keys and values from the decode
    (the prefill's import_kv, the decode's kv_rows) rather than computing
    them again."""

    def open_prefill(self, model, directory, q4_root):
        from .fused_prefill import dense

        self.prefiller = dense.load(model, directory, q4_root, context=self.capacity)
        # one position stays free for the first decode step
        self.max_prompt = min(self.prefiller.max_len, self.capacity - 1)
        self.prefill_dispatches = 0
        self._pending_kv = None
        self.position = None
        # the tokens of the decode's KV rows, in order
        self.context = []

    def _ids(self, prompt_ids, limit):
        ids = np.asarray(prompt_ids, dtype=np.int64)
        if (
            ids.ndim != 1
            or not 0 < len(ids) <= limit
            or np.any((ids < 0) | (ids >= self.vocab))
        ):
            raise ValueError(f"expected 1 to {limit} token IDs below {self.vocab}")
        return ids.tolist()

    def prefill(self, prompt_ids):
        """Last-row logits of the prompt; its KV rows go to the decode in
        finish_prefill(), after the first token is chosen."""
        if self.closed:
            raise RuntimeError("session is closed")
        ids = self._ids(prompt_ids, self.max_prompt)
        self.position = None
        self.request_number += 1
        past = self._past(ids)
        # the decode's rows past the prefill's own (the decoded tokens) go to
        # the prefill instead of running again
        take = getattr(self.prefiller, "import_kv", None)
        if past and take and self._pending_kv is None:
            take(ids[:past], self.decode.kv_rows)
        if past:
            logits = self.prefiller.prefill(ids, past=past)
        else:
            logits = self.prefiller.prefill(ids)
        self.prefill_dispatches += 1
        self.context = list(ids)
        # the prefiller keeps this prompt's KV rows until its next prefill
        self._pending_kv = len(ids)
        self.position = len(ids)
        return np.asarray(logits, np.float32)

    def _past(self, ids):
        """The leading tokens of ids the context already holds (at least the
        last one is prefilled), or 0 when the prefill cannot continue from
        them (its continues_from)."""
        resume = getattr(self.prefiller, "continues_from", None)
        if resume is None:
            return 0
        n = 0
        for a, b in zip(ids[:-1], self.context):
            if a != b:
                break
            n += 1
        return resume(ids, n)

    def decode_step(self, input_token, current_pos):
        """The logits after input_token at current_pos, the next position of
        the active request."""
        self.finish_prefill()
        if self.closed or self.position is None or current_pos != self.position:
            raise ValueError("decode position does not match active request")
        if not 0 <= input_token < self.vocab or not 0 <= current_pos < self.capacity:
            raise ValueError("decode token/position out of bounds")
        logits = self.decode_logits(input_token, current_pos)
        self.position += 1
        self.context.append(int(input_token))
        return logits

    def prefill_logits(self, prompt_ids, logits_from):
        """[n - logits_from, vocab] logits of the prompt's rows from logits_from
        on. No decode follows."""
        if self.closed:
            raise RuntimeError("session is closed")
        ids = self._ids(prompt_ids, self.prefiller.max_len)
        self.position = None
        self._pending_kv = None
        self.context = []
        rows = self.prefiller.prefill(ids, logits_from=int(logits_from))
        self.prefill_dispatches += 1
        return np.asarray(rows, np.float32)

    def finish_prefill(self):
        """The physical KV handoff, after the first-token boundary."""
        if self._pending_kv is not None:
            if self.record_state:
                keys, values = self.prefiller.kv_bf16()
                self.last_prefill_keys, self.last_prefill_values = keys, values
            else:
                kv = self.prefiller.kv
                keys, values = (_ChunkRows([a[i] for a in kv]) for i in range(2))
            self.decode.seed_kv(keys, values, self._pending_kv)
            self._pending_kv = None

    def prefill_identity(self, directory):
        from .deployment import file_hash

        directory = Path(directory)
        return {
            f"fused_prefill/{p.relative_to(directory)}": {
                "path": str(p.resolve()),
                "sha256": file_hash(p),
            }
            # with the bfp16 layer kernels prompts of up to 2048 tokens run on (fused_prefill/layer.py) and the run-time
            # shape GEMM prefill's builds (fused_prefill/rt_dense.py)
            for pattern in (
                "*.xclbin",
                "*.txn.h",
                "*.o",
                "*.so",
                "manifest.json",
                "layer_bfp16/*.elf",
                "layer_bfp16/manifest.json",
                "rt/rt_dense.json",
                "rt/*.so",
                "rt/gemm/*.xclbin",
                "rt/gemm/*.txn.h",
                "rt/gemm/*.kernels.json",
                "rt/fa/*.elf",
                "rt/fa/*.kernel",
                # the prefill ELF of each half size (rt_prefill.build_elf): the ELF, the device of each func, its
                # scratchpad layout and the host's parameter rules
                "rt/elf_m*/prefill.elf",
                "rt/elf_m*/elf.json",
                "rt/elf_m*/params.txt",
                "rt/elf_m*/host/**/*",
            )
            for p in sorted(directory.glob(pattern))
            if p.is_file()
        }

    def prefill_cpu(self, fused_work):
        """The prefill's host work: fused_work after the fused prefill; after the run-time shape GEMM prefill, its
        host steps; after the bfp16 layer kernel, the final RMSNorm of the LM head's rows (the layers' own math runs on
        the NPU)."""
        from .fused_prefill import rt_dense
        from .fused_prefill.layer import FUSED

        path = getattr(self.prefiller, "last_path", None)
        if path in (None, FUSED):
            return fused_work
        if path == rt_dense.PATH:
            return rt_dense.HOST_WORK
        return ["prefill final RMSNorm of the LM head's rows"]

    def prefill_description(self):
        """What ran the last prefill: the bfp16 layer kernel at its length, or the fused prefill."""
        from .fused_prefill.layer import FUSED

        return getattr(self.prefiller, "last_path", None) or FUSED

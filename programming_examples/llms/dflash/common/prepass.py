# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Standalone prepass with official BF16 weights and standard BFP matrix math."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

from .context_reference import ContextPrepass, rmsnorm, rope
from .model import rope_theta
from .prepass_runtime import NPUContextPrepass


class BF16ContextReference(ContextPrepass):
    """CPU reference: BF16 checkpoint weights, BF16 normalized features.

    BLAS accumulates in FP32. This reference measures BFP projection error;
    it is not an emulator for block-floating-point matrix instructions.
    """

    def __init__(self, weights):
        self.weights = weights
        self.eps = float(self.weights.config["rms_norm_eps"])
        self.theta = rope_theta(self.weights.config)
        self.fc = self.weights.tensor("fc.weight").astype(np.float32)
        self.hidden_norm = self.weights.tensor("hidden_norm.weight").astype(np.float32)
        self.k_norm = [
            self.weights.layer_qk_norm(i)[1].astype(np.float32) for i in range(5)
        ]
        self.kv_weights = [
            np.concatenate(
                [
                    self.weights.tensor(
                        f"layers.{i}.self_attn.{kind}_proj.weight"
                    ).astype(np.float32)
                    for kind in ("k", "v")
                ],
                axis=0,
            )
            for i in range(5)
        ]

    def features(self, taps):
        taps = np.asarray(taps, bfloat16).astype(np.float32)
        fused = taps @ self.fc.T
        return (
            rmsnorm(fused, self.hidden_norm, self.eps)
            .astype(bfloat16)
            .astype(np.float32)
        )


def pack_bfp_weights(weight, k_tile, n_tile):
    """[N,K] -> [Ntile,Ktile,N/8,K/8,Kinner,Ninner] BF16 operand layout."""
    weight = np.asarray(weight, bfloat16)
    n, k = weight.shape
    if n % n_tile or k % k_tile or n_tile % 8 or k_tile % 8:
        raise ValueError(("Invalid projection tile", weight.shape, k_tile, n_tile))
    return np.ascontiguousarray(
        weight.reshape(
            n // n_tile, n_tile // 8, 8, k // k_tile, k_tile // 8, 8
        ).transpose(0, 3, 1, 4, 5, 2)
    ).reshape(-1)


class BFPContextPrepass(NPUContextPrepass):
    def __init__(self, artifacts, reference, capacity=4096):
        import pyxrt as xrt
        from air.backend.xrt import XRTBackend, XRTCompileArtifact

        # Projection weights become resident BOs below; retain no duplicate
        # FP32 CPU-reference matrices after initialization.
        self.artifacts = Path(artifacts).resolve()
        manifest = json.loads((self.artifacts / "manifest.json").read_text())
        if (
            manifest.get("interface") != "bfp-prepass-v1"
            or manifest["status"] != "compiled"
        ):
            raise ValueError("Expected compiled BF16/BFP prepass artifact")
        for name, digest in manifest["artifacts"].items():
            if (
                hashlib.sha256((self.artifacts / name).read_bytes()).hexdigest()
                != digest
            ):
                raise ValueError(("Artifact hash mismatch", name))
        if reference.eps != 1e-6:
            raise ValueError("Epsilon mismatch")
        self.capacity = capacity
        self.weights = reference.weights
        self.eps, self.theta = reference.eps, reference.theta
        self.xrt = xrt
        self.backend = XRTBackend(**manifest["backend"])
        self.backend.load(
            XRTCompileArtifact(
                str(self.artifacts / "prepass.elf"), "main:context_prepass", None
            )
        )
        self.to = xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE
        self.fro = xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE
        self.hidden_size, self.feature_width = reference.fc.shape
        if self.feature_width != 5 * self.hidden_size:
            raise ValueError("Expected five target features per context row")
        if manifest.get("hidden_size", 2560) != self.hidden_size:
            raise ValueError("Prepass artifact/weight geometry mismatch")
        self.shapes = [
            (8, self.feature_width),
            (self.feature_width * self.hidden_size,),
            (self.hidden_size + 640,),
            (self.hidden_size * 10240,),
            (8, 768),
            (8, self.hidden_size),
            (8, self.hidden_size),
            (8, 10240),
            (8, 5120),
        ]
        dtypes = [
            bfloat16,
            bfloat16,
            np.float32,
            bfloat16,
            np.float32,
            np.float32,
            bfloat16,
            np.float32,
            np.float32,
        ]
        self.bos = [
            xrt.ext.bo(self.backend.device, int(np.prod(s)) * np.dtype(t).itemsize)
            for s, t in zip(self.shapes, dtypes)
        ]
        self.maps = [
            np.frombuffer(b.map(), t, count=int(np.prod(s))).reshape(s)
            for b, s, t in zip(self.bos, self.shapes, dtypes)
        ]
        k, n = manifest["projection_k"], manifest["projection_n"]
        self.maps[1][:] = pack_bfp_weights(reference.fc, k, n)
        self.maps[2][:] = np.concatenate([reference.hidden_norm, *reference.k_norm])
        self.maps[3][:] = pack_bfp_weights(
            np.concatenate(reference.kv_weights, axis=0), k, n
        )
        for i in (1, 2, 3):
            self.bos[i].sync(self.to)
        inv = 1.0 / (self.theta ** (np.arange(64, dtype=np.float64) / 64))
        angles = np.arange(capacity, dtype=np.float64)[:, None] * inv[None, :]
        self.rope = np.concatenate([np.cos(angles), np.sin(angles)], axis=1).astype(
            np.float32
        )
        self.maps[4][:, :640] = np.concatenate(reference.k_norm)
        self.last_calls = []
        self.last_raw = None


class BF16DFlareReference(ContextPrepass):
    """CPU reference for DFlare layer fusion with BF16 checkpoint weights.

    Each draft layer fuses the target taps with its own softmax weights in
    BF16 (FP32 sums rounded once), normalizes with the shared hidden norm and
    projects context K/V with its target-side projections.
    """

    def __init__(self, weights):
        self.weights = weights
        self.eps = float(weights.config["rms_norm_eps"])
        self.theta = rope_theta(weights.config)
        self.layers = int(weights.config["num_hidden_layers"])
        self.hidden_size = int(weights.config["hidden_size"])
        logits = weights.tensor("layer_fusion_weights").astype(np.float32)
        self.taps = logits.shape[1]
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        self.coefficients = (
            (e / e.sum(axis=1, keepdims=True)).astype(bfloat16).astype(np.float32)
        )
        self.hidden_norm = weights.tensor("hidden_norm.weight").astype(np.float32)
        self.k_norm = [
            weights.layer_qk_norm(i)[1].astype(np.float32) for i in range(self.layers)
        ]
        self.kv_weights = [
            np.concatenate(
                [
                    weights.tensor(f"layers.{i}.self_attn.{kind}_proj_target.weight")
                    for kind in ("k", "v")
                ],
                axis=0,
            ).astype(np.float32)
            for i in range(self.layers)
        ]

    def fused(self, taps):
        """[n, taps*H] -> unnormalized BF16 layer mixtures [layers, n, H]."""
        taps = np.asarray(taps, bfloat16).astype(np.float32)
        taps = taps.reshape(len(taps), self.taps, self.hidden_size)
        mixed = np.einsum("nth,lt->lnh", taps, self.coefficients)
        return mixed.astype(bfloat16).astype(np.float32)

    def features(self, taps):
        return (
            rmsnorm(self.fused(taps), self.hidden_norm, self.eps)
            .astype(bfloat16)
            .astype(np.float32)
        )

    def from_features(self, features, positions):
        features = np.asarray(features, np.float32)
        if features.shape[:2] != (self.layers, len(positions)):
            raise ValueError("Features and absolute positions disagree")
        keys, values = [], []
        for layer, weight in enumerate(self.kv_weights):
            kv = features[layer] @ weight.T
            k = rmsnorm(kv[:, :1024].reshape(-1, 8, 128), self.k_norm[layer], self.eps)
            keys.append(rope(k, positions, self.theta).reshape(-1, 1024))
            values.append(kv[:, 1024:])
        return np.stack(keys), np.stack(values)


class BFPDFlarePrepass:
    """NPU DFlare context prepass, eight committed rows per dispatch."""

    COEFFICIENTS = 64

    def __init__(self, artifacts, reference, capacity=4096):
        import pyxrt as xrt
        from air.backend.xrt import XRTBackend, XRTCompileArtifact

        self.artifacts = Path(artifacts).resolve()
        manifest = json.loads((self.artifacts / "manifest.json").read_text())
        if (
            manifest.get("interface") != "bfp-prepass-dflare-v1"
            or manifest["status"] != "compiled"
        ):
            raise ValueError("Expected compiled DFlare prepass artifact")
        for name, digest in manifest["artifacts"].items():
            if (
                hashlib.sha256((self.artifacts / name).read_bytes()).hexdigest()
                != digest
            ):
                raise ValueError(("Artifact hash mismatch", name))
        self.layers, self.taps = reference.layers, reference.taps
        self.hidden_size = h = reference.hidden_size
        if (
            manifest["draft_layers"],
            manifest["target_taps"],
            manifest["hidden_size"],
        ) != (self.layers, self.taps, h):
            raise ValueError("Prepass artifact/weight geometry mismatch")
        if reference.eps != 1e-6:
            raise ValueError("Epsilon mismatch")
        self.capacity = capacity
        self.feature_width = self.taps * h
        self.weights = reference.weights
        self.eps, self.theta = reference.eps, reference.theta
        self.xrt = xrt
        self.backend = XRTBackend(**manifest["backend"])
        self.backend.load(
            XRTCompileArtifact(
                str(self.artifacts / "prepass.elf"), "main:context_prepass", None
            )
        )
        self.to = xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE
        self.fro = xrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE
        L = self.layers
        self.lut_width = L * 128 + 128
        layout = [
            ((8, self.feature_width), bfloat16),
            ((self.COEFFICIENTS + h,), np.float32),
            ((h * L * 2048,), bfloat16),
            ((8, self.lut_width), np.float32),
            ((L * 8, h), bfloat16),
            ((8, L * 2048), np.float32),
            ((8, L * 1024), np.float32),
        ]
        self.bos = [
            xrt.ext.bo(self.backend.device, int(np.prod(s)) * np.dtype(t).itemsize)
            for s, t in layout
        ]
        self.maps = [
            np.frombuffer(b.map(), t, count=int(np.prod(s))).reshape(s)
            for b, (s, t) in zip(self.bos, layout)
        ]
        k, n = manifest["projection_k"], manifest["projection_n"]
        self.maps[1][:] = 0
        self.maps[1][: L * self.taps] = reference.coefficients.reshape(-1)
        self.maps[1][self.COEFFICIENTS :] = reference.hidden_norm
        self.maps[2][:] = pack_bfp_weights(
            np.concatenate(reference.kv_weights, axis=0), k, n
        )
        self.maps[3][:, : L * 128] = np.concatenate(reference.k_norm)
        for i in (1, 2):
            self.bos[i].sync(self.to)
        inv = 1.0 / (self.theta ** (np.arange(64, dtype=np.float64) / 64))
        angles = np.arange(capacity, dtype=np.float64)[:, None] * inv[None, :]
        self.rope = np.concatenate([np.cos(angles), np.sin(angles)], axis=1).astype(
            np.float32
        )
        self.last_calls = []
        self.last_raw = None

    def chunk(self, taps, positions, *, capture=False):
        taps = np.asarray(taps, np.float32)
        positions = np.asarray(positions, np.int64)
        n, L = len(positions), self.layers
        if not 1 <= n <= 8 or taps.shape != (n, self.feature_width):
            raise ValueError(
                ("Expected one to eight prepass rows", taps.shape, positions.shape)
            )
        if np.any(positions < 0) or np.any(positions >= self.capacity):
            raise ValueError("Prepass positions outside capacity")
        begin = time.perf_counter()
        self.maps[0].fill(0)
        self.maps[0][:n] = taps
        self.maps[3][:, L * 128 :] = 0
        self.maps[3][:n, L * 128 :] = self.rope[positions]
        for i in (0, 3):
            self.bos[i].sync(self.to)
        dispatch = time.perf_counter()
        run = self.xrt.run(self.backend.kernel)
        for i, bo in enumerate(self.bos):
            run.set_arg(i, bo)
        run.start()
        state = run.wait(10000)
        if not str(state).endswith("COMPLETED"):
            raise RuntimeError(f"Prepass dispatch failed: {state}")
        returned = time.perf_counter()
        for i in (4, 5, 6):
            self.bos[i].sync(self.fro)
        features = (
            self.maps[4].reshape(L, 8, self.hidden_size)[:, :n].astype(np.float32)
        )
        keys = self.maps[6][:n].reshape(n, L, 1024).transpose(1, 0, 2).copy()
        values = (
            self.maps[5][:n].reshape(n, L, 2048)[:, :, 1024:].transpose(1, 0, 2).copy()
        )
        if capture:
            self.last_raw = {"raw_kv": self.maps[5][:n].copy()}
        end = time.perf_counter()
        self.last_calls.append(
            dict(
                rows=n,
                write_ms=(dispatch - begin) * 1000,
                dispatch_ms=(returned - dispatch) * 1000,
                read_ms=(end - returned) * 1000,
                wall_ms=(end - begin) * 1000,
            )
        )
        return features, keys, values

    def run(self, taps, positions):
        taps = np.asarray(taps, np.float32)
        positions = np.asarray(positions, np.int64)
        if taps.shape != (len(positions), self.feature_width) or positions.ndim != 1:
            raise ValueError("Target taps and absolute positions disagree")
        self.last_calls = []
        if not len(positions):
            return (
                np.empty((self.layers, 0, self.hidden_size), np.float32),
                np.empty((self.layers, 0, 1024), np.float32),
                np.empty((self.layers, 0, 1024), np.float32),
            )
        chunks = [
            self.chunk(taps[i : i + 8], positions[i : i + 8])
            for i in range(0, len(positions), 8)
        ]
        return tuple(np.concatenate([c[j] for c in chunks], axis=1) for j in range(3))

    def warmup(self):
        for _ in range(3):
            self.run(np.zeros((8, self.feature_width), np.float32), np.arange(8))

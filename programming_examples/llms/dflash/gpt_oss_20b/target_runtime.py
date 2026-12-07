# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The target (layers24's one-dispatch verify body and verify_b8's LM head)
behind the shared decoder interface, and load_pair's decoder constructor.

A verify at position P writes the K and V of its 8 rows at P .. P + 7 and
reads the cache below them; rows a block rejects are overwritten by the next
verify, which starts at the first uncommitted position, so rolling back is
only moving P. The cache is [layer][K or V][position][512] BF16 here (8 KV
heads of 64); the device keeps it in the attention's block layout. One target
is loaded per process; the NPU prefill uses it rather than a copy of its
weights.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from ml_dtypes import bfloat16

import model_paths
import model_spec

_LOADED = []
KV_HEADS, HEAD_DIM = 8, 64


def loaded_target():
    return _LOADED[-1] if _LOADED else None


def read_manifest(artifacts):
    artifacts = Path(artifacts).resolve()
    path = artifacts / "manifest.json"
    manifest = json.loads(path.read_text()) if path.is_file() else {}
    if manifest.get("status") != "compiled":
        raise ValueError(f"{artifacts} holds no compiled target; run make compile")
    return artifacts, manifest


class GptOssTarget:
    def __init__(self, artifacts, model_source=None, tiled=None, log=print):
        """tiled: the layers' packed weights (default_target_cache())."""
        artifacts, manifest = read_manifest(artifacts)
        cfg = manifest["config"]
        self.config = SimpleNamespace(**cfg, taps=True)
        self.batch, self.capacity = cfg["batch"], cfg["capacity"]
        self.layers = cfg["layers"]
        self.tap_layers = list(model_spec.TAP_LAYERS)
        import layers24

        g = layers24.g
        self.model = g.GptOssQ4nx(
            model_paths.resolve_target_model(model_source or model_paths.TARGET_MODEL)
        )
        self.verify_pass = layers24.Fused24(
            self.model,
            artifacts,
            cap=self.capacity,
            log=log,
            nl=self.layers,
            wcache=str(tiled or model_paths.default_target_cache()),
            head_root=str(artifacts),
            head_wcache=model_paths.default_head_cache(),
        )
        # the input embedding [vocabulary, hidden] BF16, the verify pass's
        self.embed = self.verify_pass.emb
        self._taps = None
        # the prefill whose K and V the cache holds below its length
        self.holds = None
        _LOADED.append(self)

    def seed_kv(self, k, v, position):
        """A prompt's K and V [layer, position, 512] into the cache."""
        if not 0 <= position <= self.capacity - self.batch:
            raise ValueError("Prefill leaves no room for a whole verification block")
        if self.holds is k:
            return
        shape = (position, KV_HEADS, HEAD_DIM)
        self.verify_pass.seed(
            [
                (
                    np.asarray(k[l][:position], np.float32).reshape(shape),
                    np.asarray(v[l][:position], np.float32).reshape(shape),
                )
                for l in range(self.layers)
            ]
        )
        self.holds = k

    def read_kv(self, length=None):
        """[layer, K or V, position, 512] BF16 words of the first length."""
        n = self.capacity if length is None else int(length)
        out = np.empty((self.layers, 2, n, KV_HEADS * HEAD_DIM), np.uint16)
        for l in range(self.layers):
            for i, t in enumerate(self.verify_pass.read_kv(l, n)):
                out[l, i] = t.reshape(n, -1).astype(bfloat16).view(np.uint16)
        return out

    def verify(self, tokens, position):
        ids, p = [int(t) for t in tokens], int(position)
        if len(ids) != self.batch or not 0 <= p <= self.capacity - self.batch:
            raise ValueError("Verification block exceeds the artifact")
        logits, self._taps = self.verify_pass.forward(ids, p, taps=self.tap_layers)
        # the logits are a view of a device buffer the next verify rewrites
        return SimpleNamespace(logits=np.array(logits))

    def hidden(self, boundaries):
        """BF16 words [len(boundaries), batch, hidden] of the last verify:
        the outputs of layers boundary - 1."""
        rows = [self._taps[b - 1] for b in boundaries]
        return np.stack(rows).astype(bfloat16).view(np.uint16)

    def prefill(self, input_ids):
        """The prompt through the verify pass from position 0, 8 tokens per
        dispatch: (the first token, K, V [layer, n, 512] BF16, taps [n, taps
        x hidden] float32 of BF16 values). Rows of the last block past the
        prompt repeat its last token; the next verify overwrites their K and
        V."""
        ids = [int(t) for t in input_ids]
        n, B = len(ids), self.batch
        if not 0 < n <= self.capacity - B:
            raise ValueError(f"Prefill takes 1 through {self.capacity - B} tokens")
        taps = np.empty((n, len(self.tap_layers), model_spec.HIDDEN), np.float32)
        for p in range(0, n, B):
            chunk = ids[p : p + B]
            real = len(chunk)
            last = p + B >= n
            logits, out = self.verify_pass.forward(
                chunk + [chunk[-1]] * (B - real), p, self.tap_layers, logits=last
            )
            for i, l in enumerate(self.tap_layers):
                taps[p : p + real, i] = out[l][:real].astype(bfloat16)
        first = int(np.argmax(logits[real - 1]))
        kv = self.read_kv(n).view(bfloat16)
        self.holds = k = kv[:, 0]
        return first, k, kv[:, 1], taps.reshape(n, -1)


def target_decoder(
    artifact, *, model_weights=None, packed_cache=None, model_source=None, **_
):
    """load_pair's decoder constructor: the target, or with model_weights
    (draft_weights.DraftWeights) the drafter."""
    if model_weights is None:
        return GptOssTarget(artifact, model_source, tiled=packed_cache)
    from draft_runtime import load_drafter

    return load_drafter(artifact, model_weights, packed_cache)

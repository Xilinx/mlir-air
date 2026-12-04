# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The drafters' context prepass on the CPU (numpy, OpenBLAS): the target's
tap hidden states of committed rows -> per drafter layer the rows' context
K (after k_norm and RoPE) and V, which drafter_npu.py writes into the
drafter's device cache.

DFlash: f = hidden_norm(fc(concat of 5 taps)), the same f for every layer,
then k_proj / v_proj. DFlare: per layer i, f_i = hidden_norm(the BF16
softmax(layer_fusion_weights[i]) mix of 7 taps), then k_proj_target /
v_proj_target. Matmuls in float32; the values are rounded to bf16 where
drafter_torch's BF16 torch ops round them (each linear's output, the norm's
two steps, each RoPE product and sum).
"""

import sys
from pathlib import Path

import numpy as np
import torch
from ml_dtypes import bfloat16

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import prepare_draft as PD  # noqa: E402

EPS = 1e-5
NKV, DH = 8, 64


def bf(x):
    """x rounded to bf16 (nearest even), float32."""
    return np.asarray(x, np.float32).astype(bfloat16).astype(np.float32)


def rmsnorm_ref(x, w):
    """drafter_torch.rmsnorm on bf16 x: float32 normalize, to bf16, times w
    to bf16."""
    x = np.asarray(x, np.float32)
    r = 1 / np.sqrt((x * x).mean(-1, keepdims=True) + np.float32(EPS))
    return bf(w * bf(x * r))


def rope_ref(x, cos, sin):
    """x [n, heads, 64] bf16 values; cos, sin [n, 32] bf16 values."""
    c, s = cos[:, None], sin[:, None]
    a, b = x[..., :32], x[..., 32:]
    return np.concatenate([bf(bf(a * c) + bf(-b * s)), bf(bf(b * c) + bf(a * s))], -1)


class Rope:
    """The drafter's RoPE (HF Qwen3RotaryEmbedding with its YaRN config,
    attention scaling included): cos / sin [n, 32] float32 of their bf16
    values, as drafter_torch uses them (in the input's dtype)."""

    def __init__(self, arch, snap=None):
        from transformers.models.qwen3.modeling_qwen3 import (
            Qwen3Config,
            Qwen3RotaryEmbedding,
        )

        cfg = Qwen3Config.from_pretrained(PD.snapshot(arch, snap))
        self.rot = Qwen3RotaryEmbedding(cfg)  # on the CPU

    def __call__(self, positions):
        pos = torch.as_tensor(np.asarray(positions), dtype=torch.long)[None]
        cos, sin = self.rot(torch.zeros(1, dtype=torch.bfloat16), pos)
        return cos[0, :, :32].float().numpy(), sin[0, :, :32].float().numpy()


def _openblas_threads():
    """numpy's OpenBLAS thread setter (None if not found). A round's few rows
    are memory-bound on the float32 weights: 8 threads; all 16 waking from
    the verify's idle gap are slower on some calls, and one thread cannot
    read fast enough."""
    import ctypes
    import glob
    import os

    d = os.path.join(os.path.dirname(np.__file__), os.pardir, "numpy.libs")
    for lib in glob.glob(os.path.join(d, "*openblas*")):
        so = ctypes.CDLL(lib)
        for name in ("scipy_openblas_set_num_threads64_", "openblas_set_num_threads"):
            if hasattr(so, name):
                return getattr(so, name)
    return None


SMALL = 64  # rows up to which the prepass runs on SMALL_THREADS
SMALL_THREADS = 8


class Prepass:
    def __init__(self, arch, snap=None):
        from safetensors import safe_open
        import json

        snap = PD.snapshot(arch, snap)
        cfg = json.loads((snap / "config.json").read_text())
        self.arch = arch
        self.taps = cfg["dflash_config"]["target_layer_ids"]
        self.mask_id = cfg["dflash_config"]["mask_token_id"]
        self.L = cfg["num_hidden_layers"]
        self.rope = Rope(arch, snap)
        import os

        self._set = _openblas_threads()
        self._threads = int(os.environ.get("OPENBLAS_NUM_THREADS", "16"))
        f = safe_open(str(snap / "model.safetensors"), framework="pt")
        get = lambda n: f.get_tensor(n).float().numpy()  # noqa: E731
        self.norm = get("hidden_norm.weight")
        sfx = "_target" if arch == "dflare" else ""
        self.wk, self.bk, self.wv, self.bv, self.kn = [], [], [], [], []
        for i in range(self.L):
            a = f"layers.{i}.self_attn."
            # [out, in], k then v: one matmul per layer, as W x^T (OpenBLAS
            # is much slower on x @ W for a few rows of x)
            self.wk.append(
                np.concatenate(
                    [
                        get(a + "k_proj" + sfx + ".weight"),
                        get(a + "v_proj" + sfx + ".weight"),
                    ]
                )
            )
            self.bk.append(
                np.concatenate(
                    [
                        get(a + "k_proj" + sfx + ".bias"),
                        get(a + "v_proj" + sfx + ".bias"),
                    ]
                )
            )
            self.kn.append(get(a + "k_norm.weight"))
        if arch == "dflash":
            self.fc = np.ascontiguousarray(get("fc.weight").T)  # [5 D, D]
            self.wkall = np.ascontiguousarray(np.concatenate(self.wk, 0))
            self.bkall = np.concatenate(self.bk)
            self.wk = None
        else:
            lg = f.get_tensor("layer_fusion_weights").float()
            self.coef = (
                torch.softmax(lg, -1).to(torch.bfloat16).float().numpy()
            )  # [L, T]

    def features(self, taps):
        """taps: per tap [n, D] -> per layer f [n, D] (bf16 values)."""
        t = [bf(x) for x in taps]
        if self.arch == "dflash":
            f = rmsnorm_ref(bf(np.concatenate(t, -1) @ self.fc), self.norm)
            return [f] * self.L
        st = np.stack(t, 0)  # [T, n, D]
        mixed = bf(np.einsum("tnh,lt->lnh", st, self.coef, optimize=True))
        return [rmsnorm_ref(mixed[i], self.norm) for i in range(self.L)]

    def __call__(self, taps, positions):
        """Per layer (k, v) [n, 8, 64] float32 (bf16 values) of the rows at
        positions."""
        n = len(positions)
        if self._set is not None:
            self._set(SMALL_THREADS if n <= SMALL else self._threads)
        cos, sin = self.rope(positions)
        out = []
        feats = self.features(taps)
        if self.arch == "dflash":
            # one f for every layer: one matmul over the stacked projections
            kva = bf((self.wkall @ feats[0].T).T + self.bkall)
        for i, f in enumerate(feats):
            if self.arch == "dflash":
                kv = kva[:, 1024 * i : 1024 * (i + 1)]
            else:
                kv = bf((self.wk[i] @ f.T).T + self.bk[i])
            k = rmsnorm_ref(kv[:, :512].reshape(n, NKV, DH), self.kn[i])
            v = kv[:, 512:].reshape(n, NKV, DH)
            out.append((rope_ref(k, cos, sin), v))
        return out

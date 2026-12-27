# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""The 32 encoder layers on the bfp16 encoder layer kernel (shared/builders/ln_layer_bfp16.py): one dispatch per
layer over all 1536 rows (the 1500 frames and 36 rows of padding, which no softmax weighs: the attention reads
the first 1500 keys), on its own hardware context next to the fused prefill device's.

The kernel takes the layer's weights in bfp16, packed once from the bundle's affine Q4 weights dequantized (the
same values the fused prefill device's GEMMs compute with), and its LayerNorms and biases in bf16. The layers chain
through one device buffer: a layer's output is the next one's input, and only the last layer's is read back.
"""

import os
import sys
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

ROWS, D, HEADS, DH, FF, FRAMES, LAYERS = 1536, 1280, 20, 64, 5120, 1500, 32
_LLMS = Path(__file__).resolve().parents[1]
if str(_LLMS / "llama32_1b") not in sys.path:
    sys.path.insert(0, str(_LLMS / "llama32_1b"))

NAME = "ln_layer_bfp16"
EPS = 1e-5


def cache_dir(build_dir):
    return Path(build_dir).resolve() / "enc"


def _shapes():
    from air_examples.llms.shared.builders.ln_layer_bfp16 import Shapes

    return Shapes(ROWS, D, HEADS, DH, FF, FRAMES, EPS)


def _backend():
    from llama32_1b_prefill import _bfp16_backend

    return _bfp16_backend("layer")


def build(build_dir):
    """Compile the layer kernel into build_dir/enc (a KernelCache); the kernel objects and the compiler's work files
    go there too."""
    from air_examples.llms.shared.builders.bfp16_parts import kernel_objects
    from air_examples.llms.shared.builders.ln_layer_bfp16 import build_ln_layer_bfp16
    from air_examples.llms.shared.infra.cache import KernelCache

    out = cache_dir(build_dir)
    out.mkdir(parents=True, exist_ok=True)
    cwd = os.getcwd()
    os.chdir(out)
    try:
        kernel_objects(D, _shapes().tiles)
        cache = KernelCache(cache_dir=str(out))
        mod = build_ln_layer_bfp16(ROWS, D, HEADS, DH, FF, FRAMES, EPS)
        cache.compile_and_cache(NAME, mod, {"verbose": False, **_backend()})
        cache._save_manifest()
    finally:
        os.chdir(cwd)


class EncoderLayers:
    """The kernel's context and every layer's packed weights (written to the device on the first run)."""

    def __init__(self, build_dir, weights):
        from air_examples.llms.shared.builders import ln_layer_bfp16 as L
        from air_examples.llms.shared.builders import qkv_bfp16
        from air_examples.llms.shared.builders.bfp16_parts import STRIP
        from air_examples.llms.shared.infra.cache import KernelCache

        self.L = L
        self.cache = KernelCache(cache_dir=str(cache_dir(build_dir)))
        if not self.cache.load_manifest() or NAME not in self.cache.artifacts:
            raise FileNotFoundError(f"no {NAME} in {cache_dir(build_dir)}; build it")
        sh = self.sh = _shapes()
        q = sh.q
        bf = lambda *s: np.zeros(s, bfloat16)  # noqa: E731
        i8 = lambda n: np.zeros(n, np.int8)  # noqa: E731
        lut = np.zeros((ROWS, DH), np.float32)
        lut[:, : DH // 2] = 1.0  # cos 1, sin 0: no rotation
        lut = lut.astype(bfloat16)
        self.scratch = dict(
            px=i8(ROWS * D * 9 // 8),
            qkv=bf(ROWS, q.N),
            qp=i8(q.NH * (ROWS // 64) * DH // 64 * STRIP),
            kvb=bf(q.NKVH * ROWS * 2 * DH),
            kvp=i8(q.NKVH * (ROWS // 64) * 2 * DH // 64 * STRIP),
            pa=i8(ROWS * D * 9 // 8),
            proj=bf(ROWS, D),
            res1=bf(ROWS, D),
            pn=i8(ROWS * D * 9 // 8),
            h=bf(ROWS, FF),
            ps=i8(ROWS * FF * 9 // 8),
            down=bf(ROWS, D),
            out=bf(ROWS * D),
            qkf=bf(ROWS, q.fix_heads * DH),
            lut_q=np.repeat(lut, q.NH, axis=0).ravel(),
            lut_k=np.repeat(lut, q.NKVH, axis=0).ravel(),
        )
        self.weights = weights
        self.static = (
            {}
        )  # layer -> its packed weights, placeholders of their sizes once on the device
        for layer in range(LAYERS):
            self.static[layer] = self._pack(layer, qkv_bfp16)
        self.written = set()

    def _pack(self, layer, qkv_bfp16):
        w = self.weights
        p = f"model.encoder.layers.{layer}."
        a = p + "self_attn."
        dq = lambda n, rows, k: w.dequant(n, rows, k).T  # noqa: E731  x @ W
        bf = lambda n: np.asarray(w.bf16(n), np.float32)  # noqa: E731
        ln = lambda n: np.concatenate(
            [bf(n + ".weight"), bf(n + ".bias")]
        ).astype(  # noqa: E731
            bfloat16
        )
        wqkv = np.concatenate([dq(a + f"{n}_proj.weight", D, D) for n in "qkv"], 1)
        wqkv, wo, w1, w2 = self.L.pack_weights(
            self.sh,
            wqkv,
            dq(a + "out_proj.weight", D, D),
            dq(p + "fc1.weight", FF, D),
            dq(p + "fc2.weight", D, FF),
        )
        zero = np.zeros(D, np.float32)
        return dict(
            ln1=ln(p + "self_attn_layer_norm"),
            wqkv=wqkv,
            wo=wo,
            bo=bf(a + "out_proj.bias").astype(bfloat16),
            ln2=ln(p + "final_layer_norm"),
            w1=w1,
            b1=bf(p + "fc1.bias").astype(bfloat16),
            w2=w2,
            b2=bf(p + "fc2.bias").astype(bfloat16),
            prm=np.asarray(
                qkv_bfp16.fix_rows(
                    self.sh.q,
                    bq=bf(a + "q_proj.bias"),
                    bk=zero,
                    bv=bf(a + "v_proj.bias"),
                ),
                bfloat16,
            ),
        )

    def _args(self, layer, x):
        named = dict(self.scratch) | self.static[layer]
        if (
            layer in self.written
        ):  # in the layer's device buffers: placeholders of their sizes
            for n in ("lut_q", "lut_k"):
                a = named[n]
                named[n] = np.broadcast_to(np.zeros(1, a.dtype), a.shape)
        named["x"] = x
        return [named[n] for n in self.L.ARGS]

    def run(self, x0):
        """x0 float32 [FRAMES, D] (the front end's) through the 32 layers: float32 [ROWS, D]."""
        L = self.L
        x = np.zeros((ROWS, D), bfloat16)
        x[:FRAMES] = x0.astype(bfloat16)
        for layer in range(LAYERS):
            r = self.cache.load_and_run(
                NAME,
                _backend(),
                *self._args(layer, x),
                output_indices=[L.OUT] if layer == LAYERS - 1 else [],
                static_input_indices=L.STATIC,
                intermediate_indices=L.INTER | ({0} if layer > 0 else set()),
                bo_key=f"ln_layer_bfp16_L{layer}",
                shared_nonstatic=True,
                shared_alias={0: "enc_hidden", L.OUT: "enc_hidden"},
                resident_alias=True,
            )
            if (
                layer not in self.written
            ):  # its weights are on the device now: keep their sizes only
                self.static[layer] = {
                    n: np.broadcast_to(np.zeros(1, a.dtype), a.shape)
                    for n, a in self.static[layer].items()
                }
                self.written.add(layer)
        return np.asarray(r[L.OUT], np.float32).reshape(ROWS, D)

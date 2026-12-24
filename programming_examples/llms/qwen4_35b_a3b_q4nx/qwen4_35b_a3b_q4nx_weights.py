# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""FastFlowLM's Qwen4-35B-A3B `model.q4nx` (FastFlowLM/Qwen4-35B-A3B-NPU2),
text weights only, and its n-gram table.

The block formats are Qwen3.5's (q35_weights). Routed experts are Q4K;
every other matrix (attention, Gated DeltaNet, hyper-connection down / up,
shared expert, lm_head) is Q8. The embedding, router, shared-expert gate,
indexer and PLE projections are bf16. Norm weights that the model applies
as (1 + w) are stored with the 1 added (hyper-connection, q / k, indexer and
PLE norms); ssm_norm is the gated norm's plain weight. ssm_a holds
-exp(A_log). There is no input / post-attention / final norm: every
sublayer input and the head come from the 4-stream hyper-connection mixers.

Layer l is a full-attention layer when l % 4 == 3, else a Gated DeltaNet
layer. Layer PLE_LAYER (0-based) carries the n-gram block. Per layer:

  mixers     hc_attn, hc_ffn: norm [4 * 2048], down [256, 4 * 2048] Q8,
             up [4 * 2048, 256] Q8, inject [4, 4 * 2048]
  GDN        qkv_proj [q 2048 | k 2048 | v 4096], z (stored as
             self_attn.gate_proj) 4096, ssm_out 2048 x 4096, alpha / beta
             [32, 2048] Q8, conv1d [4, 8192], ssm_norm [128]
  attention  q_proj [q 4096 | gate 4096], k / v 512, o 2048 x 4096,
             q_norm / k_norm [256]; indexer q [512, 2048], k [128, 2048]
             bf16, q_norm / k_norm [128]
  MoE        up / gate experts [256 x 512, 2048], down experts
             [256 x 2048, 512], shared up / gate 512, shared down 2048 x 512,
             router [2048, 256] bf16 (transposed), shared-expert gate [2048]
  PLE        key [8192, 2048], value [2048, 2048] bf16, conv1d [4, 8192],
             norm_key / norm_query / norm_conv [8192]

The n-gram table (160M rows of 128 values, GGUF Q8_0: per 32 values an fp16
scale and 32 int8) is its own file, named in the bundle's metadata, and is
read row by row through a memory map (as FastFlowLM's ple_table).
"""

import functools
import os
import sys
import types
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

# llms/ is imported as the air_examples package, not through sys.path.
sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(Path(__file__).resolve().parents[2])
]

from air_examples.llms.qwen35_0_8b_q4nx import q35_weights  # noqa: E402

REPO = "FastFlowLM/Qwen4-35B-A3B-NPU2"
REVISION = "f8c14a819f8dd62ee6d655e0b8e4e0751b6d2a6e"
SHA256 = "5446381b63ffc0a7e09f86dfff39f54a69cada5eabb71de7e010c1d79a9463ce"
NGRAM_SHA256 = "0d6fdae2bf06db3dc0275cc307f147b2b4f74d0c1406f22713a6ee45ce4e31ec"

N_LAYERS, D, VOCAB, EPS = 40, 2048, 248320, 1e-6
Q8_BYTES, UNIT = q35_weights.Q8_BYTES, q35_weights.Q4K_BYTES  # a decode unit
EOS = 248044
# hyper-connections
HC, HC_RANK = 4, 256
HCD = HC * D
# Gated DeltaNet
NK, NVH, DK, DV, CONV = 16, 32, 128, 128, 4
QKV = 2 * NK * DK + NVH * DV
# full attention
NQ, NKV, DH, ROPE_DIM, THETA = 16, 2, 256, 64, 1e7
# sparse-attention indexer
IDX_NH, IDX_DH, IDX_POOL, IDX_TOPK = 4, 128, 4, 512
# MoE
N_EXPERTS, TOP_K, I_EXP, I_SHARED = 256, 8, 512, 512
# n-gram (PLE) block
PLE_LAYER, PLE_NGRAM, PLE_PER_GRAM, PLE_ROW, PLE_CONV = 1, 3, 8, 128, 4
PLE_HEADS = (PLE_NGRAM - 1) * PLE_PER_GRAM
PLE_DIM = PLE_HEADS * PLE_ROW


def is_attention(layer):
    return layer % 4 == 3


def bundle_path(source=None):
    """`source` (else $Q4NX_MODEL_SOURCE, else $QWEN4_FLM_DIR) when it is
    model.q4nx or a directory holding it, else the Hub download of REPO at
    REVISION. A downloaded file is checked against SHA256."""
    source = (
        source or os.environ.get("Q4NX_MODEL_SOURCE") or os.environ.get("QWEN4_FLM_DIR")
    )
    if source and os.path.isdir(source):
        source = os.path.join(source, "model.q4nx")
    if source and os.path.isfile(source):
        return source
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(REPO, "model.q4nx", revision=REVISION)
    got = q35_weights.sha256(path)
    if got != SHA256:
        raise ValueError(f"{path}: sha256 {got}, expected {SHA256}")
    return path


class NGramTable:
    """The n-gram table of the PLE block: hash() gives a token's 16 rows,
    rows() their values (FastFlowLM qwen4_moe_host.cpp ple_table)."""

    def __init__(self, path, meta, mult, offset, vocab):
        rows, row_bytes = int(meta["ple.table_rows"]), int(meta["ple.table_row_bytes"])
        assert row_bytes == PLE_ROW // 32 * 34, row_bytes
        size = os.path.getsize(path)
        if size != int(meta["ple.table_file_size"]):
            raise ValueError(
                f"{path}: {size} B, the bundle expects {meta['ple.table_file_size']}"
            )
        self.n_rows = rows
        self.mm = np.memmap(
            path,
            np.uint8,
            "r",
            offset=int(meta["ple.table_offset"]),
            shape=(rows, row_bytes),
        )
        self.path, self.table_offset, self.row_bytes = (
            path,
            int(meta["ple.table_offset"]),
            row_bytes,
        )
        # read(rows) -> uint8 [len(rows), row_bytes]; the decode installs a
        # parallel reader (hc_host.Ple), else the memmap
        self.read = lambda r: np.asarray(self.mm[np.asarray(r)])
        self.mult = [int(m) for m in mult]
        self.offset = [int(o) for o in offset]
        self.vocab = [int(v) for v in vocab]

    def hash(self, tok, prev):
        """The 16 table rows of token `tok` after `prev` = [the token before,
        the one before that] (-1: none). A missing token or an EOS cuts the
        context: it and every earlier one read as EOS."""
        ctx, cut = [tok], False
        for p in prev:
            cut = cut or p < 0 or p == EOS
            ctx.append(EOS if cut else p)
        rows = []
        m64 = (1 << 64) - 1
        for n in range(2, PLE_NGRAM + 1):
            mixed = (ctx[0] * self.mult[0]) & m64
            for j in range(1, n):
                mixed ^= (ctx[j] * self.mult[j]) & m64
            base = (n - 2) * PLE_PER_GRAM
            rows += [
                mixed % self.vocab[h] + self.offset[h]
                for h in range(base, base + PLE_PER_GRAM)
            ]
        return rows

    def rows(self, rows):
        """Rows `rows` as float32 [len(rows), PLE_ROW]."""
        assert all(0 <= r < self.n_rows for r in rows)
        b = self.read(rows).reshape(len(rows), PLE_ROW // 32, 34)
        d = b[..., :2].copy().view(np.float16).astype(np.float32)  # [n, 4, 1]
        q = b[..., 2:].copy().view(np.int8).astype(np.float32)  # [n, 4, 32]
        return (d * q).reshape(len(rows), PLE_ROW)

    def embed(self, tokens, start, n):
        """emb [n, PLE_DIM] of positions start..start+n-1 of `tokens`."""
        out = np.empty((n, PLE_DIM), np.float32)
        for i, p in enumerate(range(start, start + n)):
            prev = [tokens[p - s] if p - s >= 0 else -1 for s in range(1, PLE_NGRAM)]
            out[i] = self.rows(self.hash(tokens[p], prev)).reshape(-1)
        return out


def read_header(path):
    """(tensor headers, metadata, data offset) of the bundle file `path`."""
    import json

    with open(path, "rb") as f:
        n = int(np.frombuffer(f.read(8), "<u8")[0])
        hdr = json.loads(f.read(n))
    return hdr, hdr.pop("__metadata__", {}), 8 + n


class Qwen4Q4nx(q35_weights.Q4nx):
    """The bundle by layer, as float32 numpy (dequantized) or raw blocks."""

    def __init__(self, path=None):
        self.path = Path(bundle_path(path))
        self.hdr, self.meta, self.off = read_header(self.path)
        self.mm = np.memmap(self.path, np.uint8, "r")
        assert int(self.meta.get("ple.layers", -1)) == PLE_LAYER, self.meta

    def tokenizer(self):
        """The bundle's tokenizer, from next to it or from REPO."""
        from tokenizers import Tokenizer

        path = self.path.parent / "tokenizer.json"
        if not path.is_file():
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(REPO, "tokenizer.json", revision=REVISION)
        return Tokenizer.from_file(str(path))

    @functools.cached_property
    def ngram(self):
        """The n-gram table: the file the metadata names, from
        $QWEN4_NGRAM_FILE, next to the bundle, or from REPO."""
        name = self.meta["ple.table_file"]
        path = os.environ.get("QWEN4_NGRAM_FILE") or str(self.path.parent / name)
        if not os.path.isfile(path):
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(REPO, name, revision=REVISION)
        return NGramTable(
            path,
            self.meta,
            self.i64("model.ple.layer_multipliers"),
            self.i64("model.ple.head_offsets"),
            self.i64("model.ple.head_vocab_sizes"),
        )

    def i64(self, name):
        return np.asarray(self.raw(name)).view("<i8").reshape(self.shape(name))

    @staticmethod
    def name(layer, part):
        return f"model.layer.{layer}.{part}"

    def mat(self, layer, part, rows, K):
        """A whole projection, dequantized: float32 [rows, K]."""
        return self.dequant(self.name(layer, part), rows, K)

    def vec(self, layer, part):
        return self.bf16(self.name(layer, part))

    def mixer(self, layer, which):
        """(norm [HCD], down [HC_RANK, HCD], up [HCD, HC_RANK], inject
        [HC, HCD] or None) of hyper-connection mixer `which` ("hc_attn",
        "hc_ffn") of `layer`, or of the head mixer (layer None)."""
        p = "model.hc_head." if layer is None else self.name(layer, which + ".")
        inj = p + "inject.weight"
        return (
            self.bf16(p + "norm.weight"),
            self.dequant(p + "down.weight", HC_RANK, HCD),
            self.dequant(p + "up.weight", HCD, HC_RANK),
            self.bf16(inj) if inj in self.hdr else None,
        )

    def gdn(self, layer):
        """(qkv, z, out, alpha [32, D], beta [32, D], conv [8192, 4], norm,
        a, dt_bias) of a Gated DeltaNet layer."""
        la = "linear_attn."
        return (
            self.mat(layer, la + "qkv_proj.weight", QKV, D),
            self.mat(layer, "self_attn.gate_proj.weight", NVH * DV, D),
            self.mat(layer, la + "ssm_out_proj.weight", D, NVH * DV),
            *self.gdn_ssm(layer),
        )

    def gdn_ssm(self, layer):
        """gdn()'s (alpha, beta, conv, norm, a, dt_bias): without its three
        projections, whose dequantization dominates a layer's load."""
        la = "linear_attn."
        return (
            self.mat(layer, la + "ssm_alpha_proj.weight", NVH, D),
            self.mat(layer, la + "ssm_beta_proj.weight", NVH, D),
            self.vec(layer, la + "ssm_conv1d.weight").T,
            self.vec(layer, la + "ssm_norm.weight"),
            self.vec(layer, la + "ssm_a"),
            self.vec(layer, la + "ssm_dt.bias"),
        )

    def attn(self, layer):
        """(q [4096, D], gate [4096, D], k, v [512, D], o [D, 4096], q_norm,
        k_norm) of a full-attention layer."""
        sa = "self_attn."
        qg = self.mat(layer, sa + "q_proj.weight", 2 * NQ * DH, D)
        return (
            qg[: NQ * DH],
            qg[NQ * DH :],
            self.mat(layer, sa + "k_proj.weight", NKV * DH, D),
            self.mat(layer, sa + "v_proj.weight", NKV * DH, D),
            self.mat(layer, sa + "o_proj.weight", D, NQ * DH),
            *self.attn_norms(layer),
        )

    def attn_norms(self, layer):
        """attn()'s (q_norm, k_norm): without its projections, whose
        dequantization dominates a layer's load."""
        sa = "self_attn."
        return self.vec(layer, sa + "q_norm.weight"), self.vec(
            layer, sa + "k_norm.weight"
        )

    def indexer(self, layer):
        """(q [IDX_NH * IDX_DH, D], k [IDX_DH, D], q_norm, k_norm)."""
        p = "self_attn.indexer."
        return tuple(
            self.vec(layer, p + n)
            for n in (
                "q_proj.weight",
                "k_proj.weight",
                "q_norm.weight",
                "k_norm.weight",
            )
        )

    def ple(self, layer):
        """(key [HCD, PLE_DIM], value [D, PLE_DIM], conv [HCD, PLE_CONV],
        norm_key, norm_query, norm_conv [HCD]) of the n-gram block."""
        p = "ple."
        return (
            self.vec(layer, p + "key_proj.weight"),
            self.vec(layer, p + "value_proj.weight"),
            self.vec(layer, p + "conv1d.weight").T,
            self.vec(layer, p + "norm_key.weight"),
            self.vec(layer, p + "norm_query.weight"),
            self.vec(layer, p + "norm_conv.weight"),
        )

    def router(self, layer):
        """(router [N_EXPERTS, D], shared-expert gate [D])."""
        return (
            self.vec(layer, "moe_router.weight").T,
            self.vec(layer, "shared_expert_gate.weight"),
        )

    def shared(self, layer):
        """(gate, up [I_SHARED, D], down [D, I_SHARED])."""
        m = "mlp."
        return (
            self.mat(layer, m + "share_gate_exps_proj.weight", I_SHARED, D),
            self.mat(layer, m + "share_up_exps_proj.weight", I_SHARED, D),
            self.mat(layer, m + "share_down_exps_proj.weight", D, I_SHARED),
        )

    @functools.lru_cache(maxsize=4096)
    def expert(self, layer, e, path="decode"):
        """(gate, up [I_EXP, D], down [D, I_EXP]) of expert e, as the GEMMs
        of `path` take them (q35_weights.Q4nx.gemm_values)."""
        m = "mlp."
        rows = lambda part, n, K: self.dequant_rows(  # noqa: E731
            self.name(layer, m + part), e * n, (e + 1) * n, K, path
        )
        return (
            rows("gate_exps_proj.weight", I_EXP, D),
            rows("up_exps_proj.weight", I_EXP, D),
            rows("down_exps_proj.weight", D, I_EXP),
        )

    def q8_units(self, name, ds=1.0):
        """The Q8 tensor `name` as the decode GEMV's units, uint8
        [row blocks, col blocks, 2, UNIT]: unit h of block (rb, cb) holds rows
        32 rb + 16 h .. + 15 (FLM qwen4_moe_decode.cpp q8_to_npu): d bf16
        [8 g][16 r] (times ds, a power of 2: exact), q int8 [2 hp][32 kt][8 r]
        [8 k] (row 8 hp + r, column 8 kt + k), zeros."""
        assert self.kind(name) == "q8"
        nbi, nbj, _ = self.shape(name)
        b = np.asarray(self.raw(name)).reshape(nbi, nbj, Q8_BYTES)
        d = b[..., :512].copy().view(bfloat16).reshape(nbi, nbj, 8, 2, 16)
        if ds != 1.0:
            d = (d.astype(np.float32) * ds).astype(bfloat16)
        d = d.transpose(0, 1, 3, 2, 4)  # [i, j, h, g, r]
        # q[col = 8 kt + k][row = 16 h + 8 hp + r] -> [h][hp][kt][r][k]
        q = (
            b[..., 512:]
            .reshape(nbi, nbj, 32, 8, 2, 2, 8)
            .transpose(0, 1, 4, 5, 2, 6, 3)
        )
        out = np.zeros((nbi, nbj, 2, UNIT), np.uint8)
        out[..., :256] = (
            d.reshape(nbi, nbj, 2, 128).view(np.uint8).reshape(nbi, nbj, 2, 256)
        )
        out[..., 256:4352] = q.reshape(nbi, nbj, 2, 4096)
        return out

    @staticmethod
    def bf16_units(t):
        """A bf16 matrix [N, K] (N a multiple of 32, K of 256) as the decode
        GEMV's units, uint8 [N / 32, K / 256, 4, UNIT]: unit q of block
        (rb, cb) holds rows 32 rb + 8 q .. + 7 as bf16 [32 kt][8 r][8 k]
        (column 256 cb + 8 kt + k), then zeros (kernels/bf16_mvm.cc)."""
        t = np.asarray(t).astype(bfloat16)
        N, K = t.shape
        u = t.reshape(N // 32, 4, 8, K // 256, 32, 8).transpose(0, 3, 1, 4, 2, 5)
        out = np.zeros((N // 32, K // 256, 4, UNIT), np.uint8)
        out[..., :4096] = (
            np.ascontiguousarray(u).reshape(N // 32, K // 256, 4, 2048).view(np.uint8)
        )
        return out

    @functools.cached_property
    def embed_table(self):
        """The embedding, bf16 [VOCAB, D], read into memory once (1 GB): a
        decode token's row read through the memmap is a cold page fault."""
        return np.array(
            np.asarray(self.raw("model.embed_tokens.weight"))
            .view(bfloat16)
            .reshape(VOCAB, D)
        )

    def embed(self, ids):
        """Embedding rows of `ids`, float32 [len(ids), D]."""
        return self.embed_table[np.asarray(ids)].astype(np.float32)

    @functools.cached_property
    def lm_head(self):
        """lm_head, float32 [VOCAB, D] (Q8 values, exact)."""
        return self.dequant("lm_head.weight", VOCAB, D)

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Verify adapter for Qwen3.6-35B-A3B Q4NX (fused prefill + 40-layer decode).

Drives the same path `make run` uses (qwen36_35b_a3b_q4nx_inference.py): the
prompt on the shared fused_prefill device (prefill.Qwen36Prefill), its K / V
rows, conv histories and DeltaNet states handed to the decode
(Q36Decoder.seed), the first token from the decode's Q8 LM head on the last
row, then one 40-layer dispatch and one LM head dispatch per token.

REFERENCE. FastFlowLM's bundle (FastFlowLM/Qwen3.6-35B-A3B-NPU2, branch
flm_q4k_high_precision) is a quantization of Qwen/Qwen3.6-35B-A3B. The
accuracy measurements compare the NPU against that checkpoint's BF16 forward
at the pinned revision: resolve_model() returns its local snapshot, so the
tokenizer and the reference load exactly that revision.

The decode build directory is the working directory (`make accuracy` runs in
BUILD_DIR), its KV capacity Q36_MAXL; the prefill build is FUSED_PREFILL_DIR.
Pointed at via `--runner=qwen36_35b_a3b_q4nx.verify_adapter`.
"""

from __future__ import annotations

import os
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_VERIFY = _THIS_DIR.parent / "verify"
if str(_VERIFY) not in sys.path:
    sys.path.insert(0, str(_VERIFY))

from runners._records import DecodeStepRecord, PrefillRecord  # noqa: E402

# The model is imported as the air_examples package, not through sys.path.
sys.modules.setdefault("air_examples", types.ModuleType("air_examples")).__path__ = [
    str(Path(__file__).resolve().parents[2])
]
from air_examples.llms.qwen36_35b_a3b_q4nx import (  # noqa: E402
    qwen36_35b_a3b_q4nx_weights as W,
)

HF_REPO = "Qwen/Qwen3.6-35B-A3B"
HF_REVISION = "345d467b117d1fd5eda9b879a5988de9ae5f47a7"


def _bundle_source():
    """The bundle the NPU loads: $Q4NX_MODEL_SOURCE / $QWEN36_FLM_DIR as
    W.bundle_path takes them, else its cached download when there is one (a
    file, so the accuracy cache keys on it), else the repo id."""
    src = os.environ.get("Q4NX_MODEL_SOURCE") or os.environ.get("QWEN36_FLM_DIR")
    if src:
        return src
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache(W.REPO, "model.q4nx", revision=W.REVISION)
    return path if isinstance(path, str) else W.REPO


Q4NX_MODEL_SOURCE = _bundle_source()


@dataclass
class Qwen36Config:
    n_layers: int = W.N_LAYERS
    emb_dim: int = W.D
    n_heads: int = W.NQ
    head_dim: int = W.DH
    n_kv_heads: int = W.NKV
    n_experts: int = W.N_EXPERTS
    moe_dim: int = W.I_EXP
    vocab_size: int = W.VOCAB


# Qwen3.6-35B-A3B is one checkpoint (thinking and non-thinking chat in one);
# both keys map to it.
MODEL_CHOICES = {"base": HF_REPO, "instruct": HF_REPO}
DEFAULT_MODEL = "instruct"


def build_config():
    return Qwen36Config()


# HF name -> bundle name of each Q4K projection, by layer type.
_GDN = {
    "linear_attn.in_proj_qkv": "linear_attn.qkv_proj",
    "linear_attn.in_proj_z": "self_attn.gate_proj",
    "linear_attn.out_proj": "linear_attn.ssm_out_proj",
}
_ATTN = {p: p for p in ("self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")}
_SHARED = {
    "mlp.shared_expert.gate_proj": "mlp.share_gate_exps_proj",
    "mlp.shared_expert.up_proj": "mlp.share_up_exps_proj",
    "mlp.shared_expert.down_proj": "mlp.share_down_exps_proj",
}
# The model's zero-centred RMSNorms (HF applies 1 + w; the bundle stores
# bf16(1 + w)).
_NORMS_ATTN = ("self_attn.q_norm", "self_attn.k_norm")
_NORMS = ("input_layernorm", "post_attention_layernorm")


def q_proj_rows(rows, head_dim):
    """Bundle q_proj row of each HF q_proj row. The bundle stores every head's
    query, then every head's output gate; HF interleaves them per head as
    [query | gate]."""
    heads = rows // (2 * head_dim)
    return np.concatenate(
        [
            np.arange(h * head_dim, (h + 1) * head_dim) + half
            for h in range(heads)
            for half in (0, heads * head_dim)
        ]
    )


def bundle_reader(Wt, path):
    """read(name, r0, r1, K): rows r0..r1 of bundle tensor `name`, float32
    [r1 - r0, K], as the NPU runs them on `path`.

    The decode runs the Q4K blocks exactly (d * sc * q + dmin * m). The
    prefill's GEMMs run them on the affine Q4 grid, with d * sc and dmin * m
    rounded to bf16 (hostops q4k_prefill; q35_weights.Q4nx.q4). Q8 is exact on
    both paths."""
    from air_examples.llms.qwen35_0_8b_q4nx import q35_weights as Q

    def read(name, r0, r1, K):
        t = _rows(Wt, name, r0, r1)
        n = r1 - r0 + r0 % Q.RB
        if path == "decode" or Wt.kind(name) == "q8":
            v = t.dequant(name, n, K)
        else:
            q, sc, mn = t.q4(name, n, K)
            v = q * np.repeat(sc, Q.G, 1) + np.repeat(mn, Q.G, 1)
        return v[r0 % Q.RB :]

    return read


def _rows(Wt, name, r0, r1):
    """A reader of just the 32-row blocks holding rows r0..r1 of `name` (as
    q35_weights.Q4nx.dequant_rows slices them), so an expert stack is read a
    slab at a time rather than whole."""
    from air_examples.llms.qwen35_0_8b_q4nx import q35_weights as Q

    nbi, nbj, nb = Wt.shape(name)
    s, _ = Wt.hdr[name]["data_offsets"]
    b0, b1 = r0 // Q.RB, -(-r1 // Q.RB)
    sub = Wt.mm[Wt.off + s + b0 * nbj * nb : Wt.off + s + b1 * nbj * nb]
    t = Q.Q4nx.__new__(Q.Q4nx)
    t.hdr = {name: {"shape": [b1 - b0, nbj, nb], "data_offsets": [0, sub.size]}}
    t.off, t.mm = 0, sub
    return t


def dequant_weights(read, Wt, n_layers, slab=16, threads=8):
    """(HF parameter, fn(shape) -> values) for every tensor the NPU runs from
    the bundle `Wt` in a form other than the checkpoint's. `read` is
    bundle_reader's: the quantized values as one path runs them.

    Quantized: every projection, the routed and shared experts (Q4K) and
    lm_head (Q8). The routed experts' stacks are read `slab` experts at a
    time, on `threads` threads. Stored in another form than HF's: the
    zero-centred norms, as bf16(1 + w). Stored in bf16 but not as the
    checkpoint's values: the embedding and the Gated DeltaNet alpha / beta
    projections, which differ from it slightly, so they are taken from the
    bundle as well."""

    def mat(name, transform=None):
        def fn(shape):
            v = read(name, 0, shape[0], shape[1])
            return v if transform is None else transform(v, shape)

        return fn

    def slabs(E, fill):
        # the slabs are independent and numpy releases the GIL in them
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(lambda e0: fill(e0, min(E, e0 + slab)), range(0, E, slab)))

    def gate_up(gate, up):
        # HF: per expert [gate | up] rows; the bundle: every expert's gate
        # rows in one tensor, every expert's up rows in another
        def fn(shape):
            E, I, D = shape[0], shape[1] // 2, shape[2]
            out = np.empty(shape, np.float32)

            def fill(e0, e1):
                n = e1 - e0
                out[e0:e1, :I] = read(gate, e0 * I, e1 * I, D).reshape(n, I, D)
                out[e0:e1, I:] = read(up, e0 * I, e1 * I, D).reshape(n, I, D)

            slabs(E, fill)
            return out

        return fn

    def down(name):
        def fn(shape):
            E, D, I = shape
            out = np.empty(shape, np.float32)

            def fill(e0, e1):
                out[e0:e1] = read(name, e0 * D, e1 * D, I).reshape(e1 - e0, D, I)

            slabs(E, fill)
            return out

        return fn

    def norm(name):
        # HF scales by (1 + w) in float32; w = bundle - 1 is exact in bf16
        # for the bundle's bf16 values near 1, so HF reproduces them.
        return lambda shape: Wt.bf16(name).reshape(shape) - 1.0

    def vec_t(name):
        # stored [D, heads], HF's [heads, D]
        return lambda shape: Wt.bf16(name).reshape(shape[::-1]).T

    def q_proj(v, shape):
        return v[q_proj_rows(shape[0], W.DH)]

    weights = []
    for k in range(n_layers):
        L = f"model.layers.{k}."
        B = f"model.layer.{k}."
        table = _ATTN if W.is_attention(k) else _GDN
        if W.is_attention(k):
            weights.append(
                (
                    L + "self_attn.q_proj.weight",
                    mat(B + "self_attn.q_proj.weight", q_proj),
                )
            )
        for hf, b in {**table, **_SHARED}.items():
            weights.append((f"{L}{hf}.weight", mat(f"{B}{b}.weight")))
        m = B + "mlp."
        weights.append(
            (
                L + "mlp.experts.gate_up_proj",
                gate_up(m + "gate_exps_proj.weight", m + "up_exps_proj.weight"),
            )
        )
        weights.append((L + "mlp.experts.down_proj", down(m + "down_exps_proj.weight")))
        if not W.is_attention(k):
            for hf, b in (
                ("in_proj_a", "ssm_alpha_proj"),
                ("in_proj_b", "ssm_beta_proj"),
            ):
                weights.append(
                    (f"{L}linear_attn.{hf}.weight", vec_t(f"{B}linear_attn.{b}.weight"))
                )
        norms = _NORMS + (_NORMS_ATTN if W.is_attention(k) else ())
        for n in norms:
            weights.append((f"{L}{n}.weight", norm(f"{B}{n}.weight")))
    weights.append(("model.norm.weight", norm("model.norm.weight")))
    weights.append(
        (
            "model.embed_tokens.weight",
            lambda shape: Wt.bf16("model.embed_tokens.weight").reshape(shape),
        )
    )
    weights.append(("lm_head.weight", mat("lm_head.weight")))
    return weights


def build_dequant_hf_model(
    npu_model_name: str, hf_ref_model: str, config, path: str = "decode"
):
    """The `make accuracy ACC_REF=dequant` reference: the bf16 checkpoint with
    the values the NPU runs on `path` (dequant_weights), copied into the
    loaded parameters in place. The bundle's other tensors (router,
    shared-expert gate, conv, the DeltaNet's dt bias and norm) are the
    checkpoint's own bf16 values, and its A is -exp(A_log) in float32 as HF
    computes it, so they are left in place."""
    from dequant_reference import dequantized_reference

    Wt = W.Qwen36Q4nx()
    weights = dequant_weights(bundle_reader(Wt, path), Wt, config.n_layers)
    return dequantized_reference(hf_ref_model, weights)


def resolve_model(model_choice_or_id: str) -> str:
    """The pinned revision's local snapshot (downloaded on first use)."""
    repo = MODEL_CHOICES.get(model_choice_or_id, model_choice_or_id)
    if repo != HF_REPO:
        return repo
    from huggingface_hub import snapshot_download

    return snapshot_download(
        repo,
        revision=HF_REVISION,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"],
    )


def build_runner(
    model_name: str,
    config,
    max_seq: int,
    tokenizer,
    *,
    npu_attn: bool = True,
    lite_mode: bool = False,
):
    return NpuRunner(max_seq)


class NpuRunner:
    """prefill() runs the fused prefill, hands its state to the decode and
    returns the LM head's logits of the last row; decode_step() runs one
    token through the decode; prefill_logits() runs the LM head on each
    requested row of one prefill."""

    name = "npu_q4nx"

    def __init__(self, max_seq: int):
        import json
        import tempfile

        import filelock
        from ml_dtypes import bfloat16

        from air_examples.llms.qwen36_35b_a3b_q4nx import (
            qwen36_35b_a3b_q4nx_decode as Dec,
        )
        from air_examples.llms.qwen36_35b_a3b_q4nx import lm_head as LM
        from air_examples.llms.qwen36_35b_a3b_q4nx import prefill as P

        self.bf16 = bfloat16
        self.maxl = int(os.environ.get("Q36_MAXL", "2048"))
        if max_seq > self.maxl:
            raise SystemExit(
                f"sequences of {max_seq} tokens need a decode built with "
                f"MAXL >= {max_seq} (Q36_MAXL is {self.maxl})"
            )
        fused = os.environ.get("FUSED_PREFILL_DIR")
        if not fused or not (Path(fused) / "manifest.json").is_file():
            raise SystemExit(
                f"FUSED_PREFILL_DIR={fused!r}: no fused prefill build "
                "(make compile-fused-prefill)"
            )
        self.max_prompt = json.loads((Path(fused) / "manifest.json").read_text())[
            "max_len"
        ]
        waves = W.N_LAYERS // Dec.PER_WAVE
        layers = list(range(W.N_LAYERS))
        arts = Dec.compile_all(waves, self.maxl)
        self.w = w = W.Qwen36Q4nx()
        nw = np.asarray(w.final_norm()).astype(bfloat16)
        y = np.zeros((LM.NCOL, LM.ROUNDS, LM.NROW * LM.RB), bfloat16)
        # the device is held from the first context to the last dispatch, as
        # the inference driver holds it
        self.lock = filelock.FileLock(os.path.join(tempfile.gettempdir(), "npu.lock"))
        self.lock.acquire()
        self.npu = Dec.Q36Decoder(
            arts,
            w,
            layers,
            [nw, LM.pack_weights(w), y],
            waves,
            Dec.PER_WAVE,
            self.maxl,
            P.WE_SLACK,
        )
        self.pf = P.Qwen36Prefill(Path(fused), w, layers)
        self.pos = 0

    def _embed(self, t):
        return np.asarray(self.w.embed([int(t)])[0]).astype(self.bf16)

    def _prefill(self, prompt_tokens):
        ids = [int(t) for t in prompt_tokens]
        if len(ids) > self.max_prompt:
            raise ValueError(
                f"{len(ids)} tokens exceed the prefill's {self.max_prompt}"
            )
        return ids, self.pf.prefill(ids)

    def _head(self, row, L):
        return np.asarray(self.npu.head(row.astype(self.bf16), L), np.float32)

    def prefill(self, prompt_tokens: np.ndarray) -> PrefillRecord:
        ids, x = self._prefill(prompt_tokens)
        self.npu.seed(self.pf)
        logits = self._head(x[-1], len(ids))
        # its hw contexts slow the decode's dispatches; prefill() resumes it
        self.pf.suspend()
        self.pos = len(ids)
        # The decode runs all 40 layers in one dispatch and the prefill keeps
        # no per-layer probes: one empty dict per layer for the diagnosis
        # lens, which skips layers without data.
        return PrefillRecord(
            layer_intermediates=[{} for _ in range(W.N_LAYERS)],
            final_hidden_normed=np.empty((0,), dtype=np.float32),
            logits_at_pred=logits,
            top1_token=int(logits.argmax()),
        )

    def prefill_logits(self, prompt_tokens: np.ndarray, logits_from: int):
        """Logits of the prompt's rows from logits_from on, from one prefill,
        each row through the decode's LM head (accuracy.py --path prefill,
        lm_eval_npu.py loglikelihood). The decode state is left as it was."""
        ids, x = self._prefill(prompt_tokens)
        rows = [self._head(x[r], r + 1) for r in range(logits_from, len(ids))]
        self.pf.suspend()
        return np.stack(rows)

    def decode_step(self, input_token: int, current_pos: int) -> DecodeStepRecord:
        assert current_pos == self.pos, (current_pos, self.pos)
        if current_pos + 1 > self.maxl:
            raise ValueError(f"position {current_pos} is past the decode's {self.maxl}")
        logits = np.asarray(
            self.npu.step(self._embed(input_token), current_pos + 1), np.float32
        )
        self.pos += 1
        return DecodeStepRecord(lm_head_logits=logits, top1_token=int(logits.argmax()))

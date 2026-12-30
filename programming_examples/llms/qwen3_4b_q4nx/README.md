# QWEN3-4B Q4NX prefill + decode on AMD NPU2

Qwen3-4B in MLIR-AIR, reproducing FastFlowLM's mechanism end to end on the NPU:

- **prefill** — the shared [fused prefill device](../shared/fused_prefill/):
  every op of a 128-token chunk (the Q/K/V, O, gate/up, down and LM-head GEMMs
  and GQA attention) on one configured device. The host runs a layer at a time
  over the prompt's chunks and does the RMSNorms, per-head QK-norm, RoPE, the
  gate x up product and the residuals itself, overlapped with the device's work
  on the next chunk.
- **decode** — **one NPU dispatch = 36 decoder layers + the LM head**, reading
  and appending a shared per-layer KV cache seeded by the prefill. One full ELF
  serves every context length up to `ATTN_MAXL`.

Weights are Q4NX, dequantized on the cores in both halves; the prefill's tied
LM head runs on the bf16 embedding.

Qwen3-4B is the DFlash speculative-decoding **target** model (see
[`dflash/qwen3_4b`](../dflash/qwen3_4b/)); this is the
driver that makes it a real, runnable NPU target rather than a stand-in. It is
the same shared superkernel engine in
[`programming_examples/fused_decode`](../../fused_decode/) the other Q4NX
examples use, selected with `DECODE_MODEL=qwen3-4b`.

## Run

Prerequisites:

- NPU2 (Strix / AIE2P) + XRT, and a Peano (llvm-aie) install
- `source utils/env_setup.sh` (see the repo README)
- Weights: `FastFlowLM/Qwen3-4B-NPU2` from the Hub (single `model.q4nx`
  safetensors bundle). Override the source with
  `MODEL_SOURCE=<repo id | local dir | model.q4nx path>`.
- Python deps on top of the base environment: `pip install -r requirements.txt`
  (`huggingface_hub` for the bundle, `transformers` for the tokenizer).

```bash
# Build everything, weight-free: the fused prefill (into _fused_prefill/) and
# the decode (the full ELF + the xclbin templates) at ATTN_MAXL=LBUILD=2048.
make compile

# ...or just one half:
make compile-fused-prefill      # prompts up to 2048 tokens; FUSED_MAX_LEN=<n> for longer
make compile-decode LBUILD=16   # small decode (Paris gate only)
make compile-prefill            # the per-op prefill ELFs (CTX=2048), for FUSED_PREFILL_DIR=

# Correctness gate: top-k token-set inclusion vs HF bf16 (k=5, 32 tokens).
make verify       # 2-prompt CI slice;  make verify-full  sweeps every prompt

# Demo run: greedy decode, prints a *** PARIS *** verdict against a recorded
# 10-token continuation.
make run

# Per-op prefill only (no decode loop, no reference) -- first-token 12095 smoke.
make prefill      # or: make verify-paris

# A single Q&A turn on your own prompt.
make ask PROMPT="What is the capital of France?" N_TOKENS=32

# Interactive chat, streaming.
make chat N_TOKENS=64

# Decode throughput over N_TOKENS tokens (needs the production decode).
make profile N_TOKENS=64

# The alternatives: the per-op prefill, and the xclbin decode with host
# instruction patching.
make run FUSED_PREFILL_DIR=
make run DECODE_ELF=0
```

## Verification

`make verify` is the shared gate every `llms/` example uses: top-k token-set
inclusion (k=5, first divergence over 32 greedy tokens) of the NPU q4nx run
against an HF **bf16** reference, driven through
[`verify_adapter.py`](verify_adapter.py) and `llms/verify/`, on the same
prefill and decode as `make run`. It runs a 2-prompt slice; `make verify-full`
runs all 8 prompts.

**The reference is `Qwen/Qwen3-4B`.** `FastFlowLM/Qwen3-4B-NPU2`'s model card
declares that as `base_model`, and Qwen3 unifies the base and instruct variants
in one checkpoint, so both `MODEL_CHOICES` map to it. It is ungated, so CI
needs no license grant.

The Paris gate (`make run`, greedy, prompt "The capital of France is") decodes
to `" Paris. The capital of Germany is Berlin. The"` — fluent and factually
correct, recorded as `PARIS_GREEDY`.

## Performance

Decode and prefill are measured nightly on the LLMs on NPU page:
[decode](https://xilinx.github.io/mlir-air/dev/llms/#decode-throughput-vs-context-toks),
[prefill](https://xilinx.github.io/mlir-air/dev/llms/#prefill-latency-vs-prefill-length-ttft-ms).
Locally, `make profile` measures decode and `make profile-fused-prefill` the prefill.
The page's [speculative decoding](https://xilinx.github.io/mlir-air/dev/llms/#speculative-decoding)
section covers this model as the DFlash target.

## Model config

Same topology as [`qwen3_8b_q4nx`](../qwen3_8b_q4nx/) (DH=128, GQA4, per-head
qk-norm, single-theta RoPE, standard 2-norm pre-norm) at smaller dims, plus one
structural difference:

| | |
|---|---|
| model dim / head dim | 2560 / 128 |
| attention | 32 query heads, 8 KV heads (GQA 4), scale 1/sqrt(128) |
| MLP | intermediate 9728, SwiGLU |
| layers / vocab | 36 / 151936 (**tied** — the head is the embedding table, re-quantized) |
| norms | 2 per layer (input, post-attention), plain `w`, eps 1e-6 |
| RoPE | single theta 1e6, half-split |
| extras | qk-norm (RMSNorm over head_dim, before RoPE); the q-projection is decoupled from the hidden dim (32*128=4096 != 2560), so o-proj is a non-square 2560x4096 contraction |

## Design

### Prefill

`make compile` builds the shared fused prefill device for this model
(`qwen3_4b_q4nx` in
[`shared/fused_prefill/models.py`](../shared/fused_prefill/models.py)) into
`_fused_prefill/`. The device and engine are described in
[`shared/fused_prefill`](../shared/fused_prefill/) (`device.py`, `engine.py`,
`dense.py`): one PDI whose herds loop forever and take their work from RTPs, so
the ops differ only in their insts. The device runs the GEMMs (the gate GEMM
applies the SiLU as it drains) and GQA attention; the host does the norms, the
per-head QK-norm, RoPE, the gate x up product and the residuals, chunk by
chunk, overlapped with the device. The tied LM head is a bf16 GEMM over the
embedding.

The longest prompt is the build's `max_len` (2048, or `FUSED_MAX_LEN` at build
time); a longer prompt is rejected, not split. The prefill's per-layer roped-K /
raw-V records seed the decode's KV buffers (`FusedDecoder.seed_kv`) before the
first decode dispatch, and the prefill releases its hardware context to the
decoder.

#### Per-op prefill (`FUSED_PREFILL_DIR=`)

Built by `make compile-prefill`; `make prefill`, `make verify-paris` and
`make profile-prefill` run it, and the drivers fall back to it when
`FUSED_PREFILL_DIR` holds no build. It is a thin driver over the
config-parameterized builders in [`qwen3_4b`](../qwen3_4b/) — same Qwen3 shape,
different constants — at a fixed padded context `CTX`.
`qwen3_4b_q4nx_weights.py` supplies the config and builds that example's
`LlamaWeights`/`LayerWeights` from the `model.q4nx` bundle, dequantized on the
host at load.

### Decode

The decode is the shared [`fused_decode`](../../fused_decode/) engine; its
[Design](../../fused_decode/README.md#design) section covers both artifacts.
`make compile-decode` builds the **full ELF** (`decode_scratchpad.*`, the
default): one artifact for every context length in `[1, ATTN_MAXL]`, where the
KV-append slot, the attention mask threshold and the readback block counts are
mlir-aie scratchpad parameters the host writes each dispatch
([`decode_elf.py`](../../fused_decode/decode_elf.py)). It needs a pyxrt with
`run.get_ctrl_scratchpad_bo()`. `DECODE_ELF=0` selects the xclbin instead: the
two templates `decode_L<LBUILD>` + `decode_L<LBUILD-1>` the same target builds,
with the per-token instruction words patched on the host by `DecodeInstsGen`.

Prompt plus generated tokens must fit in `ATTN_MAXL` (`LBUILD`); generation
stops there.

Two model deltas from [`qwen3_8b_q4nx`](../qwen3_8b_q4nx/), both load-bearing:

- **Non-paired egress (`PAIR_ROWS=1`).** K=2560 is odd in paired-row units
  (`ROW_BLOCK*NCX*NCY*PAIR_ROWS`), so every phase uses the non-paired divisor,
  same as `gemma3_4b_q4nx` and `qwen25_7b_q4nx`.
- **Tied LM head.** `tie_word_embeddings=true`: the head is
  `model.embed_tokens.weight`, re-quantized, not a separate Q4NX `lm_head`
  tensor (`qwen3_4b_q4nx_requant.py`'s tied-head branch, mirroring
  `llama32_1b_q4nx`'s pattern rather than `qwen3_8b_q4nx`'s untied one).

No weight-BO split is needed (unlike `qwen3_8b_q4nx`'s `DECODE_WGROUP=9`): the
total decode weight is ~2.1 GiB (36 layers at K=2560), under the 4 GiB one-BO
shim-BD-offset limit.

**`fused_decode/models/qwen3-4b.h`'s `GLU_SLICE` must be 512, not 1024.** The
Python builder computes its own `GLU_SLICE` from this model's *own* egress
round parity (`GLU_PKTS = 2 if (ROUNDS_PER_DEST[GLU_DEST]//2) % 2 == 0 else 1`)
— for qwen3-4b that evaluates `GLU_PKTS=1`, i.e. `GLU_SLICE=512`, the same odd-
parity case `qwen2.5-7b.h` already documents and sets `GLU_SLICE=512` for
("18944/1024 = 37 slices is odd"). A kernel built at the wrong `GLU_SLICE`
still compiles and dispatches — it just consumes/produces GLU slices at double
the width the IR is actually feeding it, so the FFN/down-projection's
contribution to the residual comes out silently zero, every layer. There is no
compile-time or runtime error; the only symptom is wrong decode output from
the very first generated token, with prefill (which does not go through this
kernel) unaffected. Confirmed via `DECODE_ACC_STOP` (an existing debug knob
that drops the accumulate-add from a chosen pipeline stage without changing
control flow): the broken build's full-layer output was byte-identical to a
build with the FFN's contribution explicitly zeroed for all 36 layers.

### Key files

| file | role |
|---|---|
| `qwen3_4b_q4nx_inference.py` | driver: fused (or per-op) prefill for the KV seed + first token, then the fused NPU decode loop |
| `../shared/fused_prefill/` | the fused prefill device, its build (`fused_prefill.mk`) and host engine (`dense.py`) |
| `qwen3_4b_q4nx_prefill.py` | per-op prefill (`FUSED_PREFILL_DIR=`): thin driver over the `qwen3_4b` builders + its `causal_lm` interface |
| `qwen3_4b_q4nx_weights.py` | `model.q4nx` loader, Q4NX dequant, tied-head accessor, RoPE LUTs |
| `qwen3_4b_q4nx_requant.py` | Q4NX re-quantization helper (2 norm stacks + the tied lm-head) |
| `Makefile` | build / run / verify / verify-full / verify-paris / diagnosis / profile |
| `verify_adapter.py` | Binds the Q4NX prefill + fused decode to the shared `verify/` runner contract |
| `../../fused_decode/models/qwen3-4b.h` | kernel-side model config |
| `../../fused_decode/fused_decode.py` | the shared superkernel IR builder |
| `../../fused_decode/decode_elf.py` | full-ELF decode: the per-dispatch scratchpad parameters |

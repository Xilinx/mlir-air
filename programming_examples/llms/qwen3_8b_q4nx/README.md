# QWEN3-8B Q4NX prefill + decode on AMD NPU2

This implementation reimplements the corresponding AMD NPU LLM design,
originally developed by the [FastFlowLM](https://github.com/ROCm/FastFlowLM)
team, using the higher-level abstractions of the MLIR-AIR dialect.

Qwen3-8B in MLIR-AIR, reproducing FastFlowLM's mechanism end to end on the NPU:

- **prefill** — the shared [fused prefill device](../shared/fused_prefill/):
  every op of a 128-token chunk (the Q/K/V, O, gate/up, down and LM-head GEMMs
  and GQA attention) on one configured device. The host runs a layer at a time
  over the prompt's chunks and does the RMSNorms, per-head QK-norm, RoPE, the
  gate x up product and the residuals itself, overlapped with the device's work
  on the next chunk.
- **decode** — **one NPU dispatch = 36 decoder layers + the LM head**, reading
  and appending a shared per-layer KV cache seeded by the prefill. One full ELF
  serves every context length up to `ATTN_MAXL`.

Weights are Q4NX throughout, dequantized on the cores in both halves.

This is the largest model on the shared superkernel engine in
[`programming_examples/fused_decode`](../../fused_decode/), selected with
`DECODE_MODEL=qwen3-8b`. Its decode weights exceed what one buffer can address,
so they are split as described under [Decode](#decode).

## Run

Prerequisites:

- NPU2 (Strix / AIE2P) + XRT, and a Peano (llvm-aie) install
- `source utils/env_setup.sh` (see the repo README)
- Weights: `FastFlowLM/Qwen3-8B-NPU2` from the Hub (single `model.q4nx`
  safetensors bundle, ~5.6 GB). Override the source with
  `MODEL_SOURCE=<repo id | local dir | model.q4nx path>`.
- Python deps on top of the base environment: `pip install -r requirements.txt`
  (`huggingface_hub` for the bundle, `transformers` for the tokenizer).
- ~6 GB of host memory for the decode weight BOs (five buffers, see below).

```bash
# Build everything, weight-free: the fused prefill (into _fused_prefill/) and
# the decode (the full ELF + the xclbin templates) at ATTN_MAXL=LBUILD=2048.
make compile

# ...or just one half:
make compile-fused-prefill      # prompts up to 2048 tokens; FUSED_MAX_LEN=<n> for longer
make compile-decode LBUILD=64   # small decode (short prompts only)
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

# Interactive chat, streaming. The engine is built once and held across turns,
# so only the first turn pays the model load. Turns are independent.
make chat N_TOKENS=64

# Decode throughput over N_TOKENS tokens (needs the production decode).
make profile N_TOKENS=64

# A local bundle instead of the Hub.
make run MODEL_SOURCE=/path/to/Qwen3-8B-NPU2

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

**The reference is `Qwen/Qwen3-8B`.** FastFlowLM's model card for
`FastFlowLM/Qwen3-8B-NPU2` declares that as `base_model`, and Qwen3 unifies the
base and instruct variants in one checkpoint, so both `MODEL_CHOICES` map to it.
It is ungated, so CI needs no license grant.

Two cheaper checks sit beside the gate. `make verify-paris` is a first-token
smoke on the per-op prefill alone (no decode, no reference), and `make run` prints a `*** PARIS ***` verdict against a recorded
10-token greedy continuation — a demo self-check, not the gate. At 64 tokens the
demo continues coherently and factually (`" Paris. The capital of Italy is Rome.
The capital of Germany is Berlin. ..."`).

## Performance

Decode and prefill are measured nightly on the LLMs on NPU page:
[decode](https://xilinx.github.io/mlir-air/dev/llms/#decode-throughput-vs-context-toks),
[prefill](https://xilinx.github.io/mlir-air/dev/llms/#prefill-latency-vs-prefill-length-ttft-ms).
Locally, `make profile` measures decode and `make profile-fused-prefill` the prefill.

## Model config

Verified against FastFlowLM's `Qwen3-8B-NPU2` packaging and the HF config:

| | |
|---|---|
| model dim / head dim | 4096 / 128 |
| attention | 32 query heads, 8 KV heads (GQA 4), scale 1/sqrt(128) |
| MLP | intermediate 12288, SwiGLU |
| layers / vocab | 36 / 151936 (**untied** — a separate Q4NX `lm_head`) |
| norms | 2 per layer (input, post-attention), plain `w`, eps 1e-6 |
| RoPE | single theta 1e6, half-split |
| extras | qk-norm (RMSNorm over head_dim, before RoPE); no sliding window, no embed scale |

## Design

### Prefill

`make compile` builds the shared fused prefill device for this model
(`qwen3_8b_q4nx` in
[`shared/fused_prefill/models.py`](../shared/fused_prefill/models.py)) into
`_fused_prefill/`. The device and engine are described in
[`shared/fused_prefill`](../shared/fused_prefill/) (`device.py`, `engine.py`,
`dense.py`): one PDI whose herds loop forever and take their work from RTPs, so
the ops differ only in their insts. The device runs the GEMMs (the gate GEMM
applies the SiLU as it drains; the LM head is the untied Q4NX `lm_head`) and
GQA attention; the host does the norms, the per-head QK-norm, RoPE, the gate x
up product and the residuals, chunk by chunk, overlapped with the device.

The longest prompt is the build's `max_len` (2048, or `FUSED_MAX_LEN` at build
time); a longer prompt is rejected, not split. The prefill's per-layer roped-K /
raw-V records seed the decode's KV buffers (`FusedDecoder.seed_kv`) before the
first decode dispatch, and the prefill releases its hardware context to the
decoder.

#### Per-op prefill (`FUSED_PREFILL_DIR=`)

Built by `make compile-prefill`; `make prefill`, `make verify-paris` and
`make profile-prefill` run it, and the drivers fall back to it when
`FUSED_PREFILL_DIR` holds no build. It is a **thin driver over the
config-parameterized builders in [`qwen3_4b`](../qwen3_4b/)** — same Qwen3
shape, different constants — at a fixed padded context `CTX`, rather than a
self-contained clone. `qwen3_8b_q4nx_weights.py` supplies the config and builds
that example's `LlamaWeights`/`LayerWeights` from the `model.q4nx` bundle,
dequantized on the host at load.

Three things at 8B are not just bigger constants on this path:

- **`q_dim == emb_dim`.** Both are 4096, so the decoupled O-projection builder
  degenerates to a square 2048x4096x4096 GEMM. It is parameterized on
  `(q_dim, emb_dim)` and needs no special case.
- **The LM head GEMV needs three non-default knobs at K=4096.** The defaults
  blow two budgets: L2 needs `herd_m * tile_m * (K+1) * 2 <= 512 KiB` (so
  `herd_m * tile_m <= 63`, which the default 64 misses by 128 B), and
  `m_input=4` puts the ping-pong L1 A tiles at 2x32 KiB, all of L1. `herd_m`
  **must stay 8** — `herd_m=4` compiles and then hangs the dispatch. So:
  `herd_m=8, tile_m=4, m_input=2`, plus `compile_mv(tile_m=4)` because `mv.o` is
  keyed to `tile_m` through `DIM_M_OUTPUT`.
- **A separate Q4NX `lm_head`.** Qwen3-8B does not tie embeddings, so the
  requant emits a real vocab weight slab rather than reusing the embedding.

All four GEMM shapes (2048x4096x{4096,1024,12288} and 2048x12288x4096) are in
`kernel_registry/details/GEMM_bf16_in_bf16_out.json`; `gemm_config` raises on an
unregistered shape, so they must be there before the per-op prefill will build.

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

Qwen3-8B differs from the other models on this engine in
two model-level ways — 2 norms rather than Gemma's 4-norm sandwich, and qk-norm
folded into the packed `rope_w` slab — and in one engine-level way that is
specific to its size:

**The weight buffer had to be split (`DECODE_WGROUP`).** A shim BD's byte offset
is a `uint32` all the way down (`aie.dma_bd $offset` -> `aiex.npu.address_patch
$arg_plus` -> `uint32_t patchedArgPlus` in `AIETargetNPU`), so **one BO is only
addressable over a 4 GiB span**. Qwen3-8B's 36 layers are 4.04 GiB of Q4NX
weights and the lm-head adds 0.37 GiB more; past layer 33 the offsets wrap to
near the buffer start, the model reads layer-0 weights, and every logit comes
back NaN. Smaller models on this engine (llama-3.2-3b at 1.87 GiB, gemma3-4b at
2.26 GiB) fit in one BO.

`DECODE_WGROUP=G` splits the weights over `ceil(36/G)` layer buffers plus a
dedicated lm-head buffer, each addressed from its own base. This example uses
**G=9**: four 1.01 GiB groups (4x under the limit) and a 0.37 GiB lm-head, nine
buffer args, still **one dispatch**. That is the same layer-invariant addressing
FastFlowLM gets by binding one BO per layer, except FLM needs 36 dispatches (and
an XRT runlist) to do it, because their runtime sequence is one reusable program
with one weight arg. Ours is fully unrolled before BD assignment, so each wave's
BDs can name a different arg inline.

The selection is an `scf.index_switch` on the wave induction variable, one arm
per group, wrapped around the weight feeds. Once
`aie-unroll-runtime-sequence-loops` makes the IV constant, `AIRRtToNpuPass`
folds the switch to its single taken arm — the split costs **zero** extra BDs in
the final sequence (verified: 1372 `dma_bd` split and unsplit alike, with the
weight BDs simply re-attributed across args).

Two constraints on that mechanism, both load-bearing:

1. The selector may only use ops in the post-unroll fold set
   (cmpi/select/index_cast/ext/addi/subi/muli). `iv / G` and `iv % G` are the
   obvious spelling and do **not** fold — `divui`/`remui` are not in the set, so
   the switch survives and an `index_switch` cannot parent
   `aiex.dma_configure_task_for`. A nested `select` chain over the group
   boundaries folds fine.
2. The switch must wrap the whole phase fan, not each column. The cross-channel
   phase barrier opens a new phase group at every block boundary, and each
   switch arm is its own block — a per-column switch shrinks the phase group
   from 2*NCX channels to 2 and deadlocks the dispatch.

`DECODE_WGROUP=0` (the default) is a no-op: the emitted IR is that of an
unsplit build, for every model.

**The decode core stack also had to shrink.** At K=4096 the seven K-wide L1
activation buffers are 7x8 KiB, so the engine's default `stack_size=10240`
overflows the 64 KiB core. Its `_MODELS` entry in `fused_decode.py` sets
`DECODE_STACK=6144`.

### Key files

| file | role |
|---|---|
| `qwen3_8b_q4nx_inference.py` | driver: fused (or per-op) prefill for the KV seed + first token, then the fused NPU decode loop; binds the `DECODE_WGROUP` buffers |
| `../shared/fused_prefill/` | the fused prefill device, its build (`fused_prefill.mk`) and host engine (`dense.py`) |
| `qwen3_8b_q4nx_prefill.py` | per-op prefill (`FUSED_PREFILL_DIR=`): thin driver over the `qwen3_4b` builders + its `causal_lm` interface |
| `qwen3_8b_q4nx_weights.py` | `model.q4nx` loader, Q4NX dequant, RoPE LUTs, numpy reference |
| `qwen3_8b_q4nx_requant.py` | Q4NX re-quantization helper (2 norm stacks + the untied lm_head) |
| `Makefile` | build / run / verify / verify-full / verify-paris / diagnosis / profile |
| `verify_adapter.py` | Binds the Q4NX prefill + fused decode to the shared `verify/` runner contract |
| `../../fused_decode/models/qwen3-8b.h` | kernel-side model config |
| `../../fused_decode/fused_decode.py` | the shared superkernel IR builder |
| `../../fused_decode/decode_elf.py` | full-ELF decode: the per-dispatch scratchpad parameters |

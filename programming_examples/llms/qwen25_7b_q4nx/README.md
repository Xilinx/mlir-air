# QWEN2.5-7B Q4NX prefill + decode on AMD NPU2

This implementation reimplements the corresponding AMD NPU LLM design,
originally developed by the [FastFlowLM](https://github.com/ROCm/FastFlowLM)
team, using the higher-level abstractions of the MLIR-AIR dialect.

Qwen2.5-7B-Instruct in MLIR-AIR, reproducing FastFlowLM's mechanism end to end on
the NPU:

- **prefill** — the shared [fused prefill device](../shared/fused_prefill/):
  every op of a 128-token chunk (the Q/K/V, O, gate/up, down and LM-head GEMMs
  and GQA attention) on one configured device. The host runs a layer at a time
  over the prompt's chunks and does the RMSNorms, the q/k/v bias, RoPE, the
  gate x up product and the residuals itself, overlapped with the device's work
  on the next chunk.
- **decode** — **one NPU dispatch = 28 decoder layers + the LM head**, reading and
  appending a shared per-layer KV cache seeded by the prefill. One full ELF
  serves every context length up to `ATTN_MAXL`.

Weights are Q4NX throughout, dequantized on the cores in both halves.

This is a **`HAS_QKV_BIAS`** model on the shared superkernel engine in
[`programming_examples/fused_decode`](../../fused_decode/), selected with
`DECODE_MODEL=qwen2.5-7b`.

## Run

Prerequisites:

- NPU2 (Strix / AIE2P) + XRT, and a Peano (llvm-aie) install
- `source utils/env_setup.sh` (see the repo README)
- Weights: nothing to fetch beyond the ungated `Qwen/Qwen2.5-7B-Instruct`
  checkpoint (see [Weights](#weights))
- Python deps on top of the base environment: `pip install -r requirements.txt`
- **~33 GB of host RAM.** Peak is the load phase, not the run: the bf16
  checkpoint, the Q4NX dequant and the resident BOs (five decode weight
  buffers, 4x0.95 GB + 0.32 GB) are live together.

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

# Demo run: greedy decode, prints a *** PARIS *** verdict.
make run

# Per-op prefill only (no decode loop, no reference) -- first-token 12095 smoke.
make prefill      # or: make verify-paris

# A single Q&A turn on your own prompt.
make ask PROMPT="What is the capital of France?" N_TOKENS=32

# Interactive chat, streaming. The engine is built once and held across turns.
make chat N_TOKENS=64

# Decode throughput over N_TOKENS tokens (needs the production decode).
make profile N_TOKENS=64

# A local bundle instead of the default repo id.
make run MODEL_SOURCE=/path/to/qwen25_7b_q4nx_bundle

# The alternatives: the per-op prefill, and the xclbin decode with host
# instruction patching.
make run FUSED_PREFILL_DIR=
make run DECODE_ELF=0
```

### Weights

Unlike the [Qwen3-8B sibling](../qwen3_8b_q4nx/), there is no bundle to
download: **FastFlowLM publishes no Qwen2.5-7B NPU2 model** — their Qwen2.5 line
stops at 3B. So this example quantizes the upstream bf16 checkpoint itself, the
way the [Qwen2.5-3B Q4_0 sibling](../qwen25_3b_q4/) does for the analogous
reason, and needs nothing beyond an ungated HF repo:

```bash
make run                                   # MODEL_SOURCE=Qwen/Qwen2.5-7B-Instruct
make run MODEL_SOURCE=/path/to/checkpoint  # or a local checkpoint dir
```

Every projection is rounded onto the Q4NX grid at load by the **same**
quantizer the decode cascade cache uses (`host_weights.requant_q4k`): the fused
prefill reads the checkpoint through `HFBundle` in
[`shared/fused_prefill/packing.py`](../shared/fused_prefill/packing.py), the
per-op prefill through `quantize_dequantize_q4nx`. So the prefill and the fused
decode see the same weights, and the prefill models the 4-bit datapath the
hardware actually runs rather than flattering it with bf16. Norms and the q/k/v biases stay bf16, as in the
reference design.

A `model.q4nx` bundle is still accepted (`MODEL_SOURCE=<dir with model.q4nx>`)
for anyone who has one. Note that FastFlowLM's converter writes its Qwen2.5
output through a custom nibble interleave
(`q4nx/gguf_tensor.py: transform_nibble_layout`) that their Llama/Qwen3 bundles
do not use, so a Qwen2.5 bundle is **not** byte-interchangeable with those — the
loader here implements the Llama/Qwen3 layout.

## Verification

`make verify` is the shared gate every `llms/` example uses: top-k token-set
inclusion (k=5, first divergence over 32 greedy tokens) of the NPU q4nx run
against an HF **bf16** reference, driven through
[`verify_adapter.py`](verify_adapter.py) and `llms/verify/`, on the same
prefill and decode as `make run`. It runs a 2-prompt slice; `make verify-full`
runs all 8 prompts.

**The reference is `Qwen/Qwen2.5-7B-Instruct`** — the very checkpoint the NPU
weights are quantized from, so the gate measures the 4-bit loss and nothing else.
Ungated, so CI needs no license grant. Not `Qwen2.5-7B-Instruct-1M`: same
geometry, but it ropes at theta 1e7 instead of 1e6.

## Performance

Decode and prefill are measured nightly on the LLMs on NPU page:
[decode](https://xilinx.github.io/mlir-air/dev/llms/#decode-throughput-vs-context-toks),
[prefill](https://xilinx.github.io/mlir-air/dev/llms/#prefill-latency-vs-prefill-length-ttft-ms).
Locally, `make profile` measures decode and `make profile-fused-prefill` the prefill.

## Model config

Verified against the HF `config.json` and FastFlowLM's own
`generic_decoding_layer/models/qwen2.5-7b.h`:

| | |
|---|---|
| model dim / head dim | 3584 / 128 |
| attention | 28 query heads, 4 KV heads (GQA 7), scale 1/sqrt(128) |
| MLP | intermediate 18944, SwiGLU |
| layers / vocab | 28 / 152064 (**untied** — a separate Q4NX `lm_head`) |
| norms | 2 per layer (input, post-attention), plain `w`, eps 1e-6 |
| RoPE | single theta 1e6, half-split |
| extras | **q/k/v projection bias**; no qk-norm, no sliding window, no embed scale |

## Design

### Prefill

`make compile` builds the shared fused prefill device for this model
(`qwen25_7b_q4nx` in
[`shared/fused_prefill/models.py`](../shared/fused_prefill/models.py), codec
`hf`) into `_fused_prefill/`. The device and engine are described in
[`shared/fused_prefill`](../shared/fused_prefill/) (`device.py`, `engine.py`,
`dense.py`): one PDI whose herds loop forever and take their work from RTPs, so
the ops differ only in their insts. The device runs the GEMMs (the gate GEMM
applies the SiLU as it drains; the LM head is the untied Q4NX `lm_head`) and GQA
attention; the host adds the q/k/v bias and does the norms, RoPE, the gate x up
product and the residuals, chunk by chunk, overlapped with the device.

The longest prompt is the build's `max_len` (2048, or `FUSED_MAX_LEN` at build
time); a longer prompt is rejected, not split. The prefill's per-layer roped-K /
raw-V records seed the decode's KV buffers (`FusedDecoder.seed_kv`) before the
first decode dispatch, and the prefill releases its hardware context to the
decoder.

#### Per-op prefill (`FUSED_PREFILL_DIR=`)

Built by `make compile-prefill`; `make prefill`, `make verify-paris` and
`make profile-prefill` run it, and the drivers fall back to it when
`FUSED_PREFILL_DIR` holds no build or `MODEL_SOURCE` is a weight source the
fused prefill does not read (`packing.reads`). It is a **thin driver over the
config-parameterized builders in [`qwen25_3b`](../qwen25_3b/)** — same Qwen2.5
block shape, different constants — at a fixed padded context `CTX`, rather than
a self-contained clone. `qwen25_7b_q4nx_weights.py` supplies the config and
builds that example's `LlamaWeights`/`LayerWeights` from the quantized
checkpoint; those containers already carry the `bq`/`bk`/`bv` fields the
`rms_qkv_bias_rope` kernel needs.

Four things at 7B are not just bigger constants on this path:

- **`q_dim == emb_dim`.** Both are 3584, so the O-projection is a square
  2048x3584x3584 GEMM.
- **A separate `lm_head`.** Qwen2.5-7B sets `tie_word_embeddings=false` (the 3B
  ties), so the requant emits a real vocab weight slab rather than reusing the
  embedding.
- **SwiGLU has to be split.** At hidden=18944 a single launch needs 1024 DMA
  iterations and exhausts the shim's 16 buffer descriptors; `herd_x` caps at 8
  and `tile_n` at ~5120 (L1), so the floor is 1024. `swiglu_plan` in
  `qwen25_3b/qwen25_3b_prefill.py` splits it into 2 row chunks of 512 iters
  (SwiGLU is elementwise, so a row split is exact) and returns a single chunk —
  the unchanged path — for every smaller hidden_dim.
- **The gate/up GEMMs stream in K steps.** `INTERMEDIATE_SIZE=18944` is 5.3x
  hidden (2.7-4.0x for every other model in `llms/`), and at hidden 3584 the
  memtile cannot hold their B slices, so they stream A and B in K steps.

Unlike Qwen3-8B at K=4096, the LM-head GEMV needs no unusual tile knobs: the L2 A
stage needs `herd_m * tile_m * (K+1) * 2 <= 512 KiB`, which at K=3584 allows
`herd_m * tile_m <= 73`, so the default 64 fits. Only `m_input` comes down to 2,
because `m_input=4` would put the ping-pong L1 A tiles at 2x28 KiB of a 64 KiB L1.
`tile_m` stays 8, so the default `mv.o` is reused as-is.

All four GEMM shapes (2048x3584x{3584,512,18944} and 2048x18944x3584) are in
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

Qwen2.5-7B differs from the other models on this engine in
two model-level ways and one engine-level way:

**The q/k/v projection bias (`HAS_QKV_BIAS`).** Qwen2.5 is the only family here
whose Q/K/V projections carry a bias. The kernel
(`fused_decode/kernels/rope.cc::add_q_k_v_bias`, shared with the Qwen2.5-3B Q4_0
example) adds the bias in place *before* RoPE, reading it at `rope_w + DH`, and
the engine sizes the `rope_w` slab for it: this model's `ROPE_W_LEN` is
`DH + (DQ+DK+DV) = 128 + 4608 = 4736`. The driver rewrites the whole slab each
position (the cos/sin half changes; the bias half is constant).

**Non-paired proj egress (`PAIR_ROWS=1`).** D=3584 is 7 col-blocks wide, which is
odd in units of the paired egress: `PAIR_ROWS=2` would need
`I2P[0] = 4608/1024 = 4.5`. So this model takes the gemma-style non-paired path,
where each compute tile emits one block into a 4-way memtile gather.

**LM-head vocab chunking is forced, not chosen.** `VOCAB_SIZE_PADDED_FULL =
ceil(152064/3584)*3584 = 154112` → 4816 rowblocks, and `VOCAB_ROWBLKS =
16*VOCAB_I2` at `PAIR_ROWS=1` must divide it, so `UNI_LM * VOCAB_I2 = 301 = 7*43`
and `VOCAB_I2 ∈ {1,7,43,301}`. `K/PAYLOAD = 3584/512 = 7` must divide
`VOCAB_RNDS = VOCAB_I2*PAIR_ROWS`, which drops 1; the tested `2*VOCAB_I2 <= 63`
envelope drops 43 and 301. **`VOCAB_I2=7` is the only legal chunk** → 43 waves of
112 rowblocks. Getting this wrong deadlocks the vocab wave rather than failing
loudly, so the `qwen2.5-7b` entry of `_MODELS` in `fused_decode.py` pairs
`VOCAB_CHUNK_I2=7` with `UNI_LM=43`.

**The weight buffer is split (`DECODE_WGROUP`).** A shim BD's byte offset is a
`uint32` all the way down, so **one BO is only addressable over a 4 GiB span**.
28 layers of Q4NX weights are 3.80 GiB and the lm-head adds 0.32 GiB, so the total
crosses the line. `DECODE_WGROUP=7` splits the layers over four 0.95 GiB buffers
plus a dedicated lm-head buffer — nine buffer args, still **one dispatch**. See
the [Qwen3-8B README](../qwen3_8b_q4nx/README.md#decode) for the mechanism and its
two load-bearing constraints (the selector must fold, and the switch must wrap the
whole phase fan).

### Key files

| file | role |
|---|---|
| `qwen25_7b_q4nx_inference.py` | driver: fused (or per-op) prefill for the KV seed + first token, then the fused NPU decode loop; binds the `DECODE_WGROUP` buffers |
| `../shared/fused_prefill/` | the fused prefill device, its build (`fused_prefill.mk`) and host engine (`dense.py`) |
| `qwen25_7b_q4nx_prefill.py` | per-op prefill (`FUSED_PREFILL_DIR=`): thin driver over the `qwen25_3b` builders + its `causal_lm` interface |
| `qwen25_7b_q4nx_weights.py` | weight sources (HF quantize-on-load, or a `model.q4nx` bundle), RoPE LUTs, numpy reference |
| `qwen25_7b_q4nx_requant.py` | the Q4NX quantizer + the decode cascade cache (2 norm stacks + the untied lm_head) |
| `Makefile` | build / run / verify / verify-full / verify-paris / diagnosis / profile |
| `verify_adapter.py` | Binds the Q4NX prefill + fused decode to the shared `verify/` runner contract |
| `../../fused_decode/models/qwen2.5-7b.h` | kernel-side model config |
| `../../fused_decode/fused_decode.py` | the shared superkernel IR builder |
| `../../fused_decode/decode_elf.py` | full-ELF decode: the per-dispatch scratchpad parameters |

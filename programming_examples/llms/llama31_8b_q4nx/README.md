# LLAMA-3.1-8B Q4NX Inference on AMD NPU2 (MLIR-AIR)

This implementation reimplements the corresponding AMD NPU LLM design,
originally developed by the [FastFlowLM](https://github.com/ROCm/FastFlowLM)
team, using the higher-level abstractions of the MLIR-AIR dialect.

A full **prefill + decode** MLIR-AIR inference for Llama-3.1-8B using **Q4NX**
weights (per-block 4-bit affine quantization, `w = q*scale + min`) on NPU2
(AIE2P). The decoder layer runs **entirely on the AIE array** — attention
included, over a device-resident KV cache — the same mapping FastFlowLM uses.

- **Prefill** — the shared [fused prefill device](../shared/fused_prefill)
  (`make compile`): every op of a 128-token chunk (the Q4NX GEMMs, dequantized on
  the cores, GQA attention and the LM head) on one configured device. The host runs
  a layer at a time over the prompt's chunks and does RMSNorm, RoPE and the
  residuals itself, overlapped with the device's next chunk. Its per-layer roped-K /
  raw-V seed the decode's device KV cache, so the prompt is not replayed token-wise.
  `FUSED_PREFILL_DIR=` selects the per-op prefill (`llama31_8b_q4nx_prefill.py`,
  built by `make compile-prefill`) instead.
- **Autoregressive decode** (`q4nx_decode_8b.py`) — one dispatch per token through
  the [`fused_decode`](../../fused_decode) superkernel at `MODEL_TYPE=LLAMA_3_1_8B`:
  proj → RoPE → flash attention over the on-device KV → O → FFN, ×32 layers, then
  the LM head. No CPU attention, no host KV. The default artifact is one full ELF
  for every context length; `DECODE_ELF=0` selects the xclbin templates the host
  patches per token instead.
- **Host orchestration** — embedding, argmax, chat template, EOS, and streaming
  output between tokens.

NPU weights are FastFlowLM's `model.q4nx` packing of `meta-llama/Llama-3.1-8B-Instruct`
(`FastFlowLM/Llama-3.1-8B-NPU2`), so this example gates with the standard
`make verify` **top-k token-set inclusion vs HF transformers bf16**.

## Run

Prerequisites:

- NPU2 (Strix / AIE2P) + XRT, and a Peano (llvm-aie) install
- `source utils/env_setup.sh` (see the repo README)
- An `llvm-link` from LLVM <23 for `make compile-decode` (the fused_decode
  preflight enforces it). Where the AIR env script puts an LLVM 24 `llvm-link`
  first on `PATH`, prepend a compatible one:
  `export PATH=/usr/lib/llvm-20/bin:$PATH`.
- Weights: `FastFlowLM/Llama-3.1-8B-NPU2` from the Hub (single `model.q4nx`
  safetensors bundle). Override with
  `MODEL_SOURCE=<repo id | local dir | model.q4nx path>`.
- Python deps on top of the base environment: `pip install -r requirements.txt`
- 4.4 GB of host memory for the decode weight BOs (five buffers, see below), and
  ~13 GB more for the per-op prefill's resident per-layer BOs if you select it.

```bash
make compile          # fused prefill (one-time; no weights; per-op: compile-prefill)
make compile-decode   # full-ELF decode + xclbin templates into this dir (no weights)
make run              # 32 layers + LM head on-device, one dispatch per token
make verify           # top-k token-set gate: NPU q4nx vs HF bf16
```

## Verification

`make verify` is the shared gate every `llms/` example uses: top-k token-set
inclusion (k=5, first divergence over 32 greedy tokens) of the NPU q4nx run
against an HF **bf16** reference, driven through
[`verify_adapter.py`](verify_adapter.py) and `llms/verify/`. It runs a 2-prompt
slice; `make verify-full` runs all 8 prompts.

**The reference is `NousResearch/Meta-Llama-3.1-8B-Instruct`**, a faithful
ungated re-upload of the `meta-llama` checkpoint FastFlowLM's bundle names as its
`base_model`. Its config matches the FLM bundle's exactly, including the 3-way
`eos_token_id` list, so CI needs no license grant — the same pattern
`gemma3_4b_q4nx` uses for google's gated Gemma. Point `MODEL_CHOICES` in
`verify_adapter.py` at `meta-llama` instead if you have accepted Meta's license.

`make verify-paris` is a first-token smoke on the per-op prefill (no decode build,
no reference) for bringing that prefill up on its own; it passes when the argmax is
12366 (`" Paris"`). It gates on **"The capital
city of France is called"**, not the bare "The capital of France is" the 1B/3B
siblings use: on the bare phrasing this model ranks `" a"` (16.000) just above
`" Paris"` (15.938), and the HF bf16 reference ranks them the same way, so that
prompt fails a correct build. The "...is called" phrasing puts `" Paris"` 3.4
logits clear.

### Weight fidelity (Q4NX dequant vs HF bf16, layer 0)

`python3 llama31_8b_q4nx_weights.py` — measured on this bundle:

| proj | q | k | v | o | up | gate | down | lm_head |
|---|---|---|---|---|---|---|---|---|
| cosine | 0.99687 | 0.99585 | 0.99523 | 0.99775 | 0.99810 | 0.99860 | 0.99792 | 0.99964 |

Worst 0.99523 — the expected range for this codec.

## Performance

Decode and prefill are measured nightly on the LLMs on NPU page:
[decode](https://xilinx.github.io/mlir-air/dev/llms/#decode-throughput-vs-context-toks),
[prefill](https://xilinx.github.io/mlir-air/dev/llms/#prefill-latency-vs-prefill-length-ttft-ms).
Locally, `make profile` measures decode and `make profile-fused-prefill` the prefill.

## Model config

32 layers, emb_dim=4096, n_heads=32, head_dim=128, n_kv_heads=8 (GQA group=4),
q_dim=4096, kv_dim=1024, hidden_dim=14336, vocab_size=128256, rope_theta=500000
with **llama3 rope scaling factor 8.0**, eps=1e-5, **untied** embeddings
(`lm_head` ≠ `embed_tokens`). Q4NX codec: 32×256 blocks, 32-column groups.
Pure Llama (no QK-norm, no bias).

Two of those differ from the Llama-3.2 siblings and are both load-bearing:

**Untied LM head.** Llama-3.2-1B/3B set `tie_word_embeddings=true`, so their LM
head *is* the embedding matrix, and the shared requant path hard-coded that.
Llama-3.1-8B sets it false and the bundle ships a real quantized `lm_head`.
Measured `cosine(bundle lm_head, embed_tokens) = 0.017` — essentially orthogonal,
so the tied default would have produced a silently wrong model rather than a
build error. `build_requant_cache(..., tie_lm_head=False)` selects the real one.

**RoPE scaling factor 8.0.** Llama-3.1 scales by 8.0, Llama-3.2 by 32.0. This is
also exactly the curve behind FastFlowLM's shared `llama_3b_8b_rope` table:
factor 8.0 reproduces that table to 4e-05 (its print precision), 32.0 is off by
75% and unscaled by 7x. So FLM-faithful and HF-correct coincide here.

## Design

### Prefill

The [fused prefill device](../shared/fused_prefill) (see `device.py` and
`engine.py` there) built for `llama31_8b_q4nx` in `models.py`: one PDI whose herds
loop forever and take their work from RTPs, so the ops of a 128-token chunk differ
only in their insts. Every prompt is prefilled, in `ceil(P/128)` chunks with no
padding, up to the build's `max_len` (2048 in `models.py`, or `FUSED_MAX_LEN`). The
untied LM head runs on the device as Q4NX GEMMs from the bundle's `lm_head`. The
prefill runs in the driver's process; `FusedDecode8B.seed_kv` lays its per-layer
roped-K / raw-V into the device KV cache, and the prefill releases its hw_context
for the decode.

**Per-op prefill (`FUSED_PREFILL_DIR=`).** Also taken when `_fused_prefill/` holds
no build. A thin driver over the config-parameterized `llama32_3b` builders — 8B
shares 3B's `head_dim=128` head-first FA path, so the stitcher/FA builders are
reused rather than re-authored. `llama31_8b_q4nx_weights.py` supplies the config
and builds that example's `LlamaWeights`/`LayerWeights` from the `model.q4nx`
bundle. It pads to `--seq-len` (2048); a prompt shorter than `--prefill-min`
(`Q4NX_PREFILL_MIN`) is replayed through the decode instead. Two things at this
size are not just bigger constants:

- **Two FFN GEMM shapes had to be swept into the kernel registry**
  (2048x4096x14336 gate/up and 2048x14336x4096 down; the attention shapes came
  free from the Qwen3-8B sibling, which shares K=4096). Note that the Qwen3-8B
  N=12288 entry concludes fused-cast is legal only at `tile_k_l2=64` because the
  f32-out B-tile stride must stay under 1048576 — that is **not** what binds at
  N=14336, where `tile_k_l2=128` places and is the registered config.
  `tile_k_l2=256` is uncharacterized: its aiecc build did not finish.
- **The LM-head GEMV needs three non-default knobs at K=4096**, exactly as the
  Qwen3-8B sibling does. L2 needs `herd_m * tile_m * (K+1) * 2 <= 512 KiB`, which
  the default 8x8 misses by 128 B, and `m_input=4` puts the ping-pong L1 A tiles
  at all of L1. `herd_m` **must stay 8** (`herd_m=4` compiles then hangs the
  dispatch), so `herd_m=8, tile_m=4, m_input=2`, plus `compile_mv(tile_m=4)`
  because `mv.o` is keyed to `tile_m` through `DIM_M_OUTPUT`.

### Decode

One dispatch per token through the [`fused_decode`](../../fused_decode)
superkernel at `MODEL_TYPE=LLAMA_3_1_8B`: proj -> RoPE -> flash attention over
the on-device KV -> O -> FFN, x32 layers, then the LM head. No CPU attention, no
host KV. The attention topology is identical to Llama-3.2-1B/3B
(`ATTN_IMPL_2x4x1`, 8 kv heads, DH=128), so the per-CU KV geometry carries over
unchanged; only the proj/FFN widths grow. The decode is built at
`ATTN_MAXL=LBUILD` (2048); prompt plus generated tokens must fit in it. By default
it is one full ELF for every context length: the KV-append slot, the attention
mask threshold and the readback block counts are scratchpad parameters the host
writes each dispatch, which needs a pyxrt with `run.get_ctrl_scratchpad_bo()`.
`DECODE_ELF=0` runs the xclbin templates instead, with the per-token instruction
stream patched on the host; see
[fused_decode/README.md](../../fused_decode/README.md#design).

### Build notes

The decode-side knobs this geometry needs; see Run for the toolchain
requirement and Prefill above for the prefill-side tiling.

- **The weights do not fit one buffer (`DECODE_WGROUP=8`).** A shim BD's byte
  offset is a `uint32` end to end, so a single BO is addressable over at most
  4 GiB. This model's 32 layer slabs plus the lm-head are **4.375 GiB**: the
  offsets wrapped past the boundary and every logit came back NaN. `DECODE_WGROUP`
  splits the weights into four 1.02 GiB layer groups plus a 0.31 GiB lm-head
  buffer, each addressed from its own base, and the host slices its BOs to match
  (read off the engine, not the environment, so the two cannot disagree). The
  value lives in the model's `_MODELS` entry in `fused_decode.py`, and the decode
  build stamps are keyed on it. The full ELF binds the split buffers in the same
  order.
- **The rms/residual core runs a trimmed stack at this size (`DECODE_STACK=8064`).**
  It holds 7 K-sized bf16 buffers; at K=4096 that is 56 KB of the 64 KB L1, so the
  engine's default 10240-byte stack does not fit and buffer allocation fails
  outright. 8064 fits in banks (bank0 = stack + 1 buffer + the 4-byte per-herd RTP)
  and still leaves >2x headroom over the measured worst frame (2112 B). Any model
  at K=4096 hits this same wall.
- **Vocab chunking is `VOCAB_CHUNK_I2=16`, `UNI_LM=8`.** The vocab relay drains
  whole-K blocks, so `K/PAYLOAD = 8` must divide `VOCAB_I2*PAIR_ROWS`; with
  `VOCAB_FULL_ROWBLKS = 4096` the legal set is {4,8,16} and 16 gives the fewest
  host-armed waves. Another value deadlocks the vocab wave.

### Key files

| file | role |
|---|---|
| `llama31_8b_q4nx_inference.py` | driver: fused prefill (KV seed + first token) + fused NPU decode loop |
| `llama31_8b_q4nx_prefill.py` | the per-op prefill (`FUSED_PREFILL_DIR=`): thin driver over the `llama32_3b` builders + its `causal_lm` interface |
| `llama31_8b_q4nx_weights.py` | `model.q4nx` loader, Q4NX dequant, llama3-scaled RoPE LUTs |
| `q4nx_decode_8b.py` | fused decode wrapper: full-ELF (or template) load, split weight BOs, KV seeding, per-token dispatch |
| `decode_bringup_8b.py` | standalone on-device decode bring-up (no prefill), for isolating the decode |
| `Makefile` | build / run / verify / verify-full / verify-paris / diagnosis / profile |
| `verify_adapter.py` | binds the Q4NX prefill + fused decode to the shared `verify/` runner contract |
| `../llama32_1b_q4nx/q4nx_requant.py` | shared Q4NX -> q4k-cascade re-quantization (`tie_lm_head=False` here) |
| `../../fused_decode/models/llama3.1-8b.h` | kernel-side model config |
| `../../fused_decode/fused_decode.py` | the shared superkernel IR builder |
| `../shared/fused_prefill/` | the fused prefill device, its host engine, and this model's `Desc` in `models.py` |

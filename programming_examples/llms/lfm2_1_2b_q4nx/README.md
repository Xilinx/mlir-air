# LFM2-1.2B Q4_0 chatbot on AMD NPU2

This implementation reimplements the corresponding AMD NPU LLM design,
originally developed by the [FastFlowLM](https://github.com/ROCm/FastFlowLM)
team, using the higher-level abstractions of the MLIR-AIR dialect.

A full **prefill + decode** MLIR-AIR inference for
[`LiquidAI/LFM2-1.2B`](https://huggingface.co/LiquidAI/LFM2-1.2B) using **Q4_0**
weights (per-block symmetric 4-bit, `w = q * scale`), exposed as an interactive
chatbot on NPU2 (AIE2P).

**LFM2 is the first non-pure-transformer model in `llms/`.** Only 6 of its 16
layers are attention; the other 10 are `Lfm2ShortConv`, a gated causal depthwise
convolution — and the schedule is irregular (attention at 2, 5, 8, 10, 12, 14),
so nothing here may be driven off a modulo.

- **Fused prefill** (the shared [fused prefill device](../shared/fused_prefill),
  `make compile`) — every op of a 128-token chunk on one configured device: the
  Q4_0 GEMMs (dequantized on the cores), the attention layers' GQA attention and
  the LM head. The host runs a layer at a time over the prompt's chunks and does
  the norms, QK-norm, RoPE, SwiGLU products, residuals and the ShortConv gating
  and depthwise convolution itself, overlapped with the device's next chunk
  (`shared/fused_prefill/lfm2.py`). `FUSED_PREFILL_DIR=` selects the per-op
  prefill (`lfm2_1_2b_q4nx_prefill.py`, built by `make compile-prefill`) instead.
- **Fused per-token decode** (the standalone [`fused_decode`](../../fused_decode)
  example) — one dispatch = **all 16 layers, both types** + LM head. The layer
  type is chosen per wave by a runtime arm, and the kernels branch on it
  internally, so the whole hybrid is one artifact. By default that artifact is a
  full ELF serving every context length; `DECODE_ELF=0` selects the xclbin
  templates instead.
- **Host orchestration** (`lfm2_1_2b_q4nx_inference.py`) — embedding, final
  RMSNorm, sampler, chat template, EOS and streaming between tokens.

## Run

### Prerequisites

```bash
source utils/env_setup.sh
pip install -r requirements.txt        # huggingface_hub, safetensors, transformers
export HF_TOKEN=...                    # checkpoint + tokenizer download
```

### Commands

```bash
# The fused prefill (no weights or NPU needed). `make compile-prefill` builds
#   the 7 per-op prefill ELFs instead.
make compile

# The fused hybrid decode: the full ELF, plus the xclbin templates DECODE_ELF=0
#   and `make decode-gate` run on (no weights needed)
make compile-decode

# Run inference (NPU prefill + fused NPU decode)
make run

# With the decode-throughput / TTFT profiling summary
make profile

# Interactive multi-turn chatbot (streams tokens)
make chat

# Correctness gate: top-k token-set inclusion, NPU q4_0 vs HF bf16
make verify

# Fast weight-integrity smoke: prefill first token -> *** PARIS ***
make verify-paris
```

## Verification

| gate | what it covers | pass condition |
|---|---|---|
| `python3 lfm2_1_2b_q4nx_weights.py --gate` | Q4_0 round-trip on a real tensor | cosine > 0.99 (Q4_0 reaches 0.9953) |
| `make fused-prefill` / `fused-prefill-long` | fused prefill only, one and three chunks, vs the fp32 reference | logit cosine and first token |
| `make verify-paris` | per-op prefill only: weights, schedule, every GEMM's operand order | first token ' Paris' |
| `make decode-gate` | decode only, both layer types interleaved, no prefill | see below |
| `make verify` | **end to end**, top-k token-set inclusion vs HF bf16 | 2 prompts × 32 tokens, k=5 |

`make verify` is the gate that matters, and the one CI runs. The others
exist to localise a failure: they split "the weights are wrong" from "the decode
is wrong" from "the prefill is wrong", which the end-to-end gate cannot.

### Reading the decode gate

`lfm2_1_2b_q4nx_decode_gate.py` scores logits **and** the read-back ShortConv
state per layer. Two things about it are worth knowing before reading a number:

- It uploads **zero q-norm weights** on purpose, which makes every attention
  score 0 and the softmax uniform, so the attention output is exactly
  `V / ATTN_L`. That removes the unrecoverable score scale from the comparison —
  at the cost of not covering RoPE, QK-norm or the score path. `make verify`
  covers those.
- bf16-on-device against an f32 reference **compounds down the residual
  stream**, so cosine falls with depth for reasons that are not defects. Judge
  exactness at one layer (`make _compile_decode_build LAYERS=1`, expect ≥ 0.996) and
  the whole model on cosine plus top-1 agreement. The carried-state check is
  depth-independent by construction: it bounds what one *model layer* adds, not
  the total.

## Performance

Decode and prefill are measured nightly on the
[LLMs on NPU page](https://xilinx.github.io/mlir-air/dev/llms/#decode-throughput-vs-context-toks)
([prefill](https://xilinx.github.io/mlir-air/dev/llms/#prefill-latency-vs-prefill-length-ttft-ms)).
Locally: `make profile` (TTFT and decode tok/s end to end),
`make profile-fused-prefill` (fused prefill time at each of `FUSED_LENGTHS`) and
`make profile-prefill CTX=2048` (warm per-op prefill TTFT).

## Model config

16 layers (6 attention + 10 ShortConv), emb 2048, 32 heads / 8 KV heads,
head_dim 64, hidden 8192, conv_dim 2048, 3 conv taps, vocab 65536, QK-norm.

```
                        ATTENTION (6)              SHORTCONV (10)
                    ---------------------    --------------------------
  RMSNorm(operator_norm) for both
                        Q/K/V proj               in_proj -> [B | C | x]
                        QK-norm (per head)       h = B * x
                        RoPE (theta 1e6)         h = causal_dwconv(h, 3 taps)
                        FlashAttention           y = C * h
                    ------------- both then: -------------
        out_proj -> +residual -> RMSNorm(ffn_norm) -> SwiGLU FFN -> +residual
```

`out_proj` is 2048×2048 for **both** block types, so the ShortConv result lands
where attention output would, and the layer's tail (`out_proj`, residual, FFN)
is the same op for both (one `o_ffn` ELF in the per-op prefill). The decode
streams 0.755 GB of Q4_0 weights per token.

## Design

### The prefill hands the decode TWO regions

A pure transformer passes one thing across the prefill/decode boundary: a KV
cache. LFM2 passes two, because half its layers have no KV at all.

```
  arg4 = [ 16 KV-cache slabs | 16 ShortConv-state slabs ]
```

- attention layers seed a **region-major K/V** slab;
- ShortConv layers seed a **carried state**: the last `conv_L_cache - 1` rows of
  the *pre-convolution* gated signal `h`. Causality here is a left **pad**, not
  a mask, so that state *is* the pad the next token's convolution consumes.

Every layer gets a slot in both regions even though it uses exactly one. That is
deliberate: it keeps the decode's per-layer address a plain `iv * SLAB` and
costs a few hundred KB, where the alternative is an irregular per-layer offset
table threaded through every DMA in the launch.

The prefill runs in a worker subprocess that releases the NPU before the decode
sets up. It hands back the attention layers' roped-K / raw-V, the ShortConv
layers' carried state and the first token, and `FusedDecoder.seed_state` lays
them into the two regions. The fused prefill carries the same state across its
128-token chunks, so the state it hands over is the one the last chunk leaves.

### Why Q4_0 from the fp checkpoint

The device kernels are built `-DQ4_0`: symmetric signed int4, `w = q * scale`,
per 32-element group along the reduction dim, with no offset term. There is no
pre-quantized LFM2 bundle, and re-quantizing an *affine* 4-bit bundle into a
symmetric grid would quantize twice and lose more than starting from full
precision. So the weights are quantized once, from the bf16 checkpoint —
simpler and strictly more accurate. Round-trip cosine is **0.9953**
(`python3 lfm2_1_2b_q4nx_weights.py --gate`); that is the correct bar for Q4_0, not the ~0.997 an affine Q4_1
codec reaches.

### Context length

The fused prefill takes a prompt of any length up to its build's `max_len`
(2048 in `shared/fused_prefill/models.py`, or `FUSED_MAX_LEN` at
`make compile-fused-prefill`) in `ceil(P/128)` chunks with no padding; a longer
prompt is an error. The per-op prefill pads to `--seq-len` (2048).

The decode is built at `ATTN_MAXL = LBUILD` (2048); prompt plus generated tokens
must fit in it. The attention kernel skips fully-masked blocks, so one artifact
is correct at every context length in `[1, ATTN_MAXL]`. In the default full ELF
(`decode_scratchpad.*`) the context-dependent values are mlir-aie scratchpad
parameters the host writes each dispatch, which needs a pyxrt with
`run.get_ctrl_scratchpad_bo()`. With `DECODE_ELF=0` the driver runs the xclbin
templates (`decode_L2048` + `decode_L2047`), patching the L-dependent
instruction words per token (`decode_insts_gen.py`). See
[fused_decode/README.md](../../fused_decode/README.md#design).

> **Trap (xclbin templates).** `compile-decode-elf` refuses `LAYERS`, so a
> bisect build goes to the templates: `make _compile_decode_build LAYERS=N`
> writes a short build under the *same* `decode_L<ATTN_MAXL>.*` name, and the
> template is selected by context reach, not layer count — so with
> `DECODE_ELF=0` a leftover 1-layer build gets picked for a short prompt and
> silently runs one layer of a sixteen-layer model. The driver checks the
> template's own compiled signature and refuses, but `make clean` after a bisect
> is the habit to keep.

### Key files

| file | role |
|---|---|
| `lfm2_1_2b_q4nx_weights.py` | Q4_0 loader: HF bf16 → Q4_0 → bf16, plus the config |
| `../shared/fused_prefill/lfm2.py` | the fused prefill of LFM2 (default); fills the KV cache **and** the conv state |
| `lfm2_1_2b_q4nx_prefill.py` | the per-op prefill (`FUSED_PREFILL_DIR=`); same hand-off |
| `lfm2_1_2b_q4nx_inference.py` | driver: prefill + fused decode + host sampling/chat |
| `lfm2_1_2b_q4nx_decode_gate.py` | decode-only numerics, per layer |
| `verify_adapter.py` | plugs into `llms/verify/` for `make verify` |
| `../../fused_decode/` | the fused hybrid decode builder, its kernels, `decode_elf.py` |

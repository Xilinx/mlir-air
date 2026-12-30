# GEMMA3-4B Q4NX prefill + decode on AMD NPU2

This implementation reimplements the corresponding AMD NPU LLM design,
originally developed by the [FastFlowLM](https://github.com/ROCm/FastFlowLM)
team, using the higher-level abstractions of the MLIR-AIR dialect.

Gemma3-4B (text) in MLIR-AIR, reproducing FastFlowLM's mechanism end to end on
the NPU:

- **prefill** — a batched pass over the padded context: RMSNorm, Q/K/V GEMMs,
  per-head QK-norm, dual-theta RoPE, GQA flash attention (alternating
  sliding-window / global), GELU-tanh GLU and the tied LM head, all on device
  with resident weight BOs.
- **decode** — **one NPU dispatch = 34 decoder layers + the tied LM head**,
  reading and appending a shared per-layer KV cache seeded by the prefill.

Weights are Q4NX throughout (dequantized on device for decode, on the host at
load for prefill).

This is the Gemma sibling of [`llama32_1b_q4nx`](../llama32_1b_q4nx/); both
drive the same superkernel engine in
[`programming_examples/fused_decode`](../../fused_decode/), selected with
`DECODE_MODEL=gemma3-4b`.

## Run

### Prerequisites

- NPU2 (Strix / AIE2P) + XRT, and a Peano (llvm-aie) install
- `source utils/env_setup.sh` (see the repo README)
- Weights: `FastFlowLM/Gemma3-4B-NPU2` from the Hub (single `model.q4nx`
  safetensors bundle, ~3.7 GB). Override the source with
  `MODEL_SOURCE=<repo id | local dir | model.q4nx path>`.
- Python deps on top of the base environment: `pip install -r requirements.txt`
  (`huggingface_hub` for the bundle, `transformers` for the tokenizer).

### Commands

```bash
# Build everything, weight-free: the fused prefill + the decode templates.
# Production decode templates are ATTN_MAXL=2048 (slow to build).
make compile

# ...or just one half:
make compile-prefill            # the 8 prefill ELFs (CTX=2048)
make compile-decode LBUILD=16   # small decode templates (much faster)

# Correctness gate: top-k token-set inclusion vs HF bf16 (k=5, 32 tokens).
make verify       # 2-prompt CI slice;  make verify-full  sweeps every prompt

# Demo run: greedy decode, prints a *** PARIS *** verdict against a recorded
# 10-token continuation.
make run

# Prefill only (no decode loop, no reference) -- first-token 9079 smoke, useful
# when bringing up the prefill on its own.
make prefill      # or: make verify-paris

# A single Q&A turn on your own prompt.
make ask PROMPT="What is the capital of France?" N_TOKENS=32

# Shorter prefill context, and a local bundle instead of the Hub.
make run CTX=2048 MODEL_SOURCE=/path/to/Gemma3-4B-NPU2
```

## Verification

`make verify` is the shared gate every `llms/` example uses: top-k token-set
inclusion (k=5, first divergence over 32 greedy tokens) of the NPU q4nx run
against an HF **bf16** reference, driven through
[`verify_adapter.py`](verify_adapter.py) and `llms/verify/`.

**The reference is `unsloth/gemma-3-4b-it`.** FastFlowLM's own model card for
`FastFlowLM/Gemma3-4B-NPU2` declares `base_model: google/gemma-3-4b-it` and is
tagged `unsloth`, and their converter builds the bundle from
`gemma-3-4b-it-Q4_1.gguf` (`FLM_Q4NX_Converter/convert.py`). unsloth's mirror
carries those weights without google's manual license gate, so CI needs no
license grant.

Gemma3-4B is multimodal, so `AutoModelForCausalLM` returns
`Gemma3ForConditionalGeneration`; its weights bind correctly and a text-only
forward gives text logits (argmax 9079 = `" Paris"` on the canonical prompt), so
the shared `HfRunner` needs no special case. Only the text half is compared —
the NPU example implements only that.

Two cheaper checks sit beside the gate. `make verify-paris` is a prefill-only
first-token smoke (no decode templates, no reference) for bringing the prefill up
on its own, and `make run` prints a `*** PARIS ***` verdict against a recorded
10-token greedy continuation — a demo self-check, not the gate.

## Performance

Decode and prefill are measured nightly on the
[LLMs on NPU page](https://xilinx.github.io/mlir-air/dev/llms/#decode-throughput-vs-context-toks)
([prefill](https://xilinx.github.io/mlir-air/dev/llms/#prefill-latency-vs-prefill-length-ttft-ms)).
Locally: `make profile N_TOKENS=64` (TTFT + decode throughput) and
`make profile-prefill` (warm prefill TTFT at `CTX`).

## Model config

Verified against FastFlowLM's `Gemma3-4B-NPU2` packaging and the HF config:

| | |
|---|---|
| model dim / head dim | 2560 / 256 |
| attention | 8 query heads, 4 KV heads (GQA 2), scale 0.0625 |
| MLP | intermediate 10240, GELU-tanh |
| layers / vocab | 34 / 262208 (tied embeddings) |
| norms | 4 per layer (input, post-attention, pre-ffn, post-ffn), `1+w` fold, eps 1e-6 |
| RoPE | dual theta — local 1e4, global 1e6 (linear x8), pattern 5 local : 1 global |
| extras | qk-norm, sliding window 1024 on local layers, embedding scale sqrt(2560) |

Divergences from Llama are parametric, host-side, or compile flags — see
[Design](#design).

## Design

### Prefill

Five ELFs, each driven through `KernelCache.load_and_run` with per-layer
resident weight BOs (weights written once, skipped on every later call):

| ELF | contents |
|---|---|
| `rms_qkv_qknorm_rope` | input norm + Q/K/V GEMMs + per-head QK-norm + RoPE (8 launches) |
| `flash_attn_global` | GQA flash attention, plain causal — the global layers |
| `flash_attn_local` | same kernel with the 1024 sliding-window mask — the local layers |
| `o_ffn_bfp16` | O + post-attention norm + residual + pre-FFN norm + gate\|up with the GELU-tanh epilogue + down + post-FFN norm + residual, bfp16 GEMMs (weights packed once on the host) |
| `lm_head_gemv` | tied LM head, 17 partitions of 16384 (vocab 262208) |

At a padded length that is not a multiple of 512, `o_ffn_bfp16` is replaced by
the bf16 ELFs `o_norm_res_norm` (O + post-attention norm + residual + pre-FFN
norm), `gate`, `up`, `gelu_mul` and `down_norm_add` (down + post-FFN norm +
residual).

Prefill runs at a fixed padded context (`CTX`), so its cost is roughly constant
in prompt length rather than proportional to it. Loading the model (Q4NX host
dequant plus the one-time write into resident BOs) is a per-process startup
cost, not part of TTFT; the driver reports the two separately.

Two structural notes:

- **Gemma norms the sublayer *output*, before the residual add** (`O -> norm ->
  +residual`, `down -> norm -> +residual`), unlike the Llama/Qwen shape: the
  bfp16 kernel norms its O and down outputs in place before each residual add.
  All Gemma norms use eps 1e-6.
- **Attention alternates.** Five of every six layers use a 1024-token sliding
  window; the sixth is global. Both come from the same flash-attention kernel —
  the window is a compile-time mask (`apply_window_mask` in `attn_npu2.cc`,
  selected by `build_module(window=...)`), so the two ELFs differ only in that
  mask. RoPE theta switches with them (local 1e4 / global 1e6 with linear x8),
  which is purely a choice of host LUT.

At head_dim=256 the head-first flash attention tiles at `lkp=32` rather than the
head_dim=128 path's 64: the resident Q tile is `head_dim * lkp * 2B`, so `lkp=64`
needs 72 KB of L1 and aiecc rejects it.

Attention cost is set by L3 traffic, not L1 or FLOPs. The kernel
re-streams all of K once per launch iteration, so

    K bytes = (seq / lqp) * n_heads * (head_dim / dv_tile) * seq * head_dim * 2

and the two free knobs both belong in the numerator's denominators: `lqp` is
maximised by spending the 32-core budget on Q tiles rather than on unrolled
heads (`num_heads_per_unroll=1`, `num_q_tiles=8`), and `dv_tile` is widened past
`lkp` so the `dv_chunks` launch axis — which re-streams the whole of K and Q per
chunk — shrinks to 2. See `_FA_TILING` in `llms/shared/infra/fa_headfirst.py`.

### Decode

The decode engine is shared with the Llama example; Gemma differs in five
places, none of which required a new dataflow:

1. **4-norm sandwich.** Gemma norms around both the attention and the MLP. The
   two extra norm weights are packed two-per-channel and read by
   `rms_norm_lo_aie` / `rms_norm_hi_aie`, so the rms tile stays within 4 packet
   ids per S2MM port.
2. **GELU-tanh** instead of SiLU — a lookup-table selection in
   `kernels/lut_based_ops.h`.
3. **qk-norm + dual-theta RoPE**, fed as a packed `rope_w` slab (cos/sin,
   q_norm, k_norm) with the per-layer LUT chosen by the 5:1 local/global
   pattern.
4. **DH=256 GQA2 attention** — the attention accumulators size by
   `Q_HEADS_PADDED_PER_CU` rather than a fixed head count.
5. **Weight prep**: `1+w` norm fold, embedding scale, vocab-262208 chunking.

The rms tile's DMA layout depends on a compute-tile allocator rule
(`rebalanceAperiodicPacketChains`): the 4-norm structure makes the tile consume
the sublayer result twice per dispatch beside once-per-dispatch norm weights,
and such unequal-multiplicity flows must not share one S2MM BD chain.

Decode streams each proj column's weights on **both** of that column's shim
MM2S channels (`W_DUAL_CHAN`, on by default); see
[fused_decode/README.md](../../fused_decode/README.md#dual-mm2s-weight-feed-w_dual_chan-on-by-default).

### Key files

| file | role |
|---|---|
| `gemma3_4b_q4nx_inference.py` | driver: AIR prefill (KV seed + first token) + fused NPU decode loop |
| `gemma3_4b_q4nx_prefill.py` | the 8-ELF batched prefill and its `causal_lm` interface |
| `gemma3_4b_q4nx_weights.py` | `model.q4nx` loader, Q4NX dequant, RoPE LUTs, numpy reference |
| `gemma3_4b_q4nx_requant.py` | Q4NX re-quantization helper |
| `Makefile` | build / run / verify / verify-full / verify-paris / diagnosis / profile |
| `verify_adapter.py` | Binds the Q4NX prefill + fused decode to the shared `verify/` runner contract |
| `../../fused_decode/models/gemma3-4b.h` | kernel-side model config |
| `../../fused_decode/fused_decode.py` | the shared superkernel IR builder |

## Known limitations

- Prefill attention still *streams* every out-of-window K block and masks it;
  only the arithmetic is skipped. Skipping the streaming as well needs the
  per-round variable-size puts of `attn_npu2_temporal_causal.py`, which is a
  different dataflow from the head-first kernel's.
- `make verify-full` can fail on a formatting near-tie from 4-bit drift: after
  the agreed `"\n\n"` the NPU picks `"Let"` where the bf16 reference picks
  `"**"`; the reference's choice is in the NPU's top-5 but not the reverse, so
  the symmetric check fails. The CI gate is the 2-prompt `make verify`.

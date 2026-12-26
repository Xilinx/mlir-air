# Muse Glimmer 1.5 30B Q4NX on AMD NPU2

This example runs the dense Muse Glimmer 1.5 30B with the weights FastFlowLM
ships, on MLIR-AIR: the decode on the tile map of
[Qwen3.8-27B](../qwen38_27b_q4nx)'s decode, every layer an attention layer;
the prefill's projections on the f32-accumulating bfp16 GEMM of
[`matrix_multiplication/bfp16_generated_asm`](../../matrix_multiplication/bfp16_generated_asm).

Text generation (greedy autoregressive decode, batch 1) with
[`FastFlowLM/Muse-Glimmer-1.5-30B-NPU2`](https://huggingface.co/FastFlowLM/Muse-Glimmer-1.5-30B-NPU2)
at revision `4cbb8276f28bca586d4aec496894b29ec113732c`, file `model.q4nx`
(18,020,623,480 bytes, sha256
`aa8f59f02309e7390ddf394898c7239e69b3392446b4e5ddf5631b840f55c1cd`). The
quantized values are used as supplied; only their device layout changes. The
vision tower is out of scope.

## Architecture

| | |
|---|---|
| layers | 52: three sliding-window layers (window 2048, RoPE theta 5e5), then a full-attention one without RoPE (layer % 4 == 3) |
| attention | 32 query heads, 2 KV heads, head dim 128, q / k RMSNorm (q scaled by 3.87), a gate on the attention output |
| MLP | dense SiLU GLU, intermediate 19968 |
| norms | four per layer (input, post-attention, pre- and post-feedforward; the post norms' eps 1e-8), eps 1e-5 |
| hidden / vocab | 6656 / 202048, a Q4_K LM head, logits soft-capped at 20 |

`muse_glimmer15_30b_q4nx_weights.py` reads the bundle from `MUSE_FLM_DIR` or
`Q4NX_MODEL_SOURCE` (a `model.q4nx` or a directory holding it), else from the
Hub at the pinned revision, checking its sha256. Every projection and the LM
head are Q4_K in blocks of 32 rows x 256 columns (4736 bytes); the embedding
is bf16.

## Decode

One NPU dispatch per token runs the 52 layers, four at a time (a launch wave
of three sliding-window layers and a full one, the same transfers each time),
then a second runs the LM head. The Q4_K GEMV is
[`shared/decode/q4k.py`](../shared/decode/q4k.py), the GLU
[`shared/moe/glu.py`](../shared/moe/glu.py), the router
[`shared/moe/router.py`](../shared/moe/router.py), and the LM head
[`shared/decode/lm_head.py`](../shared/decode/lm_head.py) on Q4_K blocks.
The KV cache stays on the device; the prefill hands it over, and the decode's
LM head gives the first token from the prompt's last row.

## Prefill

`prefill.py` runs the whole prompt (up to 4096 tokens) through a layer at a
time, in two halves of 1024 or 2048 rows once it is longer than 1024:

- **the projections** on the GEMM of
  `matrix_multiplication/bfp16_generated_asm`, built by `f32_gemm.py` into one
  xclbin per half size with a kernel per array configuration (a change of
  configuration reloads the array, 2-4 ms, so q | gate | k | v, o and down
  share one): C accumulates in **f32** in the cores' L1. q | gate | k | v, o
  and down run as K pieces of 3328 whose bf16 outputs the host sums in f32;
  up | gate runs all of K (6656) on 64 x 64 tiles and its epilogue (`sm_gen.py`
  `swiglu64_asm`) writes SiLU(gate) * up straight into down's packed A. The
  weights are the bundle's Q4_K blocks, dequantized on the host into the
  GEMM's bfp16 layout as the cores would (`kernels/muse_host.c`).
- **the attention** on the bfp16 flash attention of
  [`shared/builders/flash_attn_bfp16.py`](../shared/builders/flash_attn_bfp16.py)
  (`fa_attn.py`): 32 cores, the sliding layers with its 2048-key window, one
  dispatch per half -- the first half's queries on a kernel of its own rows
  while the host prepares the second's.
- **the host** (`kernels/muse_host.c`) folds each step into one pass over the
  rows, as FastFlowLM's host does: the K pieces' sum, the q / k norms, RoPE and
  the attention's packed operands (`qkv_post_fa`); the output gate into o's A
  (`fa_o_gate_pack`); the residual add, the next norm and its A
  (`post_add`).

## Results

NPU2 (Strix Halo), mlir-aie 1.5.1.dev91, llvm-aie 22.0.0.2026120701; greedy
output equal to the CPU reference's.

| | this example | FastFlowLM 1.0.17 |
|---|---|---|
| decode | 277 ms/token (3.61 tok/s) | 3.55 tok/s |
| prefill, 1022 tokens | 2.39-2.45 s | 2.71 s |
| prefill, 2036 tokens | 4.13-4.15 s | 4.89 s |
| prefill, 4066 tokens | 6.91-6.95 s | 9.5 s |

Prefill times are warm runs (the first of a process is about 0.2 s slower).

## Usage

```bash
make compile                # the decode and LM head ELFs
make compile-fused-prefill  # the prefill build, into _fused_prefill
make run                    # greedy decode of PROMPT, checked against the reference
make verify                 # each stage alone, the prefill, then run
make profile                # TTFT and decode throughput
make profile-prefill CTX=4000
```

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
time:

- **the projections** (q | gate | k | v, o, up | gate, down) on the GEMM of
  `matrix_multiplication/bfp16_generated_asm`, built by `f32_gemm.py` as an
  xclbin and its instructions for two shapes (1024 and 2048 rows by K 3328 by
  N 3584). C accumulates in **f32** in the cores' L1 across a piece's K and
  is written once as bf16; a weight runs as K pieces, whose outputs the host
  sums in f32, and N pieces. The weights are the bundle's Q4_K blocks,
  dequantized on the host into the GEMM's bfp16 layout as the cores would
  (`kernels/muse_host.c`). A prompt of more than 1024 tokens runs in two
  halves whose stages interleave, so that while the host works on one half
  the device has the other half's GEMMs queued.
- **the attention** on the shared fused prefill's attention device
  (`fused_spec.py`, [`shared/fused_prefill`](../shared/fused_prefill)),
  128-token chunks, on its own hardware context.
- **the norms, RoPE, the output gate and the GLU** on the host.

## Results

NPU2 (Strix Halo), mlir-aie 1.5.1.dev79, llvm-aie 22.0.0.2026120701; greedy
output equal to the CPU reference's.

| | this example | FastFlowLM 1.0.17 |
|---|---|---|
| decode at 1k context | 275 ms/token (3.63 tok/s) | 3.55 tok/s |
| prefill, 1022 tokens | 2.68-2.71 s | 2.71 s |
| prefill, 2036 tokens | 4.58-4.68 s | 4.89 s |
| prefill, 4066 tokens | 9.11-9.31 s | 9.5 s |

Prefill times are warm runs (the first of a process is about 0.3-2 s slower).

## Usage

```bash
make compile                # the decode and LM head ELFs
make compile-fused-prefill  # the prefill build, into _fused_prefill
make run                    # greedy decode of PROMPT, checked against the reference
make verify                 # each stage alone, the prefill, then run
make profile                # TTFT and decode throughput
make profile-prefill CTX=4000
```

# Muse Glimmer 1.5 30B Q4NX on AMD NPU2

This example runs the dense Muse Glimmer 1.5 30B with the weights FastFlowLM
ships, on MLIR-AIR: the decode on the tile map of
[Qwen3.8-27B](../qwen38_27b_q4nx)'s decode, every layer an attention layer;
the prefill's projections on the run-time shape bfp16 GEMM of
[`matrix_multiplication/bfp16_runtime_shape`](../../matrix_multiplication/bfp16_runtime_shape).

Text generation (greedy autoregressive decode, batch 1) with
[`FastFlowLM/Muse-Glimmer-1.5-30B-NPU2`](https://huggingface.co/FastFlowLM/Muse-Glimmer-1.5-30B-NPU2)
at revision `4cbb8276f28bca586d4aec496894b29ec113732c`, file `model.q4nx`
(18,020,623,480 bytes, sha256
`aa8f59f02309e7390ddf394898c7239e69b3392446b4e5ddf5631b840f55c1cd`). The
quantized values are used as supplied; only their device layout changes. The
vision tower is out of scope.

## Run

```bash
make compile                # the decode and LM head ELFs
make compile-fused-prefill  # the prefill build, into _fused_prefill
make run                    # greedy decode of PROMPT, checked against the reference
make verify                 # each stage alone, the prefill, then run
make profile                # TTFT and decode throughput
make profile-prefill CTX=4000
```

## Verification

`make verify` checks each stage alone against the CPU reference, then the
prefill, then a full `make run`, whose greedy output must equal the reference's.

## Performance

This model is not on the nightly page. Locally, `make profile` reports TTFT and
decode throughput and `make profile-prefill CTX=<n>` times the prefill.

## Model config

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

## Design

### Decode

One NPU dispatch per token runs the 52 layers, four at a time (a launch wave
of three sliding-window layers and a full one, the same transfers each time),
then a second runs the LM head. The Q4_K GEMV is
[`shared/decode/q4k.py`](../shared/decode/q4k.py), the GLU
[`shared/moe/glu.py`](../shared/moe/glu.py), the router
[`shared/moe/router.py`](../shared/moe/router.py), and the LM head
[`shared/decode/lm_head.py`](../shared/decode/lm_head.py) on Q4_K blocks.
The KV cache stays on the device; the prefill hands it over, and the decode's
LM head gives the first token from the prompt's last row.

### Prefill

`prefill.py` runs the whole prompt (up to 4096 tokens) through a layer at a
time, in two halves of 1024 or 2048 rows once it is longer than 1024, on the
run-time shape GEMM prefill of
[`shared/fused_prefill/rt_prefill.py`](../shared/fused_prefill/rt_prefill.py)
(the model's shape in `rt_models.py`); this example adds its weights, norms
and attention hooks:

- **the projections** on the GEMM of
  `matrix_multiplication/bfp16_runtime_shape`, built into one xclbin per half
  size. K and N are run-time arguments, so q | gate | k | v, o,
  up | gate and down share one array configuration and none of them is padded
  to another's shape. A K above what the memtiles hold runs as pieces, each the
  f32 sum of its K steps rounded to bf16; the host adds the pieces in f32,
  partly while the device runs the next one. up | gate holds its weights in
  units of 224 gate columns then the same 224 up columns and runs in chunks of
  columns: for each chunk the host computes SiLU(gate) * up in f32 and packs it
  into down's A (`glu_pack`), and each K piece of down starts once the columns
  it reads are packed. The weights are the bundle's Q4_K blocks, dequantized on
  the host into the GEMM's bfp16 layout.
- **the attention** on the bfp16 flash attention of
  [`shared/builders/flash_attn_bfp16.py`](../shared/builders/flash_attn_bfp16.py):
  32 cores, the sliding layers with its 2048-key window, one
  dispatch per half -- the first half's queries on a kernel of its own rows
  while the host prepares the second's.
- **the host** folds each step into one pass over the rows, as FastFlowLM's
  host does. This model's steps (`kernels/muse_host.c`): the K pieces' sum, the
  q / k norms, RoPE and the attention's packed operands (`qkv_post_fa`); the
  output gate into o's A (`fa_o_gate_pack`). The shared ones
  (`shared/fused_prefill/kernels/rt_hostops.c`): the residual add, the next
  norm and its A (`post_add`); the gated MLP's activation into down's A
  (`glu_pack`).

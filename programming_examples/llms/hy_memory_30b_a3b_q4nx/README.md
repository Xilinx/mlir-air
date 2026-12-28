# Hy-Memory-30B-A3B Q4NX prefill + decode on AMD NPU2

Text generation (prefill and greedy autoregressive decode, batch 1) of
[`tencent/Hy-Memory-30B-A3B`](https://huggingface.co/tencent/Hy-Memory-30B-A3B)
with the MLIR-AIR dialect, on FastFlowLM's weights
[`FastFlowLM/Hy-Memory-30B-A3B-NPU2`](https://huggingface.co/FastFlowLM/Hy-Memory-30B-A3B-NPU2)
(revision `f658a85cb55b4307b4505e5d780b9927e1516b46`). FastFlowLM builds its
Hy-Memory decoding on its Qwen3.6 MoE decoding layer; this example does the
same, on the tile map of the [Qwen3-Coder-30B-A3B](../qwen3_coder_30b_a3b_q4k)
example (whose attention and expert shapes this model shares) with the
[Qwen3.6-35B-A3B](../qwen36_35b_a3b_q4nx) example's shared expert, and a
router kernel of its own.

- **prefill**: the prompt in 128-row chunks on the shared fused prefill
  device (the q | k | v and o projections and the attention are ops of one
  xclbin), the routed experts on the shared experts device
  (`shared/fused_prefill/experts.py`, a second xclbin: the row-split GEMM on
  all 32 cores, each Q4_K block dequantized once per core pair, a layer's
  experts one up | gate run whose SiLU GLU drain writes the down's input and
  one down run); the router, norms and RoPE run on the host.
- **decode**: **one NPU dispatch per token for the 48 layers**, the router
  choosing and fetching each layer's experts on device, then a second dispatch
  for the Q8 LM head. The KV cache stays on the device across tokens.

## Architecture

| | |
|---|---|
| layers | 48, each GQA attention then an FFN: layer 0 dense, 1-47 MoE |
| attention | 32 query heads, 4 KV heads, head dim 128, q/k RMSNorm before RoPE, RoPE over the whole head (theta 11158840) |
| MoE | 128 routed experts of 768, top 8, plus one shared expert of 768 (no gate). Router: float32 `s = sigmoid(x W)`; the top 8 of `s + bias` (a per-expert float32 bias that only picks); weights `s / sum(s) * 2.826` |
| dense FFN (layer 0) | SwiGLU, intermediate 6912 |
| hidden / vocab | 2048 / 120832, untied LM head |
| norms | RMSNorm, eps 1e-5 |

The checkpoint's `config.json` gives the expert width as `expert_hidden_dim`
(768); transformers' `hy_v3` sizes the experts by `moe_intermediate_size`
(1536 there), so the HF reference here loads the checkpoint with the latter
set to the former (`verify_adapter.load_bf16`).

## Weights

FastFlowLM's bundle (`model.q4nx`, 17.9 GB), converted from a llama.cpp Q4_K
GGUF, in the block formats of the Qwen3.5 / 3.6 examples' bundles:

- **Q4_K** for every projection and expert: blocks of 32 rows x 256 columns
  (4736 bytes), `w = d * sc * q + dmin * m`.
- **Q8** for the LM head (8704 bytes per block).
- bf16 for the embedding, norms, q/k norms and router; float32 for the expert
  bias.

How each side takes them:

- **Decode**: the Q4_K blocks as stored. The experts of all 48 layers sit in
  one buffer (`WE`) that the router core reads at the chosen experts' offsets;
  each layer's attention projections and shared expert in another (`WD`), its
  norms, bias block and router blocks in a third.
- **Prefill**: the same blocks in the fused prefill device's layout of them
  (`hostops.q4k_prefill`), its own copy of the dense projections and of the
  experts, the shared expert as one more expert of each layer.

Layer 0's dense FFN runs as the MoE block: 6912 = 9 x 768, so its gate/up rows
and down columns split into nine expert-shaped chunks. Chunks 0-7 take the
layer's first 8 expert slots and chunk 8 the shared expert's; a flag in the
layer's bias block makes the router pick slots 0-7 with weight 1. SwiGLU is
elementwise in the intermediate dimension, so the chunks' sum is the FFN.

## Placement

Decode (`hy_memory_30b_a3b_q4nx_decode.py`), one launch repeated once per four
layers:

| Columns | Role |
| --- | --- |
| 0, 1, 6, 7 | Q4_K GEMV array: k and v, q, o, the shared expert's gate/up and down, then two turns of four experts |
| 2 | RMS norm and residual, the shared expert's down rows on to the GLU core (2, 2); q/k norm and RoPE (2, 3); the array's assemble memtile |
| 3, 4 | four attention units, one KV head and 8 query heads each |
| 5 | router GEMV and the layer's bias (5, 3); router (5, 4, `kernels/router_hy.cc`); GLU and the experts' weighted sum plus the shared expert (5, 5) |

The router kernel computes the sigmoid in float32 on the vector unit (exp by
range reduction and a polynomial, the reciprocal by Newton steps): the bias
decides near-ties of the scores, which the AIE2P's bf16 exp2 would flip.

Prefill (`prefill.py`, device spec `fused_spec.py`) is the Qwen3-Coder
example's with the router changed and the shared expert as expert slot 128 of
each layer, every row routed to it with weight 1. Layer 0's nine chunks are
slots 0-7 and 128, all with weight 1. After prefill the host writes the
prompt's K / V rows into the decode's cache, and the LM head takes the last
row for the first token.

## Rounding

The decode compiles its kernels with `-DDECODE_ROUND_NEAREST`, so accum ->
bf16 conversions round to nearest even (the GEMV, GLU and RMS kernels set the
mode at entry under that flag). Without it an AIE core floors. From layer 3
on, the first position carries an attention-sink channel in the hundreds,
where a bf16 step is several units; flooring every residual add there drifts
that channel down layer after layer, enough to change the first position's
next token.

## Correctness

- **CPU reference** (`reference.py`): float32 torch on the bundle's
  dequantized weights. `check_vs_hf.py` checks it layer by layer against HF
  transformers' `HYV3DecoderLayer` fed the same weights (layers 0, 1, 47), and
  with `--hf-dir` the bundle itself against the bf16 checkpoint (norms, router
  and bias exact; Q4_K cosine >= 0.996).
- **`make verify`** (`run_npu2_verify.lit`): the router kernel on random and
  real logits against float64; the GLU, RMS and GEMV kernels' bf16 outputs
  bit for bit against round-to-nearest with this model's flags and against
  floor without them, and their RMSNorm epsilon (`kernel_tests/rounding.py`);
  a layer in one dispatch (`attn_layer.py`: the dense layer 0 and a MoE
  layer) and the LM head against the reference; the fused prefill's last-row
  logits against it (300 tokens); the prompt prefilled into the decode and its
  greedy tokens against the reference's; the prompt a token at a time across
  a read length boundary; the reference against HF; then the shared
  [verify](../verify) top-k token-set gate of the NPU against the bf16
  checkpoint.

## Results

NPU2 (Strix Halo), NPU otherwise idle.

| | this example |
| --- | --- |
| decode, 1024-token context | 46.8 ms/token (21.4 tok/s): layers 41.0 ms + LM head 5.7 ms |
| decode, 4096-token context | 57.0 ms/token (17.5 tok/s): layers 51.3 ms + LM head 5.7 ms |
| prefill, 1024-token prompt | 1.75 s |
| prefill, 2048-token prompt | 3.06 s |
| prefill, 4096-token prompt | 6.62 s |

Decode: `make profile` (20 tokens at a fixed context). Prefill: `make
profile-prefill`, the experts resident.

Prompts of 1025 to 2048 tokens run each layer's attention half (norm,
q | k | v, q / k norm, RoPE, attention, o) as one dispatch of the bfp16 kernel
over the whole prompt (`shared/fused_prefill/attn_o.py`), the MoE on the
experts device. `prefill.py --resident` (the prefill alone), Strix Halo,
interleaved: 2048 tokens 2.48 s against 2.98 s with the 128-row chunks, 1536
tokens 2.17 s against 2.32 s. Shorter prompts keep the chunks: the per-layer
switches between the two hardware contexts cost more than the kernel saves
there.

The routed experts on the experts device against the Q4_K experts kernel
(`shared/fused_prefill/moe_experts.py`, 256-row jobs) they replaced,
`prefill.py --resident`, Strix Halo, interleaved, 2 rounds: 300 tokens
0.737-0.740 s against 0.877-0.883 s, 1024 tokens 1.306-1.309 s against
1.365-1.373 s, 2048 tokens 1.611-1.632 s against 1.656-1.659 s.

## Prerequisites

- NPU2 (Strix / AIE2P) + XRT, a Peano (llvm-aie) install
- `source utils/env_setup.sh` (see the repo README), `HF_HOME` for the Hub
  cache
- a locked-memory limit above the expert buffers' size (`ulimit -l`)
- `pip install -r requirements.txt`

## Build and run

```bash
make compile                  # the decode ELF (MAXL = 64) and the LM head
make compile-fused-prefill    # the prefill device
make run PROMPT="The capital of France"   # prefill + greedy decode, vs the CPU reference
make verify                   # the gate
make profile CTX=1024         # decode time per token at a 1024-token context
make profile-decode           # decode tok/s at each of CONTEXTS
make profile-prefill CTX=2048 # TTFT of a 2048-token prompt
make accuracy ACC_REF=dequant ACC_PATH=prefill   # KL divergence on wikitext-2
make tasks TASKS=gsm8k        # GSM8K on the NPU and on HF BF16
```

## Tests

| lit | What it checks |
| --- | --- |
| `run_npu2_compile.lit` | the decode and LM head ELFs compile; no NPU, no weights |
| `run_npu2_verify.lit` | `make verify` |
| `run_npu2_profile.lit` | decode time per token at a 1024-token context |
| `run_npu2_sweep.lit` | decode tok/s at contexts 2048 to 131072 (`bench/sweep_decode_runtime.py`) |
| `run_npu2_prefill_sweep.lit` | TTFT at 512 to 32768 tokens (`bench/sweep_prefill.py`) |
| `run_npu2_accuracy.lit`, `run_npu2_accuracy_dequant.lit` | `make accuracy`: PPL and KL divergence of the decode and prefill paths against HF BF16 tencent/Hy-Memory-30B-A3B, and against it with the bundle's weights dequantized (informational) |
| `run_npu2_tasks.lit` | `make tasks`: GSM8K and MMLU on the NPU and on HF BF16 (informational) |

## Files

| File | Purpose |
| --- | --- |
| `hy_memory_30b_a3b_q4nx_inference.py` | End to end: the prompt (fused prefill or decode), then the decode; TTFT and tok/s; `make run` / `profile` |
| `hy_memory_30b_a3b_q4nx_decode.py` | The 48-layer decode ELF, the LM head dispatch, the prefill hand-off (`HyDecoder`) |
| `attn_layer.py` | One layer (attention and FFN) in one dispatch against the reference; the layer's shapes and weights the decode shares |
| `moe_block.py` | The MoE block's shapes and weight layout: shared expert, experts, bias block |
| `kernels/router_hy.cc` | The sigmoid router (and the dense layer's flag) |
| `prefill.py` | The prefill on the fused prefill device (`HyPrefill`) |
| `fused_spec.py`, `fused_build.py` | The prefill device: GEMM shapes, attention groups, build |
| `lm_head.py` | The LM head alone, against the reference |
| `kernel_tests/common.py` | The kernels compiled at this model's sizes and flags |
| `kernel_tests/router.py`, `kernel_tests/rounding.py` | The router kernel's test; the rounding mode and epsilon of the GLU, RMS and GEMV kernels |
| `hy_memory_30b_a3b_q4nx_weights.py` | The bundle reader |
| `reference.py`, `check_vs_hf.py` | CPU reference, and its checks against HF transformers and the checkpoint |
| `verify_adapter.py` | The shared `llms/verify` tools' view of the model (`make verify`, `make accuracy`, `make tasks`), and the dequantized-weights reference |

## Known limitations

- The weights are 4-bit: greedy text follows the bf16 model's closely but can
  diverge from it where two tokens are near-tied (the token-set gate allows
  for this).
- The decode's KV cache length (`MAXL`) is compiled in; `READS` adds ELFs that
  read fewer positions (as in the Qwen3-Coder example).
- Prompts up to the prefill device's `FUSED_MAX_LEN` (default 4096).
- The kernels and the host GLU are the Qwen3.6 example's, so that example's
  directory is needed alongside this one.

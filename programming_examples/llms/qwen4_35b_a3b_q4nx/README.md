# Qwen4-35B-A3B Q4NX prefill + decode on AMD NPU2

This implementation reimplements the corresponding AMD NPU LLM design,
originally developed by the [FastFlowLM](https://github.com/ROCm/FastFlowLM)
team, using the higher-level abstractions of the MLIR-AIR dialect. It follows
[qwen36_35b_a3b_q4nx](../qwen36_35b_a3b_q4nx): Qwen4 is Qwen3.6-35B-A3B's
layer stack with hyper-connections, an n-gram embedding block and a
sparse-attention indexer added, and this example adds them to Qwen3.6's decode
wave and prefill.

Text generation (prefill and greedy autoregressive decode, batch 1) of
Qwen4-35B-A3B with the weights FastFlowLM itself ships:
[`FastFlowLM/Qwen4-35B-A3B-NPU2`](https://huggingface.co/FastFlowLM/Qwen4-35B-A3B-NPU2)
at revision `f8c14a819f8dd62ee6d655e0b8e4e0751b6d2a6e`: `model.q4nx`
(22,171,868,240 bytes, sha256 `5446381b...a9463ce`) and the n-gram table
`Qwen4-35B-A3B-engram-Q8_0.gguf_file` (sha256 `0d6fdae2...ce4e31ec`). The
quantized values are used as supplied; only their device layout changes. The
vision tower is out of scope.

- **prefill**: as FastFlowLM's prefill, the GEMMs on the NPU and the rest on
  the host. Every projection and the routed experts run on the shared
  [fused_prefill](../shared/fused_prefill) device's row-split GEMM on all 32
  cores; the hyper-connection mix, the n-gram block, the Gated DeltaNet
  recurrence, the attention (dense and the indexer's sparse selection), the
  indexer and the router run on the host.
- **decode**: **one NPU dispatch per token for the 40 layers** (ten waves of
  three Gated DeltaNet layers and an attention layer, every core looping over
  the four), the router choosing and fetching each layer's experts on device,
  then a second dispatch for the Q8 LM head. The KV cache, the indexer's
  pools, the conv caches and the Gated DeltaNet states stay on the device
  across tokens.

## Architecture

| | |
|---|---|
| layers | 40: 30 Gated DeltaNet and 10 gated full attention, in groups of 3 + 1 (layer % 4 == 3 is attention) |
| hyper-connections | the residual is 4 float32 streams; before each sublayer a mixer (RMS norm per stream, a rank-256 down / up projection, sigmoid gates) mixes them into its input, and its output goes back into each stream with a weight 2 sigmoid(inject · xn) |
| n-gram block | at layer 1: the token's 2- and 3-gram rows from a 21.8 GB table (16 rows of 128 per token), gated per stream and convolved (kernel 4) into the streams |
| Gated DeltaNet | Qwen3.6's: 16 query / key heads, 32 value heads, head dim 128, conv1d (kernel 4), FP32 state 32 x 128 x 128 per layer; output gate sigmoid(z) |
| full attention | Qwen3.6's: 16 query heads, 2 KV heads, head dim 256, partial RoPE (64 of 256), sigmoid output gate; a sparse-attention indexer (4 heads of 128) keeps the top 512 pools of 4 keys once a position has more than 512 complete pools (positions from 2051) |
| MoE | 256 routed experts, top 8, intermediate 512; a shared expert (intermediate 512) scaled by sigmoid(w · x) |
| head | a fifth mixer, then the LM head (no final norm); hidden 2048, vocab 248320 |

## Design

The decode is Qwen3.6's wave (`qwen4_35b_a3b_q4nx_decode.py`): the 16-core
GEMV array (`shared/decode/array.py`) streams every dense projection, Q8_0 in
FastFlowLM's 16-row half-block units (`kernels/q8h_mvm.cc`), and the routed
experts (Q4_K); the cores around it are Qwen3.6's (conv, alpha / beta, the
recurrence column, gate, RoPE, the attention units, router, GLU). Qwen4 adds:

- **the HC core** (2, 2), `kernels/hcore.cc`: it holds the four float32
  streams in L1 for the wave, norms them for each mixer's down projection,
  takes the down projection's partials and SiLU, mixes the up projection's
  gates (the array applies their sigmoid, `mvm.cc q8h_step_sig`) into the
  sublayer's input, takes the inject dots while the array runs the sublayer,
  and combines the sublayer's output (the o / shared-down / expert-down
  rounds) back into the streams. Float32 products use native bf16 hi / lo
  splits (`f32_math.h` `mac16` / `fmul16`).
- **the n-gram block** on the HC core at layer 1; the host reads the token's
  rows (parallel `pread`) and takes their key and value products, as
  FastFlowLM's host does.
- **the indexer core** (2, 5), `kernels/indexer.cc`: the attention layer's
  indexer projections run on the array (bf16, in the q k v rounds the layer
  does not use); the core norms and ropes the query heads, scores the pools
  (memtile 3 streams them ahead of the keys), selects the top 512 and sends
  the selection to both qk cores (`attn_qk_blk_sel` masks the dropped pools'
  keys); the host completes each pool from the four raw keys the core sends
  back. Up to position 2050 every pool is selected.
- the head mixer on the host (`hc_host.head_mix`), the LM head on its output.

The prefill (`prefill.py`, `fused_spec.py`) runs the shared fused prefill
device with the row-split GEMM (`device._gemm_rs`) on all eight columns: a
core owns up to 8 groups of 16 rows of a 64-column panel, and the two cores of
a pair each dequantize half of a K step into a shared L1 buffer and multiply
against both halves. The dense projections read their Q8_0 blocks natively,
four 128-row chunks per dispatch.

- **routed experts**: per layer, one gate | up run and one down run over all
  of the layer's experts (`shared/fused_prefill/txn_batch.py` writes the
  jobs into one runtime sequence from the compiled single-job one). The gate
  | up weights are laid out so each 64-column panel holds 32 channels' up and
  gate rows, and the GEMM's drain writes SiLU(gate) * up straight into the
  down GEMM's A tiles (`gemm_rs.cc rs_glu`).
- **attention** on the host (`kernels/attn_host.c`): blocks of 16 tokens x
  the 8 query heads of a KV head against 64 keys, every key up to a token's
  own, or the indexer's selection.
- **overlap**: the Gated DeltaNet's input and output GEMMs of some chunks run
  under the host's recurrence on others; the shared expert's GEMMs run under
  the routed experts' host work; the n-gram block's products on a side
  thread.

## Correctness

The CPU reference (`reference.py`, FastFlowLM's forward in float32) matches
HF transformers' Qwen4-MoE layers fed the same weights (`check_vs_hf.py`,
cosine 1.0000000). This model's hidden states are chaotic under bf16
rounding (rounding only the GEMM inputs drops the per-layer cosine to 0.5 -
0.7 at some positions), so the decode's accuracy is measured as
teacher-forced KL divergence of its logits from the float32 reference over
three texts (605 positions): 0.0150 mean, 0.0036 median, top-1 agreement
95.9%, against 0.0072 / 0.0015 / 95.9% for the reference with every GEMM
input rounded to bf16. The prefill's, on the same texts, is within 0.0105 -
0.0142 mean KL and 95.0 - 96.5% top-1 (`make run` checks the prefill's KV
cache and Gated DeltaNet states against the reference); that range is the
spread of the measurement itself (perturbing every mixer output by 1e-6
relative moves it that much).

## Results

40 layers on a Strix Halo (NPU2), 5 s between requests (the first dispatch
after about 10 s of idle costs another ~130 ms on both):

| | this example | FastFlowLM v1.0.15, same node |
|---|---|---|
| decode | 69.5 ms / token (14.4 tok/s), host included | 67.5 ms / token (14.8 tok/s) |
| prefill, 1177 tokens | 1.77 - 1.79 s | 2.05 - 2.08 s |
| prefill, 2082 tokens | 3.02 - 3.10 s | 3.37 - 3.38 s |
| TTFT, 276 tokens (warm) | 0.66 - 0.68 s | 0.97 - 1.0 s |

## Prerequisites

The mlir-air Python environment with an NPU2 (XRT), Peano, and
`requirements.txt`. The bundle and the n-gram table come from the Hub at the
pinned revision, or from `QWEN4_FLM_DIR` (a directory holding both). The
n-gram table is read per token: keep it on a local disk.

## Build and run

```
make compile                   # the decode and LM head ELFs
make compile-fused-prefill     # the fused prefill device (FUSED_DIR)
make run                       # PROMPT prefilled, GEN tokens, against the reference
make profile                   # TTFT and decode tok/s of PROMPT, no reference
make profile-decode            # decode tok/s at each of CONTEXTS
make profile-prefill CTX=1024  # TTFT of a CTX-token prompt
make accuracy ACC_REF=dequant ACC_PATH=prefill   # KL divergence on wikitext-2
make tasks TASKS=gsm8k         # GSM8K on the NPU and on HF BF16
```

## Tests

`make verify` runs every kernel test (`kernel_tests/`, `make kernels`), the
HC core's stage against the array (`hc_stage.py`), one wave against the
reference at a short context (`--waves 1 --verify`: every layer's four
streams), one wave past the indexer's dense range (`sparse_wave.py`: a
4100-token prompt; closer to the reference with the indexer than to one with
dense attention, and a control with the pools shuffled), the 40 layers end to
end (`make run`), and `check_vs_hf.py`.

`make accuracy` measures teacher-forced PPL and KL divergence on wikitext-2
against the bf16 checkpoint (`ACC_REF=bf16`) or against transformers' model
with the bundle's own weights (`ACC_REF=dequant`), through the decode or the
prefill (`ACC_PATH`); `make tasks` scores GSM8K and MMLU on the NPU and on
the bf16 checkpoint (`run_npu2_accuracy.lit`, `run_npu2_accuracy_dequant.lit`,
`run_npu2_tasks.lit`). Both are informational; `make verify` is the gate.

## Files

| | |
|---|---|
| `qwen4_35b_a3b_q4nx_decode.py` | the decode wave (one dispatch) and `Q4Decoder` |
| `qwen4_35b_a3b_q4nx_inference.py` | prefill, decode and the reference check |
| `qwen4_35b_a3b_q4nx_weights.py` | the bundle and n-gram table reader |
| `reference.py` | the float32 CPU reference |
| `prefill.py`, `fused_spec.py`, `prefill_pack.py`, `fused_build.py` | the prefill on the fused prefill device |
| `hc_host.py` | the host's records for the HC core, the n-gram rows, the indexer's pools, the head mixer |
| `lm_head.py` | the Q8 LM head |
| `kernels/` | `hcore.cc`, `indexer.cc`, `mvm.cc` (Q8 / Q4_K / bf16 units), `glu4.cc`, the host C (`q4_host.c`, `attn_host.c`) |
| `check_vs_hf.py` | the reference against HF transformers |
| `hf_model.py` | transformers' Qwen4-MoE model with the bundle's weights or the bf16 checkpoint's (`check_vs_hf.py`, `make accuracy`, `make tasks`) |
| `verify_adapter.py` | the NPU and the references for `make accuracy` and `make tasks` (`verify/accuracy.py`, `verify/lm_eval_npu.py`) |

## Known limitations

- The decode's attention reads the KV cache to the length it was built for
  (`--maxl`), not to the token's position.

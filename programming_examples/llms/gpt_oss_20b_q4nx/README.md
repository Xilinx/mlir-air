# GPT-OSS-20B Q4NX on NPU2

Prefill and decode for `openai/gpt-oss-20b` on NPU2, with FastFlowLM's tile
layout written in AIR. Weights come from FastFlowLM's `model.q4nx` bundle
(`FastFlowLM/GPT-OSS-20B-NPU2`, downloaded on first use; `GPT_OSS_FLM_DIR`
names a local copy): attention and the LM head in Q4_1, the experts in MXFP4.
Correctness is checked against a CPU reference on the same weights and against
HF `openai/gpt-oss-20b`.

## Run

```bash
make compile                 # build the decode
make compile-fused-prefill   # build the prefill
make run                     # greedy decode of PROMPT, checked against the CPU reference
make run-long                # same after a LONG_LEN-token prompt
```

The decode keeps every weight resident, so it needs a memlock limit
(`ulimit -l`) above the size of the bundle.

## Verification

```bash
make verify     # MoE block, run, prefill-fused, decode-prefilled, CPU reference vs HF
make kernels    # every kernel test in kernel_tests/
make prefill    # per-op prefill ops, then the per-op prefill vs the CPU reference
make accuracy   # PPL and KL divergence against HF on wikitext-2
make tasks      # GSM8K / MMLU on the NPU and on HF
```

`run`, `run-long` and `prefill-fused` check their output against the CPU
reference. `check_vs_hf.py` compares the bundle loader and the CPU reference
with HF: the MXFP4 experts must match HF exactly, and the Q4_1 requantization
of attention is reported.

## Performance

Measured nightly: [decode](https://xilinx.github.io/mlir-air/dev/llms/#decode-throughput-vs-context-toks)
and [prefill](https://xilinx.github.io/mlir-air/dev/llms/#prefill-latency-vs-prefill-length-ttft-ms).
Locally: `make profile`, `make profile-decode CONTEXTS=...` and
`make profile-prefill CTX=...`.

## Model config

24 layers, hidden 2880, 64 query heads and 8 KV heads of dim 64, 32 experts
with top-4 routing and intermediate size 2880, vocab 201088, sliding window 128
on the sliding layers, RoPE theta 150000 with YaRN (factor 32).

## Design

The decode is this model's own module,
[`gpt_oss_20b_q4nx_decode.py`](gpt_oss_20b_q4nx_decode.py); its header
describes the tile map. The prefill runs on the shared
[`shared/fused_prefill`](../shared/fused_prefill) device with this model's spec
in [`fused_spec.py`](fused_spec.py) and driver in
[`prefill_fused.py`](prefill_fused.py); [`prefill.py`](prefill.py) is the
per-op prefill. [`gpt_oss_20b_q4nx_inference.py`](gpt_oss_20b_q4nx_inference.py)
decides how a prompt is prefilled and hands its KV to the decode.

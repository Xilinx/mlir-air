# GPT-OSS-20B Q4NX on NPU2

Prefill and decode for `openai/gpt-oss-20b` on NPU2, with FastFlowLM's tile
layout written in AIR. Weights come from FastFlowLM's `model.q4nx` bundle
(`FastFlowLM/GPT-OSS-20B-NPU2`, downloaded on first use; `GPT_OSS_FLM_DIR`
names a local copy): attention and the LM head in Q4_1, the experts in MXFP4.
Correctness is checked against a CPU reference on the same weights and against
HF `openai/gpt-oss-20b`.

- **Decode** (`gpt_oss_20b_q4nx_decode.py`): all 24 layers and the LM head in
  one dispatch per token. The router picks and fetches the experts on device.
- **Prefill**: a prompt of `prefill.MIN_PREFILL` tokens or more is prefilled on
  the shared fused prefill device (`fused_spec.py`, `prefill_fused.py`) and its
  KV handed to the decode. `FUSED_PREFILL_DIR=` uses the per-op prefill
  (`prefill.py`) instead. Shorter prompts go through the decode loop.
- **Host**: tokenizer, embedding, sampling.

## Run

```bash
make compile                 # decode ELF into build_decode
make compile-fused-prefill   # fused prefill device into _fused_prefill
make run                     # greedy decode of PROMPT, checked against the CPU reference
make run-long                # same after a LONG_LEN-token prompt is prefilled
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

`check_vs_hf.py` compares the bundle loader and the CPU reference with HF: the
MXFP4 experts must match HF exactly, and the Q4_1 requantization of attention
is reported.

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

The tile map follows FastFlowLM's decode layer
(see the header of `gpt_oss_20b_q4nx_decode.py`):

- one core for the RMS norms and residuals, one relay to the assemble memtile,
  one for RoPE, and attention units in columns 0 and 7;
- columns 2 to 5 form one GEMV array that runs every projection in turn (qkv
  and o in Q4_1, the experts' gate/up and down in MXFP4, one expert per column);
- column 6 holds the MoE router and the GLU.

The launch repeats once per layer (`air.launch(repeat=)`), with per-layer
weights, router block and KV cache addressed by the wave index. Every wave has
an LM-head phase whose round count is zero except in the last wave, so each DMA
ring sees the same pattern every wave. The context length is a runtime scalar;
sliding layers keep a linear cache and mask to their last 128 keys.

The DFlash and DFlare speculative-decoding drivers for this model are in
[`../dflash/gpt_oss_20b`](../dflash/gpt_oss_20b) and
[`../dflash/gpt_oss_20b_dflare`](../dflash/gpt_oss_20b_dflare).

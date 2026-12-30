# d3-edge decision model on AMD NPU2

This implementation reimplements the corresponding AMD NPU LLM design,
originally developed by the [FastFlowLM](https://github.com/ROCm/FastFlowLM)
team, using the higher-level abstractions of the MLIR-AIR dialect. It runs on
the shared [fused_prefill](../shared/fused_prefill) device as the
[Qwen3.5-0.8B prefill](../qwen35_0_8b_q4nx) does, by subclassing its
`Qwen35Prefill`.

*System One* decisions of the vLLM Semantic Router decision model
[`vllm-sr/d3-edge`](https://huggingface.co/vllm-sr/d3-edge) at revision
`c454ee39b862248d70abd7f84195d2f54ffe6d43`, with its BF16 checkpoint: one
forward pass per question over the package's own prompt format, the option
logits read by a 255-way FP32 readout at the last prompt position, the option
softmax on the host. Batch 1, text only, no decode. Its sibling
[`d3_lite_q4nx`](../d3_lite_q4nx) runs vllm-sr/d3-lite on FastFlowLM's Q4K
weights with the same engine; the runtime, gate, reference, timing and
request set in this directory serve both.

## Run

Prerequisites:

- NPU2 (Strix / AIE2P) + XRT, a Peano (llvm-aie >= 22) install
- `source utils/env_setup.sh` (see the repo README), `HF_HOME` for the Hub
  cache
- `pip install -r requirements.txt`

```bash
make compile                  # the prefill device (17 ops)
make run                      # a System One example
make verify                   # the CI gate: make reference if needed, then make gate
make reference                # CPU BF16 reference of the gate's request set
make gate WFORM=hilo          # the gate for one weight form
```

Builds go to `BUILD` (default `./build`), outputs to `OUT` (default `./out`).
`MODEL_SOURCE` may name a local copy of the package (sha256 checked). NPU runs
should be serialized, e.g. `flock /tmp/mlir-air-npu.lock make ...`.

## Verification

d3 has no LM head and no causal-LM reference, so the repository's
`llms/verify` top-5 next-token check does not apply. **`make verify` runs the
d3 decision gate** (`gate.py`, `run_npu2_verify.lit`) instead, the model's
correctness gate: the production path on the frozen request set
`requests.json` (17 requests, 67 questions of the `choice`, `noul` and `score`
types at 512 to 4096 tokens; content sha256 `21c8e0ba…7bf7`) against the upstream d3 runtime on CPU in BF16
(`make reference`, `reference.py`). A question passes when its option logits
are all finite, each answer is in the other's top 2, and the answers are equal
when the reference's top-2 margin is at least 0.25; every question must pass
and every input id sequence must equal the reference's.

| lit | What it checks |
| --- | --- |
| `run_npu2_compile_fused_prefill.lit` | the prefill device compiles; no NPU, no weights |
| `run_npu2_verify.lit` | `make verify` (PASS 67/67) |
| `run_npu2_prefill_sweep.lit` | decision latency at P = 512 ... 4096 for the nightly prefill table (`make profile-fused-prefill`, through `bench/sweep_prefill.py --fused`); latency only |

## Performance

Decision latency is in the prefill table of the nightly page:
[prefill latency](https://xilinx.github.io/mlir-air/dev/llms/#prefill-latency-vs-prefill-length-ttft-ms).
d3 has no decode; its TTFT column is the latency of one decision.

```bash
make bench                    # single-question latency at P = 512 ... 4096
make profile-fused-prefill    # the same at FUSED_LENGTHS, as the nightly sweep runs it
```

`make bench` grows one `route` question to exactly P tokens and times the span
from the token ids on the host to the option probabilities on the host, after
an untimed warm-up; it reports medians.

## Model config

| | |
| --- | --- |
| Layers | 12: `L L A L L A L L A A A A` (`L` = Gated DeltaNet, `A` = gated full attention) |
| d_model / head_dim / MLP | 1024 / 256 / 3584 |
| Attention | 8 query / 2 KV heads, q/k RMSNorm, partial RoPE 64/256, output gate; **noncausal** |
| Gated DeltaNet | 16 heads, conv1d 4 taps, delta rule on an FP32 state; causal |
| Output | final RMSNorm of the last row, FP32 readout [255, 1024], softmax over the question's options |

`decision_config.json` sets `attention_mode: noncausal_full_attention`: every
query of a full-attention layer reads every prompt key, while the Gated
DeltaNet layers stay causal. The tokenizer, `decision_config.json`,
`readout.safetensors` and `d3_runtime.py` are the upstream files.

## Design

### Placement

One fused_prefill xclbin, one hardware context per forward pass:

| Op | Where |
|---|---|
| every projection GEMM (attention q\|gate\|k\|v and o; DeltaNet in_proj and out_proj; MLP gate\|up, down) | **NPU** (fused_prefill GEMM ops, BFP16 compute, 128-row chunks, chunk pairs) |
| full-attention softmax attention, noncausal with the key-length mask | **NPU** (`attn_bfp16`, `Attn.noncausal` mode) |
| tokenization, d3 prompt rendering, embedding, orchestration | host |
| RMSNorms, q/k norm, partial RoPE, attention output gate, residual adds, SwiGLU | host (written straight into the next GEMM's bfp16 A, `kernels/d3_host.c`) |
| DeltaNet conv1d + SiLU, gates, gated norm, the delta-rule scan (FP32 state) | host (`qwen35_0_8b_q4nx/kernels/q35_host.c`), on a second host thread from 2048 tokens |
| final norm, FP32 readout of the last row, option softmax | host |

**Noncausal attention.** Every chunk's queries read the keys of the whole
prompt, so an attention layer first writes every chunk's K / V records, then
queues each chunk's attention with its queries (key count = prompt length).
The last layer (full attention) feeds only the readout: its K / V cover every
row, its queries, output projection and MLP only the last chunk / row.

**Weights.** The device's BF16-weight GEMM reads each weight as BFP16 (8
values per shared exponent). `WFORM` chooses how a BF16 weight W is held:

- `hilo:gu,down` (default): the MLP's gate|up and down as `[bfp16(W) | W −
  bfp16(W)]` at depth 2k against `[x | x]`, the cores' FP32 accumulator summing
  both; the attention and DeltaNet projections as one BFP16 copy at depth k.
- `hilo`: every projection as `[bfp16(W) | W − bfp16(W)]`, at the cost of
  more weight traffic in the attention and DeltaNet projections.

One BFP16 copy everywhere is not offered: it flips the answer of
`b1024_r3/escalate`, a question close to the reference's decision boundary.

### Files

| File | Purpose |
| --- | --- |
| `d3_npu.py` | System One on the NPU (`D3Npu`): prompts, forward, readout, answers; `make run` |
| `../shared/fused_prefill/d3.py` | The forward pass on the fused_prefill device (`D3Prefill`), the device specs, the host library build |
| `d3_spec.py`, `device_build.py` | The edge device: GEMM shapes, attention groups, build |
| `kernels/d3_host.c` | Host row ops writing the GEMMs' bfp16 A |
| `d3_weights.py` | Pinned weights of both models: the edge safetensors, the d3-lite bundle |
| `reference.py`, `gate.py`, `bench.py`, `requests.json` | CPU reference, decision gate, timing, the frozen gate request set |

## Known limitations

- The attention re-reads each KV head's K / V for each of its 4 query heads
  on a column (the shared `attn_bfp16` op); this is most of the attention's
  data movement at long prompts.
- The GEMMs are bound by data movement on the shared GEMM op (A re-read per
  384-column round); BF16 weights stream as two BFP16 packets per K step.
- Prompts up to 4096 tokens (the device's KV records).

# Granite-3.3-2B on NPU2

This example runs the prefill, all 40 transformer blocks and the complete output head on the NPU. The prefill runs on the repository's shared [fused prefill](../shared/fused_prefill/affine.py): every projection GEMM, the attention and the prefill's output head are ops of one device on one hardware context, and inputs of any length up to 4096 tokens run in 128-row chunks. Its GEMMs dequantize the group-32 affine Q4 weights on the cores and compute in **BFP16 with FP32 accumulation**. Embeddings, normalization parameters and biases retain BF16. Decode uses one fused submission containing the 40 blocks and Q4 head. Granite's embedding multiplier (12), attention multiplier (1/64), residual multiplier (0.22) and logit scaling (1/8) come from its `config.json`.

Granite residual scaling (0.22), embedding scaling (12), attention scaling and output-logit scaling (1/8).

The checkpoint is [`ibm-granite/granite-3.3-2b-instruct`](https://huggingface.co/ibm-granite/granite-3.3-2b-instruct/tree/707f574c62054322f6b5b04b6d075f0a8f05e0f0) at revision `707f574c62054322f6b5b04b6d075f0a8f05e0f0`. `model.json` pins the checkpoint config and shard hashes. `inputs.json` contains the fixed input token IDs, without expected outputs.

| Input length P | KV capacity C |
| --- | --- |
| 512 | 1024 |
| 1024 | 2048 |
| 2048 | 4096 |
| 4096 | 8192 |

These are the native configurations: the fixed-input gate, the CI tests and the profiles use them. One fused prefill build serves all of them and takes any input of up to 4096 tokens; a configuration's KV capacity C bounds the input plus the outputs. Batch size is one.

## Run

See [build, run, verification and profiling commands](../shared/AFFINE_Q4_DEPLOYMENTS.md).
`make help` lists the common interface. `make compile-all`, `make verify-all` and
`make profile-all` visit this model's native configurations sequentially.
`make verify`, `make accuracy` and `make tasks` run the shared [verify subsystem](../verify/README.md)
through `verify_adapter.py`; the fixed-input gate is `make verify-native`.

## Verification

`make accuracy` measures KL divergence, perplexity and top-token agreement against the
BF16 checkpoint on wikitext-2; `make tasks` scores GSM8K and MMLU on the NPU and on the
BF16 checkpoint over the same items. The nightly
[LLMs on NPU page](https://xilinx.github.io/mlir-air/dev/llms/#decode-throughput-vs-context-toks)
reports the KLD and task scores per run.

## Performance

Decode and prefill are measured nightly on the LLMs on NPU page:
[decode](https://xilinx.github.io/mlir-air/dev/llms/#decode-throughput-vs-context-toks),
[prefill](https://xilinx.github.io/mlir-air/dev/llms/#prefill-latency-vs-prefill-length-ttft-ms).
Locally, `make profile P=<P>` measures one native configuration's TTFT and decode,
and `make profile-fused-prefill FUSED_LENGTHS=512,1024,2048` the prefill alone.

## Design

### Prompts of up to 2048 tokens on the bfp16 layer kernel

A prompt of up to 2048 tokens runs each layer as one bfp16 kernel
([fused_prefill/layer.py](../shared/fused_prefill/layer.py)), compiled for 512, 1024 or 2048 rows,
whichever is the smallest that holds it. It uses the fused prefill's embedding and LM head. Longer prompts take
the fused prefill below.

### Prefill on the fused prefill

The host runs the embedding lookup, RMSNorm, RoPE, residual adds, SwiGLU and the
operand layouts, and overlaps them with the device's work on the next chunk.
After the first token is chosen, the prefill's roped K and V rows are copied
into the fused decode's KV buffer.

### Implementation

See the [architecture and source guide](../shared/AFFINE_Q4_IMPLEMENTATION.md) for the model-specific mapping and common infrastructure.

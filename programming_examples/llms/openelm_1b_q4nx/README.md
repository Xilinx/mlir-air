# OpenELM-1.1B on NPU2

This example runs the prefill, all 28 transformer blocks and the complete output head on the NPU. The prefill runs on the repository's shared [fused prefill](../shared/fused_prefill/affine.py): every projection GEMM, the attention and the prefill's output head are ops of one device on one hardware context, and inputs of any length up to 2048 tokens run in 128-row chunks. Its GEMMs dequantize the group-32 affine Q4 weights on the cores and compute in **BFP16 with FP32 accumulation**. Model weights use group-32 affine Q4; embeddings, normalization parameters and biases retain BF16. Decode uses one fused body submission plus a separate full BF16 tied-head submission.

Layer-dependent attention/MLP widths, per-head Q/K normalization and an original BF16 tied embedding/head. Both the prefill and the decode are built for the widest layer and zero-pad the narrower ones.

The checkpoint is [`apple/OpenELM-1_1B-Instruct`](https://huggingface.co/apple/OpenELM-1_1B-Instruct/tree/effd796da2a77361d7360e45e54c7cc14bc5df2a) at revision `effd796da2a77361d7360e45e54c7cc14bc5df2a`. `model.json` pins the checkpoint config and shard hashes. `inputs.json` contains the fixed input token IDs, without expected outputs.

| Input length P | KV capacity C |
| --- | --- |
| 512 | 1024 |
| 1024 | 2048 |

These are the native configurations: the fixed-input gate, the CI tests and the profiles use them. One fused prefill build serves all of them and takes any input of up to 2048 tokens; a configuration's KV capacity C bounds the input plus the outputs. Batch size is one.

## Usage

See [build, run, verification and profiling commands](../shared/AFFINE_Q4_DEPLOYMENTS.md).
`make help` lists the common interface. `make compile-all`, `make verify-all` and
`make profile-all` visit this model's native configurations sequentially.
`make profile-fused-prefill` times the fused prefill alone. `make verify-native`
is the fixed-input gate; `make verify`, `make accuracy` and `make tasks` run the
shared verify/ tools through `verify_adapter.py`. The checkpoint ships no
tokenizer, so the adapter uses the Llama-2 tokenizer Apple's model card names,
pinned from NousResearch's ungated mirror of the gated meta-llama repository.
The reference is the checkpoint's own Python implementation, which these tools
run in the Transformers 4.39.3 environment `AIR_OPENELM_REFERENCE_PYTHON` names
(`shared/setup_reference_envs.py`).

## Prompts of up to 2048 tokens on the bfp16 layer kernel

A prompt of up to 2048 tokens runs each layer as one bfp16 kernel
([fused_prefill/layer.py](../shared/fused_prefill/layer.py)), compiled for 512, 1024 or 2048 rows,
whichever is the smallest that holds it. It uses the fused prefill's embedding and LM head. Longer prompts take
the fused prefill below. It runs every layer at the widest layer's shape, zero-padded as the fused prefill pads it. Prefill time from `make profile-fused-prefill FUSED_LENGTHS=512,1024,2048`
(NPU2, Strix Halo, three alternating runs each, 2026-12-27):

| Input length | fused prefill (ms) | bfp16 layer kernel (ms) |
| --- | ---: | ---: |
| 512 | 191–194 | 135–148 |
| 1024 | 389–390 | 199–201 |
| 2048 | 934–938 | 356–360 |

## Prefill on the fused prefill

The host runs the embedding lookup, the RMSNorms, the per-head q/k RMSNorms,
RoPE, residual adds, SwiGLU and the operand layouts, and overlaps them with the
device's work on the next chunk. After the first token is chosen, the
prefill's K and V rows are copied into the fused decode's KV buffer. The
device is the shape of the widest layer (32 q heads, 8 KV heads, FFN 8192);
`OpenELMPrefill` reads each layer's widths from the checkpoint's config.json
and zero-pads its weights up to that shape, as the decode does.

## Implementation and measured results

The decode's RMSNorms keep OpenELM's order: normalize in FP32, round to BF16,
then multiply by the learned BF16 weight (`weight_last` in
`fused_decode/rms_core.py`).

See the [architecture and source guide](../shared/AFFINE_Q4_IMPLEMENTATION.md) for the model-specific mapping and common infrastructure. [Fresh upstream verification and profiling](../shared/AFFINE_Q4_RESULTS.md) lists all native configurations as measured with the earlier per-op prefill; the accompanying JSON retains gate hashes and individual request samples.

# DFlash speculative decoding on NPU2

DFlash uses a small block-diffusion drafter to propose several tokens in one
forward pass. A target model verifies the block and commits its accepted prefix.
This example implements both model forwards and target-feature preparation on
AMD NPU2 with MLIR-AIR. The host manages tokenization, acceptance, and KV state.

| Example | Target | Drafter | Block size |
|---|---|---|---|
| [Qwen3-4B](qwen3_4b/README.md) | Qwen/Qwen3-4B, Q4NX | z-lab/Qwen3-4B-DFlash-b16, quantized decoder | 8 |
| [Qwen3-4B DFlare](qwen3_4b_dflare/README.md) | Qwen/Qwen3-4B, Q4NX | AngelSlim/Qwen3-4b-dflare ([DFlare](https://arxiv.org/abs/2606.02091)), quantized decoder | 16 |
| [Qwen3-8B](qwen3_8b/README.md) | Qwen/Qwen3-8B, Q4NX | z-lab/Qwen3-8B-DFlash-b16, quantized decoder | 8 |
| [Qwen3-8B DFlare](qwen3_8b_dflare/README.md) | Qwen/Qwen3-8B, Q4NX | AngelSlim/Qwen3-8b-dflare ([DFlare](https://arxiv.org/abs/2606.02091)), quantized decoder | 16 |
| [Llama-3.1-8B-Instruct](llama31_8b/README.md) | Llama-3.1-8B-Instruct, Q4NX | z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat, quantized decoder | 8 |
| [Nemotron-3.5-Bolt-E4B](gemma4_bolt_e4b/README.md) | NVIDIA Nemotron-3.5-Bolt-E4B (Gemma4-E4B architecture), Q4NX | nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB-DFlash, quantized decoder | 8 |
| [Qwen3-Coder-30B-A3B](qwen3_coder_30b_a3b/README.md) | Qwen/Qwen3-Coder-30B-A3B-Instruct (MoE), Q4_K | z-lab/Qwen3-Coder-30B-A3B-DFlash, quantized decoder | 8 |
| [GPT-OSS-20B](gpt_oss_20b/README.md) | openai/gpt-oss-20b (MoE), FastFlowLM Q4NX with MXFP4 experts | z-lab/gpt-oss-20b-DFlash, quantized decoder | 8 |
| [GPT-OSS-20B DFlare](gpt_oss_20b_dflare/README.md) | openai/gpt-oss-20b (MoE), FastFlowLM Q4NX with MXFP4 experts | AngelSlim/Gpt-oss-20b-dflare ([DFlare](https://arxiv.org/abs/2606.02091)), quantized decoder | 8 |

Start with the model's README for installation and commands. Each example ships one selected mapping and a pinned model pair.
The [shared package](common/README.md) contains the DFlash loop, decoder state
operations, arithmetic kernels, context prepass and benchmark harness. Model
geometry, resource ownership and packing remain explicit in each example.

- [Architecture](qwen3_4b/ARCHITECTURE.md): execution, data layout, and NPU mapping.
- [Code map](qwen3_4b/docs/code-map.md): file roles and build/runtime entry points.
- [B1 to B8 megakernel](qwen3_4b/docs/b8-megakernel.md): operator changes and the
  storage, layout and data-supply choices behind the selected mapping.
- [Compatibility](qwen3_4b/docs/compatibility.md): toolchain and compiler changes.
- [Benchmark](qwen3_4b/benchmark/README.md): fixed inputs and measurement boundary.

- [8B mapping and code map](qwen3_8b/docs/mapping.md): four-row owners, grouped BOs and shared code.
- [8B compatibility](qwen3_8b/docs/compatibility.md): independent MemTile replay fix and standard upstream interfaces.

Acceptance and speedup over B1 decode are on the nightly page:
[speculative decoding](https://xilinx.github.io/mlir-air/dev/llms/#speculative-decoding).
Each example's `make profile` and `make full20` measure locally.

References: [DFlash project](https://z-lab.ai/projects/dflash/),
[reference implementation](https://github.com/z-lab/dflash), and the
[released drafter](https://huggingface.co/z-lab/Qwen3-4B-DFlash-b16).

# LLAMA-3.2-1B BF16 Inference on AMD NPU2

End-to-end LLAMA-3.2-1B (1B parameter, BF16) inference running on AMD NPU2 (AIE2P) hardware via MLIR-AIR. Supports both prefill (seq_len=2048) and autoregressive decode.

## Run

### Prerequisites

1. **MLIR-AIR base environment** — AMD NPU2 hardware, Peano compiler, the
   project's standard env: `source utils/env_setup.sh ...`

2. **Extra Python packages** for this example (on top of the base):
   ```bash
   pip install -r requirements.txt
   ```
   This installs `safetensors`, `huggingface_hub`, `transformers`, and `torch`
   (the last is used by `make verify` for HuggingFace reference comparison).

3. **HuggingFace model access** (one-time setup):
   - Accept Meta's license for the gated models you plan to use:
     - https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct  (default; `MODEL=instruct`)
     - https://huggingface.co/meta-llama/Llama-3.2-1B           (`MODEL=base`)
   - Create a read token at https://huggingface.co/settings/tokens
   - Authenticate locally:
     ```bash
     huggingface-cli login   # or: export HF_TOKEN=<your-token>
     ```
   - Weights (~2.5 GB per model) are auto-downloaded on the first `make run`
     and cached under `~/.cache/huggingface/hub/`.

### Commands

```bash
# One-time: compile all kernels (cached to disk)
make compile

# Run inference (instruct model by default; up to 1000 tokens, stops early on EOT)
make run

# Run with a custom prompt
make run PROMPT="How does photosynthesis work?"

# Run base (completion) model with a longer context
make run MODEL=base PROMPT="In 1969, the first man to walk on" N_TOKENS=200

# Interactive chat
make chat
```

## Verification

```bash
# Top-k token-level correctness gate (NPU vs HF transformers bf16,
# 2 prompts × 32 greedy tokens, k=5)
make verify

# The same gate over all 8 prompts
make verify-full

# Per-layer cosine diagnosis lens (informational, single prompt)
make diagnosis
```

See [Verification](docs/detail/VERIFICATION.html) for the gates' design.

## Performance

This model is not on the nightly page. To measure locally, `make
profile-prefill` times a warm prefill and `make profile-decode` times decode
at each `CONTEXTS` depth; `make profile` prints a per-kernel breakdown of one
run.

## Design

| Doc | What's in it |
|-----|-------------|
| [Architecture](ARCHITECTURE.md) | Per-layer kernel sequence, runtime flow, key design patterns |
| [Usage Guide](docs/usage.md) | All `make` targets, command-line options, file structure |
| [Implementation Guide](docs/detail/IMPLEMENTATION_GUIDE.html) | Long-form production codebase walkthrough: model math (Part A), NPU mapping (Part B), verification (Part C), future work (Part D) |
| [Verification](docs/detail/VERIFICATION.html) | `make verify` (top-k token gate) + `make diagnosis` (per-layer cosine) — design, gates, reproduction |
| [Profile (textual)](docs/profile.md) | Kernel breakdown, BO categories, memory model |
| [Profile (visualization)](docs/detail/PROFILE.html) | End-to-end dataflow diagram; BO Write / NPU Run / BO Read concept walkthrough |
| [Kernel Walkthrough](docs/explain.md) | How individual kernels are built, compiled, and stitched together |

### Key files

| File | Purpose |
|------|---------|
| `llama32_1b_inference.py` | Unified prefill + decode pipeline |
| `llama32_1b_prefill.py` | Standalone prefill (with profiler report) |
| `llama32_1b_decode.py` | Standalone decode |
| `llama32_1b_weights.py` | Weight loading from HuggingFace safetensors |
| `llama32_1b_cpu_helpers.py` | NumPy helpers shared by production + verify: `rms_norm` (LM-head GEMV final norm), `attention_reference` (prefill `cpu_attn=True` fallback), `softmax` (used by `attention_reference`). |
| `verify_adapter.py` | Hooks this model into the shared `../verify/` subsystem |
| `../shared/builders/` | Kernel and multi-launch ELF builders, including the bf16 GEMM builder (`gemm_builder.py`) |
| `../shared/infra/` | Shared MLIR stitching, kernel cache, external `.o` compilation |
| `Makefile` | Build / run / profile / chat / verify / diagnosis targets |

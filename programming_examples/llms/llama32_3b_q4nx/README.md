# LLAMA-3.2-3B Q4NX Inference on AMD NPU2 (MLIR-AIR)

This implementation reimplements the corresponding AMD NPU LLM design,
originally developed by the [FastFlowLM](https://github.com/ROCm/FastFlowLM)
team, using the higher-level abstractions of the MLIR-AIR dialect.

A full **prefill + decode** MLIR-AIR inference for Llama-3.2-3B using **Q4NX**
weights (per-block 4-bit affine quantization, `w = q*scale + min`) on NPU2
(AIE2P). The decoder layer runs **entirely on the AIE array** — attention
included, over a device-resident KV cache — the same mapping FastFlowLM uses.

- **Prefill** — the shared [fused prefill device](../shared/fused_prefill)
  (`make compile`): every op of a 128-token chunk (the Q4NX GEMMs, dequantized on
  the cores, GQA attention and the LM head) on one configured device. The host runs
  a layer at a time over the prompt's chunks and does RMSNorm, RoPE and the
  residuals itself, overlapped with the device's next chunk. Its per-layer roped-K /
  raw-V seed the decode's device KV cache, so the prompt is not replayed token-wise.
  `FUSED_PREFILL_DIR=` selects the per-op prefill (`llama32_3b_q4nx_prefill.py`,
  built by `make compile-prefill`) instead.
- **Autoregressive decode** (`q4nx_decode_3b.py`) — one dispatch per token through
  the [`fused_decode`](../../fused_decode) superkernel at `MODEL_TYPE=LLAMA_3_2_3B`:
  proj → RoPE → flash attention over the on-device KV → O → FFN, ×28 layers, then
  the LM head. No CPU attention, no host KV. The default artifact is one full ELF
  for every context length; `DECODE_ELF=0` selects the xclbin templates the host
  patches per token instead.
- **Host orchestration** — embedding, argmax, chat template, EOS, and streaming
  output between tokens.

The 3B Q4NX weights are FastFlowLM's packing of the public
`meta-llama/Llama-3.2-3B` weights, so this example gates with the standard
`make verify` **top-k token-set inclusion vs HF transformers bf16** — the closest
apples-to-bf16 signal that AIR faithfully runs the Q4NX model.

## Run

Prerequisites:

1. **MLIR-AIR base environment** — AMD NPU2, Peano (`PEANO_INSTALL_DIR`),
   `source utils/env_setup.sh ...`.
2. **Extra Python packages**: `pip install -r requirements.txt` (`safetensors`,
   `huggingface_hub`, `transformers`, `torch`).
3. **HuggingFace access** (one-time):
   - The tokenizer + the `make verify` bf16 reference come from the gated
     `meta-llama/Llama-3.2-3B-Instruct` — accept Meta's license and
     `huggingface-cli login` (or `export HF_TOKEN=<token>`).

```bash
# One-time: build the fused prefill (no weights needed; `make compile-prefill`
# builds the per-op prefill ELFs instead)
make compile

# One-time: build the fused decode for the 3B geometry into this directory:
# the full ELF (decode_scratchpad.*) and the xclbin templates DECODE_ELF=0
# runs on (decode_L2048.* / decode_L2047.*).
make compile-decode

# Run inference (instruct model by default; streams up to 1000 tokens)
make run

# Custom prompt
make run PROMPT="How does photosynthesis work?"

# Profiling breakdown (prefill + decode kernel tables)
make profile

# Interactive chat REPL
make chat

# Top-k token-set correctness gate: NPU q4nx vs HF transformers bf16
# (2 prompts × 32 greedy tokens, k=5) — the production-readiness gate
make verify

# Full 8-prompt sweep
make verify-full

# Weight-integrity smoke on the per-op prefill (first token == " Paris")
make verify-paris

# Single-prompt lens through the shared runner (informational)
make diagnosis
```

`make verify` is the PASS/FAIL gate. `make diagnosis` reports the token-level
view only: the fused decode runs all 28 layers and the LM head inside one
dispatch, so the per-layer cosines that lens would otherwise show are not
observable from the host.

Override the NPU weight source (e.g. a local bundle):

```bash
make run MODEL_SOURCE=/path/to/Llama-3.2-3B-NPU2/model.q4nx
```

### Data

**One weight source — one HuggingFace download.** Both prefill and decode read the
single `model.q4nx` bundle:

- `MODEL_SOURCE` / `Q4NX_MODEL_SOURCE` — the Q4NX model source (default
  `FastFlowLM/Llama-3.2-3B-NPU2`). `model.q4nx` is a safetensors file with
  per-layer Q4NX projections + bf16 norms/embed + a (tied) lm_head. The fused
  prefill keeps the projections 4-bit; the decode re-quantizes them once into its
  q4k-cascade layout (cached under `.decode_wcache/`); the per-op prefill
  dequantizes them to bf16 on the host. May also be a local dir/file.

`tie_word_embeddings=true`, so the LM head is the full-precision `embed_tokens`
(the bundle's separate Q4NX lm_head is ignored).

Nothing compiled is committed — `make compile` / `make compile-decode` reproduce
every ELF, xclbin, and instruction stream from source (see `.gitignore`).

### Reproducibility (decode toolchain)

`make compile-decode` merges an inline attention kernel into the core via an
**external `llvm-link`** (resolved from `PATH`) whose **LLVM major must equal
Peano's** (21 today). A newer (≥ 23) one rewrites `llvm.lifetime` to the no-size
form and Peano `opt` rejects the merged module (`Broken module found`); an older
one links quietly and *silently miscompiles* the attention kernels, so the decode
runs at full speed and emits fluent garbage. The preflight aborts on either:

```bash
which llvm-link && llvm-link --version   # must match $PEANO_INSTALL_DIR/bin/clang --version
```

Every model's decode artifacts use the same `decode_scratchpad.*` and
`decode_L<N>.*` filenames, so this example builds its own into THIS directory rather than the shared `fused_decode` one
(same as `gemma3_4b_q4nx`). A 1B build can therefore never satisfy a 3B run.

## Verification

`make verify` greedily decodes 32 tokens on the NPU (Q4NX) and on HF transformers
(bf16) per prompt, and checks that every NPU token is in HF's top-5 set at that
position. `make verify` is the 2-prompt CI gate; `make verify-full` is the
8-prompt sweep at strict k=5. The multilingual translation prompt is the one most
sensitive to 4-bit quantization against a bf16 reference: a near-miss there keeps
HF's token within the NPU top-5.

## Performance

Decode and prefill are measured nightly on the LLMs on NPU page:
[decode](https://xilinx.github.io/mlir-air/dev/llms/#decode-throughput-vs-context-toks),
[prefill](https://xilinx.github.io/mlir-air/dev/llms/#prefill-latency-vs-prefill-length-ttft-ms).
Locally, `make profile` measures decode and `make profile-fused-prefill` the prefill.

## Model config

28 layers, emb_dim=3072, n_heads=24, head_dim=128, n_kv_heads=8 (GQA group=3),
q_dim=3072, kv_dim=1024, hidden_dim=8192, vocab_size=128256, rope_theta=500000,
eps=1e-5, tied embeddings (lm_head = embed_tokens). Q4NX codec: 32×256 blocks,
32-column groups. Pure Llama (no QK-norm, no bias).

## Design

**Prefill** — the [fused prefill device](../shared/fused_prefill) (see `device.py`
and `engine.py` there) built for `llama32_3b_q4nx` in `models.py`: one PDI whose
herds loop forever and take their work from RTPs, so the ops of a 128-token chunk
differ only in their insts. Every prompt is prefilled, in `ceil(P/128)` chunks with
no padding, up to the build's `max_len` (2048 in `models.py`, or `FUSED_MAX_LEN`).
The tied LM head runs on the device from the bf16 embedding. The prefill runs in
the driver's process; `FusedDecode3B.seed_kv` lays its per-layer roped-K / raw-V
into the device KV cache, and the prefill releases its hw_context for the decode.

With `FUSED_PREFILL_DIR=`, or when `_fused_prefill/` holds no build, the per-op
prefill runs instead: the config-driven `llama32_3b` builders (`rms_gemms_rope` ·
head-first `flash_attn` · `o_ffn`) per layer, then an 8-partition LM-head GEMV,
padded to `--seq-len` (2048). On that path a prompt shorter than `--prefill-min`
(`Q4NX_PREFILL_MIN`) is replayed through the decode instead. `--no-prefill` replays
every prompt.

**Decode** — `q4nx_decode_3b.FusedDecode3B` drives the `fused_decode` superkernel
built at `MODEL_TYPE=LLAMA_3_2_3B` and `ATTN_MAXL=LBUILD` (2048); prompt plus
generated tokens must fit in it. One dispatch appends K/V at the current slot of
the device KV cache and runs proj → RoPE → flash attention → O → FFN for all 28
layers plus the LM head. By default the artifact is one full ELF for every context
length: the KV-append slot, the attention mask threshold and the readback block
counts are scratchpad parameters the host writes each dispatch, which needs a pyxrt
with `run.get_ctrl_scratchpad_bo()`. `DECODE_ELF=0` runs the xclbin templates
instead, with the per-token instruction stream patched on the host; see
[fused_decode/README.md](../../fused_decode/README.md#design). Host does embedding,
argmax, chat templating, and EOS. Each proj column's weights stream on **both** of
that column's shim MM2S channels (`W_DUAL_CHAN`, on by default) — see
[fused_decode/README.md](../../fused_decode/README.md#dual-mm2s-weight-feed-w_dual_chan-on-by-default).

**Q4NX weights** — `llama32_3b_q4nx_weights.load_q4nx_weights` wraps the
shape-agnostic `Q4nxModel` reader (from the 1B Q4NX example). For the per-op
prefill it assembles the dequantized bf16 matrices into the `llama32_3b`
`LlamaWeights` container, so every stage downstream of weight loading is the bf16
`llama32_3b` driver, unchanged.

### Key files

| Path | Purpose |
|---|---|
| `llama32_3b_q4nx_weights.py` | `load_q4nx_weights` — dequant `model.q4nx` → bf16 into the `llama32_3b` LlamaWeights container |
| `llama32_3b_q4nx_prefill.py` | The per-op prefill (`FUSED_PREFILL_DIR=`); hands its per-layer roped-K / raw-V to the decode KV cache |
| `q4nx_decode_3b.py` | `FusedDecode3B` — one-dispatch-per-token driver for the `fused_decode` superkernel (full ELF, or the templates with `DECODE_ELF=0`) |
| `llama32_3b_q4nx_inference.py` | Driver + generation loop: prefill → fused decode, chat template, streaming |
| `verify_adapter.py` | Hooks into the shared `../verify/` subsystem; NPU q4nx vs HF bf16 gate |
| `Makefile` | compile / compile-decode / run / profile / chat / verify / verify-full / verify-paris / diagnosis / clean |
| `../shared/fused_prefill/` | The fused prefill device, its host engine, and this model's `Desc` in `models.py` |

Cross-directory reuse: the [fused prefill](../shared/fused_prefill), the
[`fused_decode`](../../fused_decode) superkernel, the sibling
[`llama32_3b`](../llama32_3b) prefill builders (per-op prefill), the `Q4nxModel` reader from
[`llama32_1b_q4nx`](../llama32_1b_q4nx), and the shared `llms/` infra + `verify/`
subsystem.

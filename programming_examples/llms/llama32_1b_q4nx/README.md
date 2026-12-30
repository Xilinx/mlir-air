# LLAMA-3.2-1B Q4NX chatbot on AMD NPU2

This implementation reimplements the corresponding AMD NPU LLM design,
originally developed by the [FastFlowLM](https://github.com/ROCm/FastFlowLM)
team, using the higher-level abstractions of the MLIR-AIR dialect.

A full **prefill + decode** MLIR-AIR inference for Llama-3.2-1B using **Q4NX**
weights (per-block 4-bit affine quantization, `w = q*scale + min`), exposed as an
interactive chatbot on NPU2 (AIE2P):

- **Fused prefill** (the shared [fused prefill device](../shared/fused_prefill),
  `make compile`) — every op of a 128-token chunk (the Q4NX GEMMs, dequantized on
  the cores, GQA attention and the LM head) on one configured device. The host runs
  a layer at a time over the prompt's chunks and does RMSNorm, RoPE and the
  residuals itself, overlapped with the device's next chunk. Fills a per-layer KV
  cache. `FUSED_PREFILL_DIR=` selects the per-op prefill
  (`llama32_1b_q4nx_prefill.py`, built by `make compile-prefill`) instead.
- **Fused per-token decode** (the standalone [`fused_decode`](../../fused_decode)
  example) — one dispatch = 16 decoder layers + LM head, reading and appending that
  shared KV cache. The default artifact is one full ELF for every context length:
  the host writes the context-dependent values as mlir-aie scratchpad parameters
  each dispatch. `DECODE_ELF=0` selects the xclbin whose instruction stream the
  host patches per token (`decode_insts_gen.py`) instead.
- **Host orchestration** (`llama32_1b_q4nx_inference.py`) — embedding, final
  RMSNorm, argmax / stochastic sampler, chat template, EOS, and streaming output
  run on the host between tokens.

Like the sibling `llama32_1b`, it plugs into the shared driver
contract (`make run`/`profile`/`chat`/`verify`) and the `verify/` subsystem. It
consumes external Q4NX weights, so `make verify` compares the NPU q4nx run against
the HF **bf16** sibling checkpoint (`meta-llama/Llama-3.2-1B-Instruct`) — the same
NPU-vs-bf16 proxy the `llama32_3b_q4nx` example uses. A fast weight-integrity smoke
(greedy first token " Paris", id 12366) is kept as `make verify-paris`. See
[Verification](#verification) and [Data](#data).

## Run

Prerequisites:

1. **MLIR-AIR base environment** — AMD NPU2, Peano (`PEANO_INSTALL_DIR`),
   `source utils/env_setup.sh ...`.
2. **Extra Python packages**: `pip install -r requirements.txt`.
3. **HF tokenizer** for Llama-3.2-1B (chat template + detokenize). Point
   `Q4NX_TOKENIZER_DIR` at any local Llama-3.2-1B tokenizer directory (default
   `~/q4nx_data/tokenizer/Llama-3.2-1B`).

```bash
# The fused prefill: one build for any prompt up to its max_len (no weights or
#   NPU needed). `make compile-prefill` builds the per-op prefill ELFs instead.
make compile

# The decode: the full ELF, plus the xclbin templates DECODE_ELF=0 runs on.
#   Weight-free build, but needs an llvm-link from LLVM < 23 (see Reproducibility).
make compile-decode

# Run inference (NPU prefill + fused NPU decode)
make run

# With the decode-throughput / TTFT profiling summary
make profile

# Interactive multi-turn chatbot (streams tokens)
make chat

# Single Q&A turn
make ask PROMPT="What is the capital of France?"

# Correctness gate: top-k token-set inclusion, NPU q4nx vs HF bf16
make verify

# Fast weight-integrity smoke: prefill first token 12366 -> *** PARIS ***
make verify-paris
```

Direct invocation (equivalent to `make chat`):

```bash
python3 llama32_1b_q4nx_inference.py --interactive          # /clear resets, /exit quits
python3 llama32_1b_q4nx_inference.py --prompt "..."         # single turn
python3 llama32_1b_q4nx_inference.py --greedy               # deterministic (default: sampler)
python3 llama32_1b_q4nx_inference.py --seq-len 512          # faster prefill, caps context at 512
```

Options: `--temperature 0.7 --top-k 5 --top-p 0.9`, `--rep-penalty`, `--seed`,
`--system "..."`, `--n-tokens N`, `--no-eos-stop`. The NPU's turbo power mode is
set with `xrt-smi configure -d <BDF> --pmode turbo`.

### Data

**One weight source — one HuggingFace download.** Both prefill and decode come from
the single `model.q4nx` bundle on the Hub:

- `MODEL_SOURCE` / `Q4NX_MODEL_SOURCE` — the Q4NX model source (default
  `FastFlowLM/Llama-3.2-1B-NPU2`). `model.q4nx` is a safetensors file with per-layer
  Q4NX projections + bf16 norms/embed + a (tied) lm_head. The **prefill** reads it
  directly (the fused prefill keeps the projections 4-bit; the per-op prefill
  dequantizes them to bf16 on the host). The **decode/chatbot** derives its q4k-cascade requant
  cache + embed/norm golden from the *same* bundle on first use (one-time pack,
  cached under `~/.cache/q4nx/`). May also be a local dir/file. For the default Hub
  repo the download **pins a revision** compatible with this loader's Q4NX codec
  (`_PINNED_Q4NX_REVISION` in `llama32_1b_q4nx_weights.py`) — the Hub bundle is
  periodically re-packed to a newer block layout that would otherwise fail to load.

`tie_word_embeddings=true`, so the LM head is the full-precision `embed_tokens` (the
bundle's separate Q4NX lm_head is ignored).

Optional overrides (skip the derivation if you pre-supply them): `Q4NX_DECODE_WEIGHTS_NPZ`
(decode q4k-cascade `.npz`) and `Q4NX_GOLDEN_DIR` (embed/final_norm f32 dir).

### Reproducibility (decode toolchain)

`make compile-decode` merges an inline attention kernel into the core via an
**external `llvm-link`** (resolved from `PATH`), which must come from **LLVM < 23**.
A ≥ 23 one rewrites the `llvm.lifetime` intrinsic to the no-size form, which Peano
`opt` then rejects (`Broken module found`).

So keep any such LLVM's `bin` off `PATH` for the decode build. The
`make compile-decode` preflight prints the resolved `llvm-link` and aborts on a
≥ 23 one. Verify with:

```bash
which llvm-link && llvm-link --version   # major must be < 23
```

Neither the Peano wheel nor the MLIR distro wheel provides a usable one (the former
ships no `llvm-link`, the latter's is LLVM 24) — see
[`fused_decode`](../../fused_decode) Reproducibility for how to fetch one without
root.

Nothing compiled is committed — `make compile` / `make compile-decode` reproduce
every ELF, xclbin, and instruction stream from source (see `.gitignore`).

## Verification

`make verify` runs the shared `verify/` top-k token-set inclusion gate (k=5,
first-divergence over 32 greedy tokens across 2 prompts) comparing the NPU q4nx
fused prefill + fused decode against the HF **bf16** sibling checkpoint
(`meta-llama/Llama-3.2-1B-Instruct`) — driven by `verify_adapter.py`. `make
verify-full` runs the full prompt set; `make diagnosis` is the informational
per-layer lens. Since there is no bf16 checkpoint for the q4nx weights themselves,
the reference is the bf16 sibling (identical to the `llama32_3b_q4nx` approach).

`make verify-paris` is a fast weight-integrity smoke on the per-op prefill: for
"The capital of France is", prefill predicts argmax **12366 (" Paris")** and
prints `*** PARIS ***` — no decode build or HF reference required.

## Performance

Decode and prefill are measured nightly on the LLMs on NPU page:
[decode](https://xilinx.github.io/mlir-air/dev/llms/#decode-throughput-vs-context-toks),
[prefill](https://xilinx.github.io/mlir-air/dev/llms/#prefill-latency-vs-prefill-length-ttft-ms).
Locally, `make profile` measures decode and `make profile-fused-prefill` the prefill.

## Design

```
  user turn ─► chat template ─► [ fused PREFILL ]──fills──► shared per-layer KV cache
                              (shared/fused_prefill)                    │
                                                                        ▼
  reply ◄─ detok ◄─ sampler/argmax ◄─ host embed ◄─ [ per-token fused DECODE ]
     (streamed)                                     (fused_decode, reads+appends KV)
                                                     one dispatch = 16 layers + LM head
```

### How it works

**Prefill** — the [fused prefill device](../shared/fused_prefill) (see
`device.py` and `engine.py` there) built for `llama32_1b_q4nx` in `models.py`:
one PDI whose herds loop forever and take their work from RTPs, so the ops of a
128-token chunk differ only in their insts. The prompt runs in `ceil(P/128)`
chunks with no padding; the longest prompt is the build's `max_len` (2048 in
`models.py`, or `FUSED_MAX_LEN`), and a longer one is an error. The tied LM head
runs on the device from the bf16 embedding. The prefill runs in a worker
subprocess that releases the NPU before the decode sets up; it hands back the
per-layer roped-K / raw-V and the first token, and `FusedDecoder.seed_kv` lays
them into the decode's KV cache.

With `FUSED_PREFILL_DIR=`, or when `_fused_prefill/` holds no build, the per-op
prefill runs instead: per layer the `llama32_1b` `rms_gemms_rope` · `flash_attn`
· `o_ffn` ELFs, then an 8-partition LM-head GEMV, padded to `--seq-len` (2048)
with a kernel cache per seq_len (`_q4nx_cache_seq<N>`).

**Decode** — the [`fused_decode`](../../fused_decode) example builds the fused
decode (16 layers + LM head) at `ATTN_MAXL=2048`; prompt plus generated tokens
must fit in it. The attention block loop runs a compile-time schedule and skips
blocks past `L`, so the online softmax is not contaminated and one artifact is
correct for every `L` in `[1, ATTN_MAXL]`; the loop is single-buffered
(`air-label-scf-for-to-ping-pong` declines it: the running max and accumulator
are live across blocks). By default that artifact is a full ELF
(`decode_elf.py`): the KV-append slot, the attention mask threshold and the
readback block counts are scratchpad parameters the host writes each dispatch,
which needs a pyxrt with `run.get_ctrl_scratchpad_bo()`. `DECODE_ELF=0` runs the
xclbin path instead, where `decode_insts_gen.py` patches the L-dependent
instruction words from two templates; see
[fused_decode/README.md](../../fused_decode/README.md#design). The host performs
embedding, sampling (`Sampler`: repetition/frequency penalties + temperature +
top-k/top-p), chat templating, and EOS between tokens. Each proj column's weights
stream on **both** of that column's shim MM2S channels (`W_DUAL_CHAN`, on by
default) — see
[fused_decode/README.md](../../fused_decode/README.md#dual-mm2s-weight-feed-w_dual_chan-on-by-default).

### Key files

| Path | Purpose |
|---|---|
| `llama32_1b_q4nx_weights.py` | Q4NX unpack / dequant / dims; per-layer weight loaders (host dequant cache) |
| `llama32_1b_q4nx_prefill.py` | `LlamaQ4nxPrefill` — the per-op prefill (`FUSED_PREFILL_DIR=`); per-layer KV `kv_view()` handoff; Paris gate |
| `llama32_1b_q4nx_inference.py` | Orchestrator: `Session`, `FusedDecoder`, `Sampler`, chat template, EOS, streaming, `--interactive` REPL |
| `../shared/fused_prefill/` | The fused prefill device, its host engine, and this model's `Desc` in `models.py` |

The decode path (fused superkernel, full-ELF driver, host instruction patcher,
decode kernels) lives in the standalone [`fused_decode`](../../fused_decode)
example, which this e2e references.

Cross-directory imports: the [fused prefill](../shared/fused_prefill), the
`fused_decode` example (`decode_elf.py`; `decode_insts_gen.py` and the templates for
`DECODE_ELF=0`; the `proj_qmm_pack` Q4NX block packer / dequant reference), and for
the per-op prefill the shared `llms/` infra (kernel cache, GEMM/stitcher builders,
`lm_head_gemv_multi`) and the sibling `llama32_1b` prefill driver.

# Qwen2.5-3B Q4_0 Prefill + Fused Decode on AMD NPU2 (MLIR-AIR)

This implementation reimplements the corresponding AMD NPU LLM design,
originally developed by the [FastFlowLM](https://github.com/ROCm/FastFlowLM)
team, using the higher-level abstractions of the MLIR-AIR dialect.

- **Fused prefill** (the shared [fused prefill device](../shared/fused_prefill),
  `make compile`) — every op of a 128-token chunk on one configured device: the
  Q4_0 GEMMs (dequantized on the cores), GQA attention and the LM head. The host
  runs a layer at a time over the prompt's chunks and does RMSNorm, the QKV bias,
  RoPE, the SwiGLU product and the residuals itself, overlapped with the
  device's next chunk. `FUSED_PREFILL_DIR=` selects the per-op prefill instead
  (`qwen25_3b_q4_prefill.py`, built by `make compile-prefill`): a structural
  port of [`../llama32_1b_q4nx/`](../llama32_1b_q4nx/) that dequantizes on the
  host and reuses the block builders of [`../qwen25_3b/`](../qwen25_3b/).
- **Fused per-token decode** (the shared [`fused_decode`](../../fused_decode)
  engine, `DECODE_MODEL=qwen2.5-3b`) — one dispatch = 36 layers + LM head. By
  default one full ELF serves every context length; `DECODE_ELF=0` selects the
  xclbin templates instead.

The 36 transformer layers **and the LM head** run on the NPU, for both prefill
and decode: one dispatch per token produces vocab logits, and only the argmax is
left on the host.

## Run

```bash
make compile          # build the fused prefill (no weights, no NPU; per-op: compile-prefill)
make compile-decode   # build the full-ELF decode + the DECODE_ELF=0 templates (no weights)
make gen              # end-to-end: NPU prefill -> NPU fused decode
make run              # per-op prefill first-token gate: "The capital of France is" -> " Paris" (argmax 12095)
make fused-prefill    # fused prefill only, gated vs the fp32 reference (also fused-prefill-long)
make bench BENCH_L=2048   # warm per-op prefill TTFT + per-ELF profile
make weights          # Q4_0 weight-load smoke, layer 0
```

Correctness gates (CI runs these via `run_npu2_*.lit`):

```bash
make verify           # top-k token-set inclusion vs HF bf16 (2 prompts x 32 tokens, k=5)
make verify-full      # the same over every prompt in the shared prompt file
make verify-paris     # fast per-op prefill weight-integrity smoke (no decode build, no reference)
make diagnosis        # single-prompt lens through the shared runner (informational)
```

Weights are downloaded from HuggingFace on first use and cached under
`~/.cache/huggingface/hub/`. Override with `--model` or
`QWEN_Q4_MODEL_SOURCE=<repo-id-or-local-dir>`.

## Verification

`make verify` is the CI gate, on the same shared prompt file as the other Q4NX
examples: at the first token where NPU and HF bf16 disagree, each side's pick
must be in the other's top-5. [`verify_adapter.py`](verify_adapter.py) binds the
prefill and the fused decode to the shared runner contract. The decode cap
(`LBUILD`) does not affect the result: the decode attends over the real
context, so a 256 and a 2048 build score identically.

The gate is not just a numeric check: it runs 32 fused decode dispatches per
prompt, so it is also the guard against an under-primed fill lock (a decode
deadlock), the failure mode the refeed mechanism exists to prevent.

## Performance

Decode and prefill are measured nightly on the
[LLMs on NPU page](https://xilinx.github.io/mlir-air/dev/llms/#decode-throughput-vs-context-toks)
([prefill](https://xilinx.github.io/mlir-air/dev/llms/#prefill-latency-vs-prefill-length-ttft-ms)).
Locally: `make profile` (prefill TTFT + decode tok/s), `make profile-fused-prefill`
(fused prefill time at each of `FUSED_LENGTHS`) or `make bench` (warm per-op
prefill TTFT + per-ELF breakdown).

## Model config

36 layers, emb 2048, 16 heads × head_dim 128, 2 KV heads (GQA group 8),
hidden 11008, vocab 151936, rope_theta 1e6, eps 1e-6, tied embeddings,
QKV bias, no QK-norm.

`head_dim=128` → head-first flash attention with host seq↔head transposes; see
[`../qwen25_3b/ARCHITECTURE.md`](../qwen25_3b/ARCHITECTURE.md).

## Design

### Quant codec: Q4_0, not Q4NX

FastFlowLM ships Qwen2.5-3B as a `model.q4nx` bundle, but the bundle carries the
**Q4_0** variant of that container, not the affine Q4NX one Llama and Gemma use:
the `mins` field is exactly zero in every tensor of all 36 layers plus the
lm_head, and the nibbles are signed (`w = q*scale`, `q ∈ [-8,7]`, per 32-element
group along the reduction dim; the scale may be negative, the llama.cpp
`d = max/-8` convention). Reading it as affine gives rel_l2 ≈ 2.8 against the
reference — noise. Their decode design sets `#define Q4_0`
(`Qwen2_5/decoding_3b/models/qwen2_3b.h`) to match, and so does this port.

The bundle also folds an AWQ-style per-input-channel smoothing into the weights:
the RMSNorm weight absorbs `s` while q/k/v are divided by it, and the GLU's `up`
rows are scaled by `t` with `down`'s columns divided by it. Both are exact
rewrites, so the bundle is self-consistent and a tensor-by-tensor comparison
against the HF checkpoint disagrees by design. Nothing in the loader needs to
know `s` or `t`.

Because the shipped codes are already in the block geometry the decode cascade
wants, they are carried through **untouched** — only re-ordered into the
device's stream order. The fused prefill reads the same blocks as affine int4
(`q + 8` with `min = -8 * scale`, exact). There is no dequant/requant round trip
to lose accuracy to, and the prefill and the fused decode see bit-identical
weight values, so the prefill's KV cache is a valid decode input. Pointing
`MODEL=` at a full-precision HF checkpoint instead still works; it is quantized
once, on load, through the same `q4_0_codec.requant_q4_0`, and the prefill is
then the per-op one, since the fused prefill reads only a bundle.

Layer-0 quant error (rel L2 vs bf16), `make weights`:

| q | k | v | o | gate | up | down |
|---|---|---|---|---|---|---|
| 0.098 | 0.095 | 0.098 | 0.095 | 0.096 | 0.097 | 0.097 |

QKV **bias is not quantized** (it is not quantized in the reference design
either) — carried as bf16; the fused prefill adds it on the host, the per-op
prefill in its `rms_qkv_bias_rope` ELF.

### Hand-off to the fused NPU decode

The prefill's per-layer roped-K / raw-V cache seeds the decode's device-resident
KV cache directly (`FusedDecoder.seed_kv`). Both halves read the same Q4_0 weights, so the prefill's K/V
are exactly what the decode's own rope core would have appended at those
positions, and the hand-off is a slice (both sides are `[tokens, 256]`
head-major) rather than a shuffle.

`make compile-decode && make gen` drives the whole thing;
[`qwen25_3b_q4_inference.py`](qwen25_3b_q4_inference.py) is the driver, and it
sets the engine's geometry itself before importing `fused_decode.py`, so the
runner cannot be handed a different model than the decode was built for.

**Attention placement.** Qwen2.5-3B is the only model in the engine's table with
2 KV heads, so its attention herd is 2 compute units in a single column rather
than the usual 4 across two. Which column is load-bearing: on NPU2, cols
0/1/2/6/7 do not build, col 3 is unreliable (most runs time out), and cols 4
and 5 work. `ATTN_PCOL` (default 4) is the knob, so the sweep can be repeated.

**Context.** The decode grows a KV cache inside a build-time cap,
`ATTN_MAXL = LBUILD` (default **2048**, set with `make compile-decode LBUILD=<N>`);
prompt plus generated tokens must fit in it. In the default full ELF
(`decode_scratchpad.*`) the KV-append slot, the attention mask threshold and the
readback block counts are mlir-aie scratchpad parameters the host writes each
dispatch, which needs a pyxrt with `run.get_ctrl_scratchpad_bo()`. With
`DECODE_ELF=0` the driver runs the xclbin templates (`decode_L<N>` +
`decode_L<N-1>`), and `DecodeInstsGen` rewrites the RTP-L words and the
KV-append offset per token. Either way the device appends at the real position
and attends over the real context: any prompt up to `LBUILD` works, with no
minimum, and the decode's first token always equals the prefill's argmax (the
cross-check the adapter warns on). See
[fused_decode/README.md](../../fused_decode/README.md#design).

### Files

| File | Purpose |
|---|---|
| `qwen25_3b_q4_weights.py` | Q4_0 bundle loader/dequant → the `qwen25_3b` `LlamaWeights` container |
| `../shared/fused_prefill/` | The fused prefill (default); this model's `Desc` is in `models.py` |
| `qwen25_3b_q4_prefill.py` | `Qwen25Q4Prefill` — the per-op prefill (`FUSED_PREFILL_DIR=`): compile/preload/prefill/KV-cache/bench |
| `Makefile` | compile / compile-decode / run / gen / verify / verify-full / bench / weights / clean |
| `verify_adapter.py` | Binds the prefill + fused decode to the shared `verify/` runner contract |
| `run_npu2_*.lit` | CI gates: prefill compile, decode compile, verify, profile |
| `qwen25_3b_q4_inference.py` | `FusedDecoder` (KV seed + per-token dispatch) and the generate / REPL CLI |
| `qwen25_3b_q4_requant.py` | Cascade-packs the bundle's Q4_0 blocks into the decode weight cache |

## Known limitations

The fused prefill takes prompts up to its build's `max_len` (2048 in
`shared/fused_prefill/models.py`, or `FUSED_MAX_LEN` at
`make compile-fused-prefill`) in `ceil(P/128)` unpadded chunks; a longer prompt
is an error. The per-op prefill's `seq_len` is fixed at 2048: the GEMM registry
shapes exist at M=2048, so the prompt is padded and the last real token's row
supplies the logit — the same constraint the Llama Q4NX example has.

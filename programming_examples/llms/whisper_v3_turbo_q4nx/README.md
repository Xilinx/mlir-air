# Whisper large-v3-turbo Q4NX speech-to-text on AMD NPU2

This example reimplements the corresponding AMD NPU design, originally
developed by the [FastFlowLM](https://github.com/ROCm/FastFlowLM) team, using
the higher-level abstractions of the MLIR-AIR dialect. It runs greedy
transcription (batch 1, one 30-second window) of
[openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo)
with the weights FastFlowLM itself ships:
[`FastFlowLM/Whisper-V3-Turbo-NPU2`](https://huggingface.co/FastFlowLM/Whisper-V3-Turbo-NPU2)
at revision `594eecd2d80b20cbb04ef0099162335d1dd1899a`, file `model.q4nx`
(650,175,128 bytes, sha256
`8fb97604bf5762ee26efa696cfc9eb70724110358c7b4ca628a7973bf8a16291`). The
logical quantized values are used as supplied; only their device layout
changes.

Each of the 32 encoder layers is one dispatch of the bfp16 encoder layer
kernel ([`shared/builders/ln_layer_bfp16.py`](../shared/builders/ln_layer_bfp16.py),
`whisper_encoder.py`) over all 1536 rows, on its own hardware context: the
LayerNorms, every bias, the attention, the GELU and the residual adds run on
the device with the GEMMs. The conv front end's two convs, the cross-attention
K/V projection, the decoder and the LM head run on one
[fused_prefill](../shared/fused_prefill) device (`whisper_spec.py`).

## Run

```bash
make compile                      # the device and the encoder layer kernel, into build/device
make run AUDIO=speech.flac        # 16 kHz, one 30-second window at most
make verify                       # the gate on the first N_VERIFY clips
make verify-full                  # the gate on every clip
make profile                      # complete-request timing on the first N_VERIFY clips
```

`make verify` writes the CPU BF16 reference once (`make reference`, into
`out/ref`). See `requirements.txt` for the Python packages.

Lit tests:

- `run_npu2_compile.lit`: builds the device and the encoder layer kernel.
- `run_npu2_verify.lit`: `make verify`, the token gate.
- `run_npu2_profile.lit`: `make profile`, captured by `../bench/extract_perf.py`
  into `whisper_v3_turbo_q4nx.perf.json`: `ttft_ms` from the audio to the
  first token, `decode_tokens_per_sec` after it, and `real_time_factor`.

The verify and profile tests need the three repos this example pins in
`../hf_models.txt` in the Hugging Face cache, the LibriSpeech clips among them.

## Verification

`gate.py` runs the production path (`whisper_npu.transcribe`) on the 73
LibriSpeech dev-clean utterances of
[`hf-internal-testing/librispeech_asr_dummy`](https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy)
(revision `5be91486e11a2d616f4ec5db8d3fd248585ac07a`) and compares it with
`reference.py`, the original checkpoint in BF16 on the CPU decoded the same
way. Per clip both decode until EOS with every step's logits finite; at the
first step where the chosen tokens differ, each side's token must be in the
other side's top-5.

Transcripts that are not token-exact differ from the reference in casing,
punctuation or a near-homophone, mostly from the Q4 weights: the same weights
computed in float32 on the CPU differ from the reference in the same way.

## Performance

[Speech-to-text](https://xilinx.github.io/mlir-air/dev/llms/#speech-to-text)
on the nightly page; `make profile` measures it locally.

## Model config

| | |
|---|---|
| encoder | 2 conv layers (128 -> 1280, then stride 2), 32 pre-LayerNorm layers over 1500 frames: 20 heads x 64, no mask, GELU MLP 5120, biases on q, v, o, fc1, fc2 (none on k) |
| decoder | 4 layers: causal self-attention, cross-attention over the 1500 encoder frames, GELU MLP; learned positions, at most 448 tokens |
| head / vocab | 51866, tied to the embedding (the bundle carries a Q4 copy as `lm_head`) |
| norms | LayerNorm with bias, eps 1e-5; GELU in its erf form |

### Weights

`whisper_weights.py` reads the bundle, a safetensors file, from the Hub at the
pinned revision (cached under `HF_HOME`) or from `MODEL_SOURCE=<model.q4nx |
directory holding it>`, and checks its sha256 either way. The conv front end,
the embeddings, every LayerNorm and every bias are BF16. Each linear weight is
affine Q4 in blocks of 32 rows x 128 columns (2560 bytes): a bf16 scale and min
per row and group of 32 columns, then the 4-bit codes,
`w = scale * q + min`. That is the canonical AIR affine Q4 the device's int4
GEMM dequantizes, so the codes, scales and mins load unchanged (`q4()`).

## Design

| | |
|---|---|
| NPU, encoder layer kernel | each encoder layer whole: LayerNorms, q / k / v / o / fc1 / fc2 GEMMs (bfp16 weights: the bundle's Q4 dequantized and packed once at load), their biases, flash attention over the first 1500 keys, GELU (tanh form), residual adds |
| NPU, fused prefill device | the conv front end (both convs as GEMMs, BF16 weights), the cross-attention K/V projection, every decoder projection GEMM (int4 weights, BFP16 compute), the decoder's self- and cross-attention (attn_bfp16 at head dim 64, noncausal with a run-time key count), the LM head |
| host | log-mel spectrogram (`WhisperFeatureExtractor`), the token and position embedding lookup, the decoder's LayerNorms, biases, GELU and residual adds between GEMMs (`shared/fused_prefill/hostops`), the encoder's final LayerNorm, greedy sampling |

As in FastFlowLM, each conv is a GEMM whose rows of A are 3 consecutive
frames of its input (one frame apart for conv1, two for conv2), read as
overlapping rows of the time-major input rather than copied out.
The encoder runs its 1500 frames padded to 1536 rows; the attention reads keys
[0, 1500) (the last key block's scores past the 1500th key are masked), so the
36 pad rows never enter a softmax. The layers chain through one device buffer
and only the last layer's output is read back. The decoder steps one token at a
time, the prompt's tokens too. Its self- and cross-attention are the fused
prefill device's noncausal attention op; the self-attention reads keys
[0, pos + 1), which for a single query is the causal mask.

Decoding follows `WhisperForConditionalGeneration.generate` without timestamps:
the prompt `<|startoftranscript|><|en|><|transcribe|><|notimestamps|>`,
`begin_suppress_tokens` at the first generated token and `suppress_tokens` at
every one (from the original checkpoint's `generation_config.json`), greedy
until EOS or `MAX_NEW` tokens (`whisper_npu.py`).

The decoder runs each token as about 40 one-row dispatches on the prefill
device's 128-row ops.

## Known limitations

- One 30-second window per request; no long-form chunking, timestamps or
  language detection (the language is given, English by default).
- Greedy decoding only.

# Fused superkernel decode on AMD NPU2

A **fused per-token decode** in MLIR-AIR: **one dispatch = every decoder layer + the LM
head**, reading and appending a shared per-layer KV cache. `DECODE_MODEL` selects the
model (`_MODELS` in `fused_decode.py`; default `llama-3.2-1b`). An `llms/` example that
uses it prefills into the KV cache, and this decode generates autoregressively.

## Design

The whole transformer decode step for one token is built as a single AIR module
(`build_module()` in `fused_decode.py`): every layer's Q4NX or Q4_0 projections (`proj_core.py`),
RMSNorm + residual, RoPE, SwiGLU, and GQA attention (`decode_attn_ops.py`),
followed by the LM-head vocab projection — all in one dispatch.

**One artifact serves every context length.** The attention block loop runs a
compile-time 128-block schedule and **skips fully-masked far blocks**, so a single build
is correct for every `L` in `[1, ATTN_MAXL]`. There are two ways to get `L` to the
device, and both are built by `make compile-decode`:

- **Full ELF (default).** `make compile-decode-elf` emits
  `decode_scratchpad.{elf,params.txt,maxl}`. An ELF carries its instruction stream in
  `.ctrltext`, so there is nothing to patch per token: the KV-append offset and the
  attention mask threshold are **mlir-aie scratchpad parameters** the host writes each
  dispatch (`decode_elf.py`). No template pair, no L-slope calibration, no staircase
  windows. Requires a pyxrt exposing `run.get_ctrl_scratchpad_bo()` — XRT ≥ 2026-05-19,
  i.e. the `xrt` submodule of xdna-driver 1.7.
- **xclbin (`DECODE_ELF=0`).** The per-token, `L`-dependent instruction words (RTP-L
  bound + KV-append offset) are patched on the **host** by `decode_insts_gen.py`
  (`DecodeInstsGen`). Two same-`ATTN_MAXL` builds (`decode_L2048` + `decode_L2047`)
  calibrate the L-slope so the generator can synthesize the instruction stream for any
  `L`, byte-identical to a native per-L build. This path is the reference the ELF is
  checked against, and the only one that works on an XRT without the scratchpad
  binding.

## Files

| File | Purpose |
|---|---|
| `fused_decode.py` | Builds the fused decode AIR module (16 layers + LM head) and emits the xclbin + insts |
| `decode_insts_gen.py` | Host per-token instruction patcher (`DecodeInstsGen`); serves any L from one template |
| `proj_qmm_pack.py` | numpy Q4NX block packer + dequant reference |
| `proj_core.py` | The projection cores' Q4 block GEMV, inline on their cores |
| `decode_attn_ops.py` | The decode attention, inline on its cores |
| `attn_natural.py` | The decode attention of OLMo2 and Phi-2 (K and V as [key][head][dim]) |
| `kernels/` | model spec and kernel headers |
| `models/` | model spec headers |
| `q4_0_codec.py` | HF safetensors reader, Q4_0 quantizer and vectorized cascade packer, shared by the Q4_0 models |

### Two on-device weight formats, one builder

`fused_decode.py` covers every model, selected by `DECODE_MODEL`. What differs
between them is the **on-device weight format**, and the split is by codec, not
by model family: Qwen2.5-7B is Q4NX and sits with Llama and Gemma, while
Qwen2.5-3B and LFM2-1.2B are Q4_0.

| | Q4NX (default) | Q4_0 |
|---|---|---|
| device format | unsigned int4 **+ per-group min** | signed int4, **scale only** |
| dequant | `w = scale*q + min` | `w = q*scale` |
| `_MODELS` entry | (default) | `Q4_0=True` |

Both are `proj_core.accumulate`; a Q4_0 model's header sets `#define Q4_0` to
match, e.g. [`models/qwen2.5-3b.h`](models/qwen2.5-3b.h). This follows the
shipped bundles: FastFlowLM's Qwen2.5-3B `model.q4nx` has an all-zero `mins`
field in every tensor and signed nibbles, and its own design sets `#define Q4_0`
to match, while its Llama and Gemma designs leave it undefined.

Because the Qwen2.5-3B bundle is already symmetric, `llms/qwen25_3b_q4` passes its
codes to the device unchanged. A Q4_0 model that starts from an fp checkpoint
(`lfm2_1_2b_q4nx`, or `qwen25_3b_q4` pointed at HF weights) is quantized once, by
`q4_0_codec.py`; re-quantizing an affine bundle into the symmetric form would
quantize twice.

## Dual-MM2S weight feed (`W_DUAL_CHAN`, on by default)

Batch-1 decode is a weight-streaming problem: every token reads every weight once,
with no reuse. Each proj column's weights are therefore fed on **both** of that
column's shim MM2S channels rather than ch0 alone, following FastFlowLM. Set
`W_DUAL_CHAN=0` to fall back to the single-channel feed; the flag reaches both the
build and the run (the DDR weight layout changes with it), and every consumer keys
its requant cache and its `.decode_flags` template stamp on it, so the two can
never silently disagree.

Three things make it work, all mirroring FLM's `mem_C_1`:

| | what | why |
|---|---|---|
| split axis | **spatial**, by cascade pair -- ch0 feeds rows 2/3, ch1 rows 4/5, on two independent lock cycles | a *temporal* split (alternating fan steps) gives every core one MM2S chain alternating between both channels' buffers, couples the two shim channels at every step, and deadlocks |
| shim placement | per-column channels `@inW{0,1}c{cx}`, columns derived | a `[NCX]` bundle cannot express a per-index column, so the channels stay separate; the column itself is not stated -- each feeds an L2 buffer pinned with `air.memtile_col`, and the tile placer puts the shim in the column of the memtile it feeds |
| X memtile | on the hub column for the paired egress; its own column for the non-paired one | FLM has **no** memtile in column 2. Leaving the 16-way X broadcast there alongside the shim feeds and both cores makes the pathfinder fail outright once the weight flows double. The non-paired egress also puts a group memtile on every proj column, so hub and X together oversubscribe the column's arbiters and the packet router can then pair two flows that deadlock |

The DDR side is a pure permutation of the packed cascade
(`pack_q4k_cascade(dual_chan=True)`), so each channel still reads one contiguous
1-D run -- a strided feed cannot, because a 10240-element fan step exceeds the AIE2
per-dim wrap limit and only a contiguous BD gets the wide `buffer_length` register.

The second channel helps only when decode is weight-bandwidth-bound, which needs the
layers to pipeline. A builder whose layers run back to back gains nothing from it. Check
the achieved GB/s per token with `make profile` in the model directory before assuming
the feed is the bottleneck.

## Reproducibility (toolchain)

`make compile-decode` merges an inline attention kernel into the core via an **external
`llvm-link`** (resolved from `PATH`), which must come from **LLVM < 23** — the last
release series before the `llvm.lifetime` change. A ≥ 23 one rewrites that intrinsic to
the no-size form, which Peano `opt` then rejects (`Broken module found`). Keep any such
LLVM's `bin` off `PATH` for this build; the Makefile preflight aborts on it.

This is the same rule the lit harness gates on (`llvm_link_pre23` in
`programming_examples/lit.cfg.py`), and the two must stay in sync: every decode e2e test
is `REQUIRES`-gated on that feature, so a preflight stricter than lit turns an
UNSUPPORTED into a hard test failure. Verify:

```bash
which llvm-link && llvm-link --version   # major must be < 23
```

The Peano wheel (`llvm-aie`) does **not** ship `llvm-link`, and the MLIR distro wheel's
is too new (LLVM 24 today), so on a machine with neither you need to fetch one. Any
`llvm-link` from an LLVM < 23 release works; without root, extracting the Debian
packages is enough:

```bash
LLVM_V=21   # any < 23
BASE=https://apt.llvm.org/$(lsb_release -cs)/pool/main/l/llvm-toolchain-$LLVM_V
# grab the llvm-$LLVM_V and libllvm$LLVM_V .deb names from that index, then:
dpkg-deb -x llvm-$LLVM_V*.deb   unpack/
dpkg-deb -x libllvm$LLVM_V*.deb unpack/
export LD_LIBRARY_PATH=$PWD/unpack/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
export PATH=$PWD/unpack/usr/lib/llvm-$LLVM_V/bin:$PATH
```

Prepend only a directory holding `llvm-link` itself — putting a full system
`bin` ahead of the AIE toolchain shadows Peano's `clang`/`opt`/`llc`. (`lit.cfg.py`
does exactly this, via a shim dir containing a single symlink.)

Nothing compiled is committed — `make compile-decode` reproduces every kernel object,
xclbin, and instruction stream from source (see `.gitignore`).

## Build

```bash
# Weight-free build (weights are runtime BOs); reproduces both templates from source.
make compile-decode
```

Produces `decode_L2048.{xclbin,insts.bin}` + `decode_L2047.{xclbin,insts.bin}`.

## Use

The decode is exercised end-to-end from the LLM example:

```bash
cd ../llms/llama32_1b_q4nx
make chat        # interactive chatbot (prefill fills KV, this decode generates)
make gen         # prefill+decode Paris gate -> *** PARIS ***
```

The rolled 128-block decode loop is single-buffered:
`air-label-scf-for-to-ping-pong` declines it, because the running max and accumulator are
live across blocks and the score buffer is shared with the kv tile.
For the highest decode rate, set the NPU to turbo:
`xrt-smi configure -d <BDF> --pmode turbo`.

# GPT-OSS-20B DFlash and DFlare on NPU2 (work in progress)

This directory builds the target side of speculative decoding for
GPT-OSS-20B on NPU2: an 8-row verify pass that runs the last committed token
and seven drafted tokens through all 24 layers in one dispatch, with the
norms, residuals and expert routing on the device. Weights are FastFlowLM's
GPT-OSS-20B Q4NX bundle, as used by [gpt_oss_20b_q4nx](../../gpt_oss_20b_q4nx),
read in its own block layout.

The drafters (`z-lab/gpt-oss-20b-DFlash` and `AngelSlim/Gpt-oss-20b-dflare`,
8 layers each) do not run on the NPU yet: `stage_dflare.py` runs them in
torch on the iGPU, so the end-to-end numbers below are for an NPU target with
an iGPU drafter. There is no Makefile or lit test for the device programs
yet.

## Status

| Part | State |
|---|---|
| 8-row kernels (Q4_1 dense, MXFP4 experts + clamped SwiGLU, attention with sinks and the sliding window, router planner) | Done; each has a device test against float64 |
| Verify body as one 24-wave dispatch (`layers24.py`) | Done; next-token argmax vs the CPU reference: 8/8 at P = 20 and 600, 7/8 at P = 140 (an output tie of 0.053 logits) |
| LM head | Done; a separate program, 7 dispatches |
| Speculative loop with an iGPU drafter (`stage_dflare.py`, `stage_dflare24.py`) | Done; output matches greedy decoding through the same verify pass |
| Drafter and its context prepass on the NPU | Not started |
| Prefill | Runs on the verify pass, 8 prompt tokens per dispatch |

## Results

One Strix Halo NPU2 machine, 5 prompts (one per dataset of the shared
benchmark cohort), up to 256 new tokens, greedy decoding:

| | Tokens per round | Decode tok/s | Verify per round | Drafter per round (iGPU) |
|---|---|---|---|---|
| Single-token decode ([gpt_oss_20b_q4nx](../../gpt_oss_20b_q4nx), 512 positions) | 1 | 17.8 | | |
| DFlare, one-dispatch verify (`stage_dflare24.py`) | 4.52 | 24.1 | 167 ms | 18.5 ms |
| DFlare, per-layer dispatches (`stage_dflare.py`) | 4.46 | 19.7 | 205 ms | 19 ms |
| DFlash, per-layer dispatches (`stage_dflare.py`) | 4.09 | 18.3 | 204 ms | 19 ms |

The single-token number is the example's decode benchmark (device time); the
speculative numbers are wall-clock decode time including the drafter and the
host.

A verify body costs 22.5 ms plus 1.47 ms per turn of four experts; the
experts' weights are 84% of it. Known costs not yet removed: a turn whose slots
are partly empty takes as long as a full one (about 19 ms per verify), every
layer runs whole turns of four (a union of 13 experts takes 4 turns), and the
drafter runs after the verify instead of beside it.

## Files

| File | |
|---|---|
| `model_b8.py` | Geometry, the bfp16 two-limb operand format, emulations of the kernels' arithmetic, routing plans, float64 references of one layer over 8 rows |
| `kernels/` | `q41_b8.cc`, `mx_b8.cc`, `attn_b8.cc`, `plan_b8.cc` (8-row kernels); `attn16*.cc`, `moe16.cc` (per-dispatch glue); `layers24_*.cc` (the one-dispatch program's cores) |
| `kernel_tests/` | One device test per kernel and per dispatch (`q41_b8`, `mx_b8`, `attn_b8`, `plan_b8`, `dense16`, `attn16`, `moe16`) |
| `layers24.py` | The 24-wave verify body, its weight packing and `Fused24` runtime |
| `verify_b8.py` | The verify as per-layer dispatches (`VerifyB8`), the LM-head program, and the shared runtime pieces |
| `stage_b8.py` | The verify with every matmul and the attention on the NPU and the rest on the host, one kernel test module at a time: the reference for the device arithmetic |
| `stage_dflare.py`, `stage_dflare24.py` | The speculative loop; `drafter_torch.py` is the drafters in torch |
| `check_reference.py`, `tests/` | The float64 references against `gpt_oss_20b_q4nx`'s CPU model (needs the weights); host unit tests (no weights) |
| `ARCHITECTURE.md` | Precision, the one-dispatch program's tile map and dataflow, AIR limits met on the way |

## Running

Use the normal MLIR-AIR environment with the Peano and llvm-link
requirements of [the DFlash examples](../README.md). The device programs need
the bundle (`gpt_oss_20b_q4nx` downloads it) and an NPU; the speculative loop
also needs a ROCm torch with the iGPU and the drafter checkpoints.

```sh
cd programming_examples/llms/dflash/gpt_oss_20b
python -m unittest discover -s tests             # host checks, no weights
python check_reference.py                        # float64 layer vs the CPU model
python kernel_tests/q41_b8.py                    # each kernel test prints PASS!
python layers24.py --s4 20,140,600               # 24-wave verify vs the CPU model
python layers24.py --time-at 140,1016 --ntime 5  # verify timing
python stage_dflare24.py --arch dflare --per-dataset 1 --max-new 256 \
    --oracle 64 --output dflare.json             # speculative loop
```

Programs build into `build/`; packed weights go to
`~/.cache/mlir-air/dflash/gpt_oss_20b` (`GPT_OSS_DFLASH_CACHE`).

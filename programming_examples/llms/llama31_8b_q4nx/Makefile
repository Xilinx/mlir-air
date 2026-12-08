# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# LLAMA-3.1-8B Q4NX Inference on NPU2 (MLIR-AIR) — FLM-faithful decode
#
# The whole decoder layer runs on the AIE array (proj -> RoPE -> flash attention
# with an on-device KV cache -> o-proj -> FFN, x32, + LM head) in ONE dispatch per
# token via the fused_decode superkernel. No CPU attention, no host KV cache.
# Weights come from FastFlowLM's 4-bit model.q4nx bundle, re-quantized once into
# the decode's q4k-cascade layout and cached under .decode_wcache/.
#
# The prompt runs as one batched NPU prefill whose per-layer roped-K / raw-V seed
# the decode's device KV cache (warm start); generation then costs one fused
# dispatch per token.
#
# Quick start:
#   make compile        — Build the fused prefill (one build for any prompt up to its max_len)
#   make compile-prefill — Build the per-op prefill ELFs instead (no weights needed)
#   make compile-decode — Build the fused decode templates (~15 min; no weights)
#   make run            — Run inference: 32 layers + LM head on-device, per token
#   make verify         — Top-k token-set inclusion gate: NPU q4nx vs HF bf16
#
# Config: 32 layers, emb=4096, 32 heads / 8 KV heads, head_dim=128,
#         hidden=14336, vocab=128256 (NPU2, AMD Strix).

srcdir := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))

ifdef PEANO_INSTALL_DIR
  BUILD_DIR := build_peano
else
  BUILD_DIR := build_chess
endif

# Configurable parameters
N_TOKENS ?= 1000
PROMPT   ?= What is the capital of France?
MODEL    ?= instruct
# Q4NX weight source (HF repo id with a model.q4nx, or a local dir/file).
MODEL_SOURCE ?= FastFlowLM/Llama-3.1-8B-NPU2
export Q4NX_MODEL_SOURCE := $(MODEL_SOURCE)

DRIVER := $(srcdir)/llama31_8b_q4nx_inference.py
# The fused per-token decode engine is a SEPARATE reusable example (one dispatch =
# 32 layers + LM head); this Makefile drives it with the 8B model selection and
# builds the templates INTO THIS DIRECTORY, the same way gemma3_4b_q4nx does. Every
# model emits the same decode_L<N>.* names, so per-example output is what keeps a
# 3B build from silently satisfying an 8B run.
DEC           := $(srcdir)/../../fused_decode
DECODE_DRIVER := $(DEC)/fused_decode.py
AIEOPT_DIR    := $(shell realpath $(dir $(shell which aie-opt))/..)

# Per-kernel -O is LOAD-BEARING (see fused_decode/Makefile): proj_qmm/
# glu -O2; attn_qk/attn_kv inline .ll -O1. 8B differs only by
# -DMODEL_TYPE=LLAMA_3_1_8B (the header sets the dims, DH=128, ATTN_IMPL, vocab).
NONATTN_KERNELS := proj_qmm glu
ATTN_LL_KERNELS := attn_qk attn_kv
PEANO_KBASE := -std=c++20 --target=aie2p-none-unknown-elf \
  -Wno-parentheses -Wno-attributes -Wno-macro-redefined -Wno-empty-body -Wno-deprecated-declarations \
  -DNDEBUG -DMODEL_TYPE=LLAMA_3_1_8B -D__AIE_API_AIE_ADF_HPP__ \
  -I $(AIEOPT_DIR)/include -I $(DEC)/kernels -I $(DEC)/models \
  -DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16
# Round accum->bf16 to nearest instead of the power-up floor
# (aie_round_nearest_even in kernels/aie_kernel_utils.h).
PEANO_KBASE += -DDECODE_ROUND_NEAREST

# 8B decode env: 32 layers, vocab chunked per its _MODELS entry. That value is NOT
# free -- the vocab relay drains whole-K blocks, so (K/PAYLOAD)=8 must divide
# VOCAB_I2*PAIR_ROWS=32, and it must match the model entry's UNI_LM=8. The legal
# set here is {4,8,16}; 16 is the largest, i.e. the fewest host-armed waves. The
# 1B default (14) is not even a divisor and would deadlock the 8B vocab wave.
#
DECODE_ENV := DECODE_MODEL=llama-3.1-8b UNIFIED=1 LM_HEAD=0 \
              NLAYERS=1 DECODE_GOLDEN=1

# GLU_SLICE is derived from this model's own egress-round parity, not looked up,
# so a header copied from another model can disagree with the IR -- silently, at
# runtime. Hand the builder's value to the kernel compile; glu.cc asserts on it.
# Empty (and the assert inert) if the query fails, so this cannot break a build
# that works today.
GLU_SLICE_EXPECTED := $(shell $(DECODE_ENV) FUSED_DECODE_PRINT_CONST=GLU_SLICE python3 $(DECODE_DRIVER) 2>/dev/null)
PEANO_KBASE += $(if $(GLU_SLICE_EXPECTED),-DGLU_SLICE_EXPECTED=$(GLU_SLICE_EXPECTED))

KERNEL_DIR      := $(DEC)
KERNEL_SRC_DIRS := $(DEC)/kernels
KERNEL_FLAGS     = $(PEANO_KBASE)
O2_KERNELS      := $(NONATTN_KERNELS)
LL_KERNELS      := $(ATTN_LL_KERNELS)
include $(DEC)/decode_kernels.mk

# ATTN_MAXL to build for. 2048 = production; a small value builds fast for a gate.
LBUILD ?= 2048
LREF   := $(shell echo $$(($(LBUILD) - 1)))


# Prefill engine (weight-integrity Paris gate + the CTX prefill latency sweep).
PREFILL := $(srcdir)/llama31_8b_q4nx_prefill.py
# Padded prefill length for profile-prefill.
CTX ?= 2048
# CTX sets the length the prefill ELFs are BUILT for, not just the length the
# bench times. Without this export the driver defaults its seq_len to 2048 and
# a CTX=512 run pads 512 real tokens into a 2048-row prefill -- a number that
# parses fine and is ~4x too slow. bench/sweep_prefill.py guards against it too.
export Q4NX_SEQ_LEN := $(CTX)

.PHONY: help compile compile-prefill compile-decode _compile_decode_build run profile chat verify \
        verify-full ask gen verify-paris diagnosis profile-prefill clean

help:
	@echo "============================================================"
	@echo " LLAMA-3.1-8B Q4NX Inference on NPU2 (MLIR-AIR)"
	@echo "============================================================"
	@echo ""
	@echo "Quick start:"
	@echo "  make compile          Build the fused prefill (one build, any prompt up to its max_len)"
	@echo "  make compile-prefill  Build the per-op prefill ELFs instead (no weights)"
	@echo "  make compile-decode   Decode templates, built into this dir (~15 min, no weights)"
	@echo "  make compile-decode-elf  Full-ELF decode only"
	@echo "  make  Staircase: one template pair per ATTN_MAXL ($(WINDOWS)); ~1.11x decode"
	@echo "  make run              Run inference ($(N_TOKENS) tokens)"
	@echo "  make chat             Interactive chat REPL (streaming output)"
	@echo "  make profile          Run with profiling breakdown"
	@echo ""
	@echo "More targets:"
	@echo "  make verify           Top-k token-set inclusion gate: NPU q4nx vs HF bf16 (2 prompts x 32 tokens, k=5)"
	@echo "  make verify-replay    Same gate, prompt replayed through the decode (its 4-bit LM head)"
	@echo "  make verify-full      Same gate over the full 8-prompt set"
	@echo "  make accuracy         Teacher-forced PPL + KL divergence vs the HF reference on wikitext-2 (see verify/accuracy.mk)"
	@echo "  make diagnosis        Single-prompt lens through the shared runner (informational)"
	@echo "  make gen              Paris gate: greedy decode of \"The capital city of France is called\""
	@echo "  make verify-paris     Prefill-only weight-integrity smoke (first token == Paris)"
	@echo "  make profile-prefill  Warm prefill TTFT benchmark at CTX=$(CTX)"
	@echo "  make ask PROMPT=...   Single Q&A turn"
	@echo ""
	@echo "Options (override with make VAR=value):"
	@echo "  N_TOKENS=1000         Max decode tokens for run/profile/chat"
	@echo "  PROMPT=\"...\"          Input prompt text (run/profile)"
	@echo "  MODEL=base|instruct   Model variant (default: instruct)"
	@echo "  MODEL_SOURCE=...      Q4NX weight source (default: $(MODEL_SOURCE))"
	@echo "  LBUILD=2048           ATTN_MAXL the decode templates are built for"

## Build the fused prefill (../shared/fused_prefill). run, verify and profile
## prefill on it when it is built, and on the per-op prefill otherwise.
compile: compile-fused-prefill

## Compile the per-op prefill ELFs (cached; no weights needed). The fused decode
## templates are a separate ~15 min build -- see `make compile-decode`.
compile-prefill:
	@mkdir -p $(BUILD_DIR)
	cd $(BUILD_DIR) && python3 $(DRIVER) --compile-only

## Build the fused decode at the 8B geometry: Peano kernels (LLAMA_3_1_8B) + two
## same-ATTN_MAXL templates (decode_L$(LBUILD) + decode_L$(LREF)) into THIS dir.
## ~15 min, skipped when both are already present. Weight-free; needs an llvm-link
## from LLVM <23 (the fused_decode preflight enforces it). The driver loads
## the templates from here at run time.
# W_DUAL_CHAN changes the DDR weight layout, so a warm template built with the
# other setting must NOT be reused -- it would be fed the wrong blocks and produce
# silent garbage. The stamp makes the skip below flag-aware.
DECODE_FLAGS_STAMP := $(srcdir)/.decode_flags
# W_DUAL_CHAN / VOCAB_CHUNK_I2 / DECODE_STACK / DECODE_WGROUP are NOT set here.
# They are properties of the model, so they live in fused_decode.py's _MODELS
# table and the engine reads them from there -- a value this Makefile could pass
# is a value it could pass wrong, and the build and the host MUST agree on all
# four. Stamped below so editing the table invalidates the warm templates.
MODEL_CFG = $(or $(shell $(DECODE_ENV) FUSED_DECODE_PRINT_CONST=MODEL_CONFIG_STAMP python3 $(DECODE_DRIVER)),$(error cannot query MODEL_CONFIG_STAMP from $(DECODE_DRIVER); the stamp would be empty and a stale template silently reused -- run that command by hand to see why))
DECODE_FLAGS       = $(MODEL_CFG)

compile-decode:
	@if [ -f $(srcdir)/decode_L$(LBUILD).xclbin ] && [ -f $(srcdir)/decode_L$(LBUILD).insts.bin ] \
	    && [ -f $(srcdir)/decode_L$(LREF).xclbin ] && [ -f $(srcdir)/decode_L$(LREF).insts.bin ] \
	    && [ "`cat $(DECODE_FLAGS_STAMP) 2>/dev/null`" = "$(DECODE_FLAGS)" ]; then \
	  echo "8B decode templates already built (decode_L$(LBUILD) + decode_L$(LREF), $(DECODE_FLAGS)); skipping. Run 'make clean' to force a rebuild."; \
	else \
	  $(MAKE) --no-print-directory -f $(srcdir)/Makefile _compile_decode_build \
	    && echo "$(DECODE_FLAGS)" > $(DECODE_FLAGS_STAMP); \
	fi




_compile_decode_build:
	@# Delegate the llvm-link version preflight to the engine that owns it:
	@# a >=23 llvm-link rewrites llvm.lifetime.* and Peano opt rejects the merge.
	@$(MAKE) --no-print-directory -C $(DEC) preflight-llvm-link \
	  PEANO_INSTALL_DIR=$(PEANO_INSTALL_DIR)
	@echo ">>> decode kernels"
	@$(MAKE) --no-print-directory -f $(srcdir)/Makefile decode-kernels
	@echo ">>> 8B template decode_L$(LBUILD) (+ L$(LREF) slope ref)"
	@cd $(DEC) && $(DECODE_ENV) DECODE_GOLDEN_L=$(LBUILD) python3 $(DECODE_DRIVER) >/tmp/llama8b_decode_L$(LBUILD).log 2>&1; \
	  if [ -f decode.xclbin ]; then mv -f decode.xclbin $(srcdir)/decode_L$(LBUILD).xclbin; mv -f decode.insts.bin $(srcdir)/decode_L$(LBUILD).insts.bin; \
	  else echo "decode_L$(LBUILD) FAILED (see /tmp/llama8b_decode_L$(LBUILD).log)"; tail -30 /tmp/llama8b_decode_L$(LBUILD).log; exit 1; fi
	@cd $(DEC) && $(DECODE_ENV) DECODE_GOLDEN_L=$(LREF) python3 $(DECODE_DRIVER) >/tmp/llama8b_decode_L$(LREF).log 2>&1; \
	  if [ -f decode.insts.bin ]; then mv -f decode.insts.bin $(srcdir)/decode_L$(LREF).insts.bin; mv -f decode.xclbin $(srcdir)/decode_L$(LREF).xclbin; \
	  else echo "decode_L$(LREF) FAILED (see /tmp/llama8b_decode_L$(LREF).log)"; tail -30 /tmp/llama8b_decode_L$(LREF).log; exit 1; fi
	@echo "8B decode build complete: decode_L$(LBUILD) + decode_L$(LREF) templates."

## Full-ELF decode: one artifact for every context length up to LBUILD. The host
## passes L each token through the mlir-aie scratchpad instead of patching an
## instruction stream, so there are no templates to calibrate.
DECODE_ELF_STAMP := $(srcdir)/.decode_elf_flags
DECODE_ELF_FLAGS = $(DECODE_FLAGS) ELF_LBUILD=$(LBUILD) ELF_RT_READBACK=1 ELF_ARGS=1

## Skipped when the artifacts exist and were built with the same flags. LBUILD
## is part of the stamp because the ELF bakes in ATTN_MAXL.
.PHONY: compile-decode-elf _compile_decode_elf_build
compile-decode-elf:
	@if [ -f $(srcdir)/decode_scratchpad.elf ] && [ -f $(srcdir)/decode_scratchpad.params.txt ] \
	    && [ -f $(srcdir)/decode_scratchpad.maxl ] \
	    && [ -f $(srcdir)/decode_scratchpad.args ] \
	    && [ "`cat $(DECODE_ELF_STAMP) 2>/dev/null`" = "$(DECODE_ELF_FLAGS)" ]; then \
	  echo "Full-ELF decode already built ($(DECODE_ELF_FLAGS)); skipping. Run 'make clean' to force a rebuild."; \
	else \
	  $(MAKE) --no-print-directory -f $(srcdir)/Makefile _compile_decode_elf_build \
	    && echo "$(DECODE_ELF_FLAGS)" > $(DECODE_ELF_STAMP); \
	fi

_compile_decode_elf_build:
	@$(MAKE) --no-print-directory -C $(DEC) preflight-llvm-link \
	  PEANO_INSTALL_DIR=$(PEANO_INSTALL_DIR)
	@echo ">>> decode kernels"
	@$(MAKE) --no-print-directory -f $(srcdir)/Makefile decode-kernels
	@echo ">>> full-ELF decode (ATTN_MAXL=$(LBUILD), runtime L via scratchpad)"
	@cd $(DEC) && rm -f decode.elf params.txt decode.args; $(DECODE_ENV) DECODE_OUTPUT_FORMAT=elf DECODE_GOLDEN_L=$(LBUILD) \
	  DECODE_DYNSEQ=1 DECODE_RT_ROUNDS=1 \
	  $(if $(PYTHON),$(PYTHON),python3) $(DECODE_DRIVER) >/tmp/decode_elf_$(notdir $(srcdir))_L$(LBUILD).log 2>&1; rc=$$?; \
	  if [ $$rc -eq 0 ] && [ -f decode.elf ] && [ -s params.txt ] && [ -s decode.args ]; then \
	    mv -f decode.elf $(srcdir)/decode_scratchpad.elf; \
	    cp -f params.txt $(srcdir)/decode_scratchpad.params.txt; mv -f decode.args $(srcdir)/decode_scratchpad.args; \
	    echo $$(( (($(LBUILD)+15)/16)*16 )) > $(srcdir)/decode_scratchpad.maxl; \
	  else echo "decode ELF FAILED (see /tmp/decode_elf_$(notdir $(srcdir))_L$(LBUILD).log)"; \
	    tail -30 /tmp/decode_elf_$(notdir $(srcdir))_L$(LBUILD).log; exit 1; fi
	@echo "Full-ELF build complete: $(srcdir)/decode_scratchpad.elf"
	@cat $(srcdir)/decode_scratchpad.params.txt $(srcdir)/decode_scratchpad.args

# The ELF is a decode artifact like the templates, so compile-decode builds it.
compile-decode: compile-decode-elf

## Run unified inference
run:
	@mkdir -p $(BUILD_DIR)
	cd $(BUILD_DIR) && python3 $(DRIVER) \
		--run-only --n-tokens $(N_TOKENS) --prompt "$(PROMPT)" --model $(MODEL)

## Run with detailed profiling breakdown. --no-eos-stop so throughput is averaged
## over the full N_TOKENS budget: the default prompt answers in ~7 tokens, and a
## 7-sample average is dominated by the first (cold) dispatch. Mirrors
## llama32_1b_q4nx, whose profile target has carried this since it was written.
profile:
	@mkdir -p $(BUILD_DIR)
	cd $(BUILD_DIR) && python3 $(DRIVER) \
		--run-only --n-tokens $(N_TOKENS) --profile --no-eos-stop \
		--prompt "$(PROMPT)" --model $(MODEL)

## Interactive chat REPL
chat:
	cd $(BUILD_DIR) && python3 $(DRIVER) \
		--run-only --interactive --n-tokens $(N_TOKENS) --model $(MODEL)

# The shared verify framework lives under programming_examples/llms/verify/.
VERIFY_RUNNER = $(srcdir)/../verify/verify_runner.py
RUNNER_ADAPTER = llama31_8b_q4nx.verify_adapter

## Top-k token-set inclusion gate (NPU q4nx vs HF bf16, 2 prompts x 32 tokens, k=5).
verify:
	@mkdir -p $(BUILD_DIR)
	cd $(BUILD_DIR) && python3 $(VERIFY_RUNNER) --runner=$(RUNNER_ADAPTER) \
		--prompts topk_token --model $(MODEL) --max-prompts 2

## `verify` with the prompt replayed through the decode instead of prefilled, so
## the first token comes from the decode's 4-bit LM head.
verify-replay:
	Q4NX_VERIFY_NO_PREFILL=1 $(MAKE) --no-print-directory -f $(srcdir)/Makefile verify

## Full-sweep variant of `make verify` (all prompts in the prompt file).
verify-full:
	@mkdir -p $(BUILD_DIR)
	cd $(BUILD_DIR) && python3 $(VERIFY_RUNNER) --runner=$(RUNNER_ADAPTER) \
		--prompts topk_token --model $(MODEL)

## Diagnosis lens (single prompt through the shared runner, informational).
## The fused decode runs all 32 layers + the LM head inside one dispatch, so the
## per-layer intermediates that lens wants are not observable from the host; this
## reports the token-level view instead. `make verify` is the PASS/FAIL gate.
diagnosis:
	@mkdir -p $(BUILD_DIR)
	cd $(BUILD_DIR) && python3 $(VERIFY_RUNNER) --runner=$(RUNNER_ADAPTER) \
		--prompts single --prompt "$(PROMPT)" --model $(MODEL)

## Fast weight-integrity smoke: prefill "The capital city of France is called";
## PASS iff the
## first-token argmax == 12366 (" Paris"). Cheap (prefill only, no decode build).
verify-paris:
	@mkdir -p $(BUILD_DIR)
	cd $(BUILD_DIR) && python3 $(PREFILL) --model $(MODEL_SOURCE)

## Warm prefill TTFT benchmark at CTX (per-ELF BO-write / NPU-run / BO-read breakdown).
profile-prefill:
	@mkdir -p $(BUILD_DIR)
	cd $(BUILD_DIR) && Q4NX_BENCH_L=$(CTX) python3 $(PREFILL)

## Single Q&A turn:  make ask PROMPT="What is the capital of France?"
ask:
	@mkdir -p $(BUILD_DIR)
	cd $(BUILD_DIR) && python3 $(DRIVER) --run-only --prompt "$(PROMPT)" --model $(MODEL) --n-tokens $(N_TOKENS)

## Paris gate: greedy-decode "The capital city of France is called"; first token 12366.
gen:
	@mkdir -p $(BUILD_DIR)
	cd $(BUILD_DIR) && python3 $(DRIVER) --run-only --model base --n-tokens 12 \
		--prompt "The capital city of France is called"

## Remove build artifacts. Deliberately KEEPS $(srcdir)/.decode_wcache: that is the
## ~2 GB q4k-cascade requant of the Q4NX weights and takes ~15 min to rebuild, while
## the lit tests run `clean` before every gate. Delete it by hand to force a re-pack.
clean:
	rm -f $(DECODE_KERNEL_CLEAN) 2>/dev/null || true
	rm -f $(srcdir)/decode_L*.xclbin $(srcdir)/decode_L*.insts.bin 2>/dev/null || true
	rm -f $(srcdir)/decode_scratchpad.elf $(srcdir)/decode_scratchpad.params.txt $(srcdir)/decode_scratchpad.args $(srcdir)/decode_scratchpad.maxl $(DECODE_ELF_STAMP) 2>/dev/null || true
	rm -f $(DECODE_FLAGS_STAMP) 2>/dev/null || true
	rm -f $(addprefix $(DEC)/,$(addsuffix .o,$(NONATTN_KERNELS))) \
	      $(addprefix $(DEC)/,$(addsuffix .ll,$(ATTN_LL_KERNELS))) 2>/dev/null || true
	rm -rf $(BUILD_DIR) $(srcdir)/__pycache__ $(srcdir)/_q4nx_cache_seq* 2>/dev/null || true
	rm -rf $(srcdir)/../verify/reports 2>/dev/null || true
	@echo "Decode templates, build dirs, shared-dir kernels and verify/reports/ removed."
	@echo "Kept .decode_wcache (requant cache); remove it by hand to force a re-pack."

FUSED_MODEL := llama31_8b_q4nx
include $(srcdir)/../shared/fused_prefill/fused_prefill.mk

include $(srcdir)/../verify/accuracy.mk

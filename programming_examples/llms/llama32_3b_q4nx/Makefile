# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Llama-3.2-3B Q4NX inference on NPU2 (MLIR-AIR).
#
# Weights come from FastFlowLM's 4-bit model.q4nx bundle. The prefill is the
# shared one in ../shared/fused_prefill; the decode is ../../fused_decode,
# built for this model into this directory.
#
# Quick start:
#   make compile         Build the prefill (no weights needed)
#   make compile-decode  Build the decode (no weights needed)
#   make run             Run inference
#   make verify          Top-k token-set inclusion gate: NPU q4nx vs HF bf16
#
# Config: 28 layers, emb=3072, 24 heads / 8 KV heads, head_dim=128,
#         hidden=8192, vocab=128256.

srcdir := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))

PYTHON ?= $(if $(filter Windows_NT,$(OS)),python,python3)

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
MODEL_SOURCE ?= FastFlowLM/Llama-3.2-3B-NPU2
export Q4NX_MODEL_SOURCE := $(MODEL_SOURCE)

DRIVER := $(srcdir)/llama32_3b_q4nx_inference.py
# The decode engine, built for this model into this directory. Every model's
# decode artifacts share file names, so a per-example build keeps another
# model's artifacts from being picked up.
DEC           := $(srcdir)/../../fused_decode
DECODE_DRIVER := $(DEC)/fused_decode.py

# Decode build environment. The model's own constants live in its _MODELS
# entry in fused_decode.py.
DECODE_ENV := DECODE_MODEL=llama-3.2-3b UNIFIED=1 LM_HEAD=0 \
              NLAYERS=1 DECODE_GOLDEN=1

# Longest context (ATTN_MAXL) the decode is built for. A small value builds faster.
LBUILD ?= 2048
LREF   := $(shell echo $$(($(LBUILD) - 1)))


# The per-op prefill (verify-paris, profile-prefill).
PREFILL := $(srcdir)/llama32_3b_q4nx_prefill.py
# Padded prefill length for profile-prefill.
CTX ?= 2048
# CTX is the length the per-op prefill is built for as well as timed, so the
# driver has to see it.
export Q4NX_SEQ_LEN := $(CTX)

.PHONY: help compile compile-prefill compile-decode _compile_decode_build run profile chat verify \
        verify-full ask gen verify-paris diagnosis profile-prefill clean

help:
	@echo "============================================================"
	@echo " LLAMA-3.2-3B Q4NX Inference on NPU2 (MLIR-AIR)"
	@echo "============================================================"
	@echo ""
	@echo "Quick start:"
	@echo "  make compile          Build the prefill (no weights)"
	@echo "  make compile-prefill  Build the per-op prefill ELFs (no weights)"
	@echo "  make compile-decode   Build the decode (no weights)"
	@echo "  make compile-decode-elf  Build only the decode ELF"
	@echo "  make run              Run inference ($(N_TOKENS) tokens)"
	@echo "  make chat             Interactive chat REPL (streaming output)"
	@echo "  make profile          Run with the profiling summary"
	@echo ""
	@echo "More targets:"
	@echo "  make verify           Top-k token-set inclusion gate: NPU q4nx vs HF bf16 (2 prompts x 32 tokens, k=5)"
	@echo "  make verify-replay    Same gate, prompt replayed through the decode"
	@echo "  make verify-full      Same gate over the full prompt set"
	@echo "  make accuracy         Teacher-forced PPL + KL divergence vs the HF reference on wikitext-2 (see verify/accuracy.mk)"
	@echo "  make diagnosis        Single-prompt lens through the shared runner (informational)"
	@echo "  make gen              Paris gate: greedy decode of \"The capital of France is\""
	@echo "  make verify-paris     Prefill-only first-token check (Paris)"
	@echo "  make profile-prefill  Time the per-op prefill at CTX=$(CTX)"
	@echo "  make profile-fused-prefill  Time the fused prefill at FUSED_LENGTHS"
	@echo "  make ask PROMPT=...   Single Q&A turn"
	@echo ""
	@echo "Options (override with make VAR=value):"
	@echo "  N_TOKENS=1000         Max decode tokens for run/profile/chat"
	@echo "  PROMPT=\"...\"          Input prompt text (run/profile)"
	@echo "  MODEL=base|instruct   Model variant (default: instruct)"
	@echo "  MODEL_SOURCE=...      Q4NX weight source (default: $(MODEL_SOURCE))"
	@echo "  LBUILD=2048           Longest context the decode is built for"

## Build the prefill (../shared/fused_prefill).
compile: compile-fused-prefill

## Build the per-op prefill ELFs (cached; no weights needed).
compile-prefill:
	@mkdir -p $(BUILD_DIR)
	cd $(BUILD_DIR) && $(PYTHON) $(DRIVER) --compile-only

## Build the decode for this model into this directory, weight-free: the ELF
## (compile-decode-elf, a prerequisite below) and, in this recipe, the xclbin
## templates, skipped when present and built with the same flags. Needs an
## llvm-link that Peano accepts (the fused_decode preflight checks it).
# W_DUAL_CHAN changes the DDR weight layout, so a warm template built with the
# other setting must NOT be reused -- it would be fed the wrong blocks and produce
# silent garbage. The stamp makes the skip below flag-aware.
DECODE_FLAGS_STAMP := $(srcdir)/.decode_flags
# The model's decode constants are not set here: they live in its _MODELS entry
# in fused_decode.py, which the build and the host both read. The stamp includes
# them, so editing that entry invalidates the warm templates.
MODEL_CFG = $(or $(shell $(DECODE_ENV) FUSED_DECODE_PRINT_CONST=MODEL_CONFIG_STAMP $(PYTHON) $(DECODE_DRIVER)),$(error cannot query MODEL_CONFIG_STAMP from $(DECODE_DRIVER); the stamp would be empty and a stale template silently reused -- run that command by hand to see why))
DECODE_FLAGS       = $(MODEL_CFG)

compile-decode:
	@if [ -f $(srcdir)/decode_L$(LBUILD).xclbin ] && [ -f $(srcdir)/decode_L$(LBUILD).insts.bin ] \
	    && [ -f $(srcdir)/decode_L$(LREF).xclbin ] && [ -f $(srcdir)/decode_L$(LREF).insts.bin ] \
	    && [ "`cat $(DECODE_FLAGS_STAMP) 2>/dev/null`" = "$(DECODE_FLAGS)" ]; then \
	  echo "3B decode templates already built (decode_L$(LBUILD) + decode_L$(LREF), $(DECODE_FLAGS)); skipping. Run 'make clean' to force a rebuild."; \
	else \
	  $(MAKE) --no-print-directory -f $(srcdir)/Makefile _compile_decode_build \
	    && echo "$(DECODE_FLAGS)" > $(DECODE_FLAGS_STAMP); \
	fi




_compile_decode_build:
	@# Delegate the llvm-link version preflight to the engine that owns it:
	@# a >=23 llvm-link rewrites llvm.lifetime.* and Peano opt rejects the merge.
	@$(MAKE) --no-print-directory -C $(DEC) preflight-llvm-link \
	  PEANO_INSTALL_DIR=$(PEANO_INSTALL_DIR)
	@echo ">>> 3B template decode_L$(LBUILD) (+ L$(LREF) slope ref)"
	@cd $(DEC) && $(DECODE_ENV) DECODE_GOLDEN_L=$(LBUILD) $(PYTHON) $(DECODE_DRIVER) >/tmp/llama3b_decode_L$(LBUILD).log 2>&1; \
	  if [ -f decode.xclbin ]; then mv -f decode.xclbin $(srcdir)/decode_L$(LBUILD).xclbin; mv -f decode.insts.bin $(srcdir)/decode_L$(LBUILD).insts.bin; \
	  else echo "decode_L$(LBUILD) FAILED (see /tmp/llama3b_decode_L$(LBUILD).log)"; tail -30 /tmp/llama3b_decode_L$(LBUILD).log; exit 1; fi
	@cd $(DEC) && $(DECODE_ENV) DECODE_GOLDEN_L=$(LREF) $(PYTHON) $(DECODE_DRIVER) >/tmp/llama3b_decode_L$(LREF).log 2>&1; \
	  if [ -f decode.insts.bin ]; then mv -f decode.insts.bin $(srcdir)/decode_L$(LREF).insts.bin; mv -f decode.xclbin $(srcdir)/decode_L$(LREF).xclbin; \
	  else echo "decode_L$(LREF) FAILED (see /tmp/llama3b_decode_L$(LREF).log)"; tail -30 /tmp/llama3b_decode_L$(LREF).log; exit 1; fi
	@echo "3B decode build complete: decode_L$(LBUILD) + decode_L$(LREF) templates."

## Build only the decode ELF.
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

## Run inference.
run:
	@mkdir -p $(BUILD_DIR)
	cd $(BUILD_DIR) && $(PYTHON) $(DRIVER) \
		--run-only --n-tokens $(N_TOKENS) --prompt "$(PROMPT)" --model $(MODEL)

## Run with the profiling summary. --no-eos-stop averages throughput over the
## full N_TOKENS budget rather than the few tokens the default prompt answers
## in, where the first dispatch dominates.
profile:
	@mkdir -p $(BUILD_DIR)
	cd $(BUILD_DIR) && $(PYTHON) $(DRIVER) \
		--run-only --n-tokens $(N_TOKENS) --profile --no-eos-stop \
		--prompt "$(PROMPT)" --model $(MODEL)

## Interactive chat REPL.
chat:
	cd $(BUILD_DIR) && $(PYTHON) $(DRIVER) \
		--run-only --interactive --n-tokens $(N_TOKENS) --model $(MODEL)

# The shared verify framework lives under programming_examples/llms/verify/.
VERIFY_RUNNER = $(srcdir)/../verify/verify_runner.py
RUNNER_ADAPTER = llama32_3b_q4nx.verify_adapter

## Top-k token-set inclusion gate (NPU q4nx vs HF bf16, 2 prompts x 32 tokens, k=5).
verify:
	@mkdir -p $(BUILD_DIR)
	cd $(BUILD_DIR) && $(PYTHON) $(VERIFY_RUNNER) --runner=$(RUNNER_ADAPTER) \
		--prompts topk_token --model $(MODEL) --max-prompts 2

## `verify` with the prompt replayed through the decode instead of prefilled, so
## the first token comes from the decode's LM head.
verify-replay:
	Q4NX_VERIFY_NO_PREFILL=1 $(MAKE) --no-print-directory -f $(srcdir)/Makefile verify

## Full-sweep variant of `make verify` (all prompts in the prompt file).
verify-full:
	@mkdir -p $(BUILD_DIR)
	cd $(BUILD_DIR) && $(PYTHON) $(VERIFY_RUNNER) --runner=$(RUNNER_ADAPTER) \
		--prompts topk_token --model $(MODEL)

## Diagnosis lens (single prompt through the shared runner, informational).
## Reports the token-level view; the decode does not expose per-layer
## activations. `make verify` is the PASS/FAIL gate.
diagnosis:
	@mkdir -p $(BUILD_DIR)
	cd $(BUILD_DIR) && $(PYTHON) $(VERIFY_RUNNER) --runner=$(RUNNER_ADAPTER) \
		--prompts single --prompt "$(PROMPT)" --model $(MODEL)

## Fast weight-integrity smoke: prefill "The capital of France is"; PASS iff the
## first-token argmax == 12366 (" Paris"). Prefill only, no decode build.
verify-paris:
	@mkdir -p $(BUILD_DIR)
	cd $(BUILD_DIR) && $(PYTHON) $(PREFILL) --model $(MODEL_SOURCE)

## Time the per-op prefill at CTX, warm, with a per-ELF breakdown.
profile-prefill:
	@mkdir -p $(BUILD_DIR)
	cd $(BUILD_DIR) && Q4NX_BENCH_L=$(CTX) $(PYTHON) $(PREFILL)

## Single Q&A turn:  make ask PROMPT="What is the capital of France?"
ask:
	@mkdir -p $(BUILD_DIR)
	cd $(BUILD_DIR) && $(PYTHON) $(DRIVER) --run-only --prompt "$(PROMPT)" --model $(MODEL) --n-tokens $(N_TOKENS)

## Paris gate: greedy-decode "The capital of France is"; first token must be 12366.
gen:
	@mkdir -p $(BUILD_DIR)
	cd $(BUILD_DIR) && $(PYTHON) $(DRIVER) --run-only --model base --n-tokens 12 \
		--prompt "The capital of France is"

## Remove build artifacts. Keeps $(srcdir)/.decode_wcache, the decode's
## re-quantized weights: they are slow to rebuild and the lit tests run `clean`
## before every gate. Delete it by hand to force a re-pack.
clean:
	rm -f $(srcdir)/decode_L*.xclbin $(srcdir)/decode_L*.insts.bin 2>/dev/null || true
	rm -f $(srcdir)/decode_scratchpad.elf $(srcdir)/decode_scratchpad.params.txt $(srcdir)/decode_scratchpad.args $(srcdir)/decode_scratchpad.maxl $(DECODE_ELF_STAMP) 2>/dev/null || true
	rm -f $(DECODE_FLAGS_STAMP) 2>/dev/null || true
	rm -rf $(BUILD_DIR) $(srcdir)/__pycache__ $(srcdir)/_q4nx_cache_seq* 2>/dev/null || true
	rm -rf $(srcdir)/../verify/reports 2>/dev/null || true
	@echo "Decode ELF and templates, build dirs and verify/reports/ removed."
	@echo "Kept .decode_wcache (requant cache); remove it by hand to force a re-pack."

FUSED_MODEL := llama32_3b_q4nx
include $(srcdir)/../shared/fused_prefill/fused_prefill.mk

include $(srcdir)/../verify/accuracy.mk

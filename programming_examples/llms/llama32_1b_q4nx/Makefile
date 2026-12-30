# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Llama-3.2-1B Q4NX inference on NPU2 (MLIR-AIR).
#
# Weights come from FastFlowLM's 4-bit model.q4nx bundle. The prefill is the
# shared one in ../shared/fused_prefill; the decode is ../../fused_decode,
# built in that directory.
#
# Quick start:
#   make compile         Build the prefill (no weights needed)
#   make compile-decode  Build the decode (no weights needed)
#   make run             Run inference
#   make verify          Top-k token-set inclusion gate: NPU q4nx vs HF bf16
#
# Config: 16 layers, emb=2048, 32 heads / 8 KV heads, head_dim=64,
#         hidden=8192, vocab=128256.

srcdir := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))

PYTHON ?= $(if $(filter Windows_NT,$(OS)),python,python3)

ifdef PEANO_INSTALL_DIR
  BUILD_DIR := build_peano
else
  BUILD_DIR := build_chess
endif

# Configurable parameters (shared driver contract)
N_TOKENS ?= 1000
PROMPT   ?= What is the capital of France?
MODEL    ?= instruct
# Q4NX weight source (HF repo id with a model.q4nx, or a local dir/file).
MODEL_SOURCE ?= FastFlowLM/Llama-3.2-1B-NPU2
export Q4NX_MODEL_SOURCE := $(MODEL_SOURCE)

# Prefill-only latency sweep (see `make profile-prefill`): 256 | 512 | 1024 | 2048.
CTX ?= 2048
export Q4NX_SEQ_LEN   := $(CTX)
export Q4NX_CACHE_DIR := $(srcdir)/$(BUILD_DIR)/q4nx_kernel_cache_$(CTX)

# Unified prefill+decode inference driver (run/profile/chat/gen/ask/compile).
DRIVER := $(srcdir)/llama32_1b_q4nx_inference.py
# The per-op prefill (verify-paris, profile-prefill).
PREFILL := $(srcdir)/llama32_1b_q4nx_prefill.py
# The decode engine. `make compile-decode` builds it there and the inference
# driver loads it from there.
FUSED_DECODE := $(srcdir)/../../fused_decode

# Shared verify framework (programming_examples/llms/verify/).
VERIFY_RUNNER = $(srcdir)/../verify/verify_runner.py
RUNNER_ADAPTER = llama32_1b_q4nx.verify_adapter

.PHONY: help compile compile-prefill run profile chat verify verify-full diagnosis clean \
        compile-decode profile-prefill verify-paris ask gen

help:
	@echo "============================================================"
	@echo " LLAMA-3.2-1B Q4NX Inference on NPU2 (MLIR-AIR)"
	@echo "============================================================"
	@echo ""
	@echo "Quick start:"
	@echo "  make compile          Build the prefill (no weights)"
	@echo "  make compile-prefill  Build the per-op prefill ELFs (no weights)"
	@echo "  make compile-decode   Build the decode (no weights)"
	@echo "  make run              Run inference ($(N_TOKENS) tokens)"
	@echo "  make chat             Interactive chat REPL (streaming output)"
	@echo "  make profile          Run with the profiling summary"
	@echo ""
	@echo "Correctness:"
	@echo "  make verify           Top-k token-set inclusion gate: NPU q4nx vs HF bf16 (2 prompts x 32 tokens, k=5)"
	@echo "  make verify-full      Same gate over the full prompt set"
	@echo "  make accuracy         Teacher-forced PPL + KL divergence vs the HF reference on wikitext-2 (see verify/accuracy.mk)"
	@echo "  make diagnosis        Single-prompt lens through the shared runner (informational)"
	@echo "  make verify-paris     Prefill-only first-token check (Paris)"
	@echo ""
	@echo "Prefill timing:"
	@echo "  make profile-prefill  Time the per-op prefill at CTX=$(CTX)"
	@echo "  make profile-fused-prefill  Time the fused prefill at FUSED_LENGTHS"
	@echo ""
	@echo "Options (override with make VAR=value):"
	@echo "  N_TOKENS=1000         Max decode tokens for run/profile/chat"
	@echo "  PROMPT=\"...\"          Input prompt text (run/profile/diagnosis)"
	@echo "  MODEL=base|instruct   Model variant (default: instruct)"
	@echo "  CTX=2048              Per-op prefill length for profile-prefill"
	@echo "  MODEL_SOURCE=...       Q4NX weight source (default: $(MODEL_SOURCE))"
	@echo ""
	@echo "Data (external overrides; see README.md):"
	@echo "  Q4NX_GOLDEN_DIR / Q4NX_DECODE_WEIGHTS_NPZ pre-supply the derived decode caches."

## Build the prefill (../shared/fused_prefill).
compile: compile-fused-prefill

## Build the per-op prefill ELFs (cached; no weights or NPU needed).
compile-prefill:
	@mkdir -p $(BUILD_DIR)
	cd $(BUILD_DIR) && $(PYTHON) $(DRIVER) --compile-only

## Build the decode in ../../fused_decode, weight-free. Needs an llvm-link that
## Peano accepts (see that example's README, Reproducibility).
compile-decode:
	$(MAKE) -C $(FUSED_DECODE) compile-decode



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

## Interactive chat REPL (streams the reply token-by-token; /clear resets, /exit quits).
chat:
	@mkdir -p $(BUILD_DIR)
	cd $(BUILD_DIR) && $(PYTHON) $(DRIVER) \
		--run-only --interactive --n-tokens $(N_TOKENS) --model $(MODEL)

# ---- shared verify subsystem (top-k token-set inclusion, NPU q4nx vs HF bf16) ----

## Top-k token-set inclusion gate (NPU q4nx vs HF bf16, 2 prompts x 32 tokens, k=5).
verify:
	@mkdir -p $(BUILD_DIR)
	cd $(BUILD_DIR) && $(PYTHON) $(VERIFY_RUNNER) --runner=$(RUNNER_ADAPTER) \
		--prompts topk_token --model $(MODEL) --max-prompts 2

## Full-sweep variant of `make verify` (all prompts in the prompt file).
verify-full:
	@mkdir -p $(BUILD_DIR)
	cd $(BUILD_DIR) && $(PYTHON) $(VERIFY_RUNNER) --runner=$(RUNNER_ADAPTER) \
		--prompts topk_token --model $(MODEL)

## Diagnosis lens (single prompt through the shared runner, informational).
## Reports the token-level view; the prefill and decode do not expose per-layer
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

## Full prefill+decode Paris gate: first generated token 12366 -> *** PARIS ***.
gen:
	@mkdir -p $(BUILD_DIR)
	cd $(BUILD_DIR) && $(PYTHON) $(DRIVER) --run-only --greedy --n-tokens 12

## Remove build artifacts, kernel/weight caches and verify reports. Also cleans
## ../../fused_decode, where this example's decode is built: `compile-decode`
## skips when artifacts are present there, so leaving them would let
## `clean && compile-decode` reuse whatever was built last, possibly for another
## model.
clean:
	rm -rf $(BUILD_DIR) $(srcdir)/_q4nx_* $(srcdir)/.wcache 2>/dev/null || true
	rm -rf $(srcdir)/../verify/reports 2>/dev/null || true
	@$(MAKE) --no-print-directory -C $(FUSED_DECODE) clean
	@echo "Build dirs, caches, verify/reports/ and decode artifacts removed. Rebuild with 'make compile'."

FUSED_MODEL := llama32_1b_q4nx
include $(srcdir)/../shared/fused_prefill/fused_prefill.mk

include $(srcdir)/../verify/accuracy.mk

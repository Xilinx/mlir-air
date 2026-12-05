# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Hy-Memory-30B-A3B decode and prefill on NPU2 (MLIR-AIR): the 48 layers in one
# dispatch and the Q8 LM head in a second, the sigmoid router choosing and
# fetching the experts on device; the prompt prefilled on the shared fused
# prefill device. The weights are FastFlowLM's bundle
# (FastFlowLM/Hy-Memory-30B-A3B-NPU2, or Q4NX_MODEL_SOURCE).
#
#   make compile         Build the decode and LM head ELFs
#   make compile-fused-prefill  Build the fused prefill device into FUSED_DIR
#                       (prompts up to FUSED_MAX_LEN tokens, default 4096)
#   make run             Prefill and greedy decode of PROMPT, checked against
#                        the CPU reference
#   make prefill-fused   The fused prefill of PROMPT repeated to LONG_LEN tokens
#                        vs the CPU reference
#   make verify          The router kernel, the rounding and epsilon of the GLU /
#                        RMS / GEMV kernels, a layer and the LM head alone,
#                        prefill-fused, the decode, the decode across a READS
#                        boundary, the reference against HF transformers' hy_v3
#                        layers, then the top-k token-set gate vs HF bf16
#   make profile         Time per token at context CTX, no reference
#   make profile-decode  Decode tok/s at each of CONTEXTS (one build each)
#   make profile-prefill TTFT of a CTX-token prompt
#   make accuracy        PPL + KL divergence against HF bf16 or the bundle
#                        dequantized, on wikitext-2 (verify/accuracy.mk)
#   make tasks           GSM8K / MMLU on the NPU and on HF bf16
#
# With FUSED_PREFILL_DIR= the prompt goes through the decode a token at a time.

srcdir := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))
PYTHON ?= python3
DRIVER := $(PYTHON) $(srcdir)/hy_memory_30b_a3b_q4nx_inference.py
comma := ,

MAXL      ?= 64
# shorter cache reads below MAXL, each in a layers' ELF of its own
READS     ?=
GEN       ?= 8
PROMPT    ?= The capital of France
CTX       ?= 1024
CONTEXTS  ?= 1024,4096
BENCH     ?= 20
BUILD_DIR ?= build_decode
LONG_LEN  ?= 300
MODEL_CHOICE ?= instruct
MAX_PROMPTS  ?= 2

STAGES    := attn_layer lm_head
RUNNER_ADAPTER := hy_memory_30b_a3b_q4nx.verify_adapter
FUSED_DIR ?= $(CURDIR)/_fused_prefill
override FUSED_DIR := $(abspath $(FUSED_DIR))
FUSED_PREFILL_DIR ?= $(FUSED_DIR)
# absolute, as the recipes run in their build directories; empty opts out
override FUSED_PREFILL_DIR := $(if $(FUSED_PREFILL_DIR),$(abspath $(FUSED_PREFILL_DIR)))
export FUSED_PREFILL_DIR
FUSED_DEP := $(if $(FUSED_PREFILL_DIR),$(abspath $(FUSED_PREFILL_DIR))/manifest.json)

.PHONY: compile compile-fused-prefill run prefill-fused verify profile \
	profile-decode profile-prefill clean

compile:
	mkdir -p $(BUILD_DIR) && cd $(BUILD_DIR) && \
		$(DRIVER) --compile-only --maxl $(MAXL)

compile-fused-prefill:
	$(PYTHON) $(srcdir)/fused_build.py $(FUSED_DIR) \
		$(if $(FUSED_MAX_LEN),--max-len $(FUSED_MAX_LEN))

%/manifest.json:
	$(PYTHON) $(srcdir)/fused_build.py $* \
		$(if $(FUSED_MAX_LEN),--max-len $(FUSED_MAX_LEN))

prefill-fused: $(FUSED_DIR)/manifest.json
	$(PYTHON) $(srcdir)/prefill.py $(FUSED_DIR) --prompt "$(PROMPT)" \
		--prompt-len $(LONG_LEN)

run: $(FUSED_DEP)
	mkdir -p $(BUILD_DIR) && cd $(BUILD_DIR) && \
		$(DRIVER) --maxl $(MAXL) --reads "$(READS)" --gen $(GEN) --prompt "$(PROMPT)"

verify:
	mkdir -p build_router && cd build_router && \
		$(PYTHON) $(srcdir)/kernel_tests/router.py && \
		$(PYTHON) $(srcdir)/kernel_tests/router.py --real
	mkdir -p build_rounding && cd build_rounding && \
		$(PYTHON) $(srcdir)/kernel_tests/rounding.py
	for s in $(STAGES); do \
		mkdir -p build_$$s && (cd build_$$s && $(PYTHON) $(srcdir)/$$s.py) \
			|| exit 1; done
	$(MAKE) -f $(srcdir)/Makefile prefill-fused
	$(MAKE) -f $(srcdir)/Makefile run
	$(MAKE) -f $(srcdir)/Makefile run MAXL=64 READS=16 GEN=14 FUSED_PREFILL_DIR= \
		BUILD_DIR=build_reads
	$(PYTHON) $(srcdir)/check_vs_hf.py
	PYTHONPATH=$(srcdir)/.. $(PYTHON) $(srcdir)/../verify/verify_runner.py \
		--runner=$(RUNNER_ADAPTER) --prompts topk_token \
		--model $(MODEL_CHOICE) --max-prompts $(MAX_PROMPTS)

profile:
	mkdir -p build_ctx$(CTX) && cd build_ctx$(CTX) && \
		$(DRIVER) --maxl $(CTX) --gen 2 --no-ref --bench $(BENCH) --bench-l $(CTX)

# The context is compiled in: one build per point, each at its own maxl.
profile-decode:
	for c in $(subst $(comma), ,$(CONTEXTS)); do \
		mkdir -p build_ctx$$c && (cd build_ctx$$c && \
			$(DRIVER) --maxl $$c --gen 2 --no-ref --bench $(BENCH) --bench-l $$c) \
			|| exit 1; done

profile-prefill: $(FUSED_DEP)
	mkdir -p build_ctx$(CTX) && cd build_ctx$(CTX) && \
		$(DRIVER) --maxl $$(( ($(CTX) + 2 + 15) / 16 * 16 )) --prompt-len $(CTX) \
			--gen 2 --no-ref --warm

clean:
	rm -rf $(BUILD_DIR) build_* $(FUSED_DIR) *.o

## `make accuracy` and `make tasks` (verify/accuracy.mk) drive the adapter's
## decode, built in build_accuracy at the length they ask for (accuracy.py
## --ctx, lm_eval_npu.py --prefill-len), and its fused prefill
## (FUSED_PREFILL_DIR) for prefill_logits.
ACC_MODEL := $(MODEL_CHOICE)
ACC_DIR := $(CURDIR)/build_accuracy

accuracy tasks: $(FUSED_DEP)

include $(srcdir)/../verify/accuracy.mk

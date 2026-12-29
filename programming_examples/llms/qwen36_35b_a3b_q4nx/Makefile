# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Qwen3.6-35B-A3B Q4NX decode on NPU2 (MLIR-AIR), FastFlowLM's layout: the 40
# layers in one dispatch and the Q8 LM head in a second, the router choosing
# and fetching the experts on device. Weights come from FastFlowLM's model.q4nx
# bundle (FastFlowLM/Qwen3.6-35B-A3B-NPU2; QWEN36_FLM_DIR names a local copy).
#
#   make compile         Build the decode and LM head ELFs
#   make compile-fused-prefill  Build the fused prefill devices into FUSED_DIR
#                       (prompts up to FUSED_MAX_LEN tokens, default 4096)
#   make run             Greedy decode of PROMPT, checked against the CPU reference
#   make prefill-fused   The fused prefill of PROMPT repeated to LONG_LEN tokens
#                        vs the CPU reference
#   make verify          Each stage alone, prefill-fused, the decode, and the
#                        reference against HF transformers' Qwen3.5-MoE layers
#   make profile         TTFT and decode tok/s of PROMPT, N_TOKENS tokens,
#                        no reference
#   make profile-decode  Decode tok/s at each of CONTEXTS (one build each)
#   make profile-prefill TTFT of a CTX-token prompt
#   make kernels         Every kernel test
#   make accuracy        PPL + KL divergence against HF BF16 Qwen/Qwen3.6-35B-A3B,
#                        or with ACC_REF=dequant against it with the bundle's
#                        weights, on wikitext-2 (decode of ACC_MAXL)
#   make tasks           GSM8K / MMLU on the NPU and on HF BF16
#
# The prompt is prefilled on the shared fused prefill device (fused_spec.py,
# prefill.py) and handed to the decode, whose LM head gives the first token;
# with FUSED_PREFILL_DIR= it goes through the decode a token at a time.

srcdir := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))
PYTHON ?= python3
DRIVER := $(PYTHON) $(srcdir)/qwen36_35b_a3b_q4nx_inference.py
comma := ,

MAXL      ?= 64
GEN       ?= 8
PROMPT    ?= The capital of France
N_TOKENS  ?= 32
CTX       ?= 1024
CONTEXTS  ?= 1024,4096,8192
BENCH     ?= 20
BUILD_DIR ?= build_decode
LONG_LEN  ?= 300

FUSED_DIR ?= $(CURDIR)/_fused_prefill
override FUSED_DIR := $(abspath $(FUSED_DIR))
FUSED_PREFILL_DIR ?= $(FUSED_DIR)
# absolute, as the recipes run in their build directories; empty opts out
override FUSED_PREFILL_DIR := $(if $(FUSED_PREFILL_DIR),$(abspath $(FUSED_PREFILL_DIR)))
export FUSED_PREFILL_DIR
FUSED_DEP := $(if $(FUSED_PREFILL_DIR),$(abspath $(FUSED_PREFILL_DIR))/manifest.json)
STAGES    := moe_block gdn_layer attn_layer lm_head
KERNELS   := q4k_mvm router gdn_prep gdn_decode gate rope attn ffn

.PHONY: compile compile-fused-prefill run prefill-fused verify profile \
	profile-decode profile-prefill kernels clean

compile:
	mkdir -p $(BUILD_DIR) && cd $(BUILD_DIR) && \
		$(DRIVER) --compile-only --maxl $(MAXL)

compile-fused-prefill:
	$(PYTHON) $(srcdir)/fused_build.py $(FUSED_DIR) \
		$(if $(FUSED_MAX_LEN),--max-len $(FUSED_MAX_LEN))

%/manifest.json:
	$(PYTHON) $(srcdir)/fused_build.py $* \
		$(if $(FUSED_MAX_LEN),--max-len $(FUSED_MAX_LEN))

run: $(FUSED_DEP)
	mkdir -p $(BUILD_DIR) && cd $(BUILD_DIR) && \
		$(DRIVER) --maxl $(MAXL) --gen $(GEN) --prompt "$(PROMPT)"

prefill-fused: $(FUSED_DIR)/manifest.json
	$(PYTHON) $(srcdir)/prefill.py $(FUSED_DIR) --prompt "$(PROMPT)" \
		--prompt-len $(LONG_LEN)

verify:
	for s in $(STAGES); do \
		mkdir -p build_$$s && (cd build_$$s && $(PYTHON) $(srcdir)/$$s.py) \
			|| exit 1; done
	$(MAKE) -f $(srcdir)/Makefile prefill-fused
	$(MAKE) -f $(srcdir)/Makefile run
	$(PYTHON) $(srcdir)/check_vs_hf.py

# N_TOKENS and a prompt of up to 64 tokens; a longer prompt needs a MAXL
profile: $(FUSED_DEP)
	mkdir -p $(BUILD_DIR) && cd $(BUILD_DIR) && \
		n=$$(( ($(N_TOKENS) + 64 + 15) / 16 * 16 )) && \
		$(DRIVER) --maxl $$(( n > $(MAXL) ? n : $(MAXL) )) \
			--gen $(N_TOKENS) --no-ref --warm --prompt "$(PROMPT)"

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

kernels:
	mkdir -p build_kernels && cd build_kernels && \
		for k in $(KERNELS); do \
			$(PYTHON) $(srcdir)/kernel_tests/$$k.py || exit 1; done

clean:
	rm -rf $(BUILD_DIR) build_* $(FUSED_DIR) *.o

## `make accuracy` (teacher-forced PPL + KL divergence on wikitext-2 against
## HF BF16, or with ACC_REF=dequant against it with the bundle's weights
## dequantized) and `make tasks` (GSM8K / MMLU scores on the NPU and on HF
## BF16), verify/accuracy.mk. They run in build_acc, where the adapter builds
## the decode for sequences of ACC_MAXL tokens, and prefill on FUSED_DIR.
ACC_MAXL ?= 2048
RUNNER_ADAPTER := qwen36_35b_a3b_q4nx.verify_adapter
ACC_DIR := build_acc
ACC_ENV := Q36_MAXL=$(ACC_MAXL) FUSED_PREFILL_DIR=$(FUSED_DIR)

include $(srcdir)/../verify/accuracy.mk

accuracy tasks: $(FUSED_DIR)/manifest.json

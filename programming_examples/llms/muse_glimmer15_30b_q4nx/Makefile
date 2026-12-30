# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Muse Glimmer 1.5 30B Q4NX on NPU2 (MLIR-AIR). The decode: the 52 layers in
# one dispatch and the Q4_K LM head in a second, FastFlowLM's layout. The
# prefill: shared/fused_prefill/rt_prefill.py (the projections on the
# run-time shape bfp16 GEMM, the attention on shared/builders'
# flash_attn_bfp16, the rest on the host), this model's steps in prefill.py.
# Weights come
# from FastFlowLM's model.q4nx bundle (FastFlowLM/Muse-Glimmer-1.5-30B-NPU2;
# MUSE_FLM_DIR names a local copy).
#
#   make compile         Build the decode and LM head ELFs
#   make compile-fused-prefill  Build the prefill (GEMMs and flash attention)
#                        into FUSED_DIR (prompts up to 4096 tokens)
#   make run             Greedy decode of PROMPT, checked against the CPU
#                        reference's tokens
#   make prefill-fused   The prefill of PROMPT repeated to LONG_LEN tokens vs
#                        the CPU reference (the last position's logits)
#   make verify          The decode layer (a sliding-window and a full layer)
#                        and the LM head alone, prefill-fused, then run
#   make profile         TTFT and decode throughput of PROMPT
#   make profile-prefill TTFT of a CTX-token prompt
#   make profile-fused-prefill  The prefill's TTFT at each of FUSED_LENGTHS
#                        (bench/sweep_prefill.py --fused)
#
# The prompt is prefilled on FUSED_DIR's build and handed to the decode, whose
# LM head gives the first token; with FUSED_PREFILL_DIR= it goes through the
# decode a token at a time.

srcdir := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))
PYTHON ?= python3
DRIVER := $(PYTHON) $(srcdir)/muse_glimmer15_30b_q4nx_inference.py

MAXL      ?= 64
GEN       ?= 8
PROMPT    ?= The capital of France is
N_TOKENS  ?= 32
CTX       ?= 1024
BUILD_DIR ?= build_decode
LONG_LEN  ?= 300
FUSED_LENGTHS ?= 512,1024,2048,4096

FUSED_DIR ?= $(CURDIR)/_fused_prefill
override FUSED_DIR := $(abspath $(FUSED_DIR))
FUSED_PREFILL_DIR ?= $(FUSED_DIR)
# absolute, as the recipes run in their build directories; empty opts out
override FUSED_PREFILL_DIR := $(if $(FUSED_PREFILL_DIR),$(abspath $(FUSED_PREFILL_DIR)))
export FUSED_PREFILL_DIR
# fused_build.py's stamp, written once every build of the prefill is done
FUSED_DONE := fused_build.done
FUSED_DEP := $(if $(FUSED_PREFILL_DIR),$(abspath $(FUSED_PREFILL_DIR))/$(FUSED_DONE))

.PHONY: compile compile-fused-prefill profile-fused-prefill run prefill-fused verify profile \
	profile-prefill clean

compile:
	mkdir -p $(BUILD_DIR) && cd $(BUILD_DIR) && \
		$(DRIVER) --compile-only --maxl $(MAXL)

compile-fused-prefill:
	$(PYTHON) $(srcdir)/fused_build.py $(FUSED_DIR)

%/$(FUSED_DONE):
	$(PYTHON) $(srcdir)/fused_build.py $*

run: $(FUSED_DEP)
	mkdir -p $(BUILD_DIR) && cd $(BUILD_DIR) && \
		$(DRIVER) --maxl $(MAXL) --gen $(GEN) --prompt "$(PROMPT)"

prefill-fused: $(FUSED_DIR)/$(FUSED_DONE)
	$(PYTHON) $(srcdir)/prefill.py $(FUSED_DIR) --prompt "$(PROMPT)" \
		--prompt-len $(LONG_LEN)

# bench/sweep_prefill.py --fused: the prefill's TTFT at each of FUSED_LENGTHS
profile-fused-prefill: $(FUSED_DIR)/$(FUSED_DONE)
	$(PYTHON) $(srcdir)/prefill.py $(FUSED_DIR) --no-ref --runs 3 \
		--lengths $(FUSED_LENGTHS)

verify:
	mkdir -p build_attn_layer && cd build_attn_layer && \
		$(PYTHON) $(srcdir)/attn_layer.py --layer 0 && \
		$(PYTHON) $(srcdir)/attn_layer.py --layer 3
	mkdir -p build_lm_head && cd build_lm_head && $(PYTHON) $(srcdir)/lm_head.py
	$(MAKE) -f $(srcdir)/Makefile prefill-fused
	$(MAKE) -f $(srcdir)/Makefile run

# The context the build holds covers the prompt and the generated tokens.
profile: $(FUSED_DEP)
	mkdir -p $(BUILD_DIR) && cd $(BUILD_DIR) && \
		$(DRIVER) --maxl $$(( ($(N_TOKENS) + 64 + 15) / 16 * 16 )) \
			--gen $(N_TOKENS) --prompt "$(PROMPT)"

profile-prefill: $(FUSED_DEP)
	mkdir -p build_ctx$(CTX) && cd build_ctx$(CTX) && \
		$(DRIVER) --maxl $$(( ($(CTX) + 2 + 15) / 16 * 16 )) --prompt-len $(CTX) \
			--gen 2 --warm

clean:
	rm -rf $(BUILD_DIR) build_* _fused_prefill

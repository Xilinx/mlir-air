# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Qwen4-35B-A3B Q4NX on NPU2 (MLIR-AIR), FastFlowLM's layout as Qwen3.6's
# (qwen36_35b_a3b_q4nx): the 40 layers in one dispatch of ten waves and the Q8
# LM head in a second; hyper-connections, the n-gram block and the
# sparse-attention indexer in the wave. Weights come from FastFlowLM's
# model.q4nx bundle (FastFlowLM/Qwen4-35B-A3B-NPU2) and its n-gram table
# (QWEN4_FLM_DIR names a local copy).
#
#   make compile         Build the decode and LM head ELFs
#   make compile-fused-prefill  Build the fused prefill device into FUSED_DIR
#                        (prompts up to FUSED_MAX_LEN tokens, default 4096)
#   make run             PROMPT prefilled on the fused prefill device, then
#                        greedy decode, checked against the CPU reference
#   make verify          The kernel tests, the wave's HC stage, one wave
#                        against the reference (a short context, then one past
#                        the indexer's dense range), run, and the reference
#                        against HF transformers' Qwen4-MoE layers
#   make profile         TTFT and decode tok/s of PROMPT, N_TOKENS tokens,
#                        no reference
#   make profile-decode  Decode tok/s at each of CONTEXTS (one build each)
#   make profile-prefill TTFT of a CTX-token prompt
#   make kernels         Every kernel test
#   make accuracy        PPL + KL divergence against HF BF16 Qwen/Qwen4-35B-A3B,
#                        or with ACC_REF=dequant against it with the bundle's
#                        weights, on wikitext-2
#   make tasks           GSM8K / MMLU on the NPU and on HF BF16

srcdir := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))
PYTHON ?= python3
DRIVER := $(PYTHON) $(srcdir)/qwen4_35b_a3b_q4nx_inference.py
comma := ,

MAXL      ?= 64
GEN       ?= 8
PROMPT    ?= The capital of France is
N_TOKENS  ?= 32
CTX       ?= 1024
CONTEXTS  ?= 1024,4096,8192
BENCH     ?= 20
BUILD_DIR ?= build_decode
# the sparse-attention check's prompt: past the indexer's dense range (2051)
SPARSE_LEN ?= 4100

FUSED_DIR ?= $(CURDIR)/_fused_prefill
override FUSED_DIR := $(abspath $(FUSED_DIR))
export FUSED_PREFILL_DIR := $(FUSED_DIR)

T := $(srcdir)/kernel_tests
# the kernel tests, one command each
KERNEL_TESTS := \
	"mvm.py --tensor qkv" "mvm.py --tensor ssm_out" "mvm.py --tensor hc_down" \
	"mvm.py --tensor hc_up" "mvm.py --tensor shared_down" "mvm.py --tensor o" \
	"mvm.py --tensor lm_head --rows 4096" "mvm.py --tensor gate_exps --rows 1024" \
	"mvm.py --tensor idx_q" "mvm.py --tensor idx_k" "mvm.py --tensor ple_key" \
	"mvm.py --tensor ple_value" \
	"q36_reuse.py gdn_prep --layer 0" "q36_reuse.py gdn_prep --layer 37" \
	"q36_reuse.py gdn_decode" "q36_reuse.py gate" "q36_reuse.py router --layer 0" \
	"q36_reuse.py router --layer 21" "q36_reuse.py rope --layer 3" \
	"q36_reuse.py rope --layer 39" "q36_reuse.py attn" \
	"hcore.py" "hcore.py --layer 38 --mixer hc_ffn" \
	"indexer.py --nv 800" "indexer.py --nv 300" "attn_sel.py" \
	"router_array.py --layer 0" "router_array.py --layer 21"

.PHONY: compile compile-fused-prefill run verify profile profile-decode \
	profile-prefill kernels clean

compile:
	mkdir -p $(BUILD_DIR) && cd $(BUILD_DIR) && \
		$(DRIVER) --compile-only --maxl $(MAXL)

compile-fused-prefill:
	$(PYTHON) $(srcdir)/fused_build.py $(FUSED_DIR) \
		$(if $(FUSED_MAX_LEN),--max-len $(FUSED_MAX_LEN))

%/manifest.json:
	$(PYTHON) $(srcdir)/fused_build.py $* \
		$(if $(FUSED_MAX_LEN),--max-len $(FUSED_MAX_LEN))

run: $(FUSED_DIR)/manifest.json
	mkdir -p $(BUILD_DIR) && cd $(BUILD_DIR) && \
		$(DRIVER) --maxl $(MAXL) --gen $(GEN) --prompt "$(PROMPT)"

verify: kernels
	mkdir -p build_hc_stage && cd build_hc_stage && $(PYTHON) $(T)/hc_stage.py
	mkdir -p build_wave && cd build_wave && \
		$(DRIVER) --waves 1 --maxl $(MAXL) --prefill decode --verify
	mkdir -p build_sparse && cd build_sparse && \
		$(PYTHON) $(T)/sparse_wave.py --prompt-len $(SPARSE_LEN)
	$(MAKE) -f $(srcdir)/Makefile run
	$(PYTHON) $(srcdir)/check_vs_hf.py

# N_TOKENS and a prompt of up to 64 tokens; a longer prompt needs a MAXL
profile: $(FUSED_DIR)/manifest.json
	mkdir -p $(BUILD_DIR) && cd $(BUILD_DIR) && \
		n=$$(( ($(N_TOKENS) + 64 + 15) / 16 * 16 )) && \
		$(DRIVER) --maxl $$(( n > $(MAXL) ? n : $(MAXL) )) \
			--gen $(N_TOKENS) --no-ref --warm --prompt "$(PROMPT)"

# The context is compiled in: one build per point, each at its own maxl.
profile-decode:
	for c in $(subst $(comma), ,$(CONTEXTS)); do \
		mkdir -p build_ctx$$c && (cd build_ctx$$c && \
			$(DRIVER) --maxl $$c --gen 2 --prefill decode --no-ref --bench $(BENCH) \
				--bench-l $$c) || exit 1; done

profile-prefill: $(FUSED_DIR)/manifest.json
	mkdir -p build_ctx$(CTX) && cd build_ctx$(CTX) && \
		$(DRIVER) --maxl $$(( ($(CTX) + 2 + 15) / 16 * 16 )) --prompt-len $(CTX) \
			--gen 2 --no-ref --warm

kernels:
	mkdir -p build_kernels && cd build_kernels && \
		for k in $(KERNEL_TESTS); do \
			$(PYTHON) $(T)/$$k || exit 1; done

clean:
	rm -rf $(BUILD_DIR) build_* $(FUSED_DIR) *.o

## `make accuracy` (teacher-forced PPL + KL divergence on wikitext-2 against
## HF BF16, or with ACC_REF=dequant against transformers' model with the
## bundle's weights) and `make tasks` (GSM8K / MMLU scores on the NPU and on
## HF BF16), verify/accuracy.mk. They run in build_acc, where the adapter
## builds the decode for the tool's sequence length, and prefill on FUSED_DIR.
RUNNER_ADAPTER := qwen4_35b_a3b_q4nx.verify_adapter
ACC_DIR := build_acc

include $(srcdir)/../verify/accuracy.mk

accuracy tasks: $(FUSED_DIR)/manifest.json

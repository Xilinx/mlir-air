# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# GPT-OSS-20B DFlash B8 on NPU2. The DFlare example (../gpt_oss_20b_dflare)
# includes this file with ARCH=dflare; srcdir is then its directory, and the
# target's programs and checks come from this one (base).
srcdir := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))
base := $(abspath $(srcdir)/../gpt_oss_20b)
ARCH ?= dflash
PYTHON ?= python3
BUILD_DIR ?= $(srcdir)/build
override BUILD_DIR := $(abspath $(BUILD_DIR))
N_TOKENS ?= 128
PROMPT ?= Explain how speculative decoding speeds up language models.
# Longest prompt run and chat accept (the verify pass prefills it).
PREFILL_CTX ?= 2048
CACHE_ROOT := $(or $(GPT_OSS_DFLASH_CACHE),$(HOME)/.cache/mlir-air/dflash/gpt_oss_20b)
BENCHMARK_BUNDLE ?= $(CACHE_ROOT)/benchmark-$(ARCH)-npu-v1
BENCHMARK_OUTPUT ?= $(BUILD_DIR)/benchmark.jsonl
STUDY_TOKENS ?= 2048
PER_DATASET ?= 16
ifndef VERIFY_DIR
VERIFY_DIR := $(BUILD_DIR)/verification/$(shell date +%Y%m%d-%H%M%S)
endif
PERF_MODEL := gpt_oss_20b_$(ARCH)_b8
PROFILE_OUTPUT ?= $(BUILD_DIR)/$(PERF_MODEL).perf.json
FULL20_OUTPUT ?= $(BUILD_DIR)/$(PERF_MODEL).full20.json
FULL80_OUTPUT ?= $(BUILD_DIR)/$(PERF_MODEL).full80.json
# Contexts of the target's check against the CPU reference.
MODEL_CONTEXTS ?= 20,140,600
OFFLINE ?= 0
OFFLINE_ARG = $(if $(filter 1,$(OFFLINE)),--offline,)
export DFLASH_PROMPT := $(PROMPT)
# Also lets the builders compile on hosts without device access.
export AIR_TARGET_DEVICE := npu2
# Keep the session lock distinct from the backends' inner /tmp/npu.lock.
NPU_RUN ?= flock --exclusive /tmp/mlir-air-npu.lock $(PYTHON)
PAIR = --target-artifacts $(BUILD_DIR)/target --draft-artifacts $(BUILD_DIR)/draft
PREFILL = --prefill npu --prefill-context $(PREFILL_CTX)
MODEL_PAIR = --target $(BUILD_DIR)/target --draft $(BUILD_DIR)/draft --prepass $(BUILD_DIR)/prepass

.NOTPARALLEL:
.PHONY: help download weights compile compile-target compile-draft compile-prepass compile-baseline run chat verify verify-host verify-state verify-model benchmark-data benchmark profile full20 full80 clean
help:
	@echo 'GPT-OSS-20B $(ARCH) B8 on NPU2 (use the normal AIR environment)'
	@echo 'make download         Seed the pinned bundle, tokenizer and drafter for offline runs'
	@echo 'make weights          Pack the target for the verify pass; pack the drafter'
	@echo 'make compile          Compile the target (verify pass, LM head) and the drafter'
	@echo 'make run              Stream one response; PROMPT="..." N_TOKENS=128'
	@echo 'make chat             Load once, then read and stream independent prompts'
	@echo 'make verify-host      Host unit tests (no NPU, no weights)'
	@echo 'make verify           Host tests; loop against its sequential oracle; target against the CPU reference'
	@echo 'make benchmark        Fixed 80-prompt saved-prefill decode study'
	@echo 'make profile          Fixed-prompt NPU prefill + decode performance JSON'
	@echo 'make compile-baseline llms/gpt_oss_20b_q4nx B1 decode for 4096 positions'
	@echo 'make full20           Nightly B1 + $(ARCH) study, 4 prompts per dataset'
	@echo 'make full80           Optional B1 + $(ARCH) study, 16 prompts per dataset'
	@echo 'make clean            Remove this example build directory'

download:
	$(PYTHON) $(srcdir)/resources.py $(OFFLINE_ARG)

weights:
	$(PYTHON) $(srcdir)/resources.py $(OFFLINE_ARG)
	$(PYTHON) $(srcdir)/prepare_weights.py

compile: compile-target compile-draft compile-prepass
compile-target:
	$(PYTHON) $(base)/build_target.py --output $(BUILD_DIR)/target

compile-draft:
	$(PYTHON) $(srcdir)/build_draft.py --output $(BUILD_DIR)/draft

compile-prepass:
	$(PYTHON) $(srcdir)/build_draft.py --prepass --output $(BUILD_DIR)/prepass

compile-baseline:
	$(PYTHON) $(base)/build_baseline.py --output $(BUILD_DIR)/baseline

run:
	$(NPU_RUN) $(srcdir)/run.py $(PAIR) $(PREFILL) --tokens $(N_TOKENS)

chat:
	$(NPU_RUN) $(srcdir)/run.py $(PAIR) $(PREFILL) --tokens $(N_TOKENS) --interactive --output $(BUILD_DIR)/chat.jsonl

verify: verify-host verify-state verify-model
verify-host:
	$(PYTHON) -m unittest discover -s $(srcdir)/tests -p 'test_*.py'
ifneq ($(srcdir),$(base))
	$(MAKE) -f $(base)/Makefile verify-host
endif

verify-state:
	$(NPU_RUN) $(srcdir)/verify_loop.py $(PAIR) $(PREFILL) --output $(VERIFY_DIR)/loop.json

# The 24-wave verify pass's argmax against the CPU reference's, on caches the
# reference filled (ties within one BF16 step allowed, as in the loop check).
verify-model:
	$(NPU_RUN) $(base)/layers24.py --s4 $(MODEL_CONTEXTS) --root $(BUILD_DIR)/target --head-root $(BUILD_DIR)/target --output $(VERIFY_DIR)/model.json

benchmark-data:
	$(NPU_RUN) $(srcdir)/benchmark_data.py --destination $(BENCHMARK_BUNDLE) --target $(BUILD_DIR)/target --per-dataset $(PER_DATASET)

benchmark: benchmark-data
	$(NPU_RUN) $(srcdir)/benchmark.py --inputs $(BENCHMARK_BUNDLE)/inputs $(MODEL_PAIR) --output $(BENCHMARK_OUTPUT) --tokens $(STUDY_TOKENS) --per-dataset $(PER_DATASET)

profile:
	$(NPU_RUN) $(srcdir)/profile_dflash.py --build $(BUILD_DIR) --output $(PROFILE_OUTPUT) --model $(PERF_MODEL)

full20:
	$(MAKE) -f $(srcdir)/Makefile benchmark-data PER_DATASET=4
	$(NPU_RUN) $(srcdir)/paired_benchmark.py --build $(BUILD_DIR) --inputs $(BENCHMARK_BUNDLE)/inputs --per-dataset 4 --output $(FULL20_OUTPUT)

full80:
	$(MAKE) -f $(srcdir)/Makefile benchmark-data PER_DATASET=16
	$(NPU_RUN) $(srcdir)/paired_benchmark.py --build $(BUILD_DIR) --inputs $(BENCHMARK_BUNDLE)/inputs --per-dataset 16 --output $(FULL80_OUTPUT)

clean:
	@case "$(abspath $(BUILD_DIR))" in "$(srcdir)"/build*) ;; *) echo 'Refusing to remove a directory outside this example build*'; exit 1;; esac
	@if [ -e "$(BUILD_DIR)" ] && [ ! -d "$(BUILD_DIR)" ]; then echo "BUILD_DIR must be a directory"; exit 1; fi
	rm -rf -- "$(BUILD_DIR)"

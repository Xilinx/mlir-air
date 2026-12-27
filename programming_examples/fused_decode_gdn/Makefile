# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Fused superkernel decode WITH A GATED DELTANET MIXER on NPU2 (MLIR-AIR):
# Qwen3.5-0.8B, one dispatch = 24 layers (18 Gated DeltaNet, 6 gated full
# attention) + the LM head.
#
# A fork of ../fused_decode (as ../fused_decode_ple is for Gemma4): the Gated
# DeltaNet's recurrent state (1 MiB per layer, read and written every token)
# needs its own cores and DMA channels. The fork keeps the parent's projection
# engine, rms, GLU, LM-head waves and full-ELF machinery, uses the LFM2 hybrid
# arm for the mixer tiles, and adds the GDN herd (column 3). See README.md.
#
#   make compile-decode-elf BUILD=<dir> [LBUILD=<capacity>]
#       one full ELF for every context length up to LBUILD
#
# Consumed by llms/qwen35_0_8b_q4nx (q35_fdg.py), whose Makefile builds one ELF
# per decode capacity.

srcdir := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))
PYTHON ?= python3
BUILD ?= $(srcdir)/build
LBUILD ?= 2048

DECODE_DRIVER := $(srcdir)/fused_decode_gdn.py

DECODE_ENV := DECODE_MODEL=qwen3.5-0.8b UNIFIED=1 LM_HEAD=0 NLAYERS=1 DECODE_GOLDEN=1 \
              PROJ_RC_CACHE=1

.PHONY: help compile-decode-elf preflight clean

help:
	@echo "make compile-decode-elf BUILD=<dir> LBUILD=<capacity>   one full ELF"

## A Peano install.
preflight:
	@if [ -z "$(PEANO_INSTALL_DIR)" ] || [ ! -x "$(PEANO_INSTALL_DIR)/bin/clang++" ]; then \
	    echo "ERROR: set PEANO_INSTALL_DIR to an llvm-aie install"; exit 1; fi

## One full ELF for every context length up to LBUILD (the KV cache capacity):
## the KV append offset, the readback block count and the cores' block bound
## are scratchpad parameters written per token (../fused_decode/decode_elf.py).
## The outputs are removed first, so a failed build cannot leave a stale ELF
## behind.
compile-decode-elf: preflight
	@mkdir -p $(BUILD)
	@echo ">>> fused_decode_gdn full ELF (ATTN_MAXL=$(LBUILD)) -> $(BUILD)"
	@cd $(BUILD) && rm -f decode.elf params.txt decode.args decode_scratchpad.*; \
	  $(DECODE_ENV) DECODE_OUTPUT_FORMAT=elf DECODE_GOLDEN_L=$(LBUILD) DECODE_DYNSEQ=1 DECODE_RT_ROUNDS=1 \
	  $(PYTHON) $(DECODE_DRIVER) > $(BUILD)/build.log 2>&1; rc=$$?; \
	  if [ $$rc -eq 0 ] && [ -f decode.elf ] && [ -s params.txt ] && [ -s decode.args ]; then \
	    mv -f decode.elf decode_scratchpad.elf; cp -f params.txt decode_scratchpad.params.txt; \
	    mv -f decode.args decode_scratchpad.args; \
	    echo $$(( (($(LBUILD)+15)/16)*16 )) > decode_scratchpad.maxl; \
	    echo "fused_decode_gdn full-ELF build complete: $(BUILD)/decode_scratchpad.elf"; \
	  else echo "fused_decode_gdn ELF build FAILED (see $(BUILD)/build.log)"; tail -30 $(BUILD)/build.log; exit 1; fi

clean:
	rm -rf $(BUILD)

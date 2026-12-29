# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
srcdir := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))
gendir := $(srcdir)/../bfp16_generated_asm/gen

PYTHON ?= python3
BUILD_DIR ?= build_peano

# The build: M rows a dispatch (a chunk, a multiple of 4 * tm), the largest M (M_MAX, chunks of M), K (a multiple of
# 128) and N (of 8 * tn). SHAPES: K x N x M of each problem the run checks, each within the build's (N at least two
# column groups, 16 * tn; M a multiple of the chunk).
M ?= 2048
M_MAX ?= 4096
K ?= 2048
N ?= 3584
SHAPES ?= 2048x3584x4096,1024x3584x2048,2048x1792x2048,1024x1792x4096
TILE = $(shell $(PYTHON) $(srcdir)/rt_gemm.py --M $(M) --K $(K) --N $(N) --tile)
TM = $(word 1,$(TILE))
TN = $(word 2,$(TILE))
COMPILE_MODE ?= compile-and-run

all: run

kernel:
	@if [ ! -x "$(PEANO_INSTALL_DIR)/bin/clang" ]; then echo "Error: set PEANO_INSTALL_DIR (llvm-aie)."; exit 1; fi
	mkdir -p $(BUILD_DIR)
	cd $(BUILD_DIR) && $(PYTHON) $(gendir)/g2.py --m $(TM) --k 64 --n $(TN) --half $$(( $(TM) * $(TN) / 2 )) \
		--max-bundles 3000 --obj-asm gemm_stripe.s
	$(PEANO_INSTALL_DIR)/bin/clang --target=aie2p-none-unknown-elf -c $(BUILD_DIR)/gemm_stripe.s -o $(BUILD_DIR)/kernel.o

run: kernel
	cd $(BUILD_DIR) && $(PYTHON) $(srcdir)/rt_gemm.py --M $(M) --M-max $(M_MAX) --K $(K) --N $(N) --shapes $(SHAPES) \
		--kernel-o kernel.o --compile-mode $(COMPILE_MODE)

clean:
	rm -rf $(BUILD_DIR) __pycache__

.PHONY: all kernel run clean

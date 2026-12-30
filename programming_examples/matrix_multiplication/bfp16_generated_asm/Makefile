# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
srcdir := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))

PYTHON ?= python3
BUILD_DIR ?= build_peano

# Problem size: M a multiple of 4 * tm, N of 8 * tn, K of 64 (K * tn * 9 / 8 bytes of B must fit a memtile). gemm.py
# picks the C tile tm x tn (64 x 112, 80 x 96, 64 x 128, 64 x 64 or 64 x 96); the microkernel is generated for it,
# with the two f32 C halves tm * tn / 2 values apart.
M ?= 2048
K ?= 2048
N ?= 1792
TILE = $(shell $(PYTHON) $(srcdir)/gemm.py --M $(M) --K $(K) --N $(N) --tile)
TM = $(word 1,$(TILE))
TN = $(word 2,$(TILE))
COMPILE_MODE ?= compile-and-run

all: run

# air.generators.g2 writes gemm_stripe as an assembler function (simulated before it is written); Peano assembles it.
kernel:
	@if [ ! -x "$(PEANO_INSTALL_DIR)/bin/clang" ]; then echo "Error: set PEANO_INSTALL_DIR (llvm-aie)."; exit 1; fi
	mkdir -p $(BUILD_DIR)
	cd $(BUILD_DIR) && $(PYTHON) -m air.generators.g2 --m $(TM) --k 64 --n $(TN) --half $$(( $(TM) * $(TN) / 2 )) \
		--max-bundles 3000 --sim --obj-asm gemm_stripe.s
	$(PEANO_INSTALL_DIR)/bin/clang --target=aie2p-none-unknown-elf -c $(BUILD_DIR)/gemm_stripe.s -o $(BUILD_DIR)/kernel.o

run: kernel
	cd $(BUILD_DIR) && $(PYTHON) $(srcdir)/gemm.py --M $(M) --K $(K) --N $(N) --kernel-o kernel.o \
		--compile-mode $(COMPILE_MODE)

profile: kernel
	cd $(BUILD_DIR) && $(PYTHON) $(srcdir)/gemm.py --M $(M) --K $(K) --N $(N) --kernel-o kernel.o --perf-iters 20

clean:
	rm -rf $(BUILD_DIR) __pycache__ gen/__pycache__

.PHONY: all kernel run profile clean

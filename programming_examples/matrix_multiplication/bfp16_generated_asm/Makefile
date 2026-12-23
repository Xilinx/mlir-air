# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
srcdir := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))

PYTHON ?= python3
BUILD_DIR ?= build_peano
AIEOPT_DIR ?= $(if $(MLIR_AIE_INSTALL_DIR),$(MLIR_AIE_INSTALL_DIR),$(shell realpath $(dir $(shell which aie-opt))/..))
CXXFLAGS = -O2 -std=c++20 --target=aie2p-none-unknown-elf -DNDEBUG -D__AIE_API_AIE_ADF_HPP__ -I $(AIEOPT_DIR)/include

# Problem size (multiples of 256 x 1024 for M x N, K a multiple of 512) and the microkernel's tile: tm x tk x tn =
# 64 x 64 x 128 per call; C is f32 in L1, so the two C halves are tm * tn / 2 = 4096 values apart.
M ?= 2048
K ?= 2048
N ?= 2048
COMPILE_MODE ?= compile-and-run

all: run

# gen/g2.py writes gemm_stripe as an assembler function (simulated before it is written); Peano assembles it.
kernel:
	@if [ ! -x "$(PEANO_INSTALL_DIR)/bin/clang" ]; then echo "Error: set PEANO_INSTALL_DIR (llvm-aie)."; exit 1; fi
	mkdir -p $(BUILD_DIR)
	cd $(BUILD_DIR) && $(PYTHON) $(srcdir)/gen/g2.py --case qkvq --m 64 --k 64 --n 128 --half 4096 --ctype f32 \
		--max-bundles 3000 --sim --obj-asm gemm_stripe.s
	$(PEANO_INSTALL_DIR)/bin/clang --target=aie2p-none-unknown-elf -c $(BUILD_DIR)/gemm_stripe.s -o $(BUILD_DIR)/gemm_stripe.o
	$(PEANO_INSTALL_DIR)/bin/clang++ $(CXXFLAGS) -c $(srcdir)/kernels.cc -o $(BUILD_DIR)/helpers.o
	$(PEANO_INSTALL_DIR)/bin/ld.lld -r $(BUILD_DIR)/gemm_stripe.o $(BUILD_DIR)/helpers.o -o $(BUILD_DIR)/kernel.o

run: kernel
	cd $(BUILD_DIR) && $(PYTHON) $(srcdir)/gemm.py --M $(M) --K $(K) --N $(N) --kernel-o kernel.o \
		--compile-mode $(COMPILE_MODE)

profile: kernel
	cd $(BUILD_DIR) && $(PYTHON) $(srcdir)/gemm.py --M $(M) --K $(K) --N $(N) --kernel-o kernel.o --perf-iters 20

clean:
	rm -rf $(BUILD_DIR) __pycache__ gen/__pycache__

.PHONY: all kernel run profile clean

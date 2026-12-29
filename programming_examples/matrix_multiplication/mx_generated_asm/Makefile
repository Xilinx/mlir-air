# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
srcdir := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))

PYTHON ?= python3
BUILD_DIR ?= build_peano

# Problem size: M a multiple of 128, N of 64, K of 128 up to 512, or of 512 up to 1024 (B's K x 64 panel stays in
# L1; above 512, A comes in SEG segments of K, one kernel call each). FMT: mxf (MXFP8 E4M3) or mxi (MXINT8).
M ?= 512
K ?= 512
N ?= 512
FMT ?= mxf
# cores: COLS x ROWS (NPU3: up to 3 x 4); N a multiple of 64 COLS ROWS
COLS ?= 1
ROWS ?= 1
COMPILE_MODE ?= compile-and-run
SEG ?= $(if $(shell [ $(K) -gt 512 ] && echo y),4,1)

all: run

# gen/mxgen.py writes gemm_mx (a 64 x 64 block of C over all of K) and gemm_mx_prime as assembler functions,
# checking the schedule first; Peano assembles them.
kernel:
	@if [ ! -x "$(PEANO_INSTALL_DIR)/bin/clang" ]; then echo "Error: set PEANO_INSTALL_DIR (llvm-aie)."; exit 1; fi
	mkdir -p $(BUILD_DIR)
	cd $(BUILD_DIR) && $(PYTHON) $(srcdir)/gen/mxgen.py --fmt $(FMT) --nk $$(( $(K) / 64 )) --nt 1 --split \
		--prefetch --load-b --seg $(SEG) -o gemm_mx.s
	$(PEANO_INSTALL_DIR)/bin/clang --target=aie4-none-unknown-elf -c $(BUILD_DIR)/gemm_mx.s -o $(BUILD_DIR)/kernel.o

run: kernel
	cd $(BUILD_DIR) && $(PYTHON) $(srcdir)/gemm.py --M $(M) --K $(K) --N $(N) --fmt $(FMT) --cols $(COLS) --rows $(ROWS) \
		--seg $(SEG) --kernel-o kernel.o --compile-mode $(COMPILE_MODE)

profile: kernel
	cd $(BUILD_DIR) && $(PYTHON) $(srcdir)/gemm.py --M $(M) --K $(K) --N $(N) --fmt $(FMT) --cols $(COLS) --rows $(ROWS) \
		--seg $(SEG) --kernel-o kernel.o --perf-iters 20

clean:
	rm -rf $(BUILD_DIR) __pycache__ gen/__pycache__

.PHONY: all kernel run profile clean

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

# K above 1024 (MXINT8; K a multiple of 256, M of 128, any N): K passes in one launch (up to 8 passes; more K takes
# a launch per group of passes). One object holds every kernel the passes call: mxgen's segment, partial-sum and
# GLU-fused functions, the identity matrix for gemm_mx_inj, and the C++ kernels in kernels/. GLU=1: h = silu(gate) up
# per 64-column panel, written in blocks; HMX=1 (with GLU=1): h in MXINT8, in the A order of a GEMM that takes h as
# its A; CMX=1: C in MXINT8 blocks; ROWMAJOR=1: C row-major.
AIEOPT_DIR ?= $(if $(MLIR_AIE_INSTALL_DIR),$(subst \,/,$(MLIR_AIE_INSTALL_DIR)),$(shell realpath $(dir $(shell which aie-opt))/..))
KPASS_CXX_FLAGS = -O2 -std=c++20 --target=aie4-none-unknown-elf -DNDEBUG -I $(AIEOPT_DIR)/include \
	-D__AIE_API_AIE_ADF_HPP__ -Wno-attributes -Wno-macro-redefined
GLU ?= 0
CMX ?= 0
HMX ?= 0
ROWMAJOR ?= 0
HERD ?= --cols 0 --rows 0
KPASS_OPTS = $(if $(filter 1,$(GLU)),--glu --hblock) $(if $(filter 1,$(CMX)),--cmx) $(if $(filter 1,$(HMX)),--hmx) \
	$(if $(filter 1,$(ROWMAJOR)),--rowmajor)

kernel-kpass:
	@if [ ! -x "$(PEANO_INSTALL_DIR)/bin/clang" ]; then echo "Error: set PEANO_INSTALL_DIR (llvm-aie)."; exit 1; fi
	mkdir -p $(BUILD_DIR)
	cd $(BUILD_DIR) && $(PYTHON) $(srcdir)/gen/mxgen.py --fmt mxi --nk 16 --nt 1 --split --prefetch --seg 4 \
		--a-ebs8 --kpass --glu-fuse -o gemm_kpass.s
	$(PEANO_INSTALL_DIR)/bin/clang --target=aie4-none-unknown-elf -c $(BUILD_DIR)/gemm_kpass.s -o $(BUILD_DIR)/gemm_kpass.o
	$(PEANO_INSTALL_DIR)/bin/clang -O2 --target=aie4-none-unknown-elf -c $(srcdir)/gen/ident.c -o $(BUILD_DIR)/ident.o
	for k in glu p_recv b_recv; do \
		$(PEANO_INSTALL_DIR)/bin/clang++ $(KPASS_CXX_FLAGS) -c $(srcdir)/kernels/$$k.cc -o $(BUILD_DIR)/$$k.o || exit 1; \
	done
	$(PEANO_INSTALL_DIR)/bin/ld.lld -r $(BUILD_DIR)/gemm_kpass.o $(BUILD_DIR)/ident.o $(BUILD_DIR)/glu.o \
		$(BUILD_DIR)/p_recv.o $(BUILD_DIR)/b_recv.o -o $(BUILD_DIR)/kernel_kpass.o

run-kpass: kernel-kpass
	cd $(BUILD_DIR) && $(PYTHON) $(srcdir)/gemm.py --M $(M) --K $(K) --N $(N) --fmt mxi $(HERD) $(KPASS_OPTS) \
		--kernel-o kernel_kpass.o --compile-mode $(COMPILE_MODE)

clean:
	rm -rf $(BUILD_DIR) __pycache__ gen/__pycache__

.PHONY: all kernel run profile clean kernel-kpass run-kpass

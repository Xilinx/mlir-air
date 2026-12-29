# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# GEMV BF16: C[M] = A[M,K] @ B[K]
srcdir := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))

PYTHON ?= $(if $(filter Windows_NT,$(OS)),python,python3)

# Determine build dir based on whether PEANO_INSTALL_DIR is set
ifdef PEANO_INSTALL_DIR
  BUILD_DIR := build_peano
else
  BUILD_DIR := build_chess
endif

# Output format: xclbin (default) or elf
OUTPUT_FORMAT ?= xclbin
OUTPUT_FORMAT_FLAG = --output-format $(OUTPUT_FORMAT)

AIEOPT_DIR ?= $(if $(MLIR_AIE_INSTALL_DIR),$(subst \,/,$(MLIR_AIE_INSTALL_DIR)),$(shell realpath $(dir $(shell which aie-opt))/..))

# GEMV dimensions: C[M] = A[M,K] @ B[K]
# Note: herd_m * TILE_M * K * 2 must fit in MemTile L2 (~512KB).
# For K=8192, herd_m=4: TILE_M <= 4 (4*4*8192*2=256KB)
# For K=2048, herd_m=4: TILE_M <= 16 (4*16*2048*2=256KB)
M ?= 2048
K ?= 8192
TILE_M ?= 4
M_INPUT ?= 1
HERD_M ?= 4

# Backward compat: accept TILE_M_L2 as alias for TILE_M
ifdef TILE_M_L2
  TILE_M := $(TILE_M_L2)
endif

all: run

print:
	${powershell} $(PYTHON) ${srcdir}/matvec.py $(OUTPUT_FORMAT_FLAG) -p --m $(M) --k $(K) --tile-m $(TILE_M) --m-input $(M_INPUT) --herd-m $(HERD_M)

run:
	mkdir -p $(BUILD_DIR)
	PEANO_INSTALL_DIR=$(PEANO_INSTALL_DIR) cd $(BUILD_DIR) && ${powershell} $(PYTHON) ${srcdir}/matvec.py $(OUTPUT_FORMAT_FLAG) --m $(M) --k $(K) --tile-m $(TILE_M) --m-input $(M_INPUT) --herd-m $(HERD_M)

profile: build-test-exe
	PEANO_INSTALL_DIR=$(PEANO_INSTALL_DIR) cd $(BUILD_DIR) && $(PYTHON) ${srcdir}/matvec.py $(OUTPUT_FORMAT_FLAG) --compile-mode compile-and-xclbin --m $(M) --k $(K) --tile-m $(TILE_M) --m-input $(M_INPUT) --herd-m $(HERD_M)
	PEANO_INSTALL_DIR=$(PEANO_INSTALL_DIR) cd $(BUILD_DIR) && ./test.exe -x air.xclbin -k MLIR_AIE -i air.insts.bin -M $(M) -K $(K)

# Convenience targets matching IRON GEMV test shapes (4 columns default)
# Case 1: M=2048, K=8192, 4 columns (L2: 4*4*8192*2=256KB)
run1:
	$(MAKE) run M=2048 K=8192 TILE_M=4 M_INPUT=1 HERD_M=4

profile1:
	$(MAKE) profile M=2048 K=8192 TILE_M=4 M_INPUT=1 HERD_M=4

# Case 2: M=8192, K=2048, 4 columns (L2: 4*16*2048*2=256KB)
run2:
	$(MAKE) run M=8192 K=2048 TILE_M=16 M_INPUT=4 HERD_M=4

profile2:
	$(MAKE) profile M=8192 K=2048 TILE_M=16 M_INPUT=4 HERD_M=4

# Single-column variants (for comparison / debugging)
run1_1col:
	$(MAKE) run M=2048 K=8192 TILE_M=4 M_INPUT=1 HERD_M=1

run2_1col:
	$(MAKE) run M=8192 K=2048 TILE_M=16 M_INPUT=4 HERD_M=1

build-test-exe:
	@GPP=$$( \
		for bin in /usr/bin/g++-*; do \
			ver=$$(echo $$bin | grep -oE '[0-9]+$$'); \
			if [ "$$ver" -ge 13 ] 2>/dev/null; then \
				echo "$$ver $$bin"; \
			fi; \
		done | sort -nr | head -n1 | awk '{print $$2}' \
	); \
	if [ -z "$$GPP" ]; then \
		echo "Error: No g++ version >= 13 found in /usr/bin."; \
		exit 1; \
	fi; \
	if [ -z "$$XILINX_XRT" ]; then \
		echo "Error: XILINX_XRT environment variable not set. Please make sure to have sourced xrt/setup.sh."; \
		exit 1; \
	fi; \
	if [ -z "$(AIEOPT_DIR)" ]; then \
		echo "Error: AIEOPT_DIR environment variable not set. Please make sure to have sourced utils/env_setup.sh."; \
		exit 1; \
	fi; \
	echo "Using compiler: $$GPP"; \
	mkdir -p $(BUILD_DIR); \
	cd $(BUILD_DIR) && $$GPP ${srcdir}/test.cpp -o test.exe -std=c++23 -Wall \
		-I$$XILINX_XRT/include -L$$XILINX_XRT/lib \
		-I$(AIEOPT_DIR)/runtime_lib/x86_64/test_lib/include \
		-L$(AIEOPT_DIR)/runtime_lib/x86_64/test_lib/lib \
		-luuid -lxrt_coreutil -lrt -lstdc++ -ltest_utils

clean:
	rm -rf $(BUILD_DIR) __pycache__

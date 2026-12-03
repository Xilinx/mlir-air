# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
srcdir := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))

PYTHON ?= $(if $(filter Windows_NT,$(OS)),python,python3)

# NPU2 (Strix / AIE2P) only.
BUILD_DIR := build_peano

OUTPUT_FORMAT ?= xclbin

# Best config (see kernel_registry/details/SiLU_Mul_bf16.md): full chip width
# at the fastest placeable tile. N = 2048*8192 is llama-3.2-1B prefill scale.
N ?= 16777216
TILE_N ?= 4096
HERD_X ?= 8
HERD_Y ?= 1
ITERATIONS ?= 30

all: run

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

# Print the MLIR module (no NPU needed)
print:
	${powershell} $(PYTHON) ${srcdir}/silu_and_mul.py \
		--n $(N) --tile-n $(TILE_N) --herd-x $(HERD_X) --herd-y $(HERD_Y) -p

# Compile + run correctness check on NPU2
run: $(BUILD_DIR)
	PEANO_INSTALL_DIR=$(PEANO_INSTALL_DIR) cd $(BUILD_DIR) && \
		${powershell} $(PYTHON) ${srcdir}/silu_and_mul.py \
		--output-format $(OUTPUT_FORMAT) \
		--n $(N) --tile-n $(TILE_N) --herd-x $(HERD_X) --herd-y $(HERD_Y)

# Compile + run with latency/bandwidth profiling (correctness still checked)
profile: $(BUILD_DIR)
	PEANO_INSTALL_DIR=$(PEANO_INSTALL_DIR) cd $(BUILD_DIR) && \
		${powershell} $(PYTHON) ${srcdir}/silu_and_mul.py \
		--output-format $(OUTPUT_FORMAT) \
		--n $(N) --tile-n $(TILE_N) --herd-x $(HERD_X) --herd-y $(HERD_Y) \
		--perf-iters $(ITERATIONS)

clean:
	rm -rf $(BUILD_DIR) __pycache__

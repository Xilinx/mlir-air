# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
srcdir := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))

PYTHON ?= $(if $(filter Windows_NT,$(OS)),python,python3)

# NPU2 (Strix / AIE2P) only.
BUILD_DIR := build_peano

OUTPUT_FORMAT ?= xclbin

# LFM2-1.2B ShortConv prefill scale: seq = 2048, conv_dim = 2048.
SEQ ?= 2048
CHANNELS ?= 2048
TILE_S ?= 32
HERD_X ?= 8
HERD_Y ?= 1
ITERATIONS ?= 30
EXTRA ?=

all: run

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

# Print the MLIR module (no NPU needed)
print:
	${powershell} $(PYTHON) ${srcdir}/conv1d_depthwise.py \
		--seq $(SEQ) --channels $(CHANNELS) --tile-s $(TILE_S) \
		--herd-x $(HERD_X) --herd-y $(HERD_Y) -p

# Compile + run correctness check on NPU2
run: $(BUILD_DIR)
	PEANO_INSTALL_DIR=$(PEANO_INSTALL_DIR) cd $(BUILD_DIR) && \
		${powershell} $(PYTHON) ${srcdir}/conv1d_depthwise.py \
		--output-format $(OUTPUT_FORMAT) \
		--seq $(SEQ) --channels $(CHANNELS) --tile-s $(TILE_S) \
		--herd-x $(HERD_X) --herd-y $(HERD_Y) $(EXTRA)

# Compile + run with latency/bandwidth profiling (correctness still checked)
profile: $(BUILD_DIR)
	PEANO_INSTALL_DIR=$(PEANO_INSTALL_DIR) cd $(BUILD_DIR) && \
		${powershell} $(PYTHON) ${srcdir}/conv1d_depthwise.py \
		--output-format $(OUTPUT_FORMAT) \
		--seq $(SEQ) --channels $(CHANNELS) --tile-s $(TILE_S) \
		--herd-x $(HERD_X) --herd-y $(HERD_Y) \
		--perf-iters $(ITERATIONS)

clean:
	rm -rf $(BUILD_DIR) __pycache__

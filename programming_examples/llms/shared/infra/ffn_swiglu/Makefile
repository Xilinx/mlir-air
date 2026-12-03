# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
srcdir := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))

PYTHON ?= $(if $(filter Windows_NT,$(OS)),python,python3)
progdir := $(realpath $(srcdir)/../..)

ifdef PEANO_INSTALL_DIR
  BUILD_DIR := build_peano
else
  BUILD_DIR := build_chess
endif

all: run

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

# Print combined MLIR module
print:
	${powershell} $(PYTHON) ${srcdir}/run.py -p

# Print each sub-kernel's MLIR separately
print-kernels:
	${powershell} $(PYTHON) ${srcdir}/run.py --print-kernels -p

# Compile + run correctness test
run: $(BUILD_DIR)
	PEANO_INSTALL_DIR=$(PEANO_INSTALL_DIR) cd $(BUILD_DIR) && \
		${powershell} $(PYTHON) ${srcdir}/run.py

# Compile + run with profiling
profile: $(BUILD_DIR)
	PEANO_INSTALL_DIR=$(PEANO_INSTALL_DIR) cd $(BUILD_DIR) && \
		${powershell} $(PYTHON) ${srcdir}/run.py --profile

clean:
	rm -rf $(BUILD_DIR) __pycache__

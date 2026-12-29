# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
srcdir := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))
include $(srcdir)/../../../programming_examples/makefile-common

PYTHON ?= $(if $(filter Windows_NT,$(OS)),python,python3)
BUILD_DIR ?= build
# auto, npu1 or npu2
TARGET ?= auto

.PHONY: all run print clean sweep

all: run

run:
	mkdir -p $(BUILD_DIR)
	cd $(BUILD_DIR) && $(powershell) $(PYTHON) $(srcdir)/timing.py --target $(TARGET)

print:
	$(powershell) $(PYTHON) $(srcdir)/timing.py --target $(TARGET) -p

# Latency and bandwidth for each core count, vectorized and scalar.
sweep:
	mkdir -p $(BUILD_DIR)
	cd $(BUILD_DIR) && for c in 1 2 4; do $(powershell) $(PYTHON) $(srcdir)/timing.py --target $(TARGET) --cores $$c; done
	cd $(BUILD_DIR) && $(powershell) $(PYTHON) $(srcdir)/timing.py --target $(TARGET) --cores 4 --vector 0

clean:
	rm -rf $(BUILD_DIR)

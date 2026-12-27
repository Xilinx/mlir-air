# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
srcdir := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))
include $(srcdir)/../../programming_examples/makefile-common

PYTHON ?= $(if $(filter Windows_NT,$(OS)),python,python3)
BUILD_DIR ?= build
# auto, npu1 or npu2
TARGET ?= auto

.PHONY: all run print clean debug-ir no-pingpong no-broadcast

all: run

run:
	mkdir -p $(BUILD_DIR)
	cd $(BUILD_DIR) && $(powershell) $(PYTHON) $(srcdir)/pipeline.py --target $(TARGET)

print:
	$(powershell) $(PYTHON) $(srcdir)/pipeline.py --target $(TARGET) -p

# Keep the IR after every pass in $(BUILD_DIR)/air_project/debug_ir.
debug-ir:
	mkdir -p $(BUILD_DIR)
	cd $(BUILD_DIR) && $(powershell) $(PYTHON) $(srcdir)/pipeline.py --target $(TARGET) --debug-ir

no-pingpong:
	mkdir -p $(BUILD_DIR)
	cd $(BUILD_DIR) && $(powershell) $(PYTHON) $(srcdir)/pipeline.py --target $(TARGET) --debug-ir --omit-pingpong all

no-broadcast:
	mkdir -p $(BUILD_DIR)
	cd $(BUILD_DIR) && $(powershell) $(PYTHON) $(srcdir)/pipeline.py --target $(TARGET) --debug-ir --omit-auto-broadcast

clean:
	rm -rf $(BUILD_DIR)

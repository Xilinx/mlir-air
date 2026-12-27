# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
srcdir := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))
include $(srcdir)/../../programming_examples/makefile-common

PYTHON ?= $(if $(filter Windows_NT,$(OS)),python,python3)
BUILD_DIR ?= build
# auto, npu1 or npu2
TARGET ?= auto

.PHONY: all run print clean run-runner run-backend

all: run

run:
	mkdir -p $(BUILD_DIR)
	cd $(BUILD_DIR) && $(powershell) $(PYTHON) $(srcdir)/vector_add.py --target $(TARGET)

print:
	$(powershell) $(PYTHON) $(srcdir)/vector_add.py --target $(TARGET) -p

run-runner:
	mkdir -p $(BUILD_DIR)
	cd $(BUILD_DIR) && $(powershell) $(PYTHON) $(srcdir)/vector_add.py --target $(TARGET) --host runner

run-backend:
	mkdir -p $(BUILD_DIR)
	cd $(BUILD_DIR) && $(powershell) $(PYTHON) $(srcdir)/vector_add.py --target $(TARGET) --host backend

clean:
	rm -rf $(BUILD_DIR)

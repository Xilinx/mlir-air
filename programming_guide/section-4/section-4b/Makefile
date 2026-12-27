# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
srcdir := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))
include $(srcdir)/../../../programming_examples/makefile-common

PYTHON ?= $(if $(filter Windows_NT,$(OS)),python,python3)
BUILD_DIR ?= build

# npu1 or npu2; detected from the installed device unless given.
TARGET ?= $(shell $(PYTHON) -c "from air.api import resolve_target; print(resolve_target('auto'))")
AIE_TARGET = $(if $(filter npu1%,$(TARGET)),aie2,aie2p)

AIEOPT_DIR ?= $(if $(MLIR_AIE_INSTALL_DIR),$(subst \,/,$(MLIR_AIE_INSTALL_DIR)),$(shell realpath $(dir $(shell which aie-opt))/..))
KERNEL_FLAGS = -O2 -std=c++20 --target=$(AIE_TARGET)-none-unknown-elf -DNDEBUG \
	-I $(AIEOPT_DIR)/include -D__AIE_API_AIE_ADF_HPP__ \
	-Wno-parentheses -Wno-attributes -Wno-macro-redefined -Wno-empty-body

.PHONY: all run print profile clean

all: run

$(BUILD_DIR)/scaled_add.o: $(srcdir)/scaled_add.cc
	mkdir -p $(BUILD_DIR)
	$(PEANO_INSTALL_DIR)/bin/clang++ $(KERNEL_FLAGS) -c $< -o $@

run: $(BUILD_DIR)/scaled_add.o
	cd $(BUILD_DIR) && $(powershell) $(PYTHON) $(srcdir)/scaled_add.py --target $(TARGET)

profile: $(BUILD_DIR)/scaled_add.o
	cd $(BUILD_DIR) && $(powershell) $(PYTHON) $(srcdir)/scaled_add.py --target $(TARGET) --iters 20

print:
	$(powershell) $(PYTHON) $(srcdir)/scaled_add.py --target $(TARGET) -p

clean:
	rm -rf $(BUILD_DIR)

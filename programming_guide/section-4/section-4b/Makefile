# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
srcdir := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))
include $(srcdir)/../../../programming_examples/makefile-common

PYTHON ?= $(if $(filter Windows_NT,$(OS)),python,python3)
BUILD_DIR ?= build

# auto, npu1 or npu2; auto resolves to the installed device.
TARGET ?= auto
NPU := $(shell $(PYTHON) -c "from air.api import resolve_target; print(resolve_target('$(TARGET)'))")
AIE_TARGET = $(if $(filter npu1%,$(NPU)),aie2,aie2p)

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
	cd $(BUILD_DIR) && $(powershell) $(PYTHON) $(srcdir)/scaled_add.py --target $(NPU)

profile: $(BUILD_DIR)/scaled_add.o
	cd $(BUILD_DIR) && $(powershell) $(PYTHON) $(srcdir)/scaled_add.py --target $(NPU) --iters 20

print:
	$(powershell) $(PYTHON) $(srcdir)/scaled_add.py --target $(NPU) -p

clean:
	rm -rf $(BUILD_DIR)

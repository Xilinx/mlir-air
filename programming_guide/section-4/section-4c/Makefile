# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Traces the section-4b design and converts the trace to a Chrome/Perfetto
# JSON file.
srcdir := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))
include $(srcdir)/../../../programming_examples/makefile-common

PYTHON ?= $(if $(filter Windows_NT,$(OS)),python,python3)
BUILD_DIR ?= build
DESIGN_DIR := $(srcdir)/../section-4b

TARGET ?= auto
NPU := $(shell $(PYTHON) -c "from air.api import resolve_target; print(resolve_target('$(TARGET)'))")
AIE_TARGET = $(if $(filter npu1%,$(NPU)),aie2,aie2p)

# Trace buffer size in bytes, divided evenly among the device's columns.
TRACE_SIZE ?= 65536

AIEOPT_DIR ?= $(if $(MLIR_AIE_INSTALL_DIR),$(subst \,/,$(MLIR_AIE_INSTALL_DIR)),$(shell realpath $(dir $(shell which aie-opt))/..))
KERNEL_FLAGS = -O2 -std=c++20 --target=$(AIE_TARGET)-none-unknown-elf -DNDEBUG \
	-I $(AIEOPT_DIR)/include -D__AIE_API_AIE_ADF_HPP__ \
	-Wno-parentheses -Wno-attributes -Wno-macro-redefined -Wno-empty-body

.PHONY: all trace clean

all: trace

$(BUILD_DIR)/scaled_add.o: $(DESIGN_DIR)/scaled_add.cc
	mkdir -p $(BUILD_DIR)
	$(PEANO_INSTALL_DIR)/bin/clang++ $(KERNEL_FLAGS) -c $< -o $@

trace: $(BUILD_DIR)/scaled_add.o
	cd $(BUILD_DIR) && $(powershell) $(PYTHON) $(DESIGN_DIR)/scaled_add.py --target $(NPU) --trace-size $(TRACE_SIZE)
	cd $(BUILD_DIR) && $(PYTHON) -m aie.utils.trace.parse --input trace_data.txt --mlir air_project/npu.air.mlir --output trace.json
	cd $(BUILD_DIR) && $(PYTHON) -m aie.utils.trace.get_trace_summary --input trace.json

clean:
	rm -rf $(BUILD_DIR)

# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
srcdir := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))
MODEL_MODULE := openelm_1b_q4nx
NATIVE_LENGTHS := 512 1024
# Prefill on the shared fused prefill; verify/ through this adapter, whose
# reference runs in the interpreter AIR_OPENELM_REFERENCE_PYTHON names.
RUNNER_ADAPTER := $(MODEL_MODULE).verify_adapter
include $(srcdir)/../shared/deployment.mk

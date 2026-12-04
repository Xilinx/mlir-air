# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# GPT-OSS-20B DFlare B8 on NPU2: the DFlash example's Makefile with the
# DFlare drafter. Entry scripts run from this directory, so its model_spec.py
# and model_paths.py select the drafter; the target comes from ../gpt_oss_20b.
ARCH := dflare
include $(dir $(realpath $(firstword $(MAKEFILE_LIST))))../gpt_oss_20b/Makefile

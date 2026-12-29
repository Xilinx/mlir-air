# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import os

# The guide's designs run under the same conditions as the programming
# examples: reuse that configuration for device, Peano and XRT detection, the
# environment and the substitutions, then point it at this directory.
lit_config.load_config(
    config, os.path.join(config.air_src_root, "programming_examples", "lit.cfg.py")
)

config.name = "AIR_PROGRAMMING_GUIDE"
config.test_source_root = os.path.dirname(__file__)
config.test_exec_root = os.path.join(config.air_obj_root, "programming_guide")

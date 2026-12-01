# ./python/test/lit.cfg.py -*- Python -*-

# Copyright (C) 2022, Xilinx Inc.
# Copyright (C) 2022, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# -*- Python -*-

import os
import sys
import importlib.util
import subprocess
import re

import lit.formats

from lit.llvm import llvm_config

# Configuration file for the 'lit' test runner.

# name: The name of this test suite.
config.name = "AIRPYTHON"

# The internal shell, unconditionally. `not llvm_config.use_lit_shell` was the
# old LLVM idiom for "external shell except on Windows", and lit 23 removed the
# external shell: ShTest(execute_external=True) now raises at config-parse time,
# so the suite fails before a single test runs.
#
# Migrating rather than setting force_execute_external=True, which is an
# explicit stay of execution that LLVM-24 removes anyway. The one incompatibility
# in this repo was a bare `VAR=value` command prefix, which bash treats as an
# environment assignment and lit's internal shell treats as a command name; see
# the %ld_lib_path substitution in mlir/test/lit.cfg.py.
config.test_format = lit.formats.ShTest()
config.environment["PYTHONPATH"] = os.pathsep.join(
    [
        os.path.join(config.air_obj_root, "python"),
        os.path.join(config.aie_obj_root, "python"),
        os.path.join(config.xrt_dir, "python"),
    ]
)

try:
    import torch_mlir

    config.available_features.add("torch_mlir")
except:
    print("torch_mlir not found")
    pass


if importlib.util.find_spec("torch"):
    config.available_features.add("torch")

spensor_name = "spensor"
# If spensor is already imported or can be imported
if spensor_name in sys.modules or importlib.util.find_spec(spensor_name):
    print(spensor_name + " found")
    config.available_features.add("spensor")

print("Running with PYTHONPATH", config.environment["PYTHONPATH"])

# suffixes: A list of file extensions to treat as test files.
config.suffixes = [".py"]

# test_source_root: The root path where tests are located.
config.test_source_root = os.path.dirname(__file__)

# test_exec_root: The root path where tests should be run.
config.test_exec_root = os.path.join(config.air_obj_root, "python", "test")
air_runtime_lib = os.path.join(config.air_obj_root, "runtime_lib")

config.substitutions.append(("%PATH%", config.environment["PATH"]))
config.substitutions.append(("%shlibext", config.llvm_shlib_ext))
config.substitutions.append(("%PYTHON", config.python_executable))
# For tests that import a programming example's builder to check its contract.
config.substitutions.append(("%air_src_root", config.air_src_root))

# excludes: A list of directories to exclude from the testsuite. The 'Inputs'
# subdirectories contain auxiliary inputs for various tests in their parent
# directories.
config.excludes = []

run_on_npu1 = "echo"
run_on_npu2 = "echo"
run_on_npu3 = "echo"
xrt_flags = ""

# XRT
if config.xrt_lib_dir and config.enable_run_xrt_tests:
    print("xrt found at", os.path.dirname(config.xrt_lib_dir))
    xrt_flags = "-I{} -L{} -luuid -lxrt_coreutil".format(
        config.xrt_include_dir, config.xrt_lib_dir
    )
    config.available_features.add("xrt")

    try:
        xrtsmi = os.path.join(config.xrt_bin_dir, "xrt-smi")
        result = subprocess.run(
            [xrtsmi, "examine"], stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        result = result.stdout.decode("utf-8").split("\n")
        # Older format is "|[0000:41:00.1]  ||RyzenAI-npu1  |"
        # Newer format is "|[0000:41:00.1]  |NPU Phoenix  |"
        # Allow any npuN[suffix] by matching \w+
        # rather than just \d after "npu".
        p = re.compile(r"[\|]?(\[.+:.+:.+\]).+\|(RyzenAI-(npu\w+)|NPU (\w+))\W*\|")
        for l in result:
            m = p.match(l)
            if not m:
                continue
            print("Found Ryzen AI device:", m.group(1))
            model = "unknown"
            if m.group(3):
                model = str(m.group(3))
            if m.group(4):
                model = str(m.group(4))
            print(f"\tmodel: '{model}'")
            config.available_features.add("ryzen_ai")
            # Serialize hardware access. Concurrent hwctx creation on a single
            # NPU can time out a command, which takes down the driver/firmware
            # mailbox ("Bad message ID", "Channel in bad state"). Every later
            # aie2_ctx_connect() then fails, the context is marked
            # CTX_STATE_DEAD, and all subsequent submits -- in this process and
            # in every process after it -- return -EIO ("DRM_IOCTL_AMDXDNA_
            # EXEC_CMD IOCTL failed (err=-5)"). The device does not recover on
            # its own; it needs a power cycle. test/lit.cfg.py takes the same
            # lock, and the two must stay in agreement.
            run_on_npu = (
                f"flock /tmp/npu.lock {config.air_src_root}/utils/run_on_npu.sh"
            )
            if model in ["npu1", "Phoenix"]:
                run_on_npu1 = run_on_npu
                config.available_features.add("ryzen_ai_npu1")
                print("Running tests on NPU1 with command line: ", run_on_npu1)
            elif model in ["npu4", "Strix"]:
                run_on_npu2 = run_on_npu
                config.available_features.add("ryzen_ai_npu2")
                print("Running tests on NPU4 with command line: ", run_on_npu2)
            # AIE4: the model names XRT reports for it.
            elif model in ["npu3", "npu9"]:
                run_on_npu3 = run_on_npu
                config.available_features.add("ryzen_ai_npu3")
                print("Running tests on NPU3 with command line: ", run_on_npu3)
            else:
                print(f"WARNING: xrt-smi reported unknown NPU model '{model}'.")
            break
    except:
        print("Failed to run xrt-smi")
        pass
else:
    print("xrt not found or xrt tests disabled")
    config.excludes.append("xrt")

config.substitutions.append(("%run_on_npu1%", run_on_npu1))
config.substitutions.append(("%run_on_npu2%", run_on_npu2))
config.substitutions.append(("%run_on_npu3%", run_on_npu3))
config.substitutions.append(("%xrt_flags", xrt_flags))
config.substitutions.append(("%XRT_DIR", config.xrt_dir))

llvm_config.with_system_environment(["HOME", "INCLUDE", "LIB", "TMP", "TEMP"])

llvm_config.use_default_substitutions()

config.excludes.append("lit.cfg.py")

# test_source_root: The root path where tests are located.
config.test_source_root = os.path.dirname(__file__)

config.aie_tools_dir = os.path.join(config.aie_obj_root, "bin")
config.air_tools_dir = os.path.join(config.air_obj_root, "bin")

# Tweak the PATH to include the tools dir.
llvm_config.with_environment("PATH", config.llvm_tools_dir, append_path=True)
llvm_config.with_environment("PATH", config.aie_tools_dir, append_path=True)
llvm_config.with_environment("PATH", config.air_tools_dir, append_path=True)

tool_dirs = [config.aie_tools_dir, config.air_tools_dir, config.llvm_tools_dir]
tools = [
    "aie-opt",
    "aie-translate",
    "aiecc.py",
    "aircc",
    "air-opt",
    "clang",
    "clang++",
    "ld.lld",
    "llc",
    "llvm-objdump",
    "mlir-translate",
    "opt",
]

llvm_config.add_tool_substitutions(tools, tool_dirs)

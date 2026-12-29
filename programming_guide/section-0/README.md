<!---//===- README.md --------------------------*- Markdown -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//-->

# Section 0 - Getting set up

Running the designs in this guide requires:

* a Ryzen™ AI system with an NPU: npu1 (Phoenix, Hawk Point) or npu2 (Strix, Strix Halo, Krackan Point);
* the XDNA driver and XRT;
* MLIR-AIR, MLIR-AIE and Peano (`llvm-aie`), which the MLIR-AIR wheel installs together;
* a clone of this repository, which contains the guide's sources.

Compiling a design does not require an NPU or XRT; only running it does.

## Installation

Follow one of the installation guides:

* [Ryzen AI on Linux](../../docs/buildingRyzenLin.md). The prebuilt wheel (`pip install 'mlir_air[aie]'`) is sufficient for this guide. A source build is needed only to modify the compiler.
* [Ryzen AI on Windows](../../docs/buildingRyzenWin.md).

Both guides end by exporting `MLIR_AIR_INSTALL_DIR`, `MLIR_AIE_INSTALL_DIR` and `PEANO_INSTALL_DIR` and extending `PATH`, `PYTHONPATH` and `LD_LIBRARY_PATH`. For a source build, `utils/env_setup.sh` sets the same variables:

```bash
source utils/env_setup.sh <air-install> <aie-install> <peano-install> <llvm-install>
export PEANO_INSTALL_DIR=<peano-install>
source /opt/xilinx/xrt/setup.sh          # or the XRT installation on your system
```

## Checking the installation

1. The NPU is visible to XRT:

    ```bash
    xrt-smi examine
    ```

    The `Device(s) Present` table contains one NPU entry; its name depends on the device and the XRT version (for example `RyzenAI-npu6` on a Krackan Point system). If the table is empty, the driver is not loaded or the user lacks access to the device; the installation guides cover both cases.

2. The AIR tools are on the path, and Python finds the bindings:

    ```bash
    aircc --help
    python3 -c "from air import api; print(api.resolve_target('auto'))"
    ```

    The second command prints the NPU generation that designs will be compiled for: `npu1` or `npu2`. Without an NPU it prints `npu2`, the default for compiling without a device.

3. A design compiles and runs:

    ```bash
    cd programming_guide/section-1
    make run
    ```

    The last line of output is `PASS!`.

## Selecting the target

Every design in this guide accepts `--target auto|npu1|npu2`, and every Makefile forwards `TARGET=...`. `auto`, the default, uses the installed device. Naming a target compiles for that generation regardless of the installed device; a binary for a generation that is not installed cannot be run.

## Running the guide's tests

In a source build, every design is a lit test:

```bash
cd build
ninja check-programming-guide-peano
```

Individual sections can be run from the build directory with `lit -sv programming_guide/section-1`.

-----
[Top](..) &middot; [Next](../section-1/)

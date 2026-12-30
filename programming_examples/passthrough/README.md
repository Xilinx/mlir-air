<!---//===- README.md -----------------------------------------*- Markdown -*-===//
//
// Copyright (C) 2024, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//-->

# Passthrough

Copies a vector of bytes (4096 by default) through one AIE core, a sub-vector at
a time. The three variants show three ways to move the data and do the copy:

- [`passthrough_dma`](./passthrough_dma): `air.dma_memcpy_nd` data movement and a
  per-element copy loop in the core.
- [`passthrough_channel`](./passthrough_channel): `air.channel.put/get` data
  movement and the same per-element copy loop.
- [`passthrough_kernel`](./passthrough_kernel): channel data movement and an
  external vectorized copy kernel, [`passThrough.cc`](./passthrough_kernel/passThrough.cc).

## Files

- `passthrough_<variant>/passthrough_<variant>.py`: builds the design with the
  AIR Python bindings, then compiles and runs it on the NPU through `XRTRunner`
  and checks the output.
- `passthrough_kernel/passThrough.cc`: the vectorized copy kernel, compiled with
  Peano (or Chess when `PEANO_INSTALL_DIR` is unset).

## Run

From a variant directory:

```bash
make print   # print the AIR MLIR only
make run     # compile, run on the NPU and check the result
```

`make run OUTPUT_FORMAT=elf` builds an ELF instead of an xclbin. To change the
sizes, run the script directly, for example
`python3 passthrough_dma.py --vector_size 8192 --subvector_size 8`; `-v` prints
the compile steps.

## Design

The data flow matches the mlir-aie
[passthrough_kernel](https://github.com/Xilinx/mlir-aie/tree/main/programming_examples/basic/passthrough_kernel)
example, written with AIR's launch / segment / herd hierarchy.

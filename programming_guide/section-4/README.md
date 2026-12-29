<!---//===- README.md --------------------------*- Markdown -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//-->

# Section 4 - Performance

The performance of an NPU design is determined at two levels. At the level of the array, it depends on how the work is distributed over compute tiles and how data movement overlaps computation; the AIR program and the compiler determine both. At the level of one core, it depends on how efficiently the core's program uses the vector units, which is determined by the code generated for the herd body or by a hand-written kernel. This section measures both and introduces the corresponding tools:

* **[Section 4a - Measuring latency and vectorizing](./section-4a/)**
    * Timing a design with `XRTRunner`; fixed invocation cost; bandwidth-bound and compute-bound regimes
    * Vectorization of `air.api` elementwise code
* **[Section 4b - External C++ kernels](./section-4b/)**
    * Calling a kernel written with the AIE API from a herd body (`air.extern`)
    * Compiling kernels with Peano; conditions for software pipelining
* **[Section 4c - Hardware traces](./section-4c/)**
    * Recording core events on the NPU and measuring kernel cycle counts

-----
[Prev](../section-3/) &middot; [Top](..) &middot; [Next](./section-4a/)

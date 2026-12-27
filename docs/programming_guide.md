# Programming Guide

This section introduces the MLIR-AIR programming model: the spatial compute
abstractions (`air.launch`, `air.segment`, `air.herd`) and the asynchronous
execution and dependency model, illustrated by an end-to-end GEMM case study.

For a step-by-step introduction, start with the
[MLIR-AIR programming guide](https://github.com/Xilinx/mlir-air/tree/main/programming_guide)
in the repository. Each of its sections is built around a small design that
runs on the NPU: the AIR hierarchy, data movement with DMA transfers and
channels, host-side interfaces, performance measurement, external kernels,
hardware traces, and the compilation pipeline.

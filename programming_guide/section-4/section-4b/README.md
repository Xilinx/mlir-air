<!---//===- README.md --------------------------*- Markdown -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//-->

# Section 4b - External C++ kernels

`air.api` generates code for elementwise expressions, reductions and a set of activation functions. Computations outside that set, or ones that require explicit control of the vector instructions (matrix-multiply microkernels, fused normalization, lookup-table approximations), are written as C++ functions against the [AIE API](https://xilinx.github.io/aie_api/topics.html), compiled separately with Peano, and called from a herd body. The AIR design remains responsible for data movement; the kernel operates only on L1 buffers that the design has filled.

The design in [scaled_add.py](./scaled_add.py) computes `C = alpha * A + B` on four cores. The kernel is [scaled_add.cc](./scaled_add.cc).

## The kernel

```cpp
#include <aie_api/aie.hpp>
#include <stdint.h>

extern "C" {

void scaled_add_bf16(bfloat16 *__restrict x, bfloat16 *__restrict y,
                     bfloat16 *__restrict out, float alpha, int32_t n) {
  constexpr int V = 16;
  event0();
  const bfloat16 a = (bfloat16)alpha;
  AIE_PREPARE_FOR_PIPELINING
  AIE_LOOP_MIN_ITERATION_COUNT(8)
  for (int i = 0; i < n / V; i++) {
    aie::vector<bfloat16, V> xv = aie::load_v<V>(x);
    aie::vector<bfloat16, V> yv = aie::load_v<V>(y);
    aie::accum<accfloat, V> acc(yv);
    acc = aie::mac(acc, xv, a);
    aie::store_v(out, acc.template to_vector<bfloat16>());
    x += V;
    y += V;
    out += V;
  }
  event1();
}

} // extern "C"
```

* `extern "C"` gives the function an unmangled symbol, which the AIR module refers to by name.
* Each iteration loads 16 elements of `x` and `y` into vector registers, initializes an `accfloat` accumulator from `y`, multiplies `x` by the scalar and accumulates (`aie::mac`), and stores the accumulator rounded to `bf16`.
* `event0()` and `event1()` raise two hardware events at the start and end of the kernel. They cost one instruction each and are used to measure the kernel in [Section 4c](../section-4c/).

### Conditions for software pipelining

The loop body contains two loads, one multiply-accumulate and one store, which the AIE processor can issue in overlapping iterations if the compiler software-pipelines the loop. Peano pipelines this loop only if both of the following hold:

* The pointers are declared `__restrict`. Without it, the compiler must assume that a store to `out` may modify `x` or `y`, and cannot move loads of a later iteration above the store of an earlier one.
* The loop has a known minimum trip count, `AIE_LOOP_MIN_ITERATION_COUNT(8)`. Without it, the compiler must handle loops shorter than the pipeline's prologue and epilogue, and does not pipeline.

With both, the steady-state loop is two instruction bundles per 16 elements. Removing either produces a loop of 14 or more bundles, most of them `nop`s waiting for load latency. The assembly is produced with `clang++ ... -S` and the effect is measured in Section 4c. The macros are defined by the AIE API headers for both Peano and the Chess compiler; under Peano, `AIE_LOOP_MIN_ITERATION_COUNT` becomes a `clang loop` pragma and `AIE_PREPARE_FOR_PIPELINING` expands to nothing.

## Calling the kernel

```python
scaled_add = air.extern("scaled_add_bf16", link_with="scaled_add.o", scalars=[f32, i32])
...
scaled_add(a, b, c, ALPHA, TILE)
```

`air.extern` declares the function. `link_with` names the object file that defines it. `scalars` gives the types of the non-buffer arguments in order, because a Python number does not determine whether the kernel expects, for example, `f32` or `bf16`, or `i32` or `index`. Buffer argument types are taken from the buffers at the call site. The call passes the arguments in the order of the C signature. Each L1 buffer is passed as a pointer to its first element.

The emitted IR declares the function, attaches the object file to the herd, and calls the function in the herd body:

```mlir
func.func private @scaled_add_bf16(memref<2048xbf16, 2 : i32>, memref<2048xbf16, 2 : i32>,
    memref<2048xbf16, 2 : i32>, f32, i32) attributes {link_with = "scaled_add.o", llvm.emit_c_interface}
...
air.herd @herd_0 ... attributes {link_with = "scaled_add.o"} {
  ...
  func.call @scaled_add_bf16(%alloc, %alloc_3, %alloc_4, %cst, %c2048_i32) : (...) -> ()
```

`aircc` links `scaled_add.o` into the program of every core of the herd. It looks for the file in the working directory, which is where the Makefile compiles it.

## Compiling the kernel

```make
TARGET ?= auto
NPU := $(shell $(PYTHON) -c "from air.api import resolve_target; print(resolve_target('$(TARGET)'))")
AIE_TARGET = $(if $(filter npu1%,$(NPU)),aie2,aie2p)
KERNEL_FLAGS = -O2 -std=c++20 --target=$(AIE_TARGET)-none-unknown-elf -DNDEBUG \
	-I $(AIEOPT_DIR)/include -D__AIE_API_AIE_ADF_HPP__ ...

$(BUILD_DIR)/scaled_add.o: $(srcdir)/scaled_add.cc
	$(PEANO_INSTALL_DIR)/bin/clang++ $(KERNEL_FLAGS) -c $< -o $@
```

The object must be compiled for the processor of the target device: `aie2` for npu1 and `aie2p` for npu2. The AIE API headers are part of the MLIR-AIE installation (`$MLIR_AIE_INSTALL_DIR/include`). A mismatch is not detected during compilation: an `aie2` object linked into an npu2 design compiles, but the cores do not execute it correctly and XRT reports a timeout at run time.

## <u>Exercises</u>

1. Run `make run` and `make profile`.

2. Generate the assembly of the kernel: replace `-c` with `-S` in the compile command and inspect the loop. Then remove `AIE_LOOP_MIN_ITERATION_COUNT(8)` and compare.
    <details><summary>Answer</summary>
    With the macro, the loop between the hardware-loop labels consists of two bundles, each issuing loads, a <code>vmac</code> and a store for different iterations. Without it, the loop body is executed sequentially: the loads are followed by several <code>nop</code> bundles before the <code>vmac</code>, and further <code>nop</code>s before the store.
    </details>

3. `make profile` reports similar latencies (within about 10%) for the pipelined and the unpipelined kernel. Why?
    <details><summary>Answer</summary>
    With 65536 elements, the run time is dominated by the fixed invocation cost and by data movement between L3 and the array (Section 4a). The kernel's share is small. Section 4c measures the kernel itself.
    </details>

-----
[Prev](../section-4a/) &middot; [Top](../..) &middot; [Next](../section-4c/)

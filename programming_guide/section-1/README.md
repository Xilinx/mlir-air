<!---//===- README.md --------------------------*- Markdown -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//-->

# Section 1 - The AIR hierarchy

An AIR design specifies three things: which computation each compute tile performs, which memory level each buffer occupies, and how data moves between levels. This section introduces the constructs that express the first two, using the design in [add_one.py](./add_one.py), which adds 1 to every element of a 4096-element `int32` vector. Data movement is the subject of [Section 2](../section-2/).

## Walkthrough of add_one.py

### Tensors: the design's interface

```python
A = air.tensor([N], i32)
C = air.tensor([N], i32)
```

`air.tensor` declares an array in host memory (L3). Every tensor becomes an argument of the generated function, in declaration order. The tensors a design writes are its outputs; the others are its inputs. Inputs must be declared before outputs, because the host passes them in that order.

### `air.launch` and `air.segment`

```python
with air.launch(name="add_one") as launch:

    @launch.body
    def _():
        with air.segment(name="segment_0") as seg:

            @seg.body
            def _():
                ...
```

`air.launch` is the outermost region and the unit the host dispatches. Without an iteration space, as here, it is instantiated once. [Section 3](../section-3/) gives a launch an iteration space and uses it for outer tiling.

`air.segment` groups herds with the L2 memory they share and is the unit in which array resources are allocated. This design allocates nothing in L2. The segment could therefore be omitted, in which case the compiler wraps the herd in a launch and a segment itself (`air-insert-launch-around-herd`). It is written out here so that the emitted IR shows the complete hierarchy. [Section 2b](../section-2/section-2b/) allocates L2 buffers in a segment.

Each region's body is a Python function registered with the `@<region>.body` decorator. Its parameters are the region's induction variables: none for this launch and segment, one per dimension for a herd.

### `air.herd`

```python
with air.herd([range(0, N, TILE)], name="herd_0", shape=(cores,)) as h:

    @h.body
    def _(tx):
        ...
```

A herd is a rectangular group of compute tiles that execute the same body. Two shapes describe it:

* The **logical grid**, the first argument, is a list of one or two `range`s. `range(0, N, TILE)` has `N / TILE = 4` points, so the body is executed for four tiles. The body's parameter `tx` is the **tile index** (0 to 3), not an element offset; the step of the range is the tile size, available as `h.tile_sizes`.
* The **physical herd**, `shape=`, is the number of compute tiles that execute the grid. If it is smaller than the grid, each core executes several points of the grid in sequence: the grid is strip-mined onto the physical herd. If `shape` is omitted, `air.api` uses the largest divisor of the grid that does not exceed a default herd size per target and grid rank: 4 cores (1-D) or 1×4 (2-D) on npu1, 8 cores (1-D) or 2×4 (2-D) on npu2.

With `--cores 4`, each of four cores processes one tile. With `--cores 1` (the default), one core processes all four tiles in a loop.

### Buffers and memory levels

```python
a = air.alloc([TILE], i32, scope=h.private())
c = air.alloc([TILE], i32, scope=h.private())
```

`air.alloc` allocates a buffer at the memory level its `scope` names. `h.private()` is the L1 memory of each core in the herd: every core receives its own copy of `a` and `c`. `seg.private()` would allocate in L2 (Section 2b). The memory level is part of the buffer's type in the IR.

A compute tile has 64 KB of L1 data memory on both npu1 and npu2. It holds the core's buffers and its stack. The compiler duplicates buffers used in loops to overlap transfers with computation (Section 5), when the duplicates fit in L1.

### Transfers and computation

```python
air.ops.load(a, A[tx * TILE : (tx + 1) * TILE])
c[:] = a[:] + 1
air.ops.store(c, C[tx * TILE : (tx + 1) * TILE])
```

`air.ops.load(dst, src)` and `air.ops.store(src, dst)` are DMA transfers. The slice of `A` names the region that is transferred; its offset depends on the tile index, so each core reads a different part of `A`. Section 2a describes the access patterns that slices express.

`c[:] = a[:] + 1` is an elementwise computation over a whole L1 buffer. `air.api` lowers it to a loop over vectors of the target's native width.

## The emitted IR

`make print` (or `python3 add_one.py -p`) prints the module that the Python program traced. With `--cores 4`:

```mlir
func.func @add_one(%arg0: memref<4096xi32>, %arg1: memref<4096xi32>) {
  air.launch (%arg2, %arg3) in (%arg4=%c1, %arg5=%c1_0) args(%arg6=%arg0, %arg7=%arg1) : ... {
    air.segment @segment_0  args(%arg8=%arg6, %arg9=%arg7) : ... {
      air.herd @herd_0  tile (%arg10, %arg11) in (%arg12=%c4, %arg13=%c1_1) args(%arg14=%arg8, %arg15=%arg9) : ... {
        %alloc = memref.alloc() : memref<1024xi32, 2 : i32>
        %alloc_2 = memref.alloc() : memref<1024xi32, 2 : i32>
        %0 = affine.apply #map()[%arg10]
        air.dma_memcpy_nd (%alloc[] [] [], %arg14[%0] [1024] [1]) : (memref<1024xi32, 2 : i32>, memref<4096xi32>)
        scf.for %arg16 = %c0 to %c1024 step %c16 {
          %2 = vector.transfer_read %alloc[%arg16], %c0_i32 {in_bounds = [true]} : memref<1024xi32, 2 : i32>, vector<16xi32>
          %4 = arith.addi %2, %3 : vector<16xi32>
          vector.transfer_write %4, %alloc_2[%arg16] {in_bounds = [true]} : vector<16xi32>, memref<1024xi32, 2 : i32>
        }
        ...
        air.dma_memcpy_nd (%arg15[%1] [1024] [1], %alloc_2[] [] []) : (memref<4096xi32>, memref<1024xi32, 2 : i32>)
```

The following properties of this IR recur throughout the guide:

* **Memory spaces.** `memref<4096xi32>` (no memory space) is L3, `memref<..., 1 : i32>` is L2 and `memref<..., 2 : i32>` is L1.
* **Isolation.** `air.launch`, `air.segment` and `air.herd` are isolated from above: a value used inside a region must be passed in through its `args(...)` list. `air.api` threads the tensors through each level.
* **Herds are two-dimensional.** A one-dimensional herd of four cores is emitted as a 4×1 herd. The induction variables `%arg10, %arg11` are the core's coordinates within the herd. When the grid is not strip-mined, the tile index `tx` equals the first coordinate; otherwise it is computed from the coordinate and the strip-mining loop index.
* **Transfers.** `air.dma_memcpy_nd` takes a destination and a source, each with `[offsets] [sizes] [strides]` in elements; empty lists denote the whole buffer. Here the source offset is `tx * 1024`, computed by `affine.apply`.

## Tracing

The functions decorated with `@<region>.body` are executed once, when the program is traced, and the operations they call are recorded in the module. Three consequences follow:

* A Python `for` loop executes at trace time and unrolls its body into the IR. `air.sequential(lo, hi, step)` emits an `scf.for` loop that executes on the device.
* A tile index has no Python value at trace time, because one trace describes every core of the herd. A Python `if` on `tx` therefore raises a `TypeError`. A region that only some cores execute is written `with air.ops.branch(tx == 0): ...`.
* Python arithmetic on constants (`N // TILE`) is evaluated at trace time; arithmetic involving a tile index (`tx * TILE`) becomes index arithmetic in the IR.

## Compiling and running

```python
kernel = launch.compile(target=args.target)
a = np.arange(N, dtype=np.int32)
c = kernel(a)
```

`launch.compile()` builds the module for the target, compiles it with `aircc` and returns a callable. Calling it with NumPy arrays for the input tensors copies them to the device, runs the design and returns the output tensors, shaped as declared. [Section 3](../section-3/) describes the host-side interfaces in detail.

## <u>Exercises</u>

1. Run `make run`; the last line of output is `PASS!`. Then run `make print` and identify the memory space of each `memref.alloc`.

2. Run `python3 add_one.py -p --cores 1` and compare the herd with the one printed for `--cores 4`. What changed?
    <details><summary>Answer</summary>
    The herd is 1×1, and its body is wrapped in <code>scf.for %arg16 = %c0 to %c4</code>: the four points of the logical grid are strip-mined onto one core, and the DMA offset is computed from both the core coordinate and the loop index.
    </details>

3. Insert `if tx == 0: pass` before the computation and run `python3 add_one.py -p`. What happens, and how would a region executed only by core 0 be written?
    <details><summary>Answer</summary>
    A <code>TypeError</code> is raised during tracing: the comparison has no Python value, since the body describes all cores at once. The region is written <code>with air.ops.branch(tx == 0):</code>, which emits an <code>scf.if</code> evaluated by each core.
    </details>

4. Set `N = 16384` and `TILE = 4096` and run `make run`. Why does compilation fail, although the two declared buffers occupy 32 KB of a 64 KB L1?
    <details><summary>Answer</summary>
    Placement reports that an <code>aie.buffer</code> could not be placed. With one core, the herd body contains a loop. The compiler double-buffers the buffers of a loop (Section 5) when the declared buffers and their copies fit in the 64 KB of L1: four 16 KB buffers are exactly 64 KB and pass that check. The core's 2 KB stack, which the check does not include, then leaves too little room.
    </details>

-----
[Prev](../section-0/) &middot; [Top](..) &middot; [Next](../section-2/)

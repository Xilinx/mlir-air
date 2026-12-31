# bfp16 GEMM with a generated assembly microkernel (NPU2)

`C[M, N] = A[M, K] B[K, N]` with A and B in `bfp16ebs8` (8 values per shared exponent), C accumulated in f32 in L1
and written as bf16, on all 32 cores of an NPU2 (4 x 8 herd). The dataflow is written with `air.api` (`gemm.py`);
the per-core microkernel `gemm_stripe` is AIE2P assembly written by a generator (`air.generators.g2`, in the `air` Python package).

## Why a generator

AIE2P exposes its pipeline: an instruction reads and writes its registers at fixed cycles, and nothing stalls on a
register hazard. `air.generators.g2` builds the kernel's schedule from those timing rules (operand read / write cycles,
slots and functional-unit stages from llvm-aie's AIE2P scheduling model, and our own hardware measurements),
simulates the result cycle by cycle (`air.generators.sim3`, checked against a numpy model) and writes it
out. For the 64 x 64 x 112 tile it schedules 999 cycles per call against the 896-cycle VMAC bound (90%).

The kernel is emitted as a standalone assembler function (`--obj-asm`) and assembled by Peano, so no inline-asm
support is needed in the compiler. It follows Peano's AIE2P calling convention (pointers in p0..p2, i32 in r0..r2);
the body's scalar registers are moved into argument registers it does not need, so nothing is saved or restored.
Its `first` argument (set on a C tile's first K step) puts the zero-accumulator bit into the configuration of each
accumulation chain's first VMAC, so that step writes C rather than accumulating and C needs no clearing. The f32
accumulator is cast to bf16 in place (round to nearest even) once per pass by a second generated function,
`gemm_stripe_cast`: one load and one store per cycle, each block's loads ahead of its stores.

## Dataflow (`gemm.py`)

Each core owns a tm x tn tile of C (64 x 112, 80 x 96, 64 x 128, 64 x 64 or 64 x 96, the first that M and N allow)
and walks K in steps of 64: per step it receives one B tile and one A strip and calls `gemm_stripe` once. A pass
computes one row group of A times one column group of B on the 4 x 8 herd.

- B is stationary: a column's B slice (all of K, in 3 chunks) stays in its memtile for all row groups of a column
  group, so B is read from DDR about once and A once per column group. A streams in K steps through a ring of 2
  buffers per memtile; AIR double-buffers the cores' A and B.
- Staggered columns: all columns walk the row groups together (A is broadcast along a row), but column block j
  switches to its next column group j * gm / stag passes after block 0, so the memtiles reload B at different
  passes and a reload hides behind the other columns' compute. An offset column's first and last loads of B serve
  fewer passes than the others; AIR gives each load its own lock count.
- C leaves through the column's memtile, which reorders the core's blocked tile into rows of a `[N / tn][M][tn]` C.

All of it (tile, number of column blocks, each column's loads and C order) is derived from M, K and N.

## Run

```
make run PEANO_INSTALL_DIR=<llvm-aie>          # 2048 x 2048 x 1792, checks the result bit for bit
make run M=2560 K=3584 N=4608 PEANO_INSTALL_DIR=<llvm-aie>
make profile PEANO_INSTALL_DIR=<llvm-aie>      # + latency over 20 runs
```

The test inputs are integers in [-4, 3]: exact in bfp16, and every partial sum is exact in f32, so the device
result must equal the bf16 rounding of the exact product.

## Acknowledgement

The scheduling techniques (2 x 2 register blocking, two accumulation chains sharing one accumulator register,
software pipelining across blocks, C conversion folded into loads and stores) follow the public description of the
XDNA2 kernels at tnzr.org. The generator and its rules are an independent implementation from llvm-aie's AIE2P
scheduling model and our own hardware measurements.

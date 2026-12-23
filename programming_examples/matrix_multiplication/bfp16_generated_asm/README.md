# bfp16 GEMM with a generated assembly microkernel (NPU2)

`C[M, N] = A[M, K] B[K, N]` with A and B in `bfp16ebs8` (8 values per shared exponent), C accumulated in f32 in L1
and written as bf16, on all 32 cores of an NPU2 (4 x 8 herd). The dataflow is written with `air.api` (`gemm.py`);
the per-core microkernel `gemm_stripe` is AIE2P assembly written by a generator (`gen/g2.py`).

## Why a generator

AIE2P exposes its pipeline: an instruction reads and writes its registers at fixed cycles, and nothing stalls on a
register hazard. `gen/g2.py` builds the kernel's schedule from those timing rules (operand read / write cycles,
slots and functional-unit stages from llvm-aie's AIE2P scheduling model; every rule and its source is listed in
`gen/RULES.md`), simulates the result cycle by cycle (`gen/sim3.py`, checked against a numpy model) and writes it
out. For the 64 x 64 x 128 tile used here it schedules 1138 cycles per call against the 1024-cycle VMAC bound (90%).

The kernel is emitted as a standalone assembler function (`--obj-asm`) and assembled by Peano, so no inline-asm
support is needed in the compiler. It follows Peano's AIE2P calling convention (pointers in p0..p2, i32 in r0..r5;
r8..r15, p6, p7 saved and restored). `kernels.cc` has the two small helpers (zero the f32 accumulator, cast it to
bf16 in place).

## Dataflow (`gemm.py`)

Each core owns a 64 x 128 tile of C and walks K in steps of 64: per step it receives one B tile and one A strip and
calls `gemm_stripe` once. B is stationary: a column's B slice (all of K, in 4 chunks) stays in its memtile for all
row groups of a column group; A streams in K steps through a ring of 8 buffers per memtile. C leaves through the
column's memtile, which reorders the core's blocked tile into rows of a `[N / 128][M][128]` C.

## Run

```
make run PEANO_INSTALL_DIR=<llvm-aie>          # 2048 x 2048 x 2048, checks the result bit for bit
make profile PEANO_INSTALL_DIR=<llvm-aie>      # + latency over 20 runs
```

The test inputs are integers in [-4, 3]: exact in bfp16, and every partial sum is exact in f32, so the device
result must equal the bf16 rounding of the exact product.

## Acknowledgement

The scheduling techniques (2 x 2 register blocking, two accumulation chains sharing one accumulator register,
software pipelining across blocks, C conversion folded into loads and stores) follow the public description of the
XDNA2 kernels at tnzr.org. The generator and its rules are an independent implementation from llvm-aie's AIE2P
scheduling model and our own hardware measurements.

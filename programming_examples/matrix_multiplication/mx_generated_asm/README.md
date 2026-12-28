# MX GEMM with a generated assembly microkernel (NPU3)

`C[M, N] = A[M, K] B[K, N]` with A and B in an OCP MX format, MXFP8 (E4M3) or MXINT8, one E8M0 exponent per 32
values along K, and C written as bf16, on one core or up to all 12 cores (3 x 4) of an NPU3. The dataflow is
written with `air.api` (`gemm.py`); the per-core microkernel `gemm_mx` is AIE4 assembly written by a generator
(`gen/mxgen.py`).

## The microkernel

An AIE4 core multiplies a row of 64 MX values by a 64 x 64 MX matrix held in its matrix register (`mmac.f`), and
has 64 accumulators of 64 f32 lanes. `gemm_mx` keeps a 64 x 64 block of C in the accumulators for all of K: per
64-wide K chunk it issues one MMAC per row, while the next chunk of B is popped into the staging register and the
next rows of A into the two row registers; the staging register is swapped in as the next chunk's first MMAC reads
the matrix. The last chunk stores each row as bf16 as soon as its MMAC has written it. B's first chunk is staged by
the previous call (by `gemm_mx_load_b` when B's panel changes), so a call starts on its first MMAC as soon as A's
first rows have arrived.

`gen/mxgen.py` places every operation at a fixed cycle from llvm-aie's AIE4 scheduling model (an operand of cycle
u is read at issue + u - 1, a result of cycle d is visible from issue + d) and two resource rules measured on the
hardware: a pop moves one 128-byte line but consumes 132 bytes, so each operand needs a fill every 32 pops, and the
fills fit only if each shares a cycle with a pop of the other operand (two pops in one cycle stall); and a store of
an accumulator must not address its bank in the cycle an MMAC does. Before writing the kernel it checks that every
register read sees the write it is meant to. The kernel is a standalone assembler function, assembled by Peano.

## Dataflow (`gemm.py`)

- A is read from DDR once, broadcast to every column's memtile, and kept there.
- Each core keeps one 64-column panel of B (K x 64) in L1, and all 64-row tiles of A stream past it. For each tile
  the core sends back one 64 x 64 block of C. Core (x, y) of a `COLS` x `ROWS` herd computes panels
  (pass * COLS + x) * ROWS + y.
- The kernel consumes A faster than one DMA channel delivers it, so each tile of A is split into two halves, one
  per core input channel. The column's memtile broadcasts both halves to all cores of the column.
- Before each pass, the B panels of the column's cores are sent on the same two channels, split the same way.
  Every core receives all of them; `gemm_mx_load_b` (also generated) copies the core's own panel into B's buffer and
  stages its first chunk. As a result each input channel only fills the same two buffers, alternately, for the
  whole GEMM, and the core's DMA runs one circular chain of two descriptors per channel.
- For K above 512 the B panel leaves no room in L1 for two whole tiles of A per channel. K is then split into four
  segments (`SEG`), one kernel call each (`gemm_mx_s0` to `gemm_mx_s3`); the accumulators keep their values
  between the calls and the last call writes C. Each channel buffer then holds half a segment.
- C leaves on the core's output channel and goes to DDR from the column's memtile on two channels, as column panels
  (`[N / 64][M][64]`) so that each 64 x 64 block is written in one piece.

C is written as bf16, 2 bytes per element and one element for every K multiply-adds. With all cores busy, the
GEMM is limited by DDR bandwidth rather than by the cores, so a larger K brings it closer to the kernel's rate.

Sizes: M a multiple of 128, N a multiple of 64 COLS ROWS (twice that when ROWS + M / 64 is odd); K a multiple of
128 up to 512, or of 512 up to 1024; M x K up to about 2.5 MB of A in a memtile.

## Run

```
make run PEANO_INSTALL_DIR=<llvm-aie>                                  # MXFP8, 512 x 512 x 512, one core
make run FMT=mxi M=2048 N=2048 K=512 PEANO_INSTALL_DIR=<llvm-aie>
make run COLS=3 ROWS=4 M=2048 N=3072 K=512 PEANO_INSTALL_DIR=<llvm-aie> # 12 cores
make profile COLS=3 ROWS=4 M=2048 N=6144 K=1024 PEANO_INSTALL_DIR=<llvm-aie>
```

The test inputs are integers in [-4, 3]: exact in both formats, and every partial sum is exact in f32, so the
device result must equal the bf16 rounding of the exact product, bit for bit.

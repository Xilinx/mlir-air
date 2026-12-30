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

## K above 1024: K passes (`KConfig`, `build_kpass`)

B's K x 64 panel has to fit a core's L1, which bounds a pass to K = 1024. A larger K (MXINT8, a multiple of 256)
goes in an even number of K passes of 256 to 1024, all in one launch for up to 8 passes:

- Panel passes are the outer loop, K passes the inner one. Between K passes each core's 64 x 64 blocks stay in the
  column's memtile as MXINT8 partial sums (one exponent per 8 values, 4608 bytes a block). At the start of the
  next pass they come back on the core's input stream port 1, after that pass's B panel on the same port, and
  `gemm_mx_s0i` (or `gemm_mx_inj`) puts them back in the accumulators by multiplying them with an identity matrix
  held in front of B's panel.
- A is read from DDR once per panel pass and K pass, in the order the cores consume it: per K pass and half,
  `[M / 64][K chunks / 2][64][72]` (a row's 64 values of a chunk as MX stores write them, an exponent per 8). The
  memtile passes it on through a ring of buffers per half without reordering it.
- The cores send 8 KB per tile in every pass (C's block, or a smaller block followed by whatever comes after it in
  L1), so that their output DMA runs one chain for the whole launch. An AIE4 memtile channel runs one repeating
  chain or at most 16 tasks, so each memtile channel's transfers also repeat alike from pass to pass; this is
  what limits a launch to 8 K passes. Beyond that, K goes in a launch per group of passes, and the partial sums
  pass from one launch to the next through DDR.
- N is padded with zero columns to whole panel passes; the herd (`--cols 0 --rows 0`) is chosen by N.

Outputs: C bf16 in blocks `[M / 64][N / 64 R][64][R x 64]` (R the herd's rows; one contiguous block per tile and
column of cores), row-major (`ROWMAJOR=1`), or MXINT8 blocks `[M / 64][N / 64][64][72]` (`CMX=1`), which are K
chunks of A for a GEMM that takes C as its A. With `GLU=1`, each 64-column panel of B is 32 gate columns followed by
the 32 up columns of the same outputs, and the last pass writes h = silu(gate) up in bf16 blocks
`[M / 64][N / 64 R][64][R x 32]`; the GLU epilogue of a tile runs inside the next tile's kernel calls
(`gemm_mx_s<s>e`). With `GLU=1 HMX=1`, the cores convert each tile of h to MXINT8 (`gemm_mx_h2mx`) and the memtiles
write it in the order a GEMM with K = N / 2 reads its A, `[K / 512][M / 64][8][64][72]`, so that the next GEMM (an
FFN's down projection) takes h as it is. It needs N a multiple of 4096, so that every K pass of the next GEMM is
1024 wide, and a herd with an even number of rows that needs no padding (`--cols 0 --rows 0` picks one).

The check compares against a model that rounds the partial sums to MXINT8 as the device does, allowing one step of
that rounding where the model's rounding of a tie may differ.

## Run

```
make run PEANO_INSTALL_DIR=<llvm-aie>                                  # MXFP8, 512 x 512 x 512, one core
make run FMT=mxi M=2048 N=2048 K=512 PEANO_INSTALL_DIR=<llvm-aie>
make run COLS=3 ROWS=4 M=2048 N=3072 K=512 PEANO_INSTALL_DIR=<llvm-aie> # 12 cores
make profile COLS=3 ROWS=4 M=2048 N=6144 K=1024 PEANO_INSTALL_DIR=<llvm-aie>
make run-kpass M=2048 K=4096 N=4096 PEANO_INSTALL_DIR=<llvm-aie>           # K passes, the herd by N
make run-kpass M=512 K=2048 N=12288 GLU=1 PEANO_INSTALL_DIR=<llvm-aie>     # GLU
make run-kpass M=512 K=2048 N=12288 GLU=1 HMX=1 PEANO_INSTALL_DIR=<llvm-aie> # GLU, h in MXINT8
make run-kpass M=512 K=14336 N=4096 CMX=1 PEANO_INSTALL_DIR=<llvm-aie>     # two launches, C in MXINT8
```

The test inputs are integers in [-4, 3]: exact in both formats, and every partial sum is exact in f32, so the
device result must equal the bf16 rounding of the exact product, bit for bit.

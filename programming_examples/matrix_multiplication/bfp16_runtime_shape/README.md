# bfp16 GEMM with run-time K, N and M

`rt_gemm.py` is the GEMM of [`bfp16_generated_asm`](../bfp16_generated_asm) (bfp16 x bfp16 -> bf16 on a 4 x 8 herd,
B held in the memtiles per column group, staggered columns, the generated microkernel) built once for the largest
problem it serves, for a chunk of M rows and of N columns. Every dispatch passes its own K and N as kernel arguments
(`KS` = K / 64 K steps, `GN` = N / (8 tn) column groups) and where its piece starts (`MR`, the first row group; `NB`,
the first column group); an M or N of several chunks is that many dispatches. One xclbin and one instruction stream
run every shape up to the buffers', with no PDI switch and no zero padding of K or N.

What makes the shape a run-time value, in AIR:

- **Run-time loop bounds and extents.** The cores loop over `(KS // 2) * 2` K steps: a run-time trip count that is
  even by construction, so AIR's L1 ping-pong transform still doubles A and B. DDR transfers take `KS` as their
  outermost extent; the memtile's B chunks take `(KS + nch - 1 - q) // nch`.
- **Host chains.** A memtile channel whose transfers have run-time lengths cannot run a chain fixed at
  configuration. AIR builds its chain as usual and moves it into the instruction stream: in every dispatch the host
  writes the chain, each descriptor's length and the chain's repeat count, starts it, and waits for it at the end of
  the dispatch. Fills that wait for different numbers of reads (an offset column's first, repeated and last B fills)
  are tasks of their own on the channel, the repeated one with a run-time repeat count.
- **A run-time loop on the DDR side.** The host's transfers are one loop over the dispatch's column groups, a trip
  moving what one window of passes needs. AIR keeps the loop whole (not one loop per channel), so each trip feeds
  and drains every channel together.

```
make run M=2048 M_MAX=4096 K=2048 N=3584 N_MAX=8960 SHAPES=2048x8960x4096,1024x1792x2048 PEANO_INSTALL_DIR=...
```

M must be a multiple of its chunk (`M`). A dispatch takes at least two column groups (16 tn); the host splits N into
pieces of at least two, so only an N of one column group needs padding. The host waits for each
window's transfers before it starts the next window's, so a dispatch costs a few percent more than a build for its
own shape.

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

## K larger than the memtiles hold

The memtiles hold a column group's B slice for all of a dispatch's K, which bounds K (3584 at the 64 x 112 tile). A
larger K is several dispatches, one per piece of K: `K_MAX` (`--K-max`) is the largest K, `K` the largest piece.
Such a build differs in two ways:

- every dispatch also passes `KB`, the first K step of its piece. A and B are laid out so that a row tile's (A) or a
  column's (B) K steps are one contiguous run of the buffer, `[M / tm][K / 64][strip]` and
  `[N / (8 tn)][8][K / 64][tile]`, so a piece is one linear transfer at a run-time offset;
- the cores write C as the f32 sum over the piece's K steps instead of casting it to bf16 (the memtile's C buffers
  double, so a piece holds up to 3072 K steps' B at the 64 x 112 tile). The host adds the pieces in f32 and rounds
  the sum to bf16 once, round to nearest even. The f32 sums are grouped differently from one dispatch over all of K
  (each piece's sum is added to the others' rather than accumulated on), so for general inputs the result can differ
  from an unsplit K by f32 rounding; the example's small-integer inputs sum exactly either way, which is what lets it
  check bit for bit.

```
make run K=3072 K_MAX=8192 SHAPES=8192x8960x4096,6144x3584x2048 PEANO_INSTALL_DIR=...
```

The example adds the pieces with numpy after each dispatch, to check the result. A host that wants the GEMM's speed
overlaps the additions with the NPU: with C double- or triple-buffered, it starts the next piece's dispatch before
adding the last one's, adds in place with one thread per core (OpenMP, bound to cores: the SMT siblings make the
additions' time erratic), and folds the last piece's addition into the bf16 rounding, so that only that last pass
over C is not hidden. On NPU2 (M 2048, N 3584) a K of 12288 in four pieces runs at about 31 TF/s that way, the NPU's
own time at about 35.

M must be a multiple of its chunk (`M`). A dispatch takes at least two column groups (16 tn); the host splits N into
pieces of at least two, so only an N of one column group needs padding. The host waits for each
window's transfers before it starts the next window's, so a dispatch costs a few percent more than a build for its
own shape.

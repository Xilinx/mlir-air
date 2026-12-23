# Timing / slot rules used by the generator (with sources)

Timing convention (LLVM itinerary semantics, used by Peano for correctness on this exposed pipeline):
an instruction issued in cycle T with operand cycle u for a use reads that register during cycle T+u-1;
with operand cycle d for a def, the new value is visible to reads in cycles >= T+d and older reads (cycles
<= T+d-1) still see the old value. RAW latency = d - u + 1 (LLVM computeOperandLatency). A forwarding
(bypass) would cut this by one only when def and use share a Bypass class; the defs below are NoBypass.

| # | Rule | Source |
|---|------|--------|
| R1 | `vmac.f dmD, dmA, exS, exT, rC` (bfp16 EX x EX): reads exS/exT/rC at T, reads dmA at T+3, dmD visible at T+6. No functional-unit resources. acc1 VEC_Bypass, dst NoBypass -> no forwarding. | amd/AIE2PGenSchedule.td:9052 `II_VMAC_f_vmac_bfp_vmul_bfp_core_EX_EX` [dst 6, acc1 4, s1 1, s2 1, acc 1]; itinerary name from amd/AIE2PGenInstrInfo.td:8871 |
| R2 | Same-accumulator chain recurrence: next VMAC may issue at T+3 (6-4+1). | R1 |
| R3 | `vlda.pop.576 ex, [p0/1, lf, r24/25]` / `vldb.pop.576`: ex visible at T+8; ptr, pos visible at T+1; fifo read/written at stage 7 (pop after fill/pop on the same fifo: 1 cycle). | AIE2PGenSchedule.td:8580 `II_VLDA_POP_576_normal_pop` [dst 8, ptr_out 1, fifo_out 7, pos_out 1, ptr 1, fifo 7, pos 1]; :8902 `II_VLDB_POP_576_normal_pop` (same operand cycles) |
| R4 | `vlda.fill.512` / `vldb.fill.512 [p, lf, pos]`: ptr/pos visible at T+1, fifo 7/7. | AIE2PGenSchedule.td:8544, :8863 |
| R5 | `vlda.conv.fp32.bf16 cml/cmh, [p, #imm]` and post-modify form `[p], #imm`: half-accumulator visible at T+7, ptr_out T+1. Load-A unit only (no vldb.conv exists). | AIE2PGenSchedule.td:8535 (idx_imm), :8541 (pstm_nrm_imm) [op 7, ptr_out 1]; `grep -c vldb.conv AIE2PGenInstrInfo.td` = 0 |
| R6 | `vst.conv.bf16.fp32 cml/cmh, [p, #imm]` / `[p], #imm`: reads src at T, ptr_out T+1, reads crRnd at T; memory write MemoryCycles 5. | AIE2PGenSchedule.td:9690, :9696 |
| R7 | Scalar `add`, `eqz`, `mov` (incl. to m regs), `movxm`, `padda/paddb/padds`: result visible at T+1. `mul`: T+2. | AIE2PGenSchedule.td:4449 (EQZ), 4794 (MOVXM), 5006 (MOV scl), 7581 (MUL d0 2), 7632/7644 (PADDB/PADDS), PADDA (`II_PADDA_pstm_nrm`), ADD (`II_ADD_add_r_ri`) all [d 1] |
| R8 | Slots: pops/fills either load slot (lda or ldb), conv loads lda only, vst st, vmac vec, add/eqz/mul alu, mov mv, padda lda / paddb ldb / padds st, jnz/movxm lng. jnz cannot share a bundle with alu or mv ops (lng uses both). lda+ldb+st+alu+mv+vec in one bundle is legal (16 bytes). | AIE2PGenInstrInfo.td class names (AIE2P_inst_<slot>_instr); probes work/probe/p1.s, p2.s, p3.s (assembler: "incorrect bundle" for `jnz; mov` and `jnz; add`) |
| R9 | jnz has 5 delay slots. | Peano asm of ref/g1.cc (work/probe/g1n.s: "Delay Slot 5..1" after jnz/ret); AIE2PInstrInfo.td:102 hasDelaySlot |
| R10 | bfp16 stream: per 16 tiles (1152 B) Peano issues fill, 8 pops, fill, 8 pops; i.e. fill and pop each load 64 B, a pop consumes 72 B; position register returns to its start after 8 pops. Pops of one stream may alternate between the A and B load units but never two ops on the same stream in one cycle (both write ptr/pos). | Peano asm of ref/g1.cc (work/probe/g1n.s, stream [p0, lf0, r24]); verified on HW (see LOG) |
| R11 | Accumulators: dm0..dm4 (2048 b = one 8x8 fp32 tile), halves cml i/cmh i (1024 b = 32 fp32 = 4 rows). Vector inputs ex0..ex11 (576 b). | AIE2PRegisterInfo.td eDM, eCML/eCMH, eEXe/eEXo |
| R12 | Rounding: crRnd = 12 (conv_even) before converting stores. | g1.ll `llvm.aie2p.set.ctrl.reg(i32 1, i32 12)`; g1n.s `mov crrnd, #12` |
| R13 | VMAC config register value 780 (0x30c) for bfp16 8x8x8 with B transposed, A tile first operand (A stream), B tile second. | g1n.s `mov r11, #780`, `vmac.f dm0, dm0, ex7, ex9, r11` with ex7 from the A stream (p0) and ex9 from B (p1) |
| R14 | conv load/store immediates: multiples of 64 in [-512, 448]. | probe p1.s (assembles #448, #-512) and operand class c10s_step64 |
| R15 | Load-unit resources: every lda op (pop, fill, conv, padda) uses AGUA__AGI_I at stage 0 and DM_ADA at stage 1 etc. at the same offsets, so one lda op per cycle never conflicts across cycles; ldb ops list no shared resources. | AIE2PGenSchedule.td:8535, 8541, 8544, 8580, 8863, 8902 |

Public technique (tnzr.org XDNA2 kernel write-up, as summarized in SPEC §3): 2x2 register blocking, two
accumulator chains time-sharing one accumulator register, software pipelining across blocks, C conversion
in load/store at block boundaries. Exact cycles in our schedule come only from R1-R15 above.

Derived rule D1 (time-sharing, from R1): chain issuing VMACs every P cycles at T, T+P, ... keeps its value in
its register only during [T+6, T+P+3] (P-2 cycles); with P = 4 two chains offset by 2 cycles fit in one register
(occupancies {2,3} and {0,1} mod 4).

## Derived schedule rules used by gen/gemm_gen.py (mode pipe), all from R1, R3, R5, R6, R7

Block of k1 k-steps starting at S, period P = 4*k1; VMAC(k, c) at S+4k+c, chain c = m1 + 2*n1. Blocks alternate the
register pair (R0, R1) = (dm0, dm1) / (dm2, dm3); chains {0,2} live in R0, {1,3} in R1 (D1).
- D2 (C-out, R1+R6): the last VMAC of chain c is at S+P-4+c, result visible at S+P+2+c. Chain 1's result in R1 must be
  read before chain 3's result lands (S+P+5), chain 0's before chain 2's (S+P+4): only 3 store cycles for chains 0 and 1
  -> chain 0's last VMAC writes dm4 instead. Stores (one st slot): S+P+{2: c0 lo (dm4), 3: c1 lo, 4: c1 hi, 5: c0 hi (dm4),
  6,7: c2, 8,9: c3}.
- D3 (C-in, R1+R5): next block's chain c first VMAC reads acc1 at S'+c+3 (S' = S+P). c0 from R0' loaded <= S'-4;
  c1 from R1' <= S'-3; c2 from R0' must land after c0's read (S'+3) and by S'+5 -> loads at exactly S'-3, S'-2;
  c3 from dm4 must land after c0's C-out reads (cml at S'+2, cmh at S'+5) and by S'+6 -> cml load in [S'-4, S'-1],
  cmh load at exactly S'-1. R0'/R1' are free once block S-P's stores have read them (loads >= S'-31 / S'-29).
- D4 (vector inputs, R1+R3): two sets ex0-3 / ex4-7 alternate by k parity; a pop for tile (k, j) must issue in
  [last read of tile (k-2, j) - 7, first use - 8].
- D5 (stream pointers, R3/R4/R7): per block per stream: padds (delta) then fill, 8 pops, fill, 8 pops, each op on its
  own cycle, ALAP in a modulo-P table; the block's last op precedes the next block's first op.
- D6 (exposed end, R1/R3/R5/R6/R7): after the loop, pad until every op issued in the body has completed:
  tail = max(body position + latency) - body length, latency pop 8, conv load 7, vmac 6, store 5, mul 2, other 1.
- D7 (alignment): loop label and asm end are 16-byte aligned with ONE nop bundle of the needed size (probe
  work/probe/p4.s: nop 2 B, nopx 4, nopxm 6, nopa;nopv 8, nopa;nopb;nopv 10, nopa;nopb;nops;nopv 12,
  nopa;nopb;nopx;nops;nopv 14, all six nops 16) before the prologue, and by enlarging the last tail nop bundle.
  Padding inside the timed region would shift in-flight results relative to later reads.

## G1 additions
| # | Rule | Source |
|---|------|--------|
| R16 | `vmul.f dmD, exS, exT, rC` (bfp16 EX x EX, no accumulator input): reads ex/r at T, dmD visible at T+6. | AIE2PGenSchedule.td:9383 `II_VMUL_f_vmul_bfp_vmul_bfp_core_EX_EX` [dst 6, s1 1, s2 1, acc 1]; InstrInfo:9705 |
| R17 | `vlda bmXXi, [p, #imm]` (512-bit quarter of dm i, f32 C load): visible at T+7; lda slot only. | AIE2PGenSchedule.td:8721 `II_VLDA_dmx_lda_bm_idx_imm` [dst 7, ptr 1]; no VLDB form with bm dst in InstrInfo |
| R18 | `vst bmXXi, [p, #imm]` (f32 C store): reads src at T, MemoryCycles 5. | AIE2PGenSchedule.td:9903 `II_VST_dmx_sts_bm_idx_imm` [src 1]; InstrInfo:11450 |
| R19 | `movs mX, pY` / `movs pY, mX` / `movs pY, rX` are legal (st slot); `movs rX, pY` and `mova rX, pY` are not. | probe work/probe/p5.s |
| R20 | bfp16 B operand must be [n0][k0] per block (op_transpose); aie_api has no non-transposed bfp16 mmul. | compile error, work/probe2/s1.cc |
| R21 | Stream restart (pos register = 0, then fill) does not discard bytes left in the fifo; every stream must end exactly empty (consume a multiple of 64 B), hence odd tile counts are padded to pairs. | HW: g1 sweep v1, 8 FAILs only for shapes mixing pair and single-tile streams (LOG.md); PASS after padding |
| R22 | A core tile has two input DMA channels: three separate L2->L1 loads into one core fail in air-to-aie. | aircc error in work/g1_t1 (LOG.md) |

## G2 additions (bf16 operands converted in the kernel)
| # | Rule | Source |
|---|------|--------|
| R23 | Functional-unit stages modelled by gen/g2.py (an op at T holds unit U at T+s): vlda.conv / vlda bm: AGUA__AGI_I@0, DM_ADA@1, DM_WM_L0_PORT@6; vldb x: QEY_WB_L0_PORT@6; vconv.fp32.bf16 (x->cm, mv slot): DM_WM_L0_PORT@1; vshuffle x: L_RM_PORT@0; vconv.bfp16ebs8.fp32 (st slot): CRRND_RS@1, QEY_WA_L0_PORT@3; vst.conv.bf16.fp32: CRRND_RS@0, DMX_WRS@1, DM_ADS@1; vst bm: DMX_WRS@1, DM_ADS@1. | AIE2PGenSchedule.td: II_VLDA_CONV_*_idx_imm (8535), II_VLDA_dmx_lda_bm_idx_imm (8721), II_VLDB_dmx_ldb_x_idx_imm, II_VCONV_fp32_bf16_mv_ups_xbf, II_VSHUFFLE_vec_shuffle_x, II_VCONV_bfp16ebs8_fp32, 9690, 9903 |
| R24 | Operand cycles: vldb x dst 7; vshuffle dst 2 (MV_Bypass), s1/s2 1 (MV_Bypass); vconv.fp32.bf16 dst 2 (NoBypass), src 1 (MV_Bypass); vconv.bfp16ebs8.fp32 dst 4, src 1, uses crRnd + crF2BMask; vmul.f bf16 Y x Y dst 6; vbcst.16/.32 dst 2; vst x / vst.conv bm src 1. vconv.bfp16ebs8.fp32 is an st-slot op whose source must be a 2048-bit accumulator (eDM). | same file, itineraries of those instructions; InstrInfo VCONV_bfp16ebs8_fp32 (st slot, ins eDM) |
| R25 | MV_Bypass forwarding is real for WAR as well: a vshuffle's result reaches a vconv.fp32.bf16 (MV_Bypass source) issued 1 cycle after it, so the next vshuffle into the same x register must issue no earlier than the reading vconv (latency 2 in the model is 1 for this pair, for RAW and WAR). | HW: 32x64x32 mm DIFF (256 elements, exactly the cml half of n1=0 B tiles) with the model's latency 2; extra WAR/WAW slack only on x10/x11 -> BITEQ, slack on q4/x8-9/ex0-7/dm0-3 -> DIFF; with shuffle latency 1 -> BITEQ (LOG.md G2) |
| R26 | paddb/padda immediates: [-512, 511] (multiples of 32 used); padds immediates are restricted further (multiples, small range). | assembler probes work/probe/p7.s |
| R27 | Numerics of aie_api's bf16 emulation (bfp16 mmul): A [m0][k0] block -> vlda.conv.fp32.bf16 (exact) -> vconv.bfp16ebs8.fp32 with crRnd = 12; B [k0][n0] block -> transpose (vshuffle modes 52/53 on the two 64 B halves) -> fp32 (reference: vmul.f by broadcast 1.0, cfg 60; ours: vconv.fp32.bf16, bit-equal on HW) -> vconv.bfp16ebs8.fp32; C fp32 accumulate in k order; FA matmul_a_b's [n0][k0] B: the two transposes cancel. | Peano output of mlir-air mm_aie2p.cc / attn_npu2.cc (work/g2probe); HW bit-equality (LOG.md) |

## G2.5 additions
| # | Rule | Source |
|---|------|--------|
| R28 | vmul.f (vector slot) writes an accumulator without the DM_WM_L0 load-port stage; a bf16 x 1.0 vmul fills a whole dm in one op (staging occupancy 1 cycle, port 0) where the two vlda.conv / vconv.fp32.bf16 halves need two DM_WM_L0 cycles. | AIE2PGenSchedule.td II_VMUL_f_vmul_bf_vmul_bf_core_Y_Y (no FU stages) vs R23 |
| R29 | Every in-kernel conversion through a load needs two DM_WM_L0 cycles (one per 1024-bit half), shared with C-in loads (2 per bf16 tile, 4 per f32 tile): with both halves landing in one cycle the port conflicts (the "split" path never beats 2 cycles/conversion). | R23 stages; simulator trials (LOG.md G2.5) |
| R30 | Time-shared accumulators (D1) need chain period 4, i.e. back-to-back VMACs inside a block; vmul conversions then only fit in the gap between blocks and their ex results must live for most of a block -> ex register exhaustion (template search found no schedule up to P = 80 for 64x64x64). | g3.py template search (LOG.md G2.5) |
| R31 | Measured: for [n0][k0] B (fa_ab 64x64x64) the vmul path ran slower on hardware (0.945-0.97 vs 0.936 us/call) although it simulates 66 cycles shorter; the generator keeps the port path there. | harness timing, LOG.md G2.5 |

## S2 additions (airgemm dataflow, measured)
| id | rule | source |
|---|------|--------|
| R32 | bf16 A/B at qkv: tn112 gseg3 overflows the 4096 KB memtile budget (4144 KB); use tn96 (gseg must divide gna=7) or tn48. | airgemm/gemm.py build error, LOG.md S2 |
| R33 | gseg 6 (tn112) and gseg 7 (tn96) hang (ERT_CMD_STATE_TIMEOUT) even without a kernel; keep gseg <= 3. | nok builds iso_a/iso_e, LOG.md S2 |
| R34 | sr = tm (one strip per tile) loses A double buffering: bf16 sr128 2746 us vs sr64 2210 us, with equal nok floors. | time1.out, LOG.md S2 |
| R35 | bfp16 fill/pop streams can run across blocks: per row pair one restart (r25 = 0) at an empty fifo; the stream must end 64 B aligned (144*K8*column pairs % 64 == 0). | sim3 fifo model, S2b hardware PASS |
| R36 | dm0..dm4 rotation (block u chain c -> dm (4u + c) mod 5) lets the next block's C loads overlap the current block: qkvb 64x32x96 sim 574 -> 449 cycles. Not loop-uniform unless blocks per body % 5 == 0. | g2.py sim, LOG.md S2b |
| R37 | airgemm DDR traffic: A is re-read N/(hn*tn) times, B once, C once; every bf16-A run measured sits at ~55-57 GB/s total, so bf16 A is DMA-bound once the kernel is >= ~85%. | time1-3.out, LOG.md S2b |
| R38 | airgemm at K = 8192 hangs (ERT_CMD_STATE_TIMEOUT) in every buildable config, also without a kernel and in bfp16; K = 4096 runs. | work/s2b t3.sh |
| R39 | f32 C accumulators: a 2x2-block tile occupies its dm for ~4 + 7 + 3*(K8-1) + 1 + 6 + 4 cycles for K8 VMACs; with 5 dm registers throughput <= 5*K8/lifetime (K8 = 4: ~67%, K8 = 8: ~95%). | sim3 qkvb/qkvq f32, LOG.md F32 |
| R40 | vlda bm + vst.conv.bf16.fp32 on the same quarter in one bundle is safe (store reads the old value, load lands at +7): 64 f32 -> bf16 per 8-bundle pass; verified on hardware incl. tails. | f32_helper_test.sh, LOG.md F32 |
| R41 | L1 data memory = 4 x 16 KB banks (0x70000/0x74000/0x78000/0x7C000). Measured: a load and a store to the same bank in one bundle stall 1 cycle; two loads (lda + ldb pops) to the same bank stall too (A,B in one bank: +27% per call). The simulator does not model banks: the generator avoids same-half C load/store bundles (cbank) and placement must keep A, B and each C half in separate banks. | work/bank harness, LOG.md BANK |
| R42 | Core program memory is 16 KB: one unrolled 64x64x112 f32 kernel is 9.6 KB, three do not fit; first/last variants must be looped (jnz over row pairs, ~2.3-2.8 KB each). | aiecc ld.lld overflow, LOG.md F32c |
| R43 | Fused bf16-in-place output inside a kernel must order each bf16 store after the f32 load of the bytes it overwrites (store of element i lands on f32 element i/2): the m1 = 1 half cannot be stored in-block (its target is a not-yet-loaded m1 = 0 block) and is converted after the blocks. | sim3 last mode, LOG.md F32c |

## SM additions (softmax generator gen/sm_gen.py, SPEC_SM.md)
| # | Rule | Source |
|---|------|--------|
| R44 | Every timing number of sm_gen comes from the def's itinerary, read by gen/itin.py at generation time: operand cycles (read T+u-1, def visible T+d), bypass classes, functional-unit stages (SimpleCycle advances 1, PrefixCycle 0, EmptyCycles n; AvoidPartWordStore ignored), MemoryCycles, slot = the def's AIE2P_inst_<slot> base class. Defs used: VLDB_dmx_ldb_x_pstm_nrm_imm, VLDA_CONV_fp32_bf16_dmx_lda_ups_bf_pstm_nrm_imm, VMAC_f_vmac_bf_vmul_bf_core_Y_Y, VMUL_f_vmul_bf_vmul_bf_core_Y_Y, VEXP2, VCONV_bfp16ebs8_fp32, VST_PUSH_576, VST_FLUSH_512_normal_flush, VMAC/VMUL_f_vmac_bfp_vmul_bfp_core_EX_EX, VST_dmx_sts_bm/x_pstm_nrm_imm, VMAX_LT_bf16, VBCST_16, MOVXM. | amd/AIE2PGenInstrInfo.td (let Itinerary before each def), amd/AIE2PGenSchedule.td (InstrItinData lines printed by `python3 gen/itin.py DEF`) |
| R45 | Scheduler rules: RAW read >= visible; WAW strictly later; WAR new value visible strictly after the last read of the old one, +1 cycle if the def has MV_Bypass / VEC_Bypass (R25: forwarding can make it visible a cycle early); one op per slot per cycle (lng = alu + mv); no functional unit at the same cycle twice. | R44 + RULES header convention + R25 |
| R46 | Forms (Peano asm of our probe work/smprobe/p1.cc): bf16 x bf16 -> f32, 64 lanes elementwise = `vmul.f dm, y, y, r` / `vmac.f dm, dm, y, y, r` with r = 828; `vexp2 w, bm` (16 f32 -> 16 bf16); `vconv.bfp16ebs8.fp32 ex, dm` then `vst.push.576 ex, [p2, sf, r26]` + `vst.flush.512 [p2, sf, r26]` per tile, r26 = 0 at stream start; `vmax_lt.bf16 x, r16, x, x` (writes r16). y_i = (x_2i, x_2i+1), ex_i = x_i + e_i, dm = cml:cmh, cml = bmll:bmlh. | p1.s; aie_api detail/aie2p/array_helpers.hpp:348-351 (push = fifo_st_push + fifo_st_flush); amd/AIE2PRegisterInfo.td:437-470, 642-653, 820-826 |
| R47 | Row sums by the bfp16 matmul: `vmac.f RS, RS, A_m1, P, 780` (R13) with A_m1 = bfp16 tile whose row m1 is 1.0: RS[m1][n] += sum_k P[n][k]; both m1 of one mi share one accumulator (rows 0, 1 = lanes 0-15, stored with one `vst bmll`). | R13 + simulator + HW (R50) |
| R48 | Store-port budget of a 4-cycle tile: vconv.bfp16 (st slot), push and flush hold DMX_WRS at +2, vst at +1: push at s+23 (mod 3), flush s+24 (mod 0), vconv s+17 (mod 1), the once-per-mi rsb store at mod 2. With push/flush at mod 2/3 the store collides (sim: 319 -> 300 cycles after the move). | R44 stages of VST_PUSH_576 / VST_FLUSH_512 / VST_dmx_sts_bm |
| R49 | S loads use vldb (only QEY_WB_L0_PORT@6); vlda x holds QEY_WA_L0_PORT@6, which vconv.bfp16ebs8 holds @3. One S load per cycle (R41 bank). | R44 stages |
| R50 | HW (fa/e2e/sm_k1.py, one core): generated fa2_sm_nd vs Peano on fresh / carried / diagonal blocks: P bytes identical (0 of 4608 differ), up and r identical, sp within the vexp2 error of both (ALL PASS); per call 725 vs 1372 cycles (in-kernel loop of 201 vs 1 calls). | sm_k1.py output (LOG.md SM) |
| R51 | Zero-overhead loop: `movxm ls, #start`, `movxm le, #last_bundle`, `movxm lc, #n` (n = iterations); start 16-B aligned, body a multiple of 16 B ending in a 16-byte bundle (pad = one nop bundle at the asm start, grown bundles = free slots filled with nopa/nopb/nops/nopx/nopm/nopv). | Peano asm of our fa2_sm_nd (work/smprobe/sm_nd.s: `movxm ls/le`, `add.nc lc`, explicit nop slots in the first / last loop bundles); lc = iterations from its two loops (2 iterations with lc 2; 1 + peeled with lc 1); HW: sm_k1.py PASS, bytes identical to the unrolled version |
| R52 | A flat schedule whose windows of `per` cycles repeat textually is emitted as prologue + body x n + epilogue (loopify); identical to the simulated flat schedule by construction. | gen/sm_gen.py loopify |
| R53 | vshuffle d, s1, s2, r(mode): modes T<E>_<R>x<C>[_lo/_hi] (Peano aie2p_enums.h numbers): (s1:s2) as an R x C matrix of E-bit elements, transposed, lo / hi 512 bits; unsuffixed modes take s1 only and transpose every R x C block. dst 2, MV_Bypass (WAR margin R45). | HW table of modes 0-55 (fa/e2e/shfprobe/shf_hw.txt), gen/shuffle.py: 53 named modes match |
| R54 | Memory store -> load through L1 inside one asm: the generator keeps >= 6 cycles (store MemoryCycles 5); resc scratch: 11 cycles. | R44 MemoryCycles; resc_ops check |
| R55 | Configure cost grows with core program size: +2064 B never-called code per core = +0.085 ms per call (1 and 2 runs per configure alike) -> code size is a cost (loops over unrolling). | fa/e2e/padexp/r12.log (PASS) |
| R56 | Every implicit register write must be declared: vmax_lt writes r16 (its `cmp` operand); missing it from the clobbers hung the core (the caller kept a live value in r16). | HW: sm_k1.py ERT_CMD_STATE_TIMEOUT before, ALL PASS after (LOG.md) |
| R57 | vconv.bf16.fp32 x, cm (st slot, dst 2, crRnd) and vmov bm, x (mv slot, dst 2) move data between x and accumulators; vldb x [p, #imm] / vst x [p, #imm] / vst.conv [p, #imm] indexed forms (c10s_step64). | R44 itineraries (II_VCONV_bf16_fp32_mv_x_srs_bf, II_VMOV_alu_mv_mv_x, ...) |
| R58 | A plain x load and a FIFO pop of the same load slot one cycle apart collide on the write port: vlda / vldb x hold QEY_WA / QEY_WB_L0_PORT at +6 (II_VLDA/VLDB_dmx_..._x_*), vlda / vldb.pop.576 at +7 (II_VLDA/VLDB_POP_576_*). Measured: the fused QK + max-sweep gemm (gemm_gen --smax) without this rule computed wrong S on hardware (sim.py does not model ports); with "no plain load one cycle after a pop of its slot" S and mt are exact (fa/e2e fa2_k1.py gzs). | AIE2PGenSchedule.td stages; k1zs test |
| R59 | Load / store / pointer-add immediates of the forms [p, #imm], [p], #imm and padda / paddb #imm are [-512, 511] bytes on this assembler (llvm-aie clang, probed), although the .td operand class reads c10s_step64. | /tmp imm probe 12-22 |
| R60 | Cascade: `vmov mcd, x` (st slot, QEY_RS_L0_PORT@0) and `vmov x, scd` (lda slot, dst @7) move one 512-bit vector each, one per cycle -> 64 B/cycle per link, 8 KB = 128 cycles. Generated cput/cget: 135/140 cycles (sim). HW (12-23 trace, dummy-kernel FA, x3...dumclo): put of 8 KB + AIR up/sp loops 184 cycles exec (C version 264-272). The link has no buffering beyond the pipeline: a put stalls (CASCADE_STALL) until the neighbour reads. | gen/itin.py VMOV_st_mv_mcd_x / VMOV_lda_mv_scd_x; fa/e2e/trd3r_x3genbfkvbfqapkckdumc |

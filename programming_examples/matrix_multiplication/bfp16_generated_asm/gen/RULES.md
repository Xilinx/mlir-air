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
| R7 | Scalar `add`, `eqz`, `mov` (incl. to m regs), `movxm`, `padda/paddb/padds`: result visible at T+1. `mul`: T+2. | AIE2PGenSchedule.td:4449 (EQZ), 4794 (MOVXM), 5006 (MOV scl), 7581 (MUL d0 2), 7632/7644 (PADDB/PADDS), PADDA (`II_PADDA_pstm_nrm`), ADD (`II_ADD_add_r_ri`) all [d 1] |
| R8 | Slots: pops/fills either load slot (lda or ldb), vst st, vmac vec, add/eqz/mul alu, mov mv, padda lda / paddb ldb / padds st, jnz/movxm lng. jnz cannot share a bundle with alu or mv ops (lng uses both). lda+ldb+st+alu+mv+vec in one bundle is legal (16 bytes). | AIE2PGenInstrInfo.td class names (AIE2P_inst_<slot>_instr); probes work/probe/p1.s, p2.s, p3.s (assembler: "incorrect bundle" for `jnz; mov` and `jnz; add`) |
| R9 | jnz has 5 delay slots. | Peano asm of ref/g1.cc (work/probe/g1n.s: "Delay Slot 5..1" after jnz/ret); AIE2PInstrInfo.td:102 hasDelaySlot |
| R10 | bfp16 stream: per 16 tiles (1152 B) Peano issues fill, 8 pops, fill, 8 pops; i.e. fill and pop each load 64 B, a pop consumes 72 B; position register returns to its start after 8 pops. Pops of one stream may alternate between the A and B load units but never two ops on the same stream in one cycle (both write ptr/pos). | Peano asm of ref/g1.cc (work/probe/g1n.s, stream [p0, lf0, r24]); verified on HW (see LOG) |
| R11 | Accumulators: dm0..dm4 (2048 b = one 8x8 fp32 tile), halves cml i/cmh i (1024 b = 32 fp32 = 4 rows). Vector inputs ex0..ex11 (576 b). | AIE2PRegisterInfo.td eDM, eCML/eCMH, eEXe/eEXo |
| R13 | VMAC config register value 780 (0x30c) for bfp16 8x8x8 with B transposed, A tile first operand (A stream), B tile second. | g1n.s `mov r11, #780`, `vmac.f dm0, dm0, ex7, ex9, r11` with ex7 from the A stream (p0) and ex9 from B (p1) |
| R14 | conv load/store immediates: multiples of 64 in [-512, 448]. | probe p1.s (assembles #448, #-512) and operand class c10s_step64 |
| R15 | Load-unit resources: every lda op (pop, fill, conv, padda) uses AGUA__AGI_I at stage 0 and DM_ADA at stage 1 etc. at the same offsets, so one lda op per cycle never conflicts across cycles; ldb ops list no shared resources. | AIE2PGenSchedule.td:8535, 8541, 8544, 8580, 8863, 8902 |
| R17 | `vlda bmXXi, [p, #imm]` (512-bit quarter of dm i, f32 C load): visible at T+7; lda slot only. | AIE2PGenSchedule.td:8721 `II_VLDA_dmx_lda_bm_idx_imm` [dst 7, ptr 1]; no VLDB form with bm dst in InstrInfo |
| R18 | `vst bmXXi, [p, #imm]` (f32 C store): reads src at T, MemoryCycles 5. | AIE2PGenSchedule.td:9903 `II_VST_dmx_sts_bm_idx_imm` [src 1]; InstrInfo:11450 |
| R19 | `movs mX, pY` / `movs pY, mX` / `movs pY, rX` are legal (st slot); `movs rX, pY` and `mova rX, pY` are not. | probe work/probe/p5.s |
| R20 | bfp16 B operand must be [n0][k0] per block (op_transpose); aie_api has no non-transposed bfp16 mmul. | compile error, work/probe2/s1.cc |
| R21 | Stream restart (pos register = 0, then fill) does not discard bytes left in the fifo; every stream must end exactly empty (consume a multiple of 64 B), hence odd tile counts are padded to pairs. | HW: g1 sweep v1, 8 FAILs only for shapes mixing pair and single-tile streams (LOG.md); PASS after padding |
| R23 | Functional-unit stages modelled by gen/g2.py (an op at T holds unit U at T+s): vlda bm: AGUA__AGI_I@0, DM_ADA@1, DM_WM_L0_PORT@6; vst bm: DMX_WRS@1, DM_ADS@1. | AIE2PGenSchedule.td: II_VLDA_dmx_lda_bm_idx_imm (8721), 9903 |
| R26 | paddb/padda immediates: [-512, 511] (multiples of 32 used); padds immediates are restricted further (multiples, small range). | assembler probes work/probe/p7.s |
| R35 | bfp16 fill/pop streams can run across blocks: per row pair one restart (r25 = 0) at an empty fifo; the stream must end 64 B aligned (144*K8*column pairs % 64 == 0). | sim3 fifo model, S2b hardware PASS |
| R36 | dm0..dm4 rotation (block u chain c -> dm (4u + c) mod 5) lets the next block's C loads overlap the current block: qkvb 64x32x96 sim 574 -> 449 cycles. Not loop-uniform unless blocks per body % 5 == 0. | g2.py sim, LOG.md S2b |
| R39 | f32 C accumulators: a 2x2-block tile occupies its dm for ~4 + 7 + 3*(K8-1) + 1 + 6 + 4 cycles for K8 VMACs; with 5 dm registers throughput <= 5*K8/lifetime (K8 = 4: ~67%, K8 = 8: ~95%). | sim3 qkvb/qkvq f32, LOG.md F32 |
| R41 | L1 data memory = 4 x 16 KB banks (0x70000/0x74000/0x78000/0x7C000). Measured: a load and a store to the same bank in one bundle stall 1 cycle; two loads (lda + ldb pops) to the same bank stall too (A,B in one bank: +27% per call). The simulator does not model banks: the generator avoids same-half C load/store bundles (cbank) and placement must keep A, B and each C half in separate banks. | work/bank harness, LOG.md BANK |
| R42 | Core program memory is 16 KB: one unrolled 64x64x112 f32 kernel is 9.6 KB. | aiecc ld.lld overflow, LOG.md F32c |

Public technique (tnzr.org XDNA2 kernel write-up, as summarized in SPEC §3): 2x2 register blocking, two
accumulator chains time-sharing one accumulator register, software pipelining across blocks, C conversion
in load/store at block boundaries. Exact cycles in our schedule come only from R1-R15 above.

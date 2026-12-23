// fa2.cc (appended to attn_var.cc by fa_e2e.py for "gen" variants): flash-attention block kernels around the
// clean-room generator's bfp16 gemm_stripe (cleanroom/work/k_fa448/kernel.ll: C[64][64] += A[64][64] B[64][64]^T,
// m2 4 n2 4 k1 8, C bf16 in halves c0 / c1 = c0 + 2048). All loops are fully unrolled so Peano overlaps the
// independent tiles (a rolled AIE-API conversion loop runs ~12 cycles / tile, unrolled ~2).
//
// Layouts (one core: 64 query rows x 64 keys x d 64):
//   Q (L1 bf16, from the memtile)  [qb 8][kb 8][8][8]   (8x8 tiles row-major inside, row-block major)
//   K, V (L1 bf16, memtile)        [db 8][kb 8][8][8]   (tile (key block kb, d block db) at db*512 + kb*64)
//   A operand slot (mi, k, m1) at ((mi*8 + k)*2 + m1)*72 B holds query row block qb = m1*4 + mi, so the gemm's
//   C (half m1, block mi, column tile cb) lands at (m1*4 + mi)*512 + cb*64 = qb*512 + cb*64: S and O are
//   [qb 8][cb 8][8][8].
//   B for S = Q K^T: slot (ni, k = d block, n1) holds key block ni*2 + n1 (K tile as is).
//   B for O += P V: slot (ni, k = key block, n1) holds d block ni*2 + n1 (V tile transposed).
#define FA2_CC
#include <aie_api/aie.hpp>
#include <stdint.h>
// FA2_L2 (FA_X2L2): Q is pre-scaled by log2e at its bfp16 conversion, so the scores are in log2 units: softmax is
// exp2(S - u) with no per-element multiply, and the merge's exp is fa2_exp_d (no log2e)
#define FA2_LOG2E 1.0f
#define ND_UNROLL 4  // fully unrolled (8) gave NaN rows (12-20, not root-caused); 2 / 4 tested
#define DIAG_PU 1
extern "C" void fa2_gemm_impl(void *a, void *b, void *c);
extern "C" void fa2_gemm_impl_z(void *a, void *b, void *c);  // C = A B^T (cleanroom gemm_gen --cz, work/k_fa448z)  // gemm_stripe(a, b, c, 0, 0, 2048, 4, 4, 8), fa2_gemm.ll

namespace fa2 {
using V64 = aie::vector<bfloat16, 64>;
using V32 = aie::vector<bfloat16, 32>;
using V16 = aie::vector<bfloat16, 16>;
// one 64x64 bfp16 operand = 64 tiles x 72 B (sizeof(bfp16ebs8) is not the per-value size: size in bytes)
alignas(64) static uint8_t qa_[64 * 72];  // Q as A (this round)
alignas(64) static uint8_t ka_[64 * 72];  // K as B, then P as A (K is dead once S is computed)
static bfp16ebs8 *const qa = (bfp16ebs8 *)qa_;
static bfp16ebs8 *const ka = (bfp16ebs8 *)ka_;
alignas(64) static bfloat16 rep[64 * 8 + 32];  // a per-row vector replicated over its row's 8 lanes (+ FA2_LZA flag)

static inline void gemm(void *a, void *b, void *c) {
  fa2_gemm_impl(a, b, c);
}

static inline bfloat16 lowest() {
  uint16_t u = 0xff7f;
  return *(bfloat16 *)&u;
}

// rep[r*8 + l] = v[r] for 64 rows: row block qb's 8x8 tile of row factors is rep + qb*64.
static inline void replicate(const bfloat16 *v) {
#pragma clang loop unroll(full)
  for (int rh = 0; rh < 2; rh++) {
    V32 uv = aie::load_v<32>(v + rh * 32);
    auto z1 = aie::interleave_zip(uv, uv, 1);
    auto z2a = aie::interleave_zip(z1.first, z1.first, 2);
    auto z2b = aie::interleave_zip(z1.second, z1.second, 2);
    auto z3a = aie::interleave_zip(z2a.first, z2a.first, 4);
    auto z3b = aie::interleave_zip(z2a.second, z2a.second, 4);
    auto z3c = aie::interleave_zip(z2b.first, z2b.first, 4);
    auto z3d = aie::interleave_zip(z2b.second, z2b.second, 4);
    bfloat16 *t = rep + rh * 256;
    aie::store_v(t + 0, z3a.first);
    aie::store_v(t + 32, z3a.second);
    aie::store_v(t + 64, z3b.first);
    aie::store_v(t + 96, z3b.second);
    aie::store_v(t + 128, z3c.first);
    aie::store_v(t + 160, z3c.second);
    aie::store_v(t + 192, z3d.first);
    aie::store_v(t + 224, z3d.second);
  }
}

static inline V64 exp2_scaled(V64 d) {  // exp(d / sqrt(dk)) as 2^(d * log2e), 16 lanes per vexp2
  V16 l2 = aie::broadcast<bfloat16, 16>((bfloat16)FA2_LOG2E);
  V16 e0 = aie::exp2<bfloat16>(aie::mul(d.extract<16>(0), l2).to_vector<float>());
  V16 e1 = aie::exp2<bfloat16>(aie::mul(d.extract<16>(1), l2).to_vector<float>());
  V16 e2 = aie::exp2<bfloat16>(aie::mul(d.extract<16>(2), l2).to_vector<float>());
  V16 e3 = aie::exp2<bfloat16>(aie::mul(d.extract<16>(3), l2).to_vector<float>());
  return aie::concat(aie::concat(e0, e1), aie::concat(e2, e3));
}

// 8 row sums of an [8 rows][8 lanes] fp32 tile (two [4][8] halves, as softmax_v2)
static inline aie::vector<float, 8> row_sums(aie::vector<float, 64> v) {
  aie::vector<float, 4> rs[2];
#pragma clang loop unroll(full)
  for (int h = 0; h < 2; h++) {
    aie::vector<float, 32> t = aie::transpose(v.extract<32>(h), 4, 8);
    aie::vector<float, 16> a = aie::add(t.extract<16>(0), t.extract<16>(1));
    aie::vector<float, 8> b = aie::add(a.extract<8>(0), a.extract<8>(1));
    rs[h] = aie::add(b.extract<4>(0), b.extract<4>(1));
  }
  return aie::concat(rs[0], rs[1]);
}
// Lazy rescale (FA_X2 lazy, -DFA2_LAZY): a row's reference max moves only when the block's max exceeds it by more
// than 2^LAZY_T in exp; otherwise r = 1 exactly and the row's O needs no rescale. chg[qb] = an 8-row block moved.
alignas(64) static uint8_t chg[8];
#define LAZY_T 8
static inline void lazy_ur(bfloat16 *__restrict up, const bfloat16 *__restrict mx, bfloat16 *__restrict r) {
  // compares in f32 vectors (bf16 16-lane compare / select hit a Peano lane bug, rows 2 and 6 of 8)
  using F16 = aie::vector<float, 16>;
  V16 l2 = aie::broadcast<bfloat16, 16>((bfloat16)FA2_LOG2E);
  V16 lo16 = aie::broadcast<bfloat16, 16>(lowest());
  F16 th = aie::broadcast<float, 16>((float)(LAZY_T / FA2_LOG2E));
  F16 onef = aie::broadcast<float, 16>(1.0f);
#pragma clang loop unroll(full)
  for (int i = 0; i < 64; i += 16) {
    V16 o = aie::load_v<16>(up + i), m = aie::load_v<16>(mx + i);
    F16 of = aie::accum<accfloat, 16>(o).template to_vector<float>();
    F16 mf = aie::accum<accfloat, 16>(m).template to_vector<float>();
    auto mv = aie::gt(mf, aie::add(of, th));  // rows whose reference moves
    F16 uf = aie::select(of, mf, mv);
    V16 u = aie::accum<accfloat, 16>(uf).template to_vector<bfloat16>();
    V16 d = aie::max(aie::sub(o, u), lo16);
    F16 e = aie::accum<accfloat, 16>(aie::exp2<bfloat16>(aie::mul(d, l2).template to_vector<float>())).template to_vector<float>();
    aie::store_v(r + i, aie::accum<accfloat, 16>(aie::select(onef, e, mv)).template to_vector<bfloat16>());
    aie::store_v(up + i, u);
    uint32_t bits = mv.to_uint32();
    chg[i / 8] = (bits & 0xff) != 0;
    chg[i / 8 + 1] = (bits & 0xff00) != 0;
  }
}
}  // namespace fa2

extern "C" {

// Online softmax of one score block S [qb][cb] (causal-masked when q_block == kv_block):
// u_new = max(up, rowmax(S)); r = exp(up - u_new); P = exp(S - u_new) -> ka as the A operand (bfp16);
// sp = sp * r + rowsum(P); up = u_new. r is returned for the rescale of O.
void fa2_sm_nd(bfloat16 *__restrict s, bfloat16 *__restrict up, bfloat16 *__restrict sp, bfloat16 *__restrict r);
// diagonal block: mask in place (tiles above the diagonal -> lowest, the diagonal tiles: key col > row -> lowest),
// then the unmasked softmax (exp2(lowest - u) = 0)
void fa2_sm(bfloat16 *__restrict s, bfloat16 *__restrict up, bfloat16 *__restrict sp, bfloat16 *__restrict r,
            int q_block, int kv_block) {
  if (q_block == kv_block) {
    alignas(aie::vector_decl_align) static const int16 cmr_t[64] = {
        0,  1,  2,  3,  4,  5,  6, 7, -1, 0,  1,  2,  3,  4,  5,  6,  -2, -1, 0,  1,  2,  3,  4, 5, -3, -2, -1, 0,  1,  2,  3,  4,
        -4, -3, -2, -1, 0,  1,  2, 3, -5, -4, -3, -2, -1, 0,  1,  2, -6, -5, -4, -3, -2, -1, 0, 1, -7, -6, -5, -4, -3, -2, -1, 0};
    const auto above = aie::gt(aie::load_v<64>(cmr_t), (int16)0);
    const fa2::V64 low = aie::broadcast<bfloat16, 64>(fa2::lowest());
    for (int qb = 0; qb < 8; qb++) {
      bfloat16 *t = s + (qb * 8 + qb) * 64;
      aie::store_v(t, aie::select(aie::load_v<64>(t), low, above));
      for (int cb = qb + 1; cb < 8; cb++)
        aie::store_v(s + (qb * 8 + cb) * 64, low);
    }
  }
  fa2_sm_nd(s, up, sp, r);
}
// FA2_SMA: the two sweeps are generated asm (cleanroom/gen/sm_gen.py, SPEC_SM.md, fa2_sm.ll): fa2_smax_asm = per row
// block the elementwise max over its 8 tiles; fa2_smp_asm = P = exp2(S - u) pushed as the bfp16 A operand into ka
// plus the row sums of that bfp16 P (rsb[mi][m1][8], query block m1*4+mi).
// the per-row steps are generated too (glue A after the max sweep, glue B after the P sweep):
//   fa2_smax_asm: mt = elementwise max tiles, mx = row max, u = max(up, mx) -> up, r = exp2(up - u) -> r and the r
//                 copy behind the constants, rep[qb][row*8 + l] = -u
//   fa2_smp_asm:  P -> ka (bfp16 A operand), row sums of P, sp = bf16(rowsum + sp * r)
extern "C" void fa2_smax_asm(bfloat16 *s, bfloat16 *mt_st, bfloat16 *mt_ld, bfloat16 *up, bfloat16 *r, bfloat16 *rep,
                             bfloat16 *rcopy);
extern "C" void fa2_glue_asm(bfloat16 *s, bfloat16 *mt_st, bfloat16 *mt_ld, bfloat16 *up, bfloat16 *r, bfloat16 *rep,
                             bfloat16 *rcopy);
extern "C" void fa2_smp_asm(bfloat16 *s0, bfloat16 *s1, void *ka, bfloat16 *n0, bfloat16 *n1, float *rsb,
                            bfloat16 *cst, bfloat16 *sp);
namespace fa2 {
alignas(64) static bfloat16 sm_mt[512];
alignas(64) static float sm_rsb[64];
// [0, 128): ones-row matrices of the row-sum vmac (tile m1 has row m1 = 1.0, bf16 0x3f80); [128, 192): r copy
alignas(64) static uint16_t sm_cst_u[192] = {
    0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0};
}  // namespace fa2
void fa2_sm_nd(bfloat16 *__restrict s, bfloat16 *__restrict up, bfloat16 *__restrict sp, bfloat16 *__restrict r) {
  bfloat16 *cst = (bfloat16 *)fa2::sm_cst_u;
  fa2_smax_asm(s, fa2::sm_mt, fa2::sm_mt, up, r, fa2::rep, cst + 128);
  fa2_smp_asm(s, s + 2048, fa2::ka_, fa2::rep, fa2::rep + 256, fa2::sm_rsb, cst, sp);
}

// r = exp2(up - u) (log2 units, FA2_L2's replacement for exp_up_minus_u in the cascade merge)
void fa2_exp_d(bfloat16 *__restrict up, bfloat16 *__restrict u, bfloat16 *__restrict r) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  fa2::V16 lo16 = aie::broadcast<bfloat16, 16>(fa2::lowest());
#pragma clang loop unroll(full)
  for (int i = 0; i < 64; i += 16) {
    fa2::V16 d = aie::max(aie::sub(aie::load_v<16>(up + i), aie::load_v<16>(u + i)), lo16);
    aie::store_v(r + i, aie::exp2<bfloat16>(aie::accum<accfloat, 16>(d).template to_vector<float>()));
  }
}

// FA_X3PA: the final O block (bf16 [qb][cb] 8x8 tiles) -> the AIR GEMM's packed bfp16 A operand (4608 B), slot
// (mi, k1, m1) = rows (mi * 2 + m1) * 8 .. + 8, columns k1 * 8 .. + 8 (airgemm run.py pack_a, tm = sr = 64), RNE as
// pack_attn's pack_a16
void fa2_pk(bfloat16 *__restrict g, bfloat16 *__restrict out) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  aie::block_vector_output_buffer_stream<bfp16ebs8, 64> o((bfp16ebs8 *)out);
#pragma clang loop unroll(disable)
  for (int mi = 0; mi < 4; mi++)
#pragma clang loop unroll(full)
    for (int k = 0; k < 8; k++)
#pragma clang loop unroll(full)
      for (int m1 = 0; m1 < 2; m1++)
        o.push(aie::accum<accfloat, 64>(aie::load_v<64>(g + ((mi * 2 + m1) * 8 + k) * 64))
                   .template to_vector<bfp16ebs8>());
}

// Cascade transfer of one 64x64 bf16 tile (8 KB = 128 x 512 bit), unrolled: AIR lowers a cascade put / get of a
// buffer as a 32-lane loop at ~9 cycles per vector (~1100 ticks per tile, the no-input floor of attn_il3, 12-20)
void fa2_casc_put(bfloat16 *__restrict t) {  // 8 loads in flight, then 8 cascade writes (one register: 7 cycles each)
  const v16int32 *__restrict p = (const v16int32 *)t;
  for (int i = 0; i < 16; i++) {
    v16int32 a0 = p[0], a1 = p[1], a2 = p[2], a3 = p[3], a4 = p[4], a5 = p[5], a6 = p[6], a7 = p[7];
    p += 8;
    put_mcd(a0, 1); put_mcd(a1, 1); put_mcd(a2, 1); put_mcd(a3, 1);
    put_mcd(a4, 1); put_mcd(a5, 1); put_mcd(a6, 1); put_mcd(a7, 1);
  }
}
void fa2_casc_get(bfloat16 *__restrict t) {
  v16int32 *__restrict p = (v16int32 *)t;
  for (int i = 0; i < 16; i++) {
    v16int32 a0 = get_scd_v16int32(1), a1 = get_scd_v16int32(1), a2 = get_scd_v16int32(1), a3 = get_scd_v16int32(1);
    v16int32 a4 = get_scd_v16int32(1), a5 = get_scd_v16int32(1), a6 = get_scd_v16int32(1), a7 = get_scd_v16int32(1);
    p[0] = a0; p[1] = a1; p[2] = a2; p[3] = a3; p[4] = a4; p[5] = a5; p[6] = a6; p[7] = a7;
    p += 8;
  }
}

// S = Q K^T with Q packed as A (FA_X2BQ: from the producer, scaled by log2e) and K packed as B
void fa2_qkbq(bfloat16 *__restrict q, bfloat16 *__restrict k, bfloat16 *__restrict s) {
  fa2_gemm_impl_z(q, k, s);
}

// FA2_RSA: the O rescale is generated asm (cleanroom/gen/sm_gen.py resc_ops): O[row] *= r[row] in place
extern "C" void fa2_resc_asm(bfloat16 *ld, bfloat16 *st, bfloat16 *r, bfloat16 *scratch);
#define FA2_RESC_SCRATCH fa2::sm_mt
// O = O * r + P V with V^T packed as B
void fa2_pvb(bfloat16 *__restrict v, bfloat16 *__restrict r, bfloat16 *__restrict gp) {
  if (*(volatile uint32_t *)(fa2::rep + 512))
    fa2_resc_asm(gp, gp, r, FA2_RESC_SCRATCH);
  fa2::gemm(fa2::ka, v, gp);
}

// cascade merge in the [qb][cb] layout: gc = gc * rc + gp * rl (one fp32 accumulation)
extern "C" void fa2_merge_asm(bfloat16 *ld, bfloat16 *st, bfloat16 *fc, bfloat16 *scratch, bfloat16 *op, bfloat16 *fl);
void fa2_merge(bfloat16 *__restrict rc, bfloat16 *__restrict gc, bfloat16 *__restrict rl, bfloat16 *__restrict gp) {
  alignas(64) static bfloat16 mga_s[512];
  fa2_merge_asm(gc, gc, rc, mga_s, gp, rl);
}
void fa2_merge_div(bfloat16 *__restrict rc, bfloat16 *__restrict gc, bfloat16 *__restrict rl, bfloat16 *__restrict gp,
                   bfloat16 *__restrict sp) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  alignas(64) bfloat16 fc[64], fl[64];
#pragma clang loop unroll(full)
  for (int i = 0; i < 64; i += 32) {
    fa2::V32 inv = aie::inv(aie::load_v<32>(sp + i));
    aie::store_v(fc + i, aie::mul(aie::load_v<32>(rc + i), inv).template to_vector<bfloat16>());
    aie::store_v(fl + i, aie::mul(aie::load_v<32>(rl + i), inv).template to_vector<bfloat16>());
  }
  fa2_merge(fc, gc, fl, gp);
}


}

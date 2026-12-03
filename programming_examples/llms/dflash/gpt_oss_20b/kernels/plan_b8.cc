// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// The MoE planner for 8 token rows: the router logits, each row's top 4 of
// the 32 experts scored by a softmax over those 4, and the plan of the union
// of the rows' experts as turns of 4 slots. It also turns the normed rows into
// the bfp16 tiles the array takes.
//
// Step j: bf16 x piece [8 column tiles][8 rows][8] (columns 64 j ..), then
//   router block [8 column tiles][4 expert tiles][8 columns][8 experts]
// lg: f32 [4 expert tiles][8 rows][8 experts]
// Plan (int32 words): 0 turns, 1 experts in the union, 8.. 8 + 32 the slots'
//   expert ids (+ ebase), -1 for an empty slot; from word 40 the scores f32
//   [slot][8 rows], 0 where a row did not pick the slot's expert.

#include "b8_common.h"

namespace {

using namespace b8;
using OS = aie::block_vector_output_buffer_stream<bfp16ebs8, 64>;

constexpr int NE = 32, TOPK = 4, ROWS = 8;
constexpr int IDS = 8, SCORES = 40, PLAN_WORDS = SCORES + NE * ROWS;
constexpr int BLK = 72;

// 2^(-j / 256) in Q27, j = 0 .. 256
constexpr int32_t EXP2_Q27[257] = {
    134217728, 133854811, 133492875, 133131918, 132771936, 132412929, 132054891,
    131697822, 131341719, 130986578, 130632398, 130279175, 129926908, 129575593,
    129225227, 128875810, 128527337, 128179806, 127833215, 127487561, 127142842,
    126799055, 126456197, 126114267, 125773261, 125433177, 125094013, 124755766,
    124418433, 124082012, 123746502, 123411898, 123078199, 122745403, 122413506,
    122082507, 121752403, 121423191, 121094869, 120767436, 120440887, 120115222,
    119790437, 119466530, 119143500, 118821342, 118500056, 118179638, 117860087,
    117541400, 117223575, 116906609, 116590500, 116275246, 115960844, 115647293,
    115334589, 115022730, 114711715, 114401541, 114092206, 113783707, 113476042,
    113169210, 112863206, 112558031, 112253680, 111950152, 111647445, 111345557,
    111044485, 110744227, 110444781, 110146144, 109848315, 109551291, 109255071,
    108959651, 108665030, 108371206, 108078177, 107785939, 107494492, 107203833,
    106913960, 106624871, 106336563, 106049035, 105762284, 105476309, 105191107,
    104906676, 104623014, 104340120, 104057990, 103776623, 103496017, 103216169,
    102937078, 102658742, 102381159, 102104326, 101828242, 101552904, 101278310,
    101004459, 100731349, 100458977, 100187342, 99916441,  99646272,  99376834,
    99108125,  98840142,  98572884,  98306348,  98040534,  97775437,  97511058,
    97247394,  96984442,  96722202,  96460670,  96199846,  95939727,  95680311,
    95421597,  95163583,  94906266,  94649644,  94393717,  94138482,  93883937,
    93630080,  93376909,  93124423,  92872620,  92621498,  92371054,  92121288,
    91872197,  91623780,  91376035,  91128959,  90882551,  90636810,  90391733,
    90147319,  89903566,  89660471,  89418035,  89176253,  88935126,  88694650,
    88454825,  88215648,  87977118,  87739232,  87501990,  87265390,  87029429,
    86794107,  86559420,  86325368,  86091949,  85859162,  85627003,  85395473,
    85164568,  84934288,  84704630,  84475594,  84247176,  84019377,  83792193,
    83565624,  83339667,  83114321,  82889585,  82665456,  82441933,  82219015,
    81996699,  81774985,  81553870,  81333353,  81113432,  80894106,  80675373,
    80457231,  80239679,  80022715,  79806339,  79590547,  79375338,  79160712,
    78946666,  78733198,  78520308,  78307994,  78096253,  77885085,  77674488,
    77464461,  77255001,  77046108,  76837780,  76630015,  76422812,  76216169,
    76010084,  75804557,  75599586,  75395169,  75191305,  74987992,  74785228,
    74583013,  74381345,  74180222,  73979643,  73779606,  73580110,  73381154,
    73182735,  72984853,  72787506,  72590693,  72394412,  72198661,  72003440,
    71808747,  71614580,  71420938,  71227820,  71035224,  70843149,  70651593,
    70460555,  70270033,  70080027,  69890535,  69701555,  69513086,  69325126,
    69137675,  68950730,  68764292,  68578357,  68392925,  68207994,  68023564,
    67839632,  67656197,  67473258,  67290815,  67108864,
};

} // namespace

extern "C" {

// lg = the router bias, for every row
void rt_b8_init(bf16 *__restrict bias, float *__restrict lg) {
  for (int g = 0; g < 4; g++)
    for (int r = 0; r < ROWS; r++)
      for (int e = 0; e < 8; e++)
        lg[(g * ROWS + r) * 8 + e] = (float)bias[g * 8 + e];
}

constexpr int STEP_X = 512; // bf16 offset of a step's router block

// lg += step j's x piece . its router block
void rt_b8_blk(bf16 *__restrict step, float *__restrict lg) {
  const bf16 *x = step, *w = step + STEP_X;
  using MM = aie::mmul<8, 8, 8, bf16, bf16, accfloat>;
  for (int g = 0; g < 4; g++) {
    MM m(aie::load_v<64>(lg + g * 64));
    for (int c = 0; c < 8; c++)
      m.mac(aie::load_v<64>(x + c * 64), aie::load_v<64>(w + (c * 4 + g) * 64));
    aie::store_v(lg + g * 64, m.template to_vector<float>());
  }
}

// step j's x piece as bfp16 tiles at tile 8 j of xt
void pl_tiles(bf16 *__restrict x, uint8_t *__restrict xt, int32_t j) {
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  OS os((bfp16ebs8 *)(xt + j * 8 * BLK));
  for (int c = 0; c < 8; c++) {
    ACC a;
    a.from_vector(aie::load_v<64>(x + c * 64));
    os << a.template to_vector<bfp16ebs8>();
  }
}

// zero tiles from tile `from` to `to` (the padding of D to whole blocks)
void pl_pad(uint8_t *__restrict xt, int32_t from, int32_t to) {
  for (int i = from * BLK; i < to * BLK; i++)
    xt[i] = 0;
}

// The plan from lg: each live row's top 4 (ties to the lower expert), scored
// by a softmax over them; the experts in first-use order, row by row; ids
// offset by ebase; empty slots of the last turn -1. Floats are emulated on
// the scalar unit, so the selection compares order-preserving int keys and
// the softmax takes 2^-x from a fixed-point table.
void pl_plan(float *__restrict lg, uint8_t *__restrict plan, int32_t ebase,
             int32_t nlive) {
  int32_t *pi = (int32_t *)plan;
  float *pf = (float *)plan;
#pragma clang loop unroll(disable)
  for (int i = 0; i < PLAN_WORDS; i++)
    pi[i] = 0;
  int32_t slot[NE], ex[NE], key[NE];
#pragma clang loop unroll(disable)
  for (int e = 0; e < NE; e++)
    slot[e] = -1;
  int u = 0;
  constexpr float log2_e = 1.44269504088896341f;
#pragma clang loop unroll(disable)
  for (int r = 0; r < nlive; r++) {
#pragma clang loop unroll(disable)
    for (int e = 0; e < NE; e++) {
      const int32_t v =
          __builtin_bit_cast(int32_t, lg[(e >> 3) * 64 + r * 8 + (e & 7)]);
      key[e] = v ^ ((v >> 31) & 0x7fffffff);
    }
    int top[TOPK];
#pragma clang loop unroll(disable)
    for (int i = 0; i < TOPK; i++) {
      int32_t best = INT32_MIN;
      int bi = 0;
#pragma clang loop unroll(disable)
      for (int e = 0; e < NE; e++)
        if (key[e] > best) {
          best = key[e];
          bi = e;
        }
      top[i] = bi;
      key[bi] = INT32_MIN;
    }
    const float l0 = lg[(top[0] >> 3) * 64 + r * 8 + (top[0] & 7)];
    int32_t e[TOPK], sum = 0;
#pragma clang loop unroll(disable)
    for (int i = 0; i < TOPK; i++) {
      const float d =
          (l0 - lg[(top[i] >> 3) * 64 + r * 8 + (top[i] & 7)]) * log2_e;
      const int32_t q = d > 30.0f ? 30 << 16 : (int32_t)(d * 65536.0f + 0.5f);
      const int n = q >> 16, j = (q >> 8) & 255, f = q & 255;
      const int32_t a = EXP2_Q27[j], b = EXP2_Q27[j + 1];
      e[i] = (a + (((b - a) * f) >> 8)) >> n;
      sum += e[i];
    }
    const float inv = 1.0f / (float)sum;
#pragma clang loop unroll(disable)
    for (int i = 0; i < TOPK; i++) {
      int s = slot[top[i]];
      if (s < 0) {
        s = u++;
        slot[top[i]] = s;
        ex[s] = top[i];
      }
      pf[SCORES + ROWS * s + r] = (float)e[i] * inv;
    }
  }
  const int turns = u ? (u + 3) / 4 : 1;
  pi[0] = turns;
  pi[1] = u;
#pragma clang loop unroll(disable)
  for (int s = 0; s < NE; s++)
    pi[IDS + s] = s < u ? ebase + ex[s] : -1;
}

} // extern "C"

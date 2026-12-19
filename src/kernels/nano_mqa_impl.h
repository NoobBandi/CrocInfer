// SPDX-License-Identifier: Apache-2.0
// Private pieces of the Nano sparse MQA kernels (nano_mqa.cpp, nano_mqa_score.cpp): fp8 helpers and
// the indexer score launch.
//
// Indexer query operand (q_op), written by the append kernel, read by the score kernel as the fp16
// DPAS B operand: for N-block nb (rows 4 nb .. 4 nb + 3; column n = (row % 4) * 4 + head) and k-step
// ks (dims 16 ks .. 16 ks + 15), dword kp * 16 + n of q_op[(nb * 8 + ks) * 128] holds the fp16 pair
// (q8[16 ks + d0], q8[16 ks + d0 + 2]) with kp = 2 i + b and d0 = 4 i + b. That is the order in which
// the score kernel decodes the key bytes: dword i of a 16-dim key slice (bytes 4i .. 4i+3) gives the
// pairs (byte 0, byte 2) and (byte 1, byte 3) with four mask/shift ops, and the dot product only
// needs both operands to use the same permutation of the 16 dims.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>

namespace crocinfer::nano {

constexpr float kWiScale = 0.044194173824159216f;  // 128^-0.5 * 4^-0.5

// Smallest power of two s with 448 * s >= amax (0 for amax == 0): 2^ceil(log2(amax / 448)). The
// products 448 * 2^e are exact, so the estimate from amax / 448 is corrected exactly.
inline float pow2_scale(float amax) {
  if (!(amax > 0.f)) return 0.f;
  const float est = amax * (1.0f / 448.0f);
  float s = sycl::bit_cast<float>((sycl::bit_cast<uint32_t>(est) + 0x7FFFFFu) & 0x7F800000u);
  if (448.0f * s < amax) s *= 2.0f;
  else if (448.0f * (s * 0.5f) >= amax) s *= 0.5f;
  return s;
}
// 1 / s for a power of two s (0 -> 0)
inline float pow2_inv(float s) {
  const uint32_t e = sycl::bit_cast<uint32_t>(s) & 0x7F800000u;
  return e == 0 ? 0.f : sycl::bit_cast<float>((254u << 23) - e);
}

// float (|y| <= 448) -> e4m3 code, round to nearest even
inline uint32_t e4m3_encode(float y) {
  uint32_t u = sycl::bit_cast<uint32_t>(y);
  const uint32_t s = (u >> 24) & 0x80u;
  u &= 0x7FFFFFFFu;
  uint32_t code;
  if (u < 0x3C800000u) {  // below 2^-6: subnormal steps of 2^-9 (code 8 is 2^-6)
    code = static_cast<uint32_t>(sycl::rint(sycl::bit_cast<float>(u) * 512.0f));
  } else {
    u += 0x7FFFFu + ((u >> 20) & 1u);
    code = (u >> 20) - (120u << 3);
  }
  return s | code;
}
// e4m3 code -> its exact value as fp16 bits
inline float e4m3_value(uint32_t c) {
  const uint32_t e = (c >> 3) & 15u, m = c & 7u;
  const float f = e ? sycl::bit_cast<float>(((e + 120u) << 23) | (m << 20)) : static_cast<float>(m) * (1.0f / 512.0f);
  return (c & 0x80u) ? -f : f;
}
inline uint32_t e4m3_to_half_bits(uint32_t c) {
  return sycl::bit_cast<uint16_t>(sycl::half(e4m3_value(c)));
}

// Order-preserving key of a score: larger float, larger key; -0 is folded into +0 so that equal
// scores tie (as the reference's stable sort sees them).
inline uint32_t score_key(float f) {
  uint32_t u = sycl::bit_cast<uint32_t>(f);
  if (u == 0x80000000u) u = 0;
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

struct ScoreLaunch {
  const uint8_t* ik = nullptr;    // [capacity][128] e4m3
  const float* iks = nullptr;     // [capacity]
  const uint32_t* q_op = nullptr; // query operand, see above
  const float* w_eff = nullptr;   // [rows][4]
  const int32_t* params = nullptr;  // device: [0] position of chunk row 0 (decode); nullptr: first_host
  int first_host = 0;             // position of score row 0 (prefill)
  float* scores = nullptr;        // [rows][ld]
  int ld = 0;
  int rows = 0;                   // score rows (local row r = chunk row row0 + r)
  int row0 = 0;                   // multiple of 8
  int capacity = 0;
  uint32_t* hist = nullptr;       // optional [rows][2048]: += counts of the top 11 bits of score_key
                                  //   (the first radix digit) of every sparse row's visible scores
};
// Scores of every local row r (position first + r) against keys 0 .. first + last row of its row
// group; row groups whose last row sees at most 2048 positions are skipped.
sycl::event submit_scores(sycl::queue& q, const ScoreLaunch& s);

}  // namespace crocinfer::nano

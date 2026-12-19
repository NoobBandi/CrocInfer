// SPDX-License-Identifier: Apache-2.0
// Host FP8 e4m3fn conversion (bias 7, no infinities, 0x7F / 0xFF NaN, max finite 448), matching
// torch's float -> float8_e4m3fn cast: round to nearest even, -0 keeps its sign. Values beyond 448
// saturate to +-448 (callers clamp first, as the vLLM plugin's dense FP8 conversion does).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

namespace crocinfer::fp8 {

inline constexpr float kE4M3Max = 448.0f;

inline uint8_t e4m3_from_float(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  const uint8_t s = static_cast<uint8_t>((u >> 24) & 0x80u);
  u &= 0x7FFFFFFFu;
  if (u > 0x7F800000u) return s | 0x7Fu;   // NaN
  if (u >= 0x43E00000u) return s | 0x7Eu;  // >= 448: saturate
  if (u < 0x3C800000u) {                   // < 2^-6: subnormal, value = m * 2^-9 (m = 8 is 2^-6, code 0x08)
    float a;
    std::memcpy(&a, &u, 4);
    return s | static_cast<uint8_t>(std::nearbyint(a * 512.0f));  // exact scaling; RNE in the default mode
  }
  const uint32_t e = (u >> 23) - 127 + 7;  // 1 .. 15
  uint32_t r = (u >> 20) & 7u;
  const uint32_t rem = u & 0xFFFFFu;
  if (rem > 0x80000u || (rem == 0x80000u && (r & 1u))) ++r;  // a carry into the exponent is correct
  uint32_t code = (e << 3) + r;
  if (code > 0x7Eu) code = 0x7Eu;
  return s | static_cast<uint8_t>(code);
}

inline float e4m3_to_float(uint8_t b) {
  const int ex = (b >> 3) & 15, m = b & 7;
  if (ex == 15 && m == 7) return NAN;
  const float v = ex == 0 ? std::ldexp(static_cast<float>(m), -9) : std::ldexp(1.0f + m / 8.0f, ex - 7);
  return (b & 0x80) ? -v : v;
}

}  // namespace crocinfer::fp8

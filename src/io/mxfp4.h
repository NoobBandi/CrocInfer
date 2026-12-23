// SPDX-License-Identifier: Apache-2.0
// Host MXFP4 quantization (OCP microscaling: 32 elements share an E8M0 power-of-two scale, each
// element E2M1, values {0, 0.5, 1, 1.5, 2, 3, 4, 6} and their negatives), the layout moe_mxfp4 reads:
// element 2i of a block in the low nibble of byte i.
//
// The scale of a block is 2^e with e the smallest exponent that keeps amax / 2^e <= 6 (no clipping),
// or e - 1 (the largest values clip to 6) when that gives a smaller squared error, summed in double
// in element order; a tie keeps e. Elements round to nearest, ties to the even code. An all-zero
// block gets scale byte 0, which the kernels read as 0. tests/pack_check.py re-implements this.
#pragma once

#include <cmath>
#include <cstdint>

namespace crocinfer::mxfp4 {

inline constexpr float kGrid[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};

// |x| -> E2M1 magnitude code, round to nearest, ties to even (thresholds are the midpoints).
inline int e2m1_code(float a) {
  if (a <= 0.25f) return 0;
  if (a < 0.75f) return 1;
  if (a <= 1.25f) return 2;
  if (a < 1.75f) return 3;
  if (a <= 2.5f) return 4;
  if (a < 3.5f) return 5;
  if (a <= 5.0f) return 6;
  return 7;
}

// Squared error of the block at scale 2^e.
inline double block_error(const float* v, int e) {
  double err = 0.0;
  for (int i = 0; i < 32; ++i) {
    const float x = std::ldexp(v[i], -e);
    const float q = kGrid[e2m1_code(std::fabs(x))];
    const double d = static_cast<double>(std::fabs(v[i])) - std::ldexp(static_cast<double>(q), e);
    err += d * d;
  }
  return err;
}

// 32 floats -> 16 bytes of nibbles and the E8M0 scale byte.
inline void quantize_block(const float* v, uint8_t* nib, uint8_t* scale) {
  float amax = 0.f;
  for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(v[i]));
  for (int i = 0; i < 16; ++i) nib[i] = 0;
  if (!(amax > 0.f)) {
    *scale = 0;
    return;
  }
  // amax = m * 2^p, m in [0.5, 1): amax <= 6 * 2^e  <=>  e >= p - 3 (m <= 0.75) or p - 2
  int p;
  const float m = std::frexp(amax, &p);
  int e = m <= 0.75f ? p - 3 : p - 2;
  if (e - 1 + 127 >= 1 && block_error(v, e - 1) < block_error(v, e)) --e;
  if (e + 127 < 1) e = -126;  // tiny blocks: the smallest scale (elements round to 0)
  if (e + 127 > 254) e = 127;
  *scale = static_cast<uint8_t>(e + 127);
  for (int i = 0; i < 32; ++i) {
    const float x = std::ldexp(v[i], -e);
    int c = e2m1_code(std::fabs(x));
    if (c != 0 && x < 0.f) c |= 8;
    nib[i / 2] |= static_cast<uint8_t>(i % 2 ? c << 4 : c);
  }
}

}  // namespace crocinfer::mxfp4

// SPDX-License-Identifier: Apache-2.0
#include "crocinfer/linear.h"

#include "crocinfer/gemm.h"

#include <algorithm>
#include <stdexcept>

namespace crocinfer {
namespace {

gemv_small::Desc small_desc(const Linear& l, int M, const uint16_t* x, int ldx, void* out, int ldo, LinOut mode) {
  gemv_small::Desc d;
  d.M = M;
  d.K = l.K;
  d.N = l.N;
  d.x = x;
  d.ldx = ldx;
  d.w = static_cast<const uint8_t*>(l.w);
  d.scale = l.scale;
  d.scale_per_col = true;
  d.out = out;
  d.out_f32 = mode != LinOut::Bf16;
  d.out_round = mode == LinOut::F32Round;
  d.ldo = ldo;
  return d;
}

gemv_kn::Desc kn_desc(const Linear& l, int M, const uint16_t* x, int ldx, void* out, int ldo, LinOut mode) {
  gemv_kn::Desc d;
  d.M = M;
  d.K = l.K;
  d.N = l.N;
  d.x = x;
  d.ldx = ldx;
  d.w = static_cast<const uint16_t*>(l.w);
  d.out = out;
  d.out_f32 = mode != LinOut::Bf16;
  d.out_round = mode == LinOut::F32Round;
  d.ldo = ldo;
  return d;
}

inline float bf2f(uint16_t b) { return sycl::bit_cast<float>(static_cast<uint32_t>(b) << 16); }
inline uint16_t f2bf(float f) {
  uint32_t u = sycl::bit_cast<uint32_t>(f);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

// M > 8 rows with N < 16 columns (HC inject, N = 4): one work-group per row reduces over K.
constexpr int kSkinnyMaxN = 15;
sycl::event skinny(sycl::queue& q, const Linear& l, int M, const uint16_t* x, int ldx, void* out, int ldo, LinOut mode) {
  constexpr int WG = 256;
  const int K = l.K, N = l.N;
  const bool fp8 = l.fp8();
  const void* w = l.w;
  const float* scale = l.scale;
  const auto al16 = [](const void* p) { return reinterpret_cast<uintptr_t>(p) % 16 == 0; };
  if (!fp8 && N == 4 && K % 8 == 0 && ldx % 8 == 0 && al16(x) && al16(w)) {
    // BF16 x 4 columns (the HC inject): 8 K per lane and step, 16-byte loads of x and of the 8 x 4 weights
    const uint16_t* wb = static_cast<const uint16_t*>(w);
    return q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * WG, WG), [=](sycl::nd_item<1> it) {
      const int m = static_cast<int>(it.get_group(0)), lid = static_cast<int>(it.get_local_id(0));
      const uint16_t* xr = x + static_cast<size_t>(m) * ldx;
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
      for (int k = lid * 8; k < K; k += WG * 8) {
        const sycl::vec<uint16_t, 8> xv = *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(xr + k);
#pragma unroll
        for (int h = 0; h < 4; ++h) {  // rows k + 2h, k + 2h + 1
          const sycl::vec<uint16_t, 8> wv = *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(wb + static_cast<size_t>(k + 2 * h) * 4);
#pragma unroll
          for (int j = 0; j < 8; ++j) acc[j % 4] += bf2f(xv[2 * h + j / 4]) * bf2f(wv[j]);
        }
      }
      for (int n = 0; n < 4; ++n) {
        float v = sycl::reduce_over_group(it.get_group(), acc[n], sycl::plus<float>());
        if (lid != 0) continue;
        if (mode == LinOut::Bf16) {
          static_cast<uint16_t*>(out)[static_cast<size_t>(m) * ldo + n] = f2bf(v);
        } else {
          if (mode == LinOut::F32Round) v = bf2f(f2bf(v));
          static_cast<float*>(out)[static_cast<size_t>(m) * ldo + n] = v;
        }
      }
    });
  }
  return q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * WG, WG), [=](sycl::nd_item<1> it) {
    const int m = static_cast<int>(it.get_group(0)), lid = static_cast<int>(it.get_local_id(0));
    float acc[kSkinnyMaxN];
    for (int n = 0; n < kSkinnyMaxN; ++n) acc[n] = 0.f;
    const uint16_t* xr = x + static_cast<size_t>(m) * ldx;
    for (int k = lid; k < K; k += WG) {
      const float xv = bf2f(xr[k]);
      for (int n = 0; n < N; ++n) {
        float wv;
        if (fp8) {
          const uint8_t b = static_cast<const uint8_t*>(w)[static_cast<size_t>(k) * N + n];
          const uint16_t h = static_cast<uint16_t>(((b & 0x80u) << 8) | ((b & 0x7Fu) << 7));
          wv = static_cast<float>(sycl::bit_cast<sycl::half>(h)) * 256.0f;
        } else {
          wv = bf2f(static_cast<const uint16_t*>(w)[static_cast<size_t>(k) * N + n]);
        }
        acc[n] += xv * wv;
      }
    }
    for (int n = 0; n < N; ++n) {
      float v = sycl::reduce_over_group(it.get_group(), acc[n], sycl::plus<float>());
      if (lid != 0) continue;
      if (fp8) v *= scale[n];
      if (mode == LinOut::Bf16) {
        static_cast<uint16_t*>(out)[static_cast<size_t>(m) * ldo + n] = f2bf(v);
      } else {
        if (mode == LinOut::F32Round) v = bf2f(f2bf(v));
        static_cast<float*>(out)[static_cast<size_t>(m) * ldo + n] = v;
      }
    }
  });
}

// Placeholder pointers for check(): aligned, never dereferenced.
const uint16_t* kX = reinterpret_cast<const uint16_t*>(uintptr_t(1) << 20);
void* kOut = reinterpret_cast<void*>(uintptr_t(2) << 20);

}  // namespace

std::string linear_prepare(Linear& l) {
  for (int M = 1; M <= 8; ++M) {
    if (l.fp8()) {
      l.cs[M] = gemv_small::choose(M, l.K, l.N);
      const std::string e = gemv_small::check(small_desc(l, M, kX, l.K, kOut, l.N, LinOut::F32), l.cs[M]);
      if (!e.empty()) return "gemv_small " + std::to_string(l.K) + "x" + std::to_string(l.N) + " M " + std::to_string(M) + ": " + e;
    } else {
      l.ck[M] = gemv_kn::choose(M, l.K, l.N);
      const std::string e = gemv_kn::check(kn_desc(l, M, kX, l.K, kOut, l.N, LinOut::F32), l.ck[M]);
      if (!e.empty()) return "gemv_kn " + std::to_string(l.K) + "x" + std::to_string(l.N) + " M " + std::to_string(M) + ": " + e;
    }
  }
  return "";
}

size_t linear_part_floats(const Linear& l) {
  size_t n = 0;
  for (int M = 1; M <= 8; ++M)
    n = std::max(n, l.fp8() ? gemv_small::scratch_floats(small_desc(l, M, kX, l.K, kOut, l.N, LinOut::F32), l.cs[M])
                            : gemv_kn::scratch_floats(kn_desc(l, M, kX, l.K, kOut, l.N, LinOut::F32), l.ck[M]));
  return n;
}

size_t linear_counter_words(const Linear& l) {
  size_t n = 0;
  for (int M = 1; M <= 8; ++M)
    n = std::max(n, l.fp8() ? gemv_small::counter_words(small_desc(l, M, kX, l.K, kOut, l.N, LinOut::F32), l.cs[M])
                            : gemv_kn::counter_words(kn_desc(l, M, kX, l.K, kOut, l.N, LinOut::F32), l.ck[M]));
  return n;
}

sycl::event linear(sycl::queue& q, const Linear& l, int M, const uint16_t* x, int ldx, void* out, int ldo, LinOut mode,
                   const LinScratch& s) {
  if (M > 8) {
    gemm::Desc d;
    d.M = M, d.K = l.K, d.N = l.N, d.x = x, d.ldx = ldx, d.w = l.w, d.scale = l.scale, d.out = out, d.ldo = ldo;
    d.out_mode = static_cast<int>(mode), d.ws = s.gemm_ws, d.ws_bytes = s.gemm_ws_bytes;
    const bool ws_ok = !l.fp8() || (s.gemm_ws && s.gemm_ws_bytes >= gemm::workspace_bytes(M, l.K));
    if (ws_ok && gemm::check(d).empty()) return gemm::run(q, d);
    if (l.N <= kSkinnyMaxN) return skinny(q, l, M, x, ldx, out, ldo, mode);
    const size_t es = mode == LinOut::Bf16 ? 2 : 4;
    sycl::event e;
    for (int m0 = 0; m0 < M; m0 += 8)
      e = linear(q, l, std::min(8, M - m0), x + static_cast<size_t>(m0) * ldx, ldx,
                 static_cast<char*>(out) + static_cast<size_t>(m0) * ldo * es, ldo, mode, s);
    return e;
  }
  if (M < 1) throw std::runtime_error("linear: M must be >= 1");
  if (l.fp8()) return gemv_small::run(q, small_desc(l, M, x, ldx, out, ldo, mode), l.cs[M], s.part, s.counters);
  return gemv_kn::run(q, kn_desc(l, M, x, ldx, out, ldo, mode), l.ck[M], s.part, s.counters);
}

}  // namespace crocinfer

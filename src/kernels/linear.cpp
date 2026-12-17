// SPDX-License-Identifier: Apache-2.0
#include "b70/linear.h"

#include "b70/gemm.h"

#include <algorithm>
#include <stdexcept>

namespace b70 {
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
    d.out_mode = static_cast<int>(mode), d.ws = s.gemm_ws;
    const bool ws_ok = !l.fp8() || (s.gemm_ws && s.gemm_ws_bytes >= gemm::workspace_bytes(M, l.K));
    if (ws_ok && gemm::check(d).empty()) return gemm::run(q, d);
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

}  // namespace b70

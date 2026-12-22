// SPDX-License-Identifier: Apache-2.0
// NemoChonk Nano glue kernels, see include/crocinfer/nano_glue.h.
#include "crocinfer/nano_glue.h"

#include <stdexcept>

#include "kcommon.h"

namespace crocinfer {
namespace {

using namespace kc;

constexpr int kResWg = 256;
constexpr int kResPer = kNanoD / kResWg;  // 12 elements per lane per stream

inline float sigm(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }

struct NanoResidualParams {
  CROCINFER_GLOBAL float* S;
  const CROCINFER_GLOBAL uint16_t* emb;
  const CROCINFER_GLOBAL float* u;
  const CROCINFER_GLOBAL uint16_t* wl;
  const CROCINFER_GLOBAL uint16_t* rl;
  const CROCINFER_GLOBAL uint16_t* rd_logit[2];
  const CROCINFER_GLOBAL uint16_t* rd_w[2];
  CROCINFER_GLOBAL uint16_t* rd_out[2];
  int rd_ldo[2];
  int ldu, nreads;
  float eps;
};

struct NanoResidualKernel {
  NanoResidualParams p;
  void operator()(sycl::nd_item<1> it) const {
    const int m = static_cast<int>(it.get_group(0));
    const int l = static_cast<int>(it.get_local_id(0));
    CROCINFER_GLOBAL float* S = p.S + static_cast<size_t>(m) * kNanoStreams * kNanoD;
    // element j of lane l: index l * 4 + (j / 4) * 1024 + j % 4 (float4 chunks spread over the row)
    float v[kNanoStreams][kResPer];
#pragma unroll
    for (int s = 0; s < kNanoStreams; ++s)
#pragma unroll
      for (int c = 0; c < kResPer / 4; ++c) {
        const int k = c * 1024 + l * 4;
        const sycl::float4 x = CROCINFER_CG4(S + s * kNanoD + k);
#pragma unroll
        for (int e = 0; e < 4; ++e) v[s][c * 4 + e] = x[e];
      }
    bool dirty = false;
    if (p.emb) {
      const CROCINFER_GLOBAL uint16_t* e = p.emb + static_cast<size_t>(m) * kNanoD;
#pragma unroll
      for (int c = 0; c < kResPer / 4; ++c)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float x = bf16_to_float(e[c * 1024 + l * 4 + i]);
#pragma unroll
          for (int s = 0; s < kNanoStreams; ++s) v[s][c * 4 + i] = x;
        }
      dirty = true;
    } else if (p.u) {
      const CROCINFER_GLOBAL float* u = p.u + static_cast<size_t>(m) * p.ldu;
      float ret[kNanoStreams], wr[kNanoStreams];
#pragma unroll
      for (int s = 0; s < kNanoStreams; ++s) {
        ret[s] = 1.0f - 0.1f * sigm(-bf16_to_float(p.rl[s]));
        wr[s] = 2.0f * sigm(bf16_to_float(p.wl[s]));
      }
#pragma unroll
      for (int c = 0; c < kResPer / 4; ++c) {
        const sycl::float4 x = CROCINFER_CG4(u + c * 1024 + l * 4);
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
          for (int s = 0; s < kNanoStreams; ++s) v[s][c * 4 + i] = sycl::fma(x[i], wr[s], v[s][c * 4 + i] * ret[s]);
      }
      dirty = true;
    }
    if (dirty) {
#pragma unroll
      for (int s = 0; s < kNanoStreams; ++s)
#pragma unroll
        for (int c = 0; c < kResPer / 4; ++c)
          CROCINFER_G4(S + s * kNanoD + c * 1024 + l * 4) =
              sycl::float4{v[s][c * 4], v[s][c * 4 + 1], v[s][c * 4 + 2], v[s][c * 4 + 3]};
    }
    // unrolled: a runtime index into the parameter arrays puts the whole parameter block in private
    // memory (scratch stores at the start of every thread)
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      if (r >= p.nreads) break;
      float f[kNanoStreams];
#pragma unroll
      for (int s = 0; s < kNanoStreams; ++s) f[s] = sigm(bf16_to_float(p.rd_logit[r][s]));
      float x[kResPer], ss = 0.f;
#pragma unroll
      for (int j = 0; j < kResPer; ++j) {
        x[j] = f[0] * v[0][j] + f[1] * v[1][j] + f[2] * v[2][j];
        ss += x[j] * x[j];
      }
      ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
      const float inv = sycl::rsqrt(ss / kNanoD + p.eps);
      CROCINFER_GLOBAL uint16_t* o = p.rd_out[r] + static_cast<size_t>(m) * p.rd_ldo[r];
#pragma unroll
      for (int c = 0; c < kResPer / 4; ++c)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int k = c * 1024 + l * 4 + i;
          o[k] = float_to_bf16(x[c * 4 + i] * inv * bf16_to_float(p.rd_w[r][k]));
        }
    }
  }
};

constexpr int kRouteWg = 512;
constexpr int kRoutePer = 2;  // experts per lane (E <= 1024)

struct NanoRouteParams {
  const CROCINFER_GLOBAL float* y;
  const CROCINFER_GLOBAL float* bias;
  CROCINFER_GLOBAL float* topk_w;
  CROCINFER_GLOBAL int32_t* topk_ids;
  CROCINFER_GLOBAL uint16_t* lat;
  CROCINFER_GLOBAL float* scores;
  int ldy, E, L, topk;
  float scale;
};

inline uint32_t ord(float f) {
  const uint32_t u = sycl::bit_cast<uint32_t>(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

struct NanoRouteKernel {
  NanoRouteParams p;
  sycl::local_accessor<float, 1> sel;  // [16] selected scores
  void operator()(sycl::nd_item<1> it) const {
    const int m = static_cast<int>(it.get_group(0));
    const int l = static_cast<int>(it.get_local_id(0));
    const CROCINFER_GLOBAL float* y = p.y + static_cast<size_t>(m) * p.ldy;
    float sc[kRoutePer];
    uint64_t key[kRoutePer];
#pragma unroll
    for (int j = 0; j < kRoutePer; ++j) {
      const int e = l + j * kRouteWg;
      if (e < p.E) {
        sc[j] = 1.0f / (1.0f + sycl::exp(-y[e]));
        key[j] = (static_cast<uint64_t>(ord(sc[j] + p.bias[e])) << 32) | (0xFFFFFFFFu - static_cast<uint32_t>(e));
        if (p.scores) p.scores[static_cast<size_t>(m) * p.E + e] = sc[j];
      } else {
        sc[j] = 0.f;
        key[j] = 0;
      }
    }
    CROCINFER_LOCAL float* sm = (CROCINFER_LOCAL float*)sel.template get_multi_ptr<sycl::access::decorated::no>().get();
    for (int t = 0; t < p.topk; ++t) {
      const uint64_t best = sycl::reduce_over_group(it.get_group(), key[0] > key[1] ? key[0] : key[1], sycl::maximum<uint64_t>());
      const int e = static_cast<int>(0xFFFFFFFFu - static_cast<uint32_t>(best & 0xFFFFFFFFu));
#pragma unroll
      for (int j = 0; j < kRoutePer; ++j)
        if (l + j * kRouteWg == e) {
          sm[t] = sc[j];
          key[j] = 0;
          p.topk_ids[static_cast<size_t>(m) * p.topk + t] = e;
        }
    }
    sycl::group_barrier(it.get_group());
    if (l == 0) {
      float sum = 0.f;
      for (int t = 0; t < p.topk; ++t) sum += sm[t];
      const float f = p.scale / sum;
      for (int t = 0; t < p.topk; ++t) p.topk_w[static_cast<size_t>(m) * p.topk + t] = sm[t] * f;
    }
    for (int k = l; k < p.L; k += kRouteWg)
      p.lat[static_cast<size_t>(m) * p.L + k] = float_to_bf16(y[p.E + k]);
  }
};

constexpr int kNormWg = 256;

struct NanoNormParams {
  const CROCINFER_GLOBAL float* xf;
  const CROCINFER_GLOBAL float* xf2;
  CROCINFER_GLOBAL float* sum_out;
  const CROCINFER_GLOBAL uint16_t* xb;
  const CROCINFER_GLOBAL uint16_t* w;
  const CROCINFER_GLOBAL uint16_t* bias;
  CROCINFER_GLOBAL uint16_t* out;
  int n, ldx, ldo, col0, ncols;
  float eps;
};

struct NanoNormKernel {
  NanoNormParams p;
  void operator()(sycl::nd_item<1> it) const {
    const int m = static_cast<int>(it.get_group(0));
    const int l = static_cast<int>(it.get_local_id(0));
    const size_t row = static_cast<size_t>(m) * p.ldx;
    auto ld = [&](int k) {
      if (!p.xf) return bf16_to_float(p.xb[row + k]);
      return p.xf2 ? p.xf[row + k] + p.xf2[row + k] : p.xf[row + k];
    };
    if (p.sum_out)
      for (int k = l; k < p.n; k += kNormWg) p.sum_out[row + k] = ld(k);
    float mean = 0.f;
    if (p.bias) {
      float s = 0.f;
      for (int k = l; k < p.n; k += kNormWg) s += ld(k);
      mean = sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>()) / p.n;
    }
    float ss = 0.f;
    for (int k = l; k < p.n; k += kNormWg) {
      const float x = ld(k) - mean;
      ss += x * x;
    }
    ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
    const float inv = sycl::rsqrt(ss / p.n + p.eps);
    for (int c = l; c < p.ncols; c += kNormWg) {
      const int k = p.col0 + c;
      const float y = (ld(k) - mean) * inv * bf16_to_float(p.w[k]);
      p.out[static_cast<size_t>(m) * p.ldo + c] = float_to_bf16(p.bias ? y + bf16_to_float(p.bias[k]) : y);
    }
  }
};

struct NanoRelu2Kernel {
  CROCINFER_GLOBAL uint16_t* x;
  float clamp;
  void operator()(sycl::id<1> i) const {
    CROCINFER_GLOBAL uint16_t* p = x + i[0] * 8;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float a = bf16_to_float(p[e]);
      const float c = sycl::fmax(rbf(clamp * sycl::tanh(a / clamp)), 0.f);
      p[e] = float_to_bf16(c * c);
    }
  }
};
struct NanoAddKernel {
  const CROCINFER_GLOBAL float* a;
  const CROCINFER_GLOBAL float* b;
  CROCINFER_GLOBAL float* out;
  void operator()(sycl::id<1> i) const {
    const size_t k = i[0] * 4;
    const sycl::float4 x = CROCINFER_CG4(a + k), y = CROCINFER_CG4(b + k);
    CROCINFER_G4(out + k) = x + y;
  }
};

// One work-item per (row n, block of 32 inputs): bf16 [N][K] -> e4m3 [N][K] + E8M0 [N][K/32].
struct NanoNkToMx8Kernel {
  const uint16_t* in;
  uint8_t *w, *s;
  int K;
  void operator()(sycl::id<2> id) const {
    const int n = static_cast<int>(id[0]), kb = static_cast<int>(id[1]);
    const uint16_t* src = in + static_cast<size_t>(n) * K + kb * 32;
    float v[32], amax = 0.f;
    for (int i = 0; i < 32; ++i) {
      v[i] = sycl::bit_cast<float>(static_cast<uint32_t>(src[i]) << 16);
      amax = sycl::fmax(amax, sycl::fabs(v[i]));
    }
    int e = -127;
    if (amax > 0.f) {
      int x;
      const float m = sycl::frexp(amax / 448.0f, &x);
      e = sycl::clamp(m == 0.5f ? x - 1 : x, -127, 127);  // ceil(log2(amax / 448))
    }
    s[static_cast<size_t>(n) * (K / 32) + kb] = static_cast<uint8_t>(e + 127);
    const float inv = sycl::ldexp(1.0f, -e);
    uint8_t* o = w + static_cast<size_t>(n) * K + kb * 32;
    for (int i = 0; i < 32; ++i) {
      const float y = sycl::fmin(sycl::fabs(v[i] * inv), 448.0f);
      uint32_t u = sycl::bit_cast<uint32_t>(y), code;
      if (u < 0x3C800000u) {
        code = static_cast<uint32_t>(sycl::rint(y * 512.0f));
      } else {
        u += 0x7FFFFu + ((u >> 20) & 1u);
        code = (u >> 20) - (120u << 3);
      }
      o[i] = static_cast<uint8_t>((v[i] < 0.f && code ? 0x80u : 0u) | code);
    }
  }
};

}  // namespace

sycl::event nano_nk_bf16_to_mx8(sycl::queue& q, const uint16_t* in, int N, int K, uint8_t* w, uint8_t* s) {
  if (K % 32 || N < 1) throw std::invalid_argument("nano_nk_bf16_to_mx8: bad shape");
  return q.parallel_for(sycl::range<2>(N, K / 32), NanoNkToMx8Kernel{in, w, s, K});
}

sycl::event nano_relu2_bf16(sycl::queue& q, size_t n, uint16_t* x, float clamp) {
  if (n % 8) throw std::invalid_argument("nano_relu2_bf16: n % 8");
  return q.parallel_for(sycl::range<1>(n / 8), NanoRelu2Kernel{G(x), clamp});
}

sycl::event nano_add_f32(sycl::queue& q, size_t n, const float* a, const float* b, float* out) {
  if (n % 4) throw std::invalid_argument("nano_add_f32: n % 4");
  return q.parallel_for(sycl::range<1>(n / 4), NanoAddKernel{G(a), G(b), G(out)});
}

sycl::event nano_residual(sycl::queue& q, const NanoResidual& d) {
  if (d.M < 1 || d.nreads < 0 || d.nreads > 2 || (d.u && (!d.write_logit || !d.retain_logit)))
    throw std::invalid_argument("nano_residual: bad descriptor");
  NanoResidualParams p{};
  p.S = G(d.S), p.emb = G(d.emb), p.u = G(d.u), p.wl = G(d.write_logit), p.rl = G(d.retain_logit);
  for (int r = 0; r < 2; ++r) {
    p.rd_logit[r] = G(d.read[r].logit), p.rd_w[r] = G(d.read[r].norm_w), p.rd_out[r] = G(d.read[r].out);
    p.rd_ldo[r] = d.read[r].ldo;
  }
  p.ldu = d.ldu, p.nreads = d.nreads, p.eps = d.eps;
  return q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(d.M) * kResWg, kResWg), NanoResidualKernel{p});
}

sycl::event nano_route(sycl::queue& q, const NanoRoute& d) {
  if (d.M < 1 || d.E < 1 || d.E > kRouteWg * kRoutePer || d.topk < 1 || d.topk > 16 || d.topk > d.E)
    throw std::invalid_argument("nano_route: bad descriptor");
  NanoRouteParams p{};
  p.y = G(d.y), p.bias = G(d.bias), p.topk_w = G(d.topk_w), p.topk_ids = G(d.topk_ids), p.lat = G(d.lat);
  p.scores = G(d.scores_out);
  p.ldy = d.ldy, p.E = d.E, p.L = d.L, p.topk = d.topk, p.scale = d.scale;
  return q.submit([&](sycl::handler& cg) {
    sycl::local_accessor<float, 1> sel(sycl::range<1>(16), cg);
    cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(d.M) * kRouteWg, kRouteWg), NanoRouteKernel{p, sel});
  });
}

sycl::event nano_rmsnorm(sycl::queue& q, const NanoNorm& d) {
  if (d.M < 1 || d.n < 1 || (!d.xf) == (!d.xb) || !d.w || !d.out) throw std::invalid_argument("nano_rmsnorm: bad descriptor");
  NanoNormParams p{};
  p.xf = G(d.xf), p.xf2 = G(d.xf2), p.sum_out = G(d.sum_out), p.xb = G(d.xb), p.w = G(d.w), p.bias = G(d.bias), p.out = G(d.out);
  p.n = d.n, p.ldx = d.ldx, p.ldo = d.ldo, p.col0 = d.col0, p.ncols = d.ncols ? d.ncols : d.n, p.eps = d.eps;
  return q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(d.M) * kNormWg, kNormWg), NanoNormKernel{p});
}

}  // namespace crocinfer

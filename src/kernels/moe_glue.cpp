// SPDX-License-Identifier: Apache-2.0
// MoE glue: router + shared expert around moe_decode, see include/crocinfer/moe_glue.h.
#include "crocinfer/moe_glue.h"

#include "crocinfer/gemv_nk.h"
#include "kcommon.h"


namespace crocinfer {
namespace {

using namespace kc;

constexpr int kRouteLanes = 16;  // route kernel: one sub-group per token
constexpr int kRouteE = 256;     // experts the route kernel handles (16 per lane)

int ldy_of(const MoeGlueShape& s) { return (s.E + 2 * s.Is + 1 + 15) / 16 * 16; }

struct RouteParams {
  const CROCINFER_GLOBAL float* y;  // [M][ldy] bf16-rounded GEMV outputs: logits | gate | up | gate logit
  CROCINFER_GLOBAL float* topk_w;
  CROCINFER_GLOBAL int32_t* topk_ids;
  CROCINFER_GLOBAL uint16_t* act;   // [M][Is] bf16
  CROCINFER_GLOBAL float* sgate;    // [M]
  CROCINFER_GLOBAL float* logits_out;
  CROCINFER_GLOBAL float* sgate_out;
  int ldy, E, topk, Is;
  int off_g, off_u, off_sg;  // columns of the shared gate, up and gate logit in a y row
};

// One sub-group per token. Lane l holds the logits of experts 16 l .. 16 l + 15 as 32-bit keys
// (order-preserving float key in the high half, 0xFFFF - id in the low half: the logits are bf16
// values, so the low half of their bits is zero and the key orders by value, then lower id). Top-k
// is k rounds of "every lane offers its best key, the sub-group max is the winner" (a sub-group
// reduction: an SLM exchange with a barrier per round cost 60 % more); the owner clears the winner.
struct RouteKernel {
  RouteParams p;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::sub_group_size<16>};
  }

  static float key_value(uint32_t k) {
    const uint32_t hi = k & 0xFFFF0000u;
    return sycl::bit_cast<float>((hi & 0x80000000u) ? (hi & 0x7FFFFFFFu) : (~hi & 0xFFFF0000u));
  }

  // Work-groups M .. 2M - 1: the shared expert activation and gate of token m (they run beside the
  // routing groups).
  void shared_act(int l, int m, const CROCINFER_GLOBAL float* y) const {
    const float gl = y[p.off_sg];
    // Shared expert activation (independent of the routing): 16 consecutive values per lane and
    // chunk of 256, all loads issued before use.
    for (int c = 0; c < p.Is; c += 256) {
      const int i0 = c + l * 16;
      sycl::float4 gv[4], uv[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) gv[i] = CROCINFER_CG4(y + p.off_g + i0 + i * 4);
#pragma unroll
      for (int i = 0; i < 4; ++i) uv[i] = CROCINFER_CG4(y + p.off_u + i0 + i * 4);
      uint32_t packed[8];
#pragma unroll
      for (int i = 0; i < 16; i += 2) {
        float a2[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float g = gv[(i + h) / 4][(i + h) % 4], u = uv[(i + h) / 4][(i + h) % 4];
          a2[h] = rbf(g * fast_sigmoid(g)) * u;  // silu in bf16, times up
        }
        packed[i / 2] = static_cast<uint32_t>(float_to_bf16(a2[0])) | (static_cast<uint32_t>(float_to_bf16(a2[1])) << 16);
      }
      CROCINFER_GLOBAL sycl::uint4* dst = reinterpret_cast<CROCINFER_GLOBAL sycl::uint4*>(p.act + static_cast<size_t>(m) * p.Is + i0);
      dst[0] = sycl::uint4(packed[0], packed[1], packed[2], packed[3]);
      dst[1] = sycl::uint4(packed[4], packed[5], packed[6], packed[7]);
    }
    if (l == 0) {
      const float gate = rbf(1.0f / (1.0f + sycl::exp(-gl)));
      p.sgate[m] = gate;
      if (p.sgate_out) p.sgate_out[m] = gate;
    }
  }

  void operator()(sycl::nd_item<1> it) const {
    const int l = static_cast<int>(it.get_local_id(0));
    const int g0 = static_cast<int>(it.get_group(0));
    const int M = static_cast<int>(it.get_group_range(0)) / 2;
    const int m = g0 % M;
    const CROCINFER_GLOBAL float* y = p.y + static_cast<size_t>(m) * p.ldy;
    if (g0 >= M) {
      shared_act(l, m, y);
      return;
    }
    // This lane's 16 logits.
    sycl::float4 lv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) lv[i] = CROCINFER_CG4(y + l * 16 + i * 4);

    if (p.logits_out) {
#pragma unroll
      for (int i = 0; i < 4; ++i) CROCINFER_G4(p.logits_out + static_cast<size_t>(m) * p.E + l * 16 + i * 4) = lv[i];
    }

    uint32_t key[16];
    uint32_t best = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      key[i] = (f2key(lv[i / 4][i % 4]) & 0xFFFF0000u) | (0xFFFFu - static_cast<uint32_t>(l * 16 + i));
      best = sycl::max(best, key[i]);
    }
    uint32_t win[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      if (r < p.topk) {
        const uint32_t w = sycl::reduce_over_group(it.get_sub_group(), best, sycl::maximum<uint32_t>());
        win[r] = w;
        best = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          key[i] = key[i] == w ? 0u : key[i];
          best = sycl::max(best, key[i]);
        }
      } else {
        win[r] = 0;
      }
    }

    // Softmax in fp32 (max = the first winner), then the top-k renormalisation, rounded to bf16.
    const float mx = key_value(win[0]);
    float se = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) se += sycl::exp(lv[i / 4][i % 4] - mx);
    const float sum = sycl::reduce_over_group(it.get_sub_group(), se, sycl::plus<float>());
    float pr[8], ps = 0.0f, mine = 0.0f;
    uint32_t mykey = 0;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      pr[r] = r < p.topk ? sycl::exp(key_value(win[r]) - mx) / sum : 0.0f;
      ps += pr[r];
      mine = r == l ? pr[r] : mine;
      mykey = r == l ? win[r] : mykey;
    }
    if (l < p.topk) {
      p.topk_w[m * p.topk + l] = rbf(mine / ps);
      p.topk_ids[m * p.topk + l] = static_cast<int32_t>(0xFFFFu - (mykey & 0xFFFFu));
    }
  }
};

}  // namespace

size_t moe_glue_workspace_bytes(const MoeGlueShape& s) {
  const size_t y = static_cast<size_t>(s.M) * ldy_of(s) * sizeof(float);
  const size_t act = (static_cast<size_t>(s.M) * s.Is * sizeof(uint16_t) + 255) / 256 * 256;
  return y + act + 256;
}

bool moe_glue_supported(const MoeGlueShape& s) {
  GemvBf16 g1{};
  g1.M = s.M, g1.K = s.K, g1.N = s.E + 2 * s.Is + 1, g1.ldx = s.K;
  GemvBf16 g2{};
  g2.M = s.M, g2.K = s.Is, g2.N = s.H, g2.ldx = s.Is;
  // Alignment of the real pointers is checked at launch; use aligned dummies here.
  return s.M >= 1 && s.M <= 8 && s.E == kRouteE && s.topk >= 1 && s.topk <= 8 && s.topk <= s.E &&
         s.Is % 256 == 0 && gemv_bf16_supported(g1, gemv_bf16_choose(g1)) &&
         gemv_bf16_supported(g2, gemv_bf16_choose(g2));
}

sycl::event moe_glue(sycl::queue& q, const MoeGlueShape& s, const MoeGlueArgs& a, sycl::event* ev_parts) {
  const int ldy = ldy_of(s);
  float* y = static_cast<float*>(a.workspace);
  uint16_t* act = reinterpret_cast<uint16_t*>(y + static_cast<size_t>(s.M) * ldy);
  float* sgate = reinterpret_cast<float*>(reinterpret_cast<char*>(act) +
                                          (static_cast<size_t>(s.M) * s.Is * sizeof(uint16_t) + 255) / 256 * 256);

  GemvBf16 g1{};
  g1.M = s.M, g1.K = s.K, g1.N = s.E + 2 * s.Is + 1;
  g1.x = a.x, g1.ldx = a.ldx, g1.w = a.wcat, g1.y = y, g1.ldy = ldy, g1.round_bf16 = true;
  sycl::event e1 = gemv_bf16(q, g1);

  RouteParams rp{};
  rp.y = G(static_cast<const float*>(y)), rp.topk_w = G(a.topk_w), rp.topk_ids = G(a.topk_ids);
  rp.act = G(act), rp.sgate = G(sgate), rp.logits_out = G(a.logits_out), rp.sgate_out = G(a.sgate_out);
  rp.ldy = ldy, rp.E = s.E, rp.topk = s.topk, rp.Is = s.Is;
  rp.off_g = s.E, rp.off_u = s.E + s.Is, rp.off_sg = s.E + 2 * s.Is;
  sycl::event e2 = q.submit([&](sycl::handler& cg) {
    cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(2 * s.M) * kRouteLanes, kRouteLanes), RouteKernel{rp});
  });

  GemvBf16 g2{};
  g2.M = s.M, g2.K = s.Is, g2.N = s.H;
  g2.x = act, g2.ldx = s.Is, g2.w = a.wdown, g2.y = a.shared, g2.ldy = s.H, g2.round_bf16 = false;
  g2.row_scale = sgate;
  sycl::event e3 = gemv_bf16(q, g2);
  if (ev_parts) ev_parts[0] = e1, ev_parts[1] = e2, ev_parts[2] = e3;
  return e3;
}

sycl::event moe_route(sycl::queue& q, const MoeGlueShape& s, const MoeRouteArgs& a) {
  RouteParams rp{};
  rp.y = G(a.y), rp.topk_w = G(a.topk_w), rp.topk_ids = G(a.topk_ids);
  rp.act = G(a.act), rp.sgate = G(a.sgate), rp.logits_out = G(a.logits_out), rp.sgate_out = nullptr;
  rp.ldy = a.ldy, rp.E = s.E, rp.topk = s.topk, rp.Is = s.Is;
  rp.off_g = a.off_gate, rp.off_u = a.off_up, rp.off_sg = a.off_sgate;
  return q.submit([&](sycl::handler& cg) {
    cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(2 * s.M) * kRouteLanes, kRouteLanes), RouteKernel{rp});
  });
}

}  // namespace crocinfer

// SPDX-License-Identifier: Apache-2.0
// Gated GQA attention of one rank (crocinfer::attn_prep + crocinfer::attention) against a CPU reference of
// Qwen3_5Attention / Qwen4ExpTextAttention: q/k zero-centred head norms, partial RoPE (64 of 256 dims,
// bf16 cos/sin, bf16 rounding of each product and the sum), KV cache append, softmax(q k^T / 16) v
// over dense causal keys or a QSA selection (blocks of 4 + the tail), sigmoid output gate.
// Also checks the host RoPE table against torch values. Decode timings for M = 1..8.
//
//   test_attention [iters]
#include "crocinfer/attention.h"

#include "ref_util.h"

#include <cstdlib>
#include <numeric>

namespace {

// torch 2.15 reference (CPU fp32): inv_freq bits and bf16 cos/sin rows of selected positions
[[maybe_unused]] const uint32_t kTorchInvFreq[32] = {0x3f800000u, 0x3f1ab32bu, 0x3ebaf81bu, 0x3e61f835u, 0x3e088d77u, 0x3da50956u, 0x3d47763fu, 0x3cf11177u, 0x3c91ad39u, 0x3c301052u, 0x3bd4ca15u, 0x3b80967du, 0x3b1b690du, 0x3abbd3edu, 0x3a6301e2u, 0x3a092e02u, 0x39a5cb60u, 0x394860c1u, 0x38f22ce2u, 0x3892587eu, 0x3830df52u, 0x37d5c441u, 0x37812dabu, 0x371c1fc4u, 0x36bcb0c1u, 0x36640cc6u, 0x3609cf4au, 0x35a68e4cu, 0x35494c57u, 0x34f3499du, 0x3493048eu, 0x3431af44u};
struct TorchRope { int pos; uint16_t cs[64]; };
const TorchRope kTorchRope[] = {
    {0, {0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000}},
    {1, {0x3f0a, 0x3f53, 0x3f6f, 0x3f7a, 0x3f7e, 0x3f7f, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f57, 0x3f11, 0x3eb7, 0x3e60, 0x3e08, 0x3da5, 0x3d47, 0x3cf1, 0x3c92, 0x3c30, 0x3bd5, 0x3b81, 0x3b1b, 0x3abc, 0x3a63, 0x3a09, 0x39a6, 0x3948, 0x38f2, 0x3892, 0x3831, 0x37d6, 0x3781, 0x371c, 0x36bd, 0x3664, 0x360a, 0x35a7, 0x3549, 0x34f3, 0x3493, 0x3432}},
    {3, {0xbf7d, 0xbe75, 0x3eea, 0x3f4a, 0x3f6c, 0x3f79, 0x3f7d, 0x3f7f, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3e11, 0x3f79, 0x3f64, 0x3f1d, 0x3ec7, 0x3e75, 0x3e15, 0x3db5, 0x3d5a, 0x3d04, 0x3ca0, 0x3c41, 0x3be9, 0x3b8d, 0x3b2a, 0x3ace, 0x3a79, 0x3a16, 0x39b6, 0x395c, 0x3905, 0x38a0, 0x3842, 0x37ea, 0x378e, 0x372b, 0x36cf, 0x367a, 0x3617, 0x35b6, 0x355d, 0x3505}},
    {77, {0xbcfe, 0xbf54, 0xbf7d, 0xbe91, 0xbf2a, 0x3f7f, 0xbf52, 0xbf24, 0x3e4d, 0x3f2d, 0x3f61, 0x3f74, 0x3f7c, 0x3f7e, 0x3f7f, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f0f, 0x3e1f, 0xbf76, 0xbf3f, 0xbda0, 0xbf12, 0x3f45, 0x3f7b, 0x3f3c, 0x3ef5, 0x3e98, 0x3e3a, 0x3de2, 0x3d88, 0x3d25, 0x3cc7, 0x3c71, 0x3c12, 0x3bb0, 0x3b55, 0x3b01, 0x3a9b, 0x3a3c, 0x39e3, 0x3989, 0x3926, 0x38c8, 0x3872, 0x3812, 0x37b1, 0x3756}},
    {2047, {0x3e80, 0x3f34, 0x3f7c, 0x3f49, 0xbf71, 0xbcb6, 0x3f29, 0xbf5b, 0x3e8a, 0xbf80, 0x3f3f, 0xbe36, 0x3e11, 0xbf7a, 0xbe4d, 0x3ef5, 0x3f4c, 0x3f6d, 0x3f79, 0x3f7d, 0x3f7f, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0xbf78, 0xbf36, 0xbe3f, 0xbf1f, 0x3eae, 0x3f80, 0xbf40, 0xbf05, 0xbf77, 0xbbc7, 0x3f2a, 0x3f7c, 0xbf7d, 0x3e54, 0x3f7b, 0x3f61, 0x3f1a, 0x3ec3, 0x3e70, 0x3e12, 0x3db1, 0x3d56, 0x3d01, 0x3c9c, 0x3c3d, 0x3be4, 0x3b8a, 0x3b26, 0x3ac9, 0x3a73, 0x3a13, 0x39b2}},
    {4096, {0x3f4e, 0x3f6e, 0x3f70, 0x3f1f, 0x3f69, 0xbf7b, 0xbcef, 0x3ecf, 0xbf56, 0x3f80, 0x3dd6, 0xbf6f, 0xbf75, 0x3f6a, 0xbf6b, 0xbf0b, 0x3e8b, 0x3f36, 0x3f64, 0x3f76, 0x3f7c, 0x3f7f, 0x3f7f, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0xbf18, 0xbebc, 0x3eb2, 0xbf49, 0xbed4, 0xbe51, 0xbf80, 0x3f6a, 0xbf0d, 0x3d0a, 0x3f7f, 0xbeb7, 0xbe92, 0xbece, 0xbeca, 0x3f57, 0x3f76, 0x3f35, 0x3ee9, 0x3e90, 0x3e30, 0x3dd5, 0x3d81, 0x3d1c, 0x3cbd, 0x3c64, 0x3c0a, 0x3ba7, 0x3b49, 0x3af3, 0x3a93, 0x3a32}},
    {100003, {0x3f7c, 0x3f7a, 0x3f4e, 0x3dec, 0xbf67, 0xbf63, 0x3f70, 0xbf28, 0x3f7b, 0x3f7a, 0xbf1d, 0xbf77, 0xbd3b, 0x3eb6, 0x3e51, 0xbef3, 0x3f7a, 0x3f77, 0x3f06, 0x3f45, 0xbef3, 0xbf54, 0x3cfc, 0x3f19, 0x3f59, 0x3f71, 0x3f7b, 0x3f7e, 0x3f7f, 0x3f80, 0x3f80, 0x3f80, 0xbe35, 0xbe63, 0x3f19, 0x3f7e, 0x3edd, 0xbeeb, 0x3eb1, 0x3f41, 0x3e43, 0x3e5b, 0x3f4a, 0x3e88, 0xbf80, 0xbf6f, 0xbf7b, 0x3f61, 0x3e53, 0x3e84, 0xbf5a, 0x3f24, 0xbf61, 0x3f0f, 0x3f80, 0x3f4d, 0x3f08, 0x3eab, 0x3e51, 0x3dfd, 0x3d99, 0x3d3a, 0x3ce0, 0x3c88}},
    {262143, {0xbf1c, 0x3f6c, 0xbf6e, 0x3e8a, 0xbf2d, 0x3f5e, 0xbeaf, 0xbcdd, 0x3f62, 0xbf0a, 0x3f68, 0xbe30, 0x3f6c, 0x3e6d, 0x3f30, 0x3efe, 0x3eb2, 0x3f7c, 0x3ed4, 0x3f59, 0x3d71, 0x3f6c, 0xbf20, 0xbf43, 0x3dc6, 0x3f21, 0x3f5c, 0x3f73, 0x3f7b, 0x3f7e, 0x3f7f, 0x3f80, 0x3f4b, 0x3ec5, 0xbebb, 0xbf77, 0xbf3d, 0x3efe, 0xbf71, 0xbf80, 0xbef0, 0x3f57, 0xbed8, 0xbf7c, 0xbec6, 0xbf79, 0x3f3a, 0xbf5e, 0x3f70, 0xbe2e, 0xbf69, 0xbf07, 0xbf80, 0x3ec6, 0xbf48, 0x3f25, 0x3f7f, 0x3f47, 0x3f03, 0x3ea4, 0x3e48, 0x3df3, 0x3d93, 0x3d32}},
};

using ref::r;
constexpr int D = crocinfer::kHeadDim, HQ = crocinfer::kQPerKv, RD = crocinfer::kRopeDim;

// CPU: norm + rope of one 256 row, as HF
void ref_norm_rope(const float* x, const float* w, const uint16_t* cs, float* y) {
  ref::rmsnorm_group(x, w, y, D);
  float t[RD];
  for (int i = 0; i < RD; ++i) {
    const int f = i % (RD / 2);
    const float c = ref::bf(cs[f]), s = ref::bf(cs[RD / 2 + f]);
    const float partner = i < RD / 2 ? -y[i + RD / 2] : y[i - RD / 2];
    t[i] = r(r(y[i] * c) + r(partner * s));
  }
  for (int i = 0; i < RD; ++i) y[i] = t[i];
}

struct Case {
  int L0;      // tokens already in the cache
  int M;       // new tokens
  bool sparse; // use a random QSA-like selection
  int parts;
  bool timed;
};

bool run(sycl::queue& q, const Case& c, const std::vector<uint16_t>& rope, uint16_t* d_rope, int cap, int iters) {
  std::mt19937 g(c.L0 * 31 + c.M * 7 + c.sparse);
  const int M = c.M, L = c.L0 + M;
  // existing cache content (already normed / roped keys): random
  auto kc = ref::randn_bf16(g, static_cast<size_t>(L) * D, 1.0f);
  auto vc = ref::randn_bf16(g, static_cast<size_t>(L) * D, 1.0f);
  const int ldqg = HQ * 2 * D;
  auto qg = ref::randn_bf16(g, static_cast<size_t>(M) * ldqg, 2.0f);
  auto kn = ref::randn_bf16(g, static_cast<size_t>(M) * D, 2.0f);
  auto vn = ref::randn_bf16(g, static_cast<size_t>(M) * D, 1.0f);
  auto qw = ref::randn_bf16(g, D, 0.2f), kw = ref::randn_bf16(g, D, 0.2f);
  std::vector<int32_t> pos(M);
  std::iota(pos.begin(), pos.end(), c.L0);

  // device buffers
  uint16_t* d_kc = sycl::malloc_device<uint16_t>(static_cast<size_t>(cap) * D, q);
  uint16_t* d_vc = sycl::malloc_device<uint16_t>(static_cast<size_t>(cap) * D, q);
  q.memcpy(d_kc, kc.data(), static_cast<size_t>(c.L0) * D * 2);
  q.memcpy(d_vc, vc.data(), static_cast<size_t>(c.L0) * D * 2);
  uint16_t* d_qg = ref::to_dev(q, qg);
  uint16_t* d_kn = ref::to_dev(q, kn);
  uint16_t* d_vn = ref::to_dev(q, vn);
  uint16_t* d_qw = ref::to_dev(q, qw);
  uint16_t* d_kw = ref::to_dev(q, kw);
  int32_t* d_pos = ref::to_dev(q, pos);
  uint16_t* d_q = sycl::malloc_device<uint16_t>(static_cast<size_t>(M) * HQ * D, q);
  uint16_t* d_out = sycl::malloc_device<uint16_t>(static_cast<size_t>(M) * HQ * D, q);
  float* d_scr = sycl::malloc_device<float>(crocinfer::attn_scratch_floats(M, c.parts), q);
  uint32_t* d_ctr = sycl::malloc_device<uint32_t>(crocinfer::attn_counter_words(M), q);
  q.memset(d_ctr, 0, crocinfer::attn_counter_words(M) * 4).wait();

  // selection: per query a random sorted subset of its complete blocks (budget 512)
  const int kBudget = 512;
  std::vector<int32_t> blocks(static_cast<size_t>(M) * kBudget, -1), cnt(M, 0);
  for (int m = 0; m < M; ++m) {
    const int nb = (pos[m] + 1) / 4;
    std::vector<int> all(nb);
    std::iota(all.begin(), all.end(), 0);
    if (nb > kBudget) {
      std::shuffle(all.begin(), all.end(), g);
      all.resize(kBudget);
      std::sort(all.begin(), all.end());
    }
    cnt[m] = static_cast<int>(all.size());
    for (int i = 0; i < cnt[m]; ++i) blocks[static_cast<size_t>(m) * kBudget + i] = all[i];
  }
  int32_t* d_blocks = ref::to_dev(q, blocks);
  int32_t* d_cnt = ref::to_dev(q, cnt);
  crocinfer::AttnSelection sel{d_blocks, d_cnt, kBudget};

  crocinfer::AttnPrepDesc pd;
  pd.M = M;
  pd.pos = d_pos;
  pd.qg = d_qg;
  pd.ldqg = ldqg;
  pd.k = d_kn;
  pd.ldk = D;
  pd.v = d_vn;
  pd.ldv = D;
  pd.q_norm_w = d_qw;
  pd.k_norm_w = d_kw;
  pd.rope = d_rope;
  pd.q_out = d_q;
  pd.k_cache = d_kc;
  pd.v_cache = d_vc;
  crocinfer::AttnDesc ad;
  ad.M = M;
  ad.pos = d_pos;
  ad.q = d_q;
  ad.gate = d_qg + D;
  ad.ldg = ldqg;
  ad.k_cache = d_kc;
  ad.v_cache = d_vc;
  ad.sel = c.sparse ? &sel : nullptr;
  ad.out = d_out;
  ad.parts = c.parts;
  ad.scratch = d_scr;
  ad.counters = d_ctr;
  ad.bf16_probs = false;  // strict check first; the default (bf16 probabilities) is checked below
  crocinfer::attn_prep(q, pd);
  crocinfer::attention(q, ad);
  q.wait();

  // CPU reference
  const auto qwf = ref::to_f(qw), kwf = ref::to_f(kw);
  std::vector<float> qr(static_cast<size_t>(M) * HQ * D), kcf = ref::to_f(kc), vcf = ref::to_f(vc);
  for (int m = 0; m < M; ++m) {
    const uint16_t* cs = &rope[static_cast<size_t>(pos[m]) * RD];
    for (int hh = 0; hh < HQ; ++hh) {
      std::vector<float> x(D);
      for (int i = 0; i < D; ++i) x[i] = ref::bf(qg[static_cast<size_t>(m) * ldqg + hh * 2 * D + i]);
      ref_norm_rope(x.data(), qwf.data(), cs, &qr[(static_cast<size_t>(m) * HQ + hh) * D]);
    }
    std::vector<float> x(D);
    for (int i = 0; i < D; ++i) x[i] = ref::bf(kn[static_cast<size_t>(m) * D + i]);
    ref_norm_rope(x.data(), kwf.data(), cs, &kcf[static_cast<size_t>(pos[m]) * D]);
    for (int i = 0; i < D; ++i) vcf[static_cast<size_t>(pos[m]) * D + i] = ref::bf(vn[static_cast<size_t>(m) * D + i]);
  }
  std::vector<float> want(static_cast<size_t>(M) * HQ * D);
  for (int m = 0; m < M; ++m) {
    std::vector<int> keys;
    const int nb = (pos[m] + 1) / 4;
    if (c.sparse) {
      for (int i = 0; i < cnt[m]; ++i)
        for (int j = 0; j < 4; ++j) keys.push_back(blocks[static_cast<size_t>(m) * kBudget + i] * 4 + j);
      for (int t = nb * 4; t <= pos[m]; ++t) keys.push_back(t);
    } else {
      for (int t = 0; t <= pos[m]; ++t) keys.push_back(t);
    }
    for (int hh = 0; hh < HQ; ++hh) {
      const float* qq = &qr[(static_cast<size_t>(m) * HQ + hh) * D];
      std::vector<double> s(keys.size());
      double mx = -1e300;
      for (size_t i = 0; i < keys.size(); ++i) {
        double a = 0;
        for (int d = 0; d < D; ++d) a += static_cast<double>(qq[d]) * kcf[static_cast<size_t>(keys[i]) * D + d];
        s[i] = a / 16.0;
        mx = std::max(mx, s[i]);
      }
      double l = 0;
      for (auto& v : s) l += (v = std::exp(v - mx));
      for (int d = 0; d < D; ++d) {
        double o = 0;
        for (size_t i = 0; i < keys.size(); ++i) o += s[i] * vcf[static_cast<size_t>(keys[i]) * D + d];
        const float gt = ref::bf(qg[static_cast<size_t>(m) * ldqg + hh * 2 * D + D + d]);
        want[(static_cast<size_t>(m) * HQ + hh) * D + d] = r(r(static_cast<float>(o / l)) * r(ref::sigm(gt)));
      }
    }
  }
  auto gq = ref::from_dev(q, d_q, qr.size());
  auto gk = ref::from_dev(q, d_kc, static_cast<size_t>(L) * D);
  auto gv = ref::from_dev(q, d_vc, static_cast<size_t>(L) * D);
  auto go = ref::from_dev(q, d_out, want.size());
  ref::Err eq, ek, ev, eo;
  for (size_t i = 0; i < gq.size(); ++i) eq.add(ref::bf(gq[i]), qr[i]);
  for (int m = 0; m < M; ++m)
    for (int d = 0; d < D; ++d) {
      const size_t i = static_cast<size_t>(pos[m]) * D + d;
      ek.add(ref::bf(gk[i]), kcf[i]);
      ev.add(ref::bf(gv[i]), vcf[i]);
    }
  for (size_t i = 0; i < go.size(); ++i) eo.add(ref::bf(go[i]), want[i]);
  std::printf("L0=%d M=%d %s parts=%d\n", c.L0, M, c.sparse ? "QSA-selected" : "dense", c.parts);
  eq.print("q normed+roped");
  ek.print("k cache row");
  ev.print("v cache row");
  eo.print("gated attention out");
  // default path: probabilities rounded to bf16 before P V (as the oracle), vs the same exact reference
  ad.bf16_probs = true;
  crocinfer::attention(q, ad).wait();
  auto gob = ref::from_dev(q, d_out, want.size());
  ref::Err eob;
  for (size_t i = 0; i < gob.size(); ++i) eob.add(ref::bf(gob[i]), want[i]);
  eob.print("gated out, bf16 probs");
  // strided output (ldo): the second KV head's columns of a two-head row (one card holds both heads);
  // the same values, and nothing else of the row written
  bool strided_ok = true;
  {
    const int ldo = 2 * HQ * D;
    const size_t n = static_cast<size_t>(M) * ldo;
    uint16_t* d_wide = sycl::malloc_device<uint16_t>(n, q);
    q.memset(d_wide, 0xff, n * 2).wait();
    crocinfer::AttnDesc as = ad;
    as.out = d_wide + HQ * D;
    as.ldo = ldo;
    crocinfer::attention(q, as).wait();
    const auto gw = ref::from_dev(q, d_wide, n);
    for (int m = 0; m < M; ++m)
      for (int i = 0; i < ldo; ++i) {
        const uint16_t v = gw[static_cast<size_t>(m) * ldo + i];
        const uint16_t want_v = i < HQ * D ? uint16_t(0xffff) : gob[static_cast<size_t>(m) * HQ * D + i - HQ * D];
        strided_ok &= v == want_v;
      }
    sycl::free(d_wide, q);
    std::printf("  strided out (ldo %d): %s\n", ldo, strided_ok ? "same" : "DIFFERENT");
  }
  const bool ok = eq.max_rel < 1.6e-2 && ek.max_rel < 1.6e-2 && ev.max_abs == 0 && eo.max_abs < 2e-2 &&
                  eo.rel_rms() < 4e-3 && eob.max_abs < 3e-2 && eob.rel_rms() < 8e-3 && strided_ok;
  if (c.timed) {
    auto t = ref::time_it(q, iters, [&](std::vector<sycl::event>& e) {
      e.push_back(crocinfer::attn_prep(q, pd));
      crocinfer::attention(q, ad, &e);
    });
    std::printf("  time: prep %.1f + attention %.1f = %.1f us (median kernels, span %.1f)\n", t.per_kernel[0],
                t.per_kernel[1], t.kernels_us, t.span_us);
    if (std::getenv("CROCINFER_ATTN_SWEEP")) {
      for (int parts : {4, 8, 16, 24, 32, 48, 64, 96, 128}) {
        crocinfer::AttnDesc a2 = ad;
        a2.parts = parts;
        float* scr2 = sycl::malloc_device<float>(crocinfer::attn_scratch_floats(M, parts), q);
        a2.scratch = scr2;
        auto t2 = ref::time_it(q, iters, [&](std::vector<sycl::event>& e) { crocinfer::attention(q, a2, &e); });
        std::printf("    parts %3d: attention %.1f us\n", parts, t2.kernels_us);
        sycl::free(scr2, q);
      }
    }
  }
  for (void* p : {static_cast<void*>(d_kc), static_cast<void*>(d_vc), static_cast<void*>(d_qg), static_cast<void*>(d_kn),
                  static_cast<void*>(d_vn), static_cast<void*>(d_qw), static_cast<void*>(d_kw), static_cast<void*>(d_pos),
                  static_cast<void*>(d_q), static_cast<void*>(d_out), static_cast<void*>(d_scr), static_cast<void*>(d_ctr),
                  static_cast<void*>(d_blocks), static_cast<void*>(d_cnt)})
    sycl::free(p, q);
  std::printf("  %s\n", ok ? "OK" : "FAIL");
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  const int iters = argc > 1 ? std::atoi(argv[1]) : 100;
  sycl::queue q = ref::make_queue();
  bool ok = true;
  // RoPE table vs torch
  const int cap = 262144;
  auto rope = crocinfer::rope_table_bf16(cap);
  {
    int bad = 0, total = 0;
    for (const auto& t : kTorchRope)
      for (int i = 0; i < RD; ++i, ++total) bad += rope[static_cast<size_t>(t.pos) * RD + i] != t.cs[i];
    std::printf("rope table vs torch: %d / %d bf16 values differ\n", bad, total);
    ok &= bad == 0;
  }
  uint16_t* d_rope = ref::to_dev(q, rope);
  const int cache_cap = 40000;
  if (std::getenv("CROCINFER_ATTN_FIXED")) {  // fixed costs: keys per query vs parts
    for (const Case& c : std::vector<Case>{{0, 1, false, 1, true},
                                           {63, 1, false, 1, true},
                                           {127, 1, false, 1, true},
                                           {255, 1, false, 1, true},
                                           {63, 1, false, 2, true},
                                           {127, 1, false, 2, true}})
      ok &= run(q, c, rope, d_rope, cache_cap, iters);
    return ok ? 0 : 1;
  }
  for (const Case& c : std::vector<Case>{{0, 1, false, 4, false},
                                         {0, 8, false, 4, false},
                                         {5, 3, false, 2, false},
                                         {1000, 1, false, 32, false},
                                         {2047, 4, false, 32, true},
                                         {1990, 8, true, 32, false},
                                         {3001, 1, true, 32, true},
                                         {3001, 2, true, 32, true},
                                         {3001, 4, true, 32, true},
                                         {3001, 8, true, 32, true},
                                         {30000, 1, true, 32, true},
                                         {32760, 1, false, 64, true},
                                         {0, 300, false, 4, true}}) {
    ok &= run(q, c, rope, d_rope, cache_cap, iters);
  }
  std::printf("%s\n", ok ? "ALL OK" : "SOME FAILED");
  return ok ? 0 : 1;
}

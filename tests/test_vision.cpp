// SPDX-License-Identifier: Apache-2.0
// Qwen4 vision tower: kernels against CPU references, the whole tower against the HF oracle
// (ref/oracle/vision_oracle.py dumps), and timing.
//   test_vision unit                               kernels vs CPU references
//   test_vision oracle MODEL_DIR DUMPS [case,...]  tower vs dumps: rel_rms / max abs per checkpoint
//   test_vision time MODEL_DIR [N,...]             tower time for square grids of N patches
#include <sycl/sycl.hpp>

#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "crocinfer/gemm.h"
#include "crocinfer/vision.h"
#include "model/qwen4_vision.h"
#include "oracle_io.h"
#include "test_util.h"

using namespace tu;
namespace vz = crocinfer::vision;

namespace {

sycl::queue make_queue() {
  return sycl::queue(sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order(),
                                                               sycl::property::queue::enable_profiling()});
}

std::vector<std::string> split(const std::string& s) {
  std::vector<std::string> r;
  size_t a = 0;
  while (a <= s.size()) {
    const size_t b = s.find(',', a);
    r.push_back(s.substr(a, b == std::string::npos ? std::string::npos : b - a));
    if (b == std::string::npos) break;
    a = b + 1;
  }
  return r;
}

struct Diff {
  double rel_rms = 0, max_abs = 0, ref_rms = 0;
};
Diff diff(const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref) {
  double se = 0, sr = 0;
  Diff d;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double g = bf(got[i]), r = bf(ref[i]);
    se += (g - r) * (g - r);
    sr += r * r;
    d.max_abs = std::max(d.max_abs, std::abs(g - r));
    if (!std::isfinite(g)) d.max_abs = INFINITY;
  }
  d.rel_rms = std::sqrt(se / std::max(sr, 1e-30));
  d.ref_rms = std::sqrt(sr / std::max<size_t>(ref.size(), 1));
  return d;
}

// ---- CPU references ---------------------------------------------------------------------------------

void patch_pos(const vz::Segment& s, int p, int& row, int& col) {
  const int within = p - s.start, w2 = s.w / 2, blk = within / 4;
  row = 2 * (blk / w2) + ((within / 2) & 1);
  col = 2 * (blk % w2) + (within & 1);
}

// attention of one head, queries qs of a segment, as HF's CPU flash kernel in bf16 (global max)
void ref_attention(const std::vector<uint16_t>& qkv, const vz::Segment& s, int head, int qi, float* out72) {
  const int L = s.h * s.w;
  const uint16_t* qr = &qkv[static_cast<size_t>(s.start + qi) * 3 * vz::kHidden + head * vz::kHeadDim];
  std::vector<float> sc(L);
  float mx = -INFINITY;
  for (int j = 0; j < L; ++j) {
    const uint16_t* kr = &qkv[static_cast<size_t>(s.start + j) * 3 * vz::kHidden + vz::kHidden + head * vz::kHeadDim];
    double a = 0;
    for (int d = 0; d < vz::kHeadDim; ++d) a += static_cast<double>(bf(qr[d])) * bf(kr[d]);
    sc[j] = static_cast<float>(a / std::sqrt(72.0));
    mx = std::max(mx, sc[j]);
  }
  double l = 0;
  std::vector<double> o(vz::kHeadDim, 0.0);
  for (int j = 0; j < L; ++j) {
    const float e = std::exp(sc[j] - mx);
    l += e;
    const float pb = rbf(e);
    const uint16_t* vr = &qkv[static_cast<size_t>(s.start + j) * 3 * vz::kHidden + 2 * vz::kHidden + head * vz::kHeadDim];
    for (int d = 0; d < vz::kHeadDim; ++d) o[d] += pb * static_cast<double>(bf(vr[d]));
  }
  for (int d = 0; d < vz::kHeadDim; ++d) out72[d] = static_cast<float>(o[d] / l);
}

int unit(sycl::queue& q) {
  std::mt19937 g(7);
  std::normal_distribution<float> nd(0.f, 1.f);
  bool ok = true;

  // --- LayerNorm
  {
    const int M = 37;
    std::vector<uint16_t> x(static_cast<size_t>(M) * vz::kHidden), ga(vz::kHidden), be(vz::kHidden);
    for (auto& v : x) v = tobf(nd(g) * 3 + 0.5f);
    for (auto& v : ga) v = tobf(1 + 0.2f * nd(g));
    for (auto& v : be) v = tobf(0.1f * nd(g));
    uint16_t *dx = upload(q, x), *dg = upload(q, ga), *db = upload(q, be);
    uint16_t* dout = sycl::malloc_device<uint16_t>(x.size(), q);
    vz::layernorm(q, dx, M, dg, db, 1e-6f, dout).wait();
    auto got = download(q, dout, x.size());
    Cmp c;
    for (int m = 0; m < M; ++m) {
      double mu = 0, var = 0;
      for (int i = 0; i < vz::kHidden; ++i) mu += bf(x[m * vz::kHidden + i]);
      mu /= vz::kHidden;
      for (int i = 0; i < vz::kHidden; ++i) var += std::pow(bf(x[m * vz::kHidden + i]) - mu, 2);
      var /= vz::kHidden;
      for (int i = 0; i < vz::kHidden; ++i) {
        const double r = (bf(x[m * vz::kHidden + i]) - mu) / std::sqrt(var + 1e-6) * bf(ga[i]) + bf(be[i]);
        c.add(bf(got[m * vz::kHidden + i]), rbf(static_cast<float>(r)), 1e-6, 8e-3);
      }
    }
    c.print("layernorm");
    ok &= c.ok();
    sycl::free(dx, q), sycl::free(dg, q), sycl::free(db, q), sycl::free(dout, q);
  }

  // --- GEMM epilogues: bias, gelu tanh / erf, residual (also through split-K: small M with a workspace)
  for (int act : {crocinfer::gemm::kActNone, crocinfer::gemm::kGeluTanh, crocinfer::gemm::kGeluErf})
    for (int M : {8, 300}) {
      const int K = 1152, N = 4304;
      std::vector<uint16_t> x(static_cast<size_t>(M) * K), w(static_cast<size_t>(K) * N), bias(N), res(static_cast<size_t>(M) * N);
      for (auto& v : x) v = tobf(nd(g));
      for (auto& v : w) v = tobf(nd(g) * 0.03f);
      for (auto& v : bias) v = tobf(nd(g) * 0.5f);
      for (auto& v : res) v = tobf(nd(g));
      uint16_t *dx = upload(q, x), *dw = upload(q, w), *db = upload(q, bias), *dr = upload(q, res);
      uint16_t* dout = sycl::malloc_device<uint16_t>(res.size(), q);
      uint8_t* ws = sycl::malloc_device<uint8_t>(16 << 20, q);
      crocinfer::gemm::Desc d;
      d.M = M, d.K = K, d.N = N, d.x = dx, d.ldx = K, d.w = dw, d.out = dout, d.ldo = N, d.ws = ws, d.ws_bytes = 16 << 20;
      d.bias = db, d.act = act, d.residual = act == crocinfer::gemm::kActNone ? dr : nullptr, d.ldr = N;
      crocinfer::gemm::run(q, d).wait();
      auto got = download(q, dout, res.size());
      Cmp c;
      for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; n += 7) {
          double a = 0;
          for (int k = 0; k < K; ++k) a += static_cast<double>(bf(x[m * K + k])) * bf(w[static_cast<size_t>(k) * N + n]);
          double y = rbf(static_cast<float>(a + bf(bias[n])));
          if (act == crocinfer::gemm::kGeluTanh) y = rbf(static_cast<float>(0.5 * y * (1 + std::tanh(std::sqrt(2 / M_PI) * (y + 0.044715 * y * y * y)))));
          if (act == crocinfer::gemm::kGeluErf) y = rbf(static_cast<float>(0.5 * y * (1 + std::erf(y / std::sqrt(2.0)))));
          if (d.residual) y = rbf(static_cast<float>(y + bf(res[static_cast<size_t>(m) * N + n])));
          c.add(bf(got[static_cast<size_t>(m) * N + n]), y, 1e-3, 1.6e-2);
        }
      char nm[64];
      std::snprintf(nm, sizeof nm, "gemm act %d M %d", act, M);
      c.print(nm);
      ok &= c.ok();
      sycl::free(dx, q), sycl::free(dw, q), sycl::free(db, q), sycl::free(dr, q), sycl::free(dout, q), sycl::free(ws, q);
    }

  // --- pos_embed, rope + split, attention over several segments
  {
    const std::vector<vz::Segment> segs = {{0, 10, 10, 0}, {100, 16, 26, 0}, {516, 2, 6, 0}, {528, 32, 32, 0}};
    const int N = 528 + 1024, nseg = static_cast<int>(segs.size());
    const int ld = (N + 63) / 64 * 64;
    std::vector<vz::AttnWg> wgs(64);
    const int nw = vz::make_attn_wgs(segs.data(), nseg, wgs.data(), 64);
    vz::Segment* dsegs = upload(q, segs);
    vz::AttnWg* dwgs = upload(q, wgs);
    // pos_embed
    std::vector<uint16_t> table(48 * 48 * vz::kHidden);
    for (auto& v : table) v = tobf(nd(g));
    uint16_t* dtab = upload(q, table);
    uint16_t* dpos = sycl::malloc_device<uint16_t>(static_cast<size_t>(N) * vz::kHidden, q);
    vz::pos_embed(q, dsegs, nseg, N, dtab, dpos).wait();
    auto pos = download(q, dpos, static_cast<size_t>(N) * vz::kHidden);
    Cmp cp;
    for (const auto& s : segs)
      for (int p = s.start; p < s.start + s.h * s.w; ++p) {
        int row, col;
        patch_pos(s, p, row, col);
        auto taps = [](int i, int size, int* t, float* w) {
          const float src = static_cast<float>(i) * 47.0f / static_cast<float>(std::max(size - 1, 1));
          const float fl = std::floor(src);
          t[0] = std::clamp(static_cast<int>(fl), 0, 47), t[1] = std::clamp(static_cast<int>(fl) + 1, 0, 47);
          w[0] = std::max(1 - std::abs(src - fl), 0.f), w[1] = std::max(1 - std::abs(src - fl - 1), 0.f);
        };
        int th[2], tw[2];
        float wh[2], ww[2];
        taps(row, s.h, th, wh);
        taps(col, s.w, tw, ww);
        for (int c = 0; c < vz::kHidden; c += 5) {
          double a = 0;
          for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j) a += static_cast<double>(bf(table[(th[i] * 48 + tw[j]) * vz::kHidden + c])) * wh[i] * ww[j];
          cp.add(bf(pos[static_cast<size_t>(p) * vz::kHidden + c]), rbf(static_cast<float>(a)), 1e-4, 1.6e-2);  // 1 ulp: fp32 vs fp64 sums
        }
      }
    cp.print("pos_embed");
    ok &= cp.ok();

    // rope + split
    std::vector<uint16_t> qkv(static_cast<size_t>(N) * 3 * vz::kHidden);
    for (auto& v : qkv) v = tobf(nd(g) * 1.5f);
    const int max_pos = 64;
    std::vector<float> tc(max_pos * 18), ts(max_pos * 18);
    for (int p = 0; p < max_pos; ++p)
      for (int f = 0; f < 18; ++f) {
        const float a = static_cast<float>(p) * (1.0f / std::pow(10000.0f, static_cast<float>(2 * f) / 36.0f));
        tc[p * 18 + f] = std::cos(a), ts[p * 18 + f] = std::sin(a);
      }
    float *dtc = upload(q, tc), *dts = upload(q, ts);
    float* dcos = sycl::malloc_device<float>(static_cast<size_t>(N) * 36, q);
    float* dsin = sycl::malloc_device<float>(static_cast<size_t>(N) * 36, q);
    uint16_t* dqkv = upload(q, qkv);
    const size_t hel = static_cast<size_t>(16) * ld * 72;
    uint16_t* dqh = sycl::malloc_device<uint16_t>(3 * hel, q);
    q.memset(dqh, 0, 3 * hel * 2).wait();
    uint16_t *dkh = dqh + hel, *dvt = dkh + hel;
    uint16_t* dout = sycl::malloc_device<uint16_t>(static_cast<size_t>(N) * vz::kHidden, q);
    vz::rope_table(q, dsegs, nseg, N, dtc, dts, max_pos, dcos, dsin);
    vz::rope_split(q, dqkv, N, dcos, dsin, dqh, dkh, dvt, ld).wait();
    auto qh = download(q, dqh, 3 * hel);
    Cmp cr;
    std::vector<uint16_t> roped = qkv;  // q and k rotated, the input of the attention reference
    for (const auto& s : segs)
      for (int p = s.start; p < s.start + s.h * s.w; ++p) {
        int row, col;
        patch_pos(s, p, row, col);
        for (int h = 0; h < 16; ++h)
          for (int part = 0; part < 3; ++part)
            for (int j = 0; j < 72; ++j) {
              const uint16_t* x = &qkv[static_cast<size_t>(p) * 3456 + part * 1152 + h * 72];
              float r;
              if (part == 2) {
                r = bf(x[j]);
                cr.add(bf(qh[2 * hel + (static_cast<size_t>(h) * 72 + j) * ld + p]), r, 0, 0);
                continue;
              }
              const int f = j % 36, ps = f < 18 ? row : col, ff = f % 18;
              const float c = tc[ps * 18 + ff], sn = ts[ps * 18 + ff];
              r = j < 36 ? bf(x[j]) * c - bf(x[j + 36]) * sn : bf(x[j]) * c + bf(x[j - 36]) * sn;
              cr.add(bf(qh[part * hel + (static_cast<size_t>(h) * ld + p) * 72 + j]), rbf(r), 1e-6, 8e-3);
              roped[static_cast<size_t>(p) * 3456 + part * 1152 + h * 72 + j] = qh[part * hel + (static_cast<size_t>(h) * ld + p) * 72 + j];
            }
      }
    cr.print("rope_split");
    ok &= cr.ok();

    vz::attention(q, dwgs, nw, dqh, dkh, dvt, ld, dout).wait();
    auto out = download(q, dout, static_cast<size_t>(N) * vz::kHidden);
    Cmp ca;
    double se = 0, sr = 0;
    for (const auto& s : segs)
      for (int qi = 0; qi < s.h * s.w; qi += (s.h * s.w > 200 ? 3 : 1))
        for (int h = 0; h < 16; ++h) {
          float r[72];
          ref_attention(roped, s, h, qi, r);
          for (int d = 0; d < 72; ++d) {
            const float gv = bf(out[static_cast<size_t>(s.start + qi) * vz::kHidden + h * 72 + d]);
            ca.add(gv, r[d], 4e-3, 2e-2);
            se += (gv - r[d]) * (gv - r[d]), sr += r[d] * r[d];
          }
        }
    ca.print("attention");
    std::printf("  attention rel_rms %.3e\n", std::sqrt(se / sr));
    ok &= ca.ok();
    for (auto* p : {dtab, dpos, dqkv, dqh, dout}) sycl::free(p, q);
    for (auto* p : {dtc, dts, dcos, dsin}) sycl::free(p, q);
    sycl::free(dsegs, q), sycl::free(dwgs, q);
  }

  // --- attention, one long segment (16384), a sample of queries; then its time
  for (int L : {4096, 16384}) {
    const int side = static_cast<int>(std::lround(std::sqrt(static_cast<double>(L))));
    const std::vector<vz::Segment> segs = {{0, side, side, 0}};
    const int ld = (L + 63) / 64 * 64;
    std::vector<vz::AttnWg> wgs(256);
    const int nw = vz::make_attn_wgs(segs.data(), 1, wgs.data(), 256);
    vz::AttnWg* dwgs = upload(q, wgs);
    std::vector<uint16_t> qkv(static_cast<size_t>(L) * 3456);
    for (size_t i = 0; i < qkv.size(); ++i) qkv[i] = tobf(nd(g) * (i % 3456 < 2304 ? 1.2f : 1.0f));
    // heads in the layout rope_split writes (no rotation needed here: the reference reads the same q/k)
    const size_t hel = static_cast<size_t>(16) * ld * 72;
    std::vector<uint16_t> hm(3 * hel, 0);
    for (int p = 0; p < L; ++p)
      for (int h = 0; h < 16; ++h)
        for (int j = 0; j < 72; ++j) {
          hm[(static_cast<size_t>(h) * ld + p) * 72 + j] = qkv[static_cast<size_t>(p) * 3456 + h * 72 + j];
          hm[hel + (static_cast<size_t>(h) * ld + p) * 72 + j] = qkv[static_cast<size_t>(p) * 3456 + 1152 + h * 72 + j];
          hm[2 * hel + (static_cast<size_t>(h) * 72 + j) * ld + p] = qkv[static_cast<size_t>(p) * 3456 + 2304 + h * 72 + j];
        }
    uint16_t* dh = upload(q, hm);
    uint16_t* dout = sycl::malloc_device<uint16_t>(static_cast<size_t>(L) * vz::kHidden, q);
    vz::attention(q, dwgs, nw, dh, dh + hel, dh + 2 * hel, ld, dout).wait();
    auto out = download(q, dout, static_cast<size_t>(L) * vz::kHidden);
    Cmp ca;
    for (int qi : {0, 1, 17, 255, 256, 4095, L / 2 + 3, L - 1})
      for (int h : {0, 7, 15}) {
        float r[72];
        ref_attention(qkv, segs[0], h, qi, r);
        for (int d = 0; d < 72; ++d) {
          const float gv = bf(out[static_cast<size_t>(qi) * vz::kHidden + h * 72 + d]);
          ca.add(gv, r[d], 4e-3, 2e-2);
        }
      }
    char nm[64];
    std::snprintf(nm, sizeof nm, "attention L=%d", L);
    ca.print(nm);
    ok &= ca.ok();
    warm_up(q);
    std::vector<double> ts;
    for (int r = 0; r < 5; ++r) ts.push_back(event_us(vz::attention(q, dwgs, nw, dh, dh + hel, dh + 2 * hel, ld, dout)));
    const double us = median(ts);
    const double flops = 4.0 * L * static_cast<double>(L) * 72 * 16;
    std::printf("  attention L=%d: %.0f us per layer, %.1f TFLOPS (head_dim 72)\n", L, us, flops / us * 1e-6);
    sycl::free(dh, q), sycl::free(dout, q), sycl::free(dwgs, q);
  }
  std::printf("%s\n", ok ? "ALL OK" : "FAILURES");
  return ok ? 0 : 1;
}

// ---- oracle -----------------------------------------------------------------------------------------

// rel_rms of a against the fp32 reference r
double rel_rms_f32(const std::vector<uint16_t>& a, const std::vector<float>& r) {
  double se = 0, sr = 0;
  for (size_t i = 0; i < r.size(); ++i) {
    const double d = bf(a[i]) - r[i];
    se += d * d, sr += static_cast<double>(r[i]) * r[i];
  }
  return std::sqrt(se / std::max(sr, 1e-30));
}

// "  | vs fp32: engine x, HF bf16 y" when <dumps>/<case>_f32/<name>.npy exists
std::string f32_note(const std::string& dumps, const std::string& cs, const std::string& name,
                     const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref) {
  const std::string path = dumps + "/" + cs + "_f32/" + name + ".npy";
  if (!oracle::exists(path)) return "";
  const oracle::Array a = oracle::load_npy(path);
  if (a.dtype != "<f4" || static_cast<size_t>(a.numel()) != ref.size()) return "  | fp32 dump mismatch";
  const std::vector<float> r(a.as<float>(), a.as<float>() + a.numel());
  char b[96];
  std::snprintf(b, sizeof b, "  | vs fp32: engine %.3e, HF bf16 %.3e", rel_rms_f32(got, r), rel_rms_f32(ref, r));
  return b;
}

std::vector<uint16_t> npy_u16(const std::string& path, size_t& rows, size_t& cols) {
  const oracle::Array a = oracle::load_npy(path);
  if (a.dtype != "<u2" || a.shape.size() != 2) throw std::runtime_error("expected 2-D <u2: " + path);
  rows = a.shape[0], cols = a.shape[1];
  return std::vector<uint16_t>(a.as<uint16_t>(), a.as<uint16_t>() + a.numel());
}

int oracle_check(sycl::queue& q, const std::string& model, const std::string& dumps, const std::string& cases) {
  const auto names = split(cases);
  struct Case {
    std::string name;
    std::vector<uint16_t> patches;
    std::vector<std::array<int, 3>> grid;
    size_t N;
  };
  std::vector<Case> cs;
  size_t maxn = 0;
  for (const auto& n : names) {
    Case c;
    c.name = n;
    size_t r, k;
    c.patches = npy_u16(dumps + "/" + n + "/patches.npy", r, k);
    if (k != vz::kPatchIn) throw std::runtime_error("patch width");
    c.N = r;
    const oracle::Array g = oracle::load_npy(dumps + "/" + n + "/grid_thw.npy");
    for (int64_t i = 0; i < g.shape[0]; ++i)
      c.grid.push_back({g.as<int32_t>()[3 * i], g.as<int32_t>()[3 * i + 1], g.as<int32_t>()[3 * i + 2]});
    maxn = std::max(maxn, r);
    cs.push_back(std::move(c));
  }
  auto t0 = std::chrono::steady_clock::now();
  crocinfer::model::Qwen4Vision vis(q, model, static_cast<int>((maxn + 3) / 4 * 4));
  std::printf("loaded: weights %.1f MB, workspace %.1f MB for %zu patches (%.1f s)\n", vis.weight_bytes() / 1e6,
              vis.workspace_bytes() / 1e6, maxn,
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  bool ok = true;
  for (auto& c : cs) {
    uint16_t* dp = sycl::malloc_device<uint16_t>(c.patches.size(), q);
    q.memcpy(dp, c.patches.data(), c.patches.size() * 2).wait();
    const size_t mrows = static_cast<size_t>(crocinfer::model::Qwen4Vision::merged_rows(c.grid));
    uint16_t* dout = sycl::malloc_device<uint16_t>(mrows * vz::kOutHidden, q);
    const std::vector<std::string> taps = {"embed", "b00", "b13", "b26", "merger.norm"};
    std::vector<std::pair<std::string, uint16_t*>> tp;
    for (const auto& t : taps) tp.push_back({t, sycl::malloc_device<uint16_t>(c.N * vz::kHidden, q)});
    vis.set_taps(tp);
    vis.encode(q, dp, c.grid, dout).wait();
    vis.set_taps({});
    std::printf("%s (N %zu, %zu image(s)):\n", c.name.c_str(), c.N, c.grid.size());
    for (const auto& [t, d] : tp) {
      size_t r, k;
      auto ref = npy_u16(dumps + "/" + c.name + "/" + t + ".npy", r, k);
      auto got = download(q, d, ref.size());
      const Diff df = diff(got, ref);
      std::printf("  %-12s rel_rms %.3e  max abs %.3e  (ref rms %.3g)%s\n", t.c_str(), df.rel_rms, df.max_abs, df.ref_rms,
                  f32_note(dumps, c.name, t, got, ref).c_str());
      sycl::free(d, q);
    }
    {
      size_t r, k;
      auto ref = npy_u16(dumps + "/" + c.name + "/merged.npy", r, k);
      if (r != mrows || k != vz::kOutHidden) throw std::runtime_error("merged shape");
      auto got = download(q, dout, ref.size());
      const Diff df = diff(got, ref);
      std::printf("  %-12s rel_rms %.3e  max abs %.3e  (ref rms %.3g)%s\n", "merged", df.rel_rms, df.max_abs, df.ref_rms,
                  f32_note(dumps, c.name, "merged", got, ref).c_str());
      ok &= df.rel_rms < 5e-2;
    }
    // time
    crocinfer::model::Qwen4Vision::Timing tm;
    vis.set_timing(&tm);
    std::vector<double> tot, att;
    for (int r = 0; r < 5; ++r) {
      vis.encode(q, dp, c.grid, dout).wait();
      tot.push_back(tm.total_ms), att.push_back(tm.attention_ms);
    }
    vis.set_timing(nullptr);
    std::printf("  time %.2f ms (attention %.2f ms)\n", median(tot), median(att));
    sycl::free(dp, q), sycl::free(dout, q);
  }
  std::printf("%s\n", ok ? "ORACLE OK" : "ORACLE MISMATCH");
  return ok ? 0 : 1;
}

int time_tower(sycl::queue& q, const std::string& model, const std::string& list) {
  std::vector<int> ns;
  for (const auto& s : split(list)) ns.push_back(std::stoi(s));
  int maxn = 0;
  for (int n : ns) maxn = std::max(maxn, n);
  crocinfer::model::Qwen4Vision vis(q, model, maxn);
  std::printf("weights %.1f MB, workspace %.1f MB for %d patches\n", vis.weight_bytes() / 1e6, vis.workspace_bytes() / 1e6, maxn);
  std::mt19937 g(3);
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  std::vector<uint16_t> patches(static_cast<size_t>(maxn) * vz::kPatchIn);
  for (auto& v : patches) v = tobf(u(g));
  uint16_t* dp = upload(q, patches);
  uint16_t* dout = sycl::malloc_device<uint16_t>(static_cast<size_t>(maxn / 4) * vz::kOutHidden, q);
  warm_up(q);
  for (int n : ns) {
    int side = static_cast<int>(std::lround(std::sqrt(static_cast<double>(n))));
    side -= side % 2;
    std::array<int, 3> grid{1, side, n / side};
    if (grid[2] % 2 || grid[1] * grid[2] != n) grid = {1, 2, n / 2};
    crocinfer::model::Qwen4Vision::Timing tm;
    vis.set_timing(&tm);
    std::vector<double> tot, att;
    for (int r = 0; r < 5; ++r) {
      vis.encode(q, dp, {grid}, dout).wait();
      tot.push_back(tm.total_ms), att.push_back(tm.attention_ms);
    }
    std::printf("grid %dx%d (%d patches): %.2f ms, attention %.2f ms (%.0f%%)\n ", grid[1], grid[2], n, median(tot),
                median(att), 100 * median(att) / median(tot));
    for (const auto& [what, t] : tm.stages) std::printf(" %s %.1f", what.c_str(), t);
    std::printf("\n");
  }
  vis.set_timing(nullptr);
  sycl::free(dp, q), sycl::free(dout, q);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "unit";
  try {
    sycl::queue q = make_queue();
    std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    if (mode == "unit") return unit(q);
    if (mode == "oracle" && argc >= 4) return oracle_check(q, argv[2], argv[3], argc > 4 ? argv[4] : "sq32,r24x40,batch2");
    if (mode == "time" && argc >= 3) return time_tower(q, argv[2], argc > 3 ? argv[3] : "1024,4096,16384");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 2;
  }
  std::fprintf(stderr, "usage: test_vision unit | oracle MODEL_DIR DUMPS [cases] | time MODEL_DIR [N,...]\n");
  return 2;
}

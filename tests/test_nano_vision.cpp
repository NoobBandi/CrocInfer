// SPDX-License-Identifier: Apache-2.0
// NemoChonk Nano vision encoder: kernels against CPU references, the preprocessing and the whole
// encoder against ref/nano/vision_ref.py dumps, and timing.
//   test_nano_vision unit                              kernels vs CPU references
//   test_nano_vision oracle MODEL_DIR DUMPS [case,...] preprocessing + encoder vs DUMPS/vision/<case>
//                                                     (images read from DUMPS/in/; also vs <case>-fp32
//                                                     when vision_ref.py --fp32 wrote it)
//   test_nano_vision time MODEL_DIR [HxW,...]          encode time for patch grids (default 110x110 ...)
#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "crocinfer/pixtral.h"
#include "io/json.h"
#include "io/safetensors.h"
#include "model/nano_vision.h"
#include "oracle_io.h"
#include "test_util.h"
#include "vision/mistral_preprocess.h"

using namespace tu;
namespace px = crocinfer::pixtral;
namespace vz = crocinfer::vision;

namespace {

sycl::queue make_queue() {
  return sycl::queue(sycl::gpu_selector_v, sycl::property::queue::in_order());
}

struct Diff {
  double rel_rms = 0, max_abs = 0;
};
Diff diff(const uint16_t* got, const uint16_t* ref, size_t n) {
  double se = 0, sr = 0;
  Diff d;
  for (size_t i = 0; i < n; ++i) {
    const double g = bf(got[i]), r = bf(ref[i]);
    se += (g - r) * (g - r);
    sr += r * r;
    d.max_abs = std::isfinite(g) ? std::max(d.max_abs, std::abs(g - r)) : INFINITY;
  }
  d.rel_rms = std::sqrt(se / std::max(sr, 1e-30));
  return d;
}

int unit(sycl::queue& q) {
  std::mt19937 g(11);
  std::normal_distribution<float> nd(0.f, 1.f);
  bool ok = true;

  {  // RMSNorm (vLLM forward_native rounding)
    const int M = 29;
    std::vector<uint16_t> x(static_cast<size_t>(M) * px::kHidden), w(px::kHidden);
    for (auto& v : x) v = tobf(nd(g) * 2 + 0.3f);
    for (auto& v : w) v = tobf(1 + 0.3f * nd(g));
    uint16_t *dx = upload(q, x), *dw = upload(q, w), *dout = sycl::malloc_device<uint16_t>(x.size(), q);
    px::rmsnorm(q, dx, M, dw, 1e-5f, dout).wait();
    const auto got = download(q, dout, x.size());
    Cmp c;
    for (int m = 0; m < M; ++m) {
      double ss = 0;
      for (int i = 0; i < px::kHidden; ++i) ss += std::pow(bf(x[m * px::kHidden + i]), 2);
      const double inv = 1 / std::sqrt(ss / px::kHidden + 1e-5);
      for (int i = 0; i < px::kHidden; ++i)
        c.add(bf(got[m * px::kHidden + i]), rbf(rbf(static_cast<float>(bf(x[m * px::kHidden + i]) * inv)) * bf(w[i])), 1e-6, 8e-3);
    }
    c.print("rmsnorm");
    ok &= c.ok();
    sycl::free(dx, q), sycl::free(dw, q), sycl::free(dout, q);
  }

  {  // rope + head split, attention of one 4-head group
    const int gh = 14, gw = 22, N = gh * gw, G = 4, ld = 320, ldo = px::kHidden;
    std::vector<uint16_t> qkv(static_cast<size_t>(N) * 3 * G * px::kHeadDim);
    for (auto& v : qkv) v = tobf(nd(g));
    std::vector<float> tab(2 * px::kMaxSide * px::kRopePairs);
    px::rope_table(10000.f, tab.data());
    uint16_t* dqkv = upload(q, qkv);
    float* dtab = upload(q, tab);
    const size_t hs = static_cast<size_t>(G) * ld * px::kHeadDim;
    uint16_t* qh = sycl::malloc_device<uint16_t>(3 * hs, q);
    uint16_t* dout = sycl::malloc_device<uint16_t>(static_cast<size_t>(N) * ldo, q);
    px::rope_split(q, dqkv, N, gw, G, dtab, qh, qh + hs, qh + 2 * hs, ld);
    px::attention(q, qh, qh + hs, qh + 2 * hs, N, ld, G, dout, ldo, 8).wait();  // heads 8..11 of the output
    const auto heads = download(q, qh, 3 * hs);
    const auto out = download(q, dout, static_cast<size_t>(N) * ldo);
    // CPU: rotate in fp32 with the same table, attention in double from the rounded q / k / v
    std::vector<float> rq(static_cast<size_t>(G) * N * px::kHeadDim), rk(rq.size()), rv(rq.size());
    Cmp cr;
    for (int i = 0; i < N; ++i)
      for (int h = 0; h < G; ++h)
        for (int p = 0; p < px::kRopePairs; ++p) {
          const int pos = p < 32 ? i / gw : i % gw;
          const float c = tab[pos * px::kRopePairs + p], s = tab[(px::kMaxSide + pos) * px::kRopePairs + p];
          for (int t = 0; t < 3; ++t) {
            const size_t src = static_cast<size_t>(i) * 3 * G * px::kHeadDim + t * G * px::kHeadDim + h * px::kHeadDim + 2 * p;
            const float a = bf(qkv[src]), b = bf(qkv[src + 1]);
            const float o0 = t < 2 ? rbf(a * c - b * s) : a, o1 = t < 2 ? rbf(a * s + b * c) : b;
            const size_t dst = (static_cast<size_t>(h) * ld + i) * px::kHeadDim + 2 * p;
            cr.add(bf(heads[t * hs + dst]), o0, 1e-6, 8e-3);
            cr.add(bf(heads[t * hs + dst + 1]), o1, 1e-6, 8e-3);
            auto& R = t == 0 ? rq : (t == 1 ? rk : rv);
            R[(static_cast<size_t>(h) * N + i) * px::kHeadDim + 2 * p] = bf(heads[t * hs + dst]);
            R[(static_cast<size_t>(h) * N + i) * px::kHeadDim + 2 * p + 1] = bf(heads[t * hs + dst + 1]);
          }
        }
    cr.print("rope_split");
    ok &= cr.ok();
    Cmp ca;
    std::vector<double> sc(N), o(px::kHeadDim);
    for (int h = 0; h < G; ++h)
      for (int i = 0; i < N; i += 3) {
        double mx = -1e300;
        for (int j = 0; j < N; ++j) {
          double a = 0;
          for (int d = 0; d < px::kHeadDim; ++d)
            a += static_cast<double>(rq[(static_cast<size_t>(h) * N + i) * px::kHeadDim + d]) * rk[(static_cast<size_t>(h) * N + j) * px::kHeadDim + d];
          sc[j] = a / std::sqrt(128.0);
          mx = std::max(mx, sc[j]);
        }
        double l = 0;
        std::fill(o.begin(), o.end(), 0.0);
        for (int j = 0; j < N; ++j) {
          const double e = std::exp(sc[j] - mx);
          l += e;
          for (int d = 0; d < px::kHeadDim; ++d) o[d] += rbf(static_cast<float>(e)) * rv[(static_cast<size_t>(h) * N + j) * px::kHeadDim + d];
        }
        for (int d = 0; d < px::kHeadDim; ++d)
          ca.add(bf(out[static_cast<size_t>(i) * ldo + (8 + h) * px::kHeadDim + d]), o[d] / l, 2e-3, 2e-2);
      }
    ca.print("attention");
    ok &= ca.ok();
    sycl::free(dqkv, q), sycl::free(dtab, q), sycl::free(qh, q), sycl::free(dout, q);
  }

  {  // SiLU * up, 2x2 merge
    const int M = 33, n = px::kInter;
    std::vector<uint16_t> gg(static_cast<size_t>(M) * n), uu(gg.size());
    for (auto& v : gg) v = tobf(nd(g) * 3);
    for (auto& v : uu) v = tobf(nd(g));
    uint16_t *dg = upload(q, gg), *du = upload(q, uu);
    px::silu_mul(q, dg, du, M, n, n, dg).wait();
    const auto got = download(q, dg, gg.size());
    Cmp c;
    for (size_t i = 0; i < gg.size(); ++i) {
      const double x = bf(gg[i]);
      c.add(bf(got[i]), rbf(static_cast<float>(x / (1 + std::exp(-x)) * bf(uu[i]))), 1e-6, 8e-3);
    }
    c.print("silu_mul");
    ok &= c.ok();
    const int gh = 6, gw = 10;
    std::vector<uint16_t> x(static_cast<size_t>(gh) * gw * px::kHidden);
    for (auto& v : x) v = tobf(nd(g));
    uint16_t* dx = upload(q, x);
    uint16_t* dm = sycl::malloc_device<uint16_t>(x.size(), q);
    px::merge(q, dx, gh, gw, dm).wait();
    const auto mg = download(q, dm, x.size());
    size_t bad = 0;
    for (int bi = 0; bi < gh / 2; ++bi)
      for (int bj = 0; bj < gw / 2; ++bj)
        for (int d = 0; d < px::kHidden; ++d)
          for (int k = 0; k < 4; ++k)
            bad += mg[(static_cast<size_t>(bi) * (gw / 2) + bj) * px::kMergeIn + d * 4 + k] !=
                   x[(static_cast<size_t>(2 * bi + k / 2) * gw + 2 * bj + k % 2) * px::kHidden + d];
    std::printf("  %-22s bad %zu  %s\n", "merge", bad, bad ? "FAIL" : "OK");
    ok &= bad == 0;
    sycl::free(dg, q), sycl::free(du, q), sycl::free(dx, q), sycl::free(dm, q);
  }
  std::printf(ok ? "unit: all OK\n" : "unit: FAILED\n");
  return ok ? 0 : 1;
}

int run_oracle(sycl::queue& q, const std::string& model, const std::string& dumps, std::vector<std::string> cases) {
  if (cases.empty())
    for (const auto& e : std::filesystem::directory_iterator(dumps + "/vision")) {
      const std::string n = e.path().filename();
      if (n.size() < 5 || n.compare(n.size() - 5, 5, "-fp32") != 0) cases.push_back(n);
    }
  crocinfer::model::NanoVision enc(q, model);
  std::printf("encoder: %.2f GB host, %.0f MB device\n", enc.host_bytes() / 1e9, enc.device_bytes() / 1e6);
  bool ok = true;
  for (const std::string& c : cases) {
    const std::string dir = dumps + "/vision/" + c;
    const crocinfer::json::Value man = crocinfer::json::parse(crocinfer::io::read_file(dir + "/manifest.json"));
    const std::string bytes = oracle::slurp(dumps + "/in/" + man.at("image").as_string());
    vz::Image img;
    std::string err;
    vz::DecodeOptions dopt;
    dopt.apply_exif_orientation = false;
    if (!vz::decode_image(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size(), img, err, dopt)) {
      std::printf("%s: %s\n", c.c_str(), err.c_str());
      return 1;
    }
    const auto& ps = man.at("pixels_shape").as_array();
    const int H = static_cast<int>(ps[1].as_int()), W = static_cast<int>(ps[2].as_int());
    std::vector<uint16_t> patches;
    std::vector<float> pixels;
    vz::mistral_patches(img, W, H, patches, &pixels);
    const oracle::Array rp = oracle::load_npy(dir + "/pixels.npy");
    double pmax = 0;
    for (size_t i = 0; i < pixels.size(); ++i) pmax = std::max(pmax, std::abs(double(pixels[i]) - rp.as<float>()[i]));
    const oracle::Array rpat = oracle::load_npy(dir + "/patches.npy");
    size_t pdiff = 0;
    const int gh = H / vz::kNanoPatch, gw = W / vz::kNanoPatch;
    for (int r = 0; r < gh * gw; ++r)
      for (int k = 0; k < vz::kNanoPatchIn; ++k)
        pdiff += patches[static_cast<size_t>(r) * vz::kNanoPatchK + k] != rpat.as<uint16_t>()[static_cast<size_t>(r) * vz::kNanoPatchIn + k];
    std::printf("%s: %dx%d px, %dx%d patches; pixels max abs %.3g, bf16 patches differing %zu / %d\n", c.c_str(), W, H, gw,
                gh, pmax, pdiff, gh * gw * vz::kNanoPatchIn);
    // the encoder on the reference patches (so the comparison is of the encoder alone), then on ours
    std::vector<uint16_t> ref_patches(static_cast<size_t>(gh) * gw * vz::kNanoPatchK, 0);
    for (int r = 0; r < gh * gw; ++r)
      std::memcpy(&ref_patches[static_cast<size_t>(r) * vz::kNanoPatchK], rpat.as<uint16_t>() + static_cast<size_t>(r) * vz::kNanoPatchIn,
                  vz::kNanoPatchIn * 2);
    // With a <case>-fp32 directory (vision_ref.py --fp32) each point is also compared with the fp32
    // computation, next to the bf16 reference's own distance from it: the yardstick for bf16 drift.
    const std::string d32 = dir + "-fp32";
    const bool have32 = oracle::exists(d32 + "/features.npy");
    std::map<std::string, Diff> got, got32, ref32;
    enc.set_tap([&](const std::string& name, const uint16_t* h, int rows, int cols) {
      const std::string f = dir + "/" + name + ".npy";
      if (!oracle::exists(f)) return;
      const oracle::Array a = oracle::load_npy(f);
      if (a.numel() != static_cast<int64_t>(rows) * cols) return;
      got[name] = diff(h, a.as<uint16_t>(), a.numel());
      if (!have32 || !oracle::exists(d32 + "/" + name + ".npy")) return;
      const std::vector<float> r = oracle::to_float(oracle::load_npy(d32 + "/" + name + ".npy"));
      std::vector<uint16_t> rb(r.size());
      for (size_t i = 0; i < r.size(); ++i) rb[i] = tobf(r[i]);
      got32[name] = diff(h, rb.data(), rb.size());
      ref32[name] = diff(a.as<uint16_t>(), rb.data(), rb.size());
    });
    std::vector<uint16_t> feats(static_cast<size_t>(gh * gw / 4) * px::kOut);
    enc.encode(ref_patches.data(), gh, gw, feats.data());
    for (const char* n : {"embed", "b00.attn", "b00", "b07", "b14", "b22", "b29", "norm", "merged", "features"})
      if (got.count(n)) {
        std::printf("  %-9s rel_rms %.4f  max abs %.4g", n, got[n].rel_rms, got[n].max_abs);
        if (got32.count(n)) std::printf("   vs fp32: ours %.4f, bf16 reference %.4f", got32[n].rel_rms, ref32[n].rel_rms);
        std::printf("\n");
      }
    const double fr = got.count("features") ? got["features"].rel_rms : 1;
    enc.set_tap({});
    std::vector<uint16_t> feats2(feats.size());
    enc.encode(patches.data(), gh, gw, feats2.data());
    const oracle::Array rf = oracle::load_npy(dir + "/features.npy");
    const Diff d2 = diff(feats2.data(), rf.as<uint16_t>(), feats2.size());
    std::printf("  features from our own preprocessing: rel_rms %.4f; encode %.1f ms\n", d2.rel_rms, enc.last_encode_ms());
    // This encoder drifts in bf16: by the last blocks the bf16 reference itself is ~0.1-0.2 (rel rms)
    // away from fp32 (huge activations in a few channels), so a bf16-vs-bf16 bound would only measure
    // that noise. With the fp32 run: ours must be about as close to it as the bf16 reference is.
    // Without: a loose bound that still catches a broken block (that gives ~1).
    const bool cok = have32 ? got32["features"].rel_rms <= 1.3 * ref32["features"].rel_rms + 0.01 && d2.rel_rms < fr + 0.05
                            : fr < 0.25 && d2.rel_rms < fr + 0.05;
    std::printf("  %s\n", cok ? "OK" : "FAIL");
    ok &= cok;
  }
  return ok ? 0 : 1;
}

int timing(sycl::queue& q, const std::string& model, const std::vector<std::string>& sizes) {
  crocinfer::model::NanoVision enc(q, model);
  std::mt19937 g(3);
  std::normal_distribution<float> nd(0.f, 1.f);
  for (const std::string& s : sizes) {
    const int gh = std::stoi(s.substr(0, s.find('x'))), gw = std::stoi(s.substr(s.find('x') + 1));
    std::vector<uint16_t> p(static_cast<size_t>(gh) * gw * vz::kNanoPatchK);
    for (auto& v : p) v = tobf(nd(g) * 0.5f);
    std::vector<uint16_t> out(static_cast<size_t>(gh * gw / 4) * px::kOut);
    std::vector<double> ms;
    for (int i = 0; i < 4; ++i) enc.encode(p.data(), gh, gw, out.data()), ms.push_back(enc.last_encode_ms());
    std::printf("%4dx%-4d %6d patches -> %5d tokens: %7.1f ms (median of the last 3)\n", gh, gw, gh * gw, gh * gw / 4,
                median({ms[1], ms[2], ms[3]}));
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "unit";
  sycl::queue q = make_queue();
  try {
    if (mode == "unit") return unit(q);
    if (mode == "oracle" && argc >= 4) {
      std::vector<std::string> cases;
      for (int i = 4; i < argc; ++i) cases.push_back(argv[i]);
      return run_oracle(q, argv[2], argv[3], cases);
    }
    if (mode == "time" && argc >= 3) {
      std::vector<std::string> sizes;
      for (int i = 3; i < argc; ++i) sizes.push_back(argv[i]);
      if (sizes.empty()) sizes = {"110x110", "74x56", "40x40", "16x16"};
      return timing(q, argv[2], sizes);
    }
  } catch (const std::exception& e) {
    std::printf("error: %s\n", e.what());
    return 1;
  }
  std::printf("usage: test_nano_vision unit | oracle MODEL_DIR DUMPS [case...] | time MODEL_DIR [HxW...]\n");
  return 2;
}

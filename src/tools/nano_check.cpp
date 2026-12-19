// SPDX-License-Identifier: Apache-2.0
// Block-by-block check of the Nano forward against the reference dumps (ref/nano).
//
//   b70-nano-check --packs DIR --dump ref/dumps/nano/en [--rows 8] [--mixer-from-dump]
//
// --mixer-from-dump: every block's mixer output is the dump's (prefill/Bxx.mixer_out of the first
// rows), fed through the all-reduce, so the residual, router, experts, dense / shared FFN, readout
// and lm_head are checked without the GDP / MQA kernels (whose states would need the whole prompt).
// Prints, per block, the relative error of every probed tensor against the dump rows and the router
// overlap (selected experts compared as sets; flips at near-ties are expected, see NANO_ARCH 13.9).

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "model/nano.h"
#include "oracle_io.h"

using namespace b70;

namespace {

float bf2f(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

}  // namespace

int main(int argc, char** argv) {
  std::string packs, dump;
  int rows = 8;
  bool mixer_dump = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--packs" && i + 1 < argc) packs = argv[++i];
    else if (a == "--dump" && i + 1 < argc) dump = argv[++i];
    else if (a == "--rows" && i + 1 < argc) rows = std::atoi(argv[++i]);
    else if (a == "--mixer-from-dump") mixer_dump = true;
    else {
      std::fprintf(stderr, "usage: b70-nano-check --packs DIR --dump DIR [--rows N] [--mixer-from-dump]\n");
      return 2;
    }
  }
  if (packs.empty() || dump.empty() || rows < 1 || rows > 8) return 2;
  try {
    const auto ids = oracle::to_i64(oracle::load_npy(dump + "/input_ids.npy"));
    if (static_cast<int>(ids.size()) < rows) throw std::runtime_error("prompt shorter than --rows");
    const std::string pf = dump + "/prefill/";
    auto rows_of = [&](const std::string& name, int width) {
      const auto a = oracle::load_npy(pf + name + ".npy");
      auto f = oracle::to_float(a);
      if (static_cast<int64_t>(f.size()) < static_cast<int64_t>(rows) * width) throw std::runtime_error(name + ": too small");
      f.resize(static_cast<size_t>(rows) * width);
      return f;
    };
    char nm[64];
    auto bname = [&](int b, const char* what) {
      if (b < 0) return std::string(what);
      std::snprintf(nm, sizeof nm, "B%02d.%s", b, what);
      return std::string(nm);
    };

    rt::Cluster cl(2);
    model::Nano nano(cl, packs);
    std::printf("loaded in %.1f s\n", nano.load_seconds());

    std::map<int, std::vector<float>> mixer_rows;
    if (mixer_dump)
      for (int b = 0; b < model::NanoDims::kBlocks; ++b) mixer_rows[b] = rows_of(bname(b, "mixer_out"), 3072);
    nano.set_mixer([&](int b, int r, int M, const uint16_t*, float* part, sycl::queue& q) {
      if (!mixer_dump) return false;
      if (r == 0) q.memcpy(part, mixer_rows[b].data(), static_cast<size_t>(M) * 3072 * 4).wait();
      else q.memset(part, 0, static_cast<size_t>(M) * 3072 * 4);
      return true;
    });

    struct Stat { double worst = 0; std::string where; };
    std::map<std::string, Stat> worst;
    int route_rows = 0, route_same = 0;
    nano.set_probe([&](int b, const char* name, int M, int width, char dt, const void* devp, sycl::queue& q) {
      const std::string fname = bname(b, name);
      std::vector<uint8_t> raw(static_cast<size_t>(M) * width * 4);
      q.memcpy(raw.data(), devp, static_cast<size_t>(M) * width * (dt == 'b' ? 2 : 4)).wait();
      if (dt == 'i') {
        const auto want = oracle::to_i64(oracle::load_npy(pf + fname + ".npy"));
        const auto* got = reinterpret_cast<const int32_t*>(raw.data());
        for (int m = 0; m < M; ++m) {
          std::set<int64_t> a, w;
          for (int j = 0; j < width; ++j) a.insert(got[m * width + j]), w.insert(want[static_cast<size_t>(m) * width + j]);
          route_rows++;
          if (a == w) route_same++;
          else {
            int common = 0;
            for (auto e : a) common += w.count(e) ? 1 : 0;
            std::printf("  %s row %d: %d/%d experts shared\n", fname.c_str(), m, common, width);
          }
        }
        return;
      }
      std::vector<float> got(static_cast<size_t>(M) * width);
      for (size_t i = 0; i < got.size(); ++i)
        got[i] = dt == 'b' ? bf2f(reinterpret_cast<const uint16_t*>(raw.data())[i]) : reinterpret_cast<const float*>(raw.data())[i];
      const auto want = rows_of(fname, width);
      double num = 0, den = 0;
      for (size_t i = 0; i < got.size(); ++i) {
        const double d = got[i] - want[i];
        num += d * d, den += static_cast<double>(want[i]) * want[i];
      }
      const double rel = std::sqrt(num / std::max(den, 1e-30));
      std::printf("%-26s rel %.2e\n", fname.c_str(), rel);
      auto& s = worst[name];
      if (rel > s.worst) s.worst = rel, s.where = fname;
    });

    std::vector<int32_t> tok(rows);
    for (int m = 0; m < rows; ++m) tok[m] = static_cast<int32_t>(ids[m]);
    std::vector<int32_t> next(rows);
    std::vector<float> logits(static_cast<size_t>(rows) * model::NanoDims::kVocab);
    nano.step(tok.data(), rows, next.data(), logits.data());

    std::printf("\nworst per tensor:\n");
    for (auto& [k, s] : worst) std::printf("  %-22s %.2e (%s)\n", k.c_str(), s.worst, s.where.c_str());
    std::printf("router: %d/%d rows with the same expert set\n", route_same, route_rows);
    std::printf("greedy next tokens:");
    for (int m = 0; m < rows; ++m) std::printf(" %d", next[m]);
    std::printf("\n");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}

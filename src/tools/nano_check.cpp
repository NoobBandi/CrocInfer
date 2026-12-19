// SPDX-License-Identifier: Apache-2.0
// Block-by-block check of the Nano forward against the reference dumps (ref/nano).
//
//   crocinfer-nano-check --packs DIR --dump ref/dumps/nano/en [--rows 8] [--core-from-dump] [--mtp]
//                  [--full [--prefill] [--gen N]] [--bench N [--spec D]]
//
// --core-from-dump: every mixer's core output (the wo input: GDP gdp.norm_out, MQA attn.out, this
// rank's columns) comes from the dump's prefill rows, so the residual, wo, router, experts, dense /
// shared FFN, readout and lm_head are checked without the GDP / MQA kernels (whose states would need
// the whole prompt). --mtp: one teacher-forced MTP application at the dump's first draft position
// (mtp/teacher), its attention core from the dump as well; compares the draft with drafts.npy.
// Prints the relative error of every probed tensor against the dump rows and the router overlap
// (selected experts compared as sets; flips at near-ties are expected, see NANO_ARCH 13.9).
// --full: the whole prompt through the engine's own mixers in steps of --rows rows (every probe
// against its prompt row), then N generated tokens teacher-forced one per step: greedy agreement
// and the logits at the reference's top-20 ids (greedy_top20_*). With --core-from-dump only the MQA
// cores come from the dump (GDP runs in the engine) and the decode phase is skipped. --prefill: the
// prompt but its last token through prefill() (GEMM path), then step() on the last token.
// --bench N: prefill the prompt, then N free-running greedy tokens on the device sampler: tok/s and
// how many leading tokens equal the reference generation. --spec D: the same with MTP speculative
// decoding of D drafts per cycle (greedy), and the acceptance.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "io/json.h"
#include "model/nano.h"
#include "oracle_io.h"

using namespace crocinfer;
using model::NanoDims;

namespace {

float bf2f(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
uint16_t f2bf(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

// Rows [row0, row0 + n) of a dump tensor [L, width...] as floats.
std::vector<float> dump_rows(const std::string& path, int64_t row0, int n, int64_t width) {
  const auto a = oracle::load_npy(path);
  auto f = oracle::to_float(a);
  if (static_cast<int64_t>(f.size()) < (row0 + n) * width) throw std::runtime_error(path + ": too few rows");
  return std::vector<float>(f.begin() + row0 * width, f.begin() + (row0 + n) * width);
}

}  // namespace

int main(int argc, char** argv) {
  std::string packs, dump;
  int rows = 8;
  bool core_dump = false, mtp = false, full = false, use_prefill = false;
  int gen = 32, bench = 0, spec = -1;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--packs" && i + 1 < argc) packs = argv[++i];
    else if (a == "--dump" && i + 1 < argc) dump = argv[++i];
    else if (a == "--rows" && i + 1 < argc) rows = std::atoi(argv[++i]);
    else if (a == "--core-from-dump") core_dump = true;
    else if (a == "--mtp") mtp = true;
    else if (a == "--full") full = true;
    else if (a == "--prefill") use_prefill = true;
    else if (a == "--bench" && i + 1 < argc) bench = std::atoi(argv[++i]);
    else if (a == "--spec" && i + 1 < argc) spec = std::atoi(argv[++i]);
    else if (a == "--gen" && i + 1 < argc) gen = std::atoi(argv[++i]);
    else {
      std::fprintf(stderr, "usage: crocinfer-nano-check --packs DIR --dump DIR [--rows N] [--core-from-dump] [--mtp] [--full [--prefill] [--gen N]] [--bench N [--spec D]]\n");
      return 2;
    }
  }
  if (packs.empty() || dump.empty() || rows < 1 || rows > 8) return 2;
  try {
    auto seq = oracle::to_i64(oracle::load_npy(dump + "/input_ids.npy"));
    const int prompt = static_cast<int>(seq.size());
    for (auto t : oracle::to_i64(oracle::load_npy(dump + "/generated_ids.npy"))) seq.push_back(t);
    if (prompt < rows) throw std::runtime_error("prompt shorter than --rows");
    const std::string pf = dump + "/prefill/";
    // the dump directory and first row of a probed block's tensors
    std::string probe_dir = pf;
    int64_t probe_row0 = 0;
    char nm[64];
    auto fname = [&](int b, const char* what) {
      if (b < 0) return std::string(what);
      if (b == NanoDims::kMtpBlock) return "MTP." + std::string(what);
      std::snprintf(nm, sizeof nm, "B%02d.%s", b, what);
      return std::string(nm);
    };

    rt::Cluster cl(2);
    model::NanoOptions nopt;
    nopt.fp8_in_proj = !std::getenv("NANO_BF16_IN_PROJ");  // env: keep the checkpoint's bf16 in_proj
    nopt.fp8_draft_head = !std::getenv("NANO_BF16_DRAFT_HEAD");
    model::Nano nano(cl, packs, nopt);
    std::printf("loaded in %.1f s\n", nano.load_seconds());

    // core outputs per (block, rank) in bf16
    std::map<std::pair<int, int>, std::vector<uint16_t>> cores;
    auto load_core = [&](int b, const std::string& path, int64_t row0, int n, int width) {
      const auto f = dump_rows(path, row0, n, width);
      for (int r = 0; r < 2; ++r) {
        auto& v = cores[{b, r}];
        const int w = width / 2;
        v.resize(static_cast<size_t>(n) * w);
        for (int m = 0; m < n; ++m)
          for (int j = 0; j < w; ++j) v[static_cast<size_t>(m) * w + j] = f2bf(f[static_cast<size_t>(m) * width + r * w + j]);
      }
    };
    nano.set_core([&](int b, int r, int M, const uint16_t*, uint16_t* core, sycl::queue& q) {
      auto it = cores.find({b, r});
      if (it == cores.end()) return false;
      if (static_cast<int>(it->second.size()) < M) return false;
      q.memcpy(core, it->second.data(), it->second.size() * 2).wait();
      return true;
    });

    std::map<std::string, std::pair<double, std::string>> worst;
    int route_rows = 0, route_same = 0;
    bool probing = true;
    nano.set_probe([&](int b, const char* name, int M, int width, char dt, const void* devp, sycl::queue& q) {
      if (!probing) return;
      const std::string fn = fname(b, name);
      std::vector<uint8_t> raw(static_cast<size_t>(M) * width * 4);
      q.memcpy(raw.data(), devp, static_cast<size_t>(M) * width * (dt == 'b' ? 2 : 4)).wait();
      const std::string path = probe_dir + fn + ".npy";
      if (dt == 'i') {
        const auto want = oracle::to_i64(oracle::load_npy(path));
        const auto* got = reinterpret_cast<const int32_t*>(raw.data());
        for (int m = 0; m < M; ++m) {
          std::set<int64_t> a, w;
          for (int j = 0; j < width; ++j)
            a.insert(got[m * width + j]), w.insert(want[static_cast<size_t>(probe_row0 + m) * width + j]);
          route_rows++;
          if (a == w) {
            route_same++;
          } else {
            int common = 0;
            for (auto e : a) common += w.count(e) ? 1 : 0;
            std::printf("  %s row %d: %d/%d experts shared\n", fn.c_str(), m, common, width);
          }
        }
        return;
      }
      std::vector<float> got(static_cast<size_t>(M) * width);
      for (size_t i = 0; i < got.size(); ++i)
        got[i] = dt == 'b' ? bf2f(reinterpret_cast<const uint16_t*>(raw.data())[i]) : reinterpret_cast<const float*>(raw.data())[i];
      const auto want = dump_rows(path, probe_row0, M, width);
      double num = 0, den = 0;
      for (size_t i = 0; i < got.size(); ++i) {
        const double d = got[i] - want[i];
        num += d * d, den += static_cast<double>(want[i]) * want[i];
      }
      const double rel = std::sqrt(num / std::max(den, 1e-30));
      if (!full) std::printf("%-26s rel %.2e\n", fn.c_str(), rel);
      auto& s = worst[name];
      if (rel > s.first) s = {rel, fn};
    });
    auto report = [&] {
      std::printf("\nworst per tensor:\n");
      for (auto& [k, s] : worst) std::printf("  %-22s %.2e (%s)\n", k.c_str(), s.first, s.second.c_str());
      std::printf("router: %d/%d rows with the same expert set\n", route_same, route_rows);
      worst.clear();
      route_rows = route_same = 0;
    };

    if (bench > 0) {
      probing = false;
      nano.set_probe({});  // hooks force eager calls; the bench runs the graphs
      nano.set_core({});
      if (std::getenv("NANO_EAGER")) nano.set_graphs(false);
      if (const char* e = std::getenv("NANO_PF_LEN")) {  // prefill speed: the prompt repeated to this length
        const int n = std::atoi(e);
        std::vector<int32_t> t(n);
        for (int i = 0; i < n; ++i) t[i] = static_cast<int32_t>(seq[i % (prompt - 1)]);
        nano.set_mtp(spec >= 0);
        for (int rep = 0; rep < 2; ++rep) {
          nano.reset();
          const auto a0 = std::chrono::steady_clock::now();
          nano.prefill(t.data(), n, t[0]);
          const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - a0).count();
          std::printf("prefill %d tokens%s: %.3f s = %.0f tok/s\n", n, spec >= 0 ? " (+ MTP rows)" : "", s, n / s);
        }
        nano.reset();
      }
      std::vector<int32_t> tok(seq.begin(), seq.begin() + prompt - 1);
      nano.set_mtp(spec >= 0);
      auto t0 = std::chrono::steady_clock::now();
      int32_t cur = static_cast<int32_t>(seq[prompt - 1]), nx = 0;
      nano.prefill(tok.data(), prompt - 1, cur);
      nano.step(&cur, 1, &nx);
      const double ttft = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      std::vector<int32_t> out{nx};
      t0 = std::chrono::steady_clock::now();
      if (spec >= 0) {
        model::Nano::SpecConfig sc;
        sc.drafts = spec;
        nano.spec_start(nx, sc);
        while (static_cast<int>(out.size()) < bench) nano.spec_cycle(out);
      } else {
        for (int i = 1; i < bench; ++i) {
          cur = out.back();
          nano.step(&cur, 1, &nx);
          out.push_back(nx);
        }
      }
      const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      if (spec >= 0) {
        const auto& st = nano.spec_stats();
        std::printf("spec %d: %d cycles, %.2f tokens per cycle, draft acceptance %.1f%%\n", spec, st.cycles,
                    static_cast<double>(out.size() - 1) / std::max(1, st.cycles), 100.0 * st.accepted / std::max(1, st.drafted));
        std::printf("  per cycle: drafts %.2f ms, verify %.2f ms, MTP refill %.2f ms\n", 1e3 * st.t_draft / st.cycles,
                    1e3 * st.t_verify / st.cycles, 1e3 * st.t_refill / st.cycles);
        for (int i = 0; i < spec; ++i)
          std::printf("  depth %d: %d/%d accepted\n", i + 1, st.depth_ok[i], st.depth_tried[i]);
        bench = static_cast<int>(out.size());
      }
      if (spec >= 0) {  // the engine's own plain greedy decode of the same prompt
        nano.reset();
        nano.set_mtp(false);
        int32_t c = static_cast<int32_t>(seq[prompt - 1]), t = 0;
        nano.prefill(tok.data(), prompt - 1);
        nano.step(&c, 1, &t);
        std::vector<int32_t> plain{t};
        while (plain.size() < out.size()) {
          c = plain.back();
          nano.step(&c, 1, &t);
          plain.push_back(t);
        }
        int eq = 0;
        while (eq < static_cast<int>(out.size()) && out[eq] == plain[eq]) ++eq;
        std::printf("spec vs plain greedy: first %d of %zu tokens equal\n", eq, out.size());
      }
      int same = 0;
      while (same < static_cast<int>(out.size()) && prompt + same < static_cast<int>(seq.size()) && out[same] == seq[prompt + same]) ++same;
      std::printf("prompt %d tokens: %.3f s to the first token; decode %d tokens in %.2f s = %.1f tok/s; "
                  "first %d tokens equal the reference generation\n", prompt, ttft, bench - 1, dt, (bench - 1) / dt, same);
    } else if (full) {
      const auto t20i = oracle::to_i64(oracle::load_npy(dump + "/greedy_top20_ids.npy"));
      const auto t20l = oracle::to_float(oracle::load_npy(dump + "/greedy_top20_logits.npy"));
      const int ngen = static_cast<int>(t20l.size() / 20);
      gen = std::min(gen, std::min(ngen - 1, static_cast<int>(seq.size()) - prompt - 1));
      if (core_dump) gen = 0;  // the dump has MQA cores of the prompt rows only
      std::vector<float> logits(static_cast<size_t>(rows) * NanoDims::kVocab);
      int agree = 0, total = 0;
      double worst_abs = 0;
      // row i of greedy_top20: the logits that chose generated token i
      auto score = [&](const float* l, int i, int32_t got) {
        const int64_t want = seq[prompt + i];
        double mx = 0;
        for (int j = 0; j < 20; ++j)
          mx = std::max(mx, static_cast<double>(std::fabs(l[t20i[static_cast<size_t>(i) * 20 + j]] - t20l[static_cast<size_t>(i) * 20 + j])));
        worst_abs = std::max(worst_abs, mx);
        total++;
        if (got == want) {
          agree++;
        } else {
          std::printf("  gen %3d: engine %d, reference %lld (reference margin %.3f, engine logit gap %.3f), max |dlogit| %.3f\n", i,
                      got, static_cast<long long>(want), t20l[static_cast<size_t>(i) * 20] - t20l[static_cast<size_t>(i) * 20 + 1],
                      l[want] - l[got], mx);
        }
      };
      std::vector<int32_t> next(rows);
      auto mqa_cores = [&](int c, int n) {  // MQA cores of prompt rows [c, c + n) from the dump
        if (!core_dump) return;
        cores.clear();
        for (int b = 0; b < NanoDims::kBlocks; ++b)
          if (!nano.blocks()[b].gdp) load_core(b, pf + fname(b, "attn.out") + ".npy", c, n, 4096);
      };
      if (use_prefill) {
        std::vector<int32_t> tok(seq.begin(), seq.begin() + prompt - 1);
        probe_row0 = 0;
        mqa_cores(0, prompt - 1);
        nano.prefill(tok.data(), prompt - 1);
        nano.save_prefix();
        probe_row0 = prompt - 1;
        mqa_cores(prompt - 1, 1);
        const int32_t last = static_cast<int32_t>(seq[prompt - 1]);
        nano.step(&last, 1, next.data(), logits.data());
        score(logits.data(), 0, next[0]);
        const int32_t host_tok = next[0];
        probing = false;
        // the prefix snapshot: the same step again must give bit-identical logits
        std::vector<float> again(logits.size());
        if (!nano.restore_prefix()) throw std::runtime_error("no prefix snapshot");
        nano.step(&last, 1, next.data(), again.data());
        std::printf("restore_prefix + step: logits %s\n",
                    std::memcmp(again.data(), logits.data(), static_cast<size_t>(NanoDims::kVocab) * 4) == 0 ? "bit-identical" : "DIFFERENT");
        // the same through the device sampler (greedy, no host logits)
        nano.restore_prefix();
        nano.step(&last, 1, next.data());
        std::printf("device greedy sampler: %d, host argmax %d%s\n", next[0], host_tok, next[0] == host_tok ? " (same)" : " (DIFFERENT)");
        probing = true;
      }
      for (int c = 0; c < prompt && !use_prefill; c += rows) {
        const int n = std::min(rows, prompt - c);
        std::vector<int32_t> tok(seq.begin() + c, seq.begin() + c + n);
        probe_row0 = c;
        mqa_cores(c, n);  // GDP runs in the engine
        nano.step(tok.data(), n, next.data(), logits.data());
        if (c + n == prompt) score(logits.data() + static_cast<size_t>(n - 1) * NanoDims::kVocab, 0, next[n - 1]);
      }
      report();
      probing = false;
      for (int i = 0; i < gen; ++i) {
        const int32_t tok = static_cast<int32_t>(seq[prompt + i]);
        nano.step(&tok, 1, next.data(), logits.data());
        score(logits.data(), i + 1, next[0]);
      }
      std::printf("greedy agreement: %d/%d (prompt end + %d teacher-forced decode steps), max |dlogit| at the reference top-20: %.3f\n",
                  agree, total, gen, worst_abs);
    } else if (!mtp) {
      if (core_dump)
        for (int b = 0; b < NanoDims::kBlocks; ++b) {
          if (nano.blocks()[b].gdp) load_core(b, pf + fname(b, "gdp.norm_out") + ".npy", 0, rows, 1536);
          else load_core(b, pf + fname(b, "attn.out") + ".npy", 0, rows, 4096);
        }
      std::vector<int32_t> tok(rows), next(rows);
      for (int m = 0; m < rows; ++m) tok[m] = static_cast<int32_t>(seq[m]);
      nano.step(tok.data(), rows, next.data());
      report();
      int agree = 0;
      std::printf("greedy next tokens (target in brackets):");
      for (int m = 0; m < rows; ++m) {
        std::printf(" %d[%lld]", next[m], static_cast<long long>(seq[m + 1]));
        agree += next[m] == seq[m + 1];
      }
      std::printf("\n%d/%d rows predict the next prompt token\n", agree, rows);
    } else {
      const auto man = json::parse(oracle::slurp(dump + "/mtp/manifest.json"));
      const int pos = static_cast<int>(man.at("teacher_forced_pass").at("rows")[0].as_int());
      if (pos + 1 >= static_cast<int>(seq.size()) || pos >= prompt) throw std::runtime_error("MTP teacher row outside the prompt dump");
      const auto h = dump_rows(pf + "final.hidden.npy", pos, 1, NanoDims::kD);
      std::vector<uint16_t> hb(h.size());
      for (size_t i = 0; i < h.size(); ++i) hb[i] = f2bf(h[i]);
      load_core(NanoDims::kMtpBlock, dump + "/mtp/teacher/MTP.attn.out.npy", 0, 1, 4096);
      probe_dir = dump + "/mtp/teacher/";
      probe_row0 = 0;
      const int32_t tok = static_cast<int32_t>(seq[pos + 1]);
      int32_t draft = -1;
      nano.mtp_step(&tok, 1, pos, model::Nano::MtpIn::Host, 0, &draft, hb.data());
      report();
      const auto drafts = oracle::to_i64(oracle::load_npy(dump + "/mtp/drafts.npy"));
      const auto dshape = oracle::load_npy(dump + "/mtp/drafts.npy").shape;
      const int64_t want = drafts.at(static_cast<size_t>(pos) * dshape.at(1));
      std::printf("MTP depth-1 draft at position %d: %d, reference %lld%s\n", pos, draft, static_cast<long long>(want),
                  draft == want ? " (same)" : " (DIFFERENT)");
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}

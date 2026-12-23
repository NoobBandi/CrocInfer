// SPDX-License-Identifier: Apache-2.0
// crocinfer-run: drive the Qwen4 engine on both cards.
//
//   crocinfer-run --packs DIR --oracle DUMPDIR/en     P1 gate checks against the HF oracle:
//        1. prefill (chunks of 8) with every layer's output stream compared to the dump
//        2. teacher-forced decode over the oracle's 128 tokens: does the engine pick the same token?
//        3. free-running greedy decode: first step where the engine's text leaves the oracle's
//   crocinfer-run --packs DIR --model MODELDIR --prompt "text" [--max-new N] [--temp T]
//        chat-formatted generation with timing
//   crocinfer-run --packs DIR --model MODELDIR --bench-prompts bench/prompts/qwen4 [--max-new 300] [--spec 0,7]
//        the prompt files timed like --spec-bench, one result line per prompt and drafts value
//        (0: plain decoding, else the most drafts per cycle); with --prefill-bench SIZES that runs too
// NemoChonk Nano (a --model with params.json + tekken.json and no config.json, or Nano packs without
// --model) has its own options: see run_nano.cpp.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "model/qwen4.h"
#include "io/json.h"
#include "oracle_io.h"
#include "tokenizer/chat_template.h"
#include "tokenizer/tokenizer.h"
#include "tools/run_nano.h"

using namespace crocinfer;
using D = model::Qwen4Dims;

namespace {

float bf2f(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

struct Err {
  double se = 0, sr = 0, maxabs = 0;
  long n = 0;
  void add(const uint16_t* got, const uint16_t* want, size_t cnt) {
    for (size_t i = 0; i < cnt; ++i) {
      const double g = bf2f(got[i]), w = bf2f(want[i]);
      se += (g - w) * (g - w);
      sr += w * w;
      maxabs = std::max(maxabs, std::fabs(g - w));
    }
    n += static_cast<long>(cnt);
  }
  double rel() const { return sr > 0 ? std::sqrt(se / sr) : 0; }
};

// Top-1 value of a rank record and the value for a given id if it is among the candidates.
struct RecView {
  const uint32_t* r;
  float value(int i) const {
    float f;
    std::memcpy(&f, &r[4 + i], 4);
    return f;
  }
  int32_t id(int i) const { return static_cast<int32_t>(r[4 + kLmCand + i]); }
  bool find(int32_t tok, float* v) const {
    for (int i = 0; i < kLmCand; ++i)
      if (id(i) == tok) {
        *v = value(i);
        return true;
      }
    return false;
  }
};

std::string arg(int argc, char** argv, const std::string& key, const std::string& def = "") {
  for (int i = 1; i + 1 < argc; ++i)
    if (key == argv[i]) return argv[i + 1];
  return def;
}

std::vector<int32_t> ids_of(const oracle::Array& a) {
  std::vector<int32_t> v(a.shape.empty() ? 0 : a.shape[0]);
  for (size_t i = 0; i < v.size(); ++i)
    v[i] = a.dtype == "<i8" ? static_cast<int32_t>(a.as<int64_t>()[i]) : a.as<int32_t>()[i];
  return v;
}

// torch.topk on the CPU as the HF reference runs it (std::nth_element + std::sort of the first k-1 over
// the fp32 softmax, comparator "greater"): reproduces the reference's choice among tied bf16 logits.
// Weights: renormalised over the chosen 8, rounded to bf16 (as moe_glue does).
void hf_route(const float* logits, int32_t* ids, float* w) {
  constexpr int E = 256, K = 8;
  float mx = -INFINITY;
  for (int e = 0; e < E; ++e) mx = std::max(mx, logits[e]);
  std::vector<std::pair<float, int64_t>> qv(E);
  float sum = 0;
  for (int e = 0; e < E; ++e) sum += (qv[e].first = std::exp(logits[e] - mx)), qv[e].second = e;
  for (auto& v : qv) v.first /= sum;
  auto gt = [](const std::pair<float, int64_t>& a, const std::pair<float, int64_t>& b) { return a.first > b.first; };
  std::nth_element(qv.begin(), qv.begin() + K - 1, qv.end(), gt);
  std::sort(qv.begin(), qv.begin() + K - 1, gt);
  float s = 0;
  for (int j = 0; j < K; ++j) s += qv[j].first;
  for (int j = 0; j < K; ++j) {
    ids[j] = static_cast<int32_t>(qv[j].second);
    uint32_t u;
    float f = qv[j].first / s;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    u &= 0xffff0000u;
    std::memcpy(&w[j], &u, 4);
  }
}

int run_oracle(model::Qwen4& eng, const std::string& dir, bool use_prefill) {
  if (std::getenv("CROCINFER_HF_ROUTE")) {
    std::printf("(router ties broken like the HF CPU reference: CROCINFER_HF_ROUTE)\n");
    eng.set_route_override([](int, int M, const float* lg, int32_t* ids, float* w) {
      for (int m = 0; m < M; ++m) hf_route(lg + m * 256, ids + m * 8, w + m * 8);
      return true;
    });
  }
  const auto input = ids_of(oracle::load_npy(dir + "/input_ids.npy"));
  const auto gen = ids_of(oracle::load_npy(dir + "/generated_ids.npy"));
  const auto top20 = oracle::load_npy(dir + "/greedy_top20_logits.npy");
  const auto top20id = oracle::load_npy(dir + "/greedy_top20_ids.npy");
  const int T = static_cast<int>(input.size());
  LmSampleParams greedy;
  greedy.temperature = 0;
  int fails = 0;

  // ---- 1. prefill with per-layer checks ----
  std::vector<oracle::Array> want(D::kLayers);
  for (int l = 0; l < D::kLayers; ++l) {
    char nm[64];
    std::snprintf(nm, sizeof nm, "/prefill/L%02d.layer_out.npy", l);
    want[l] = oracle::load_npy(dir + nm);
  }
  std::vector<Err> err(D::kLayers);
  int row0 = 0;  // first row of a step (the router override)
  eng.set_layer_hook([&](int l, int pos0, int M, const uint16_t* h, sycl::queue& q) {
    std::vector<uint16_t> got(static_cast<size_t>(M) * D::kStream);
    q.memcpy(got.data(), h, got.size() * 2).wait();
    err[l].add(got.data(), want[l].as<uint16_t>() + static_cast<size_t>(pos0) * D::kStream, got.size());
  });
  const char* pnames[4] = {"attn_mixed", "mixer_out", "mlp_mixed", "moe_out"};
  const char* dnames[4] = {"attn_hc.mixed_input", "mixer_out", "mlp_hc.mixed_input", "moe.out"};
  std::map<std::string, oracle::Array> pwant;
  std::map<std::string, Err> perr;
  for (int l = 0; l < D::kLayers; ++l)
    for (int i = 0; i < 4; ++i) {
      char nm[96];
      std::snprintf(nm, sizeof nm, "/prefill/L%02d.%s.npy", l, dnames[i]);
      if (oracle::exists(dir + nm)) pwant[std::to_string(l) + pnames[i]] = oracle::load_npy(dir + nm);
    }
  eng.set_probe_hook([&](int l, const char* name, int pos0, int M, int width, const uint16_t* d, sycl::queue& q) {
    auto it = pwant.find(std::to_string(l) + name);
    if (it == pwant.end()) return;
    std::vector<uint16_t> got(static_cast<size_t>(M) * width);
    q.memcpy(got.data(), d, got.size() * 2).wait();
    perr[std::to_string(l) + name].add(got.data(), it->second.as<uint16_t>() + static_cast<size_t>(pos0) * width,
                                       got.size());
  });
  std::vector<oracle::Array> rid(D::kLayers), rw(D::kLayers);
  const bool force_route = std::getenv("CROCINFER_ORACLE_ROUTE") != nullptr;
  if (force_route) {
    for (int l = 0; l < D::kLayers; ++l) {
      char nm[96];
      std::snprintf(nm, sizeof nm, "/prefill/L%02d.router.topk_ids.npy", l);
      rid[l] = oracle::load_npy(dir + nm);
      std::snprintf(nm, sizeof nm, "/prefill/L%02d.router.topk_weights.npy", l);
      rw[l] = oracle::load_npy(dir + nm);
    }
    std::printf("(prefill uses the oracle's router choices: CROCINFER_ORACLE_ROUTE)\n");
    eng.set_route_override([&](int l, int M, const float*, int32_t* ids, float* w) {
      for (int i = 0; i < M * 8; ++i) {
        ids[i] = static_cast<int32_t>(rid[l].as<int64_t>()[static_cast<size_t>(row0) * 8 + i]);
        w[i] = bf2f(rw[l].as<uint16_t>()[static_cast<size_t>(row0) * 8 + i]);
      }
      return true;
    });
  }
  eng.reset();
  int32_t out[8];
  auto t0 = std::chrono::steady_clock::now();
  if (use_prefill) {
    // prefill() over all but the last token, then the last one through step() (as the server does)
    row0 = 0;
    eng.prefill(input.data(), T - 1, input[T - 1]);
    eng.step(&input[T - 1], 1, greedy, out);
    out[(T - 1) % 8] = out[0];
  } else {
    for (row0 = 0; row0 < T; row0 += 8) {
      const int M = std::min(8, T - row0);
      eng.step(input.data() + row0, M, greedy, out);
    }
  }
  const double pre_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("prefill %d tokens in %.3f s (%s, with per-layer checks)\n", T, pre_s,
              use_prefill ? "prefill() + one step" : "eager 8-row steps");
  std::printf("layer  stream rel_rms (max_abs)   attn_mixed  mixer_out  mlp_mixed  moe_out   (rel_rms vs oracle)\n");
  for (int l = 0; l < D::kLayers; ++l) {
    std::printf("  L%02d  %.2e (%.4g)  ", l, err[l].rel(), err[l].maxabs);
    for (auto* pn : pnames) {
      auto it = perr.find(std::to_string(l) + pn);
      if (it == perr.end()) std::printf("   -      ");
      else std::printf(" %.2e ", it->second.rel());
    }
    std::printf("\n");
  }
  eng.set_layer_hook(nullptr);
  eng.set_probe_hook(nullptr);
  if (force_route) eng.set_route_override(nullptr);
  const int first = out[(T - 1) % 8];
  std::printf("prefill next token: engine %d, oracle %d  %s\n", first, gen[0], first == gen[0] ? "OK" : "MISMATCH");
  fails += first != gen[0];

  // ---- 2. teacher-forced decode ----
  int tf_bad = 0, tf_bad_clear = 0;
  double max_dlogit = 0;
  for (int s = 1; s < static_cast<int>(gen.size()); ++s) {
    eng.step(&gen[s - 1], 1, greedy, out);
    const float* tl = top20.as<float>() + static_cast<size_t>(s) * 20;
    const float margin = tl[0] - tl[1];
    // engine's logit of the oracle's top token vs the oracle's value
    float v;
    const int32_t otop = static_cast<int32_t>(top20id.as<int64_t>()[static_cast<size_t>(s) * 20]);
    RecView r0{eng.records(0)}, r1{eng.records(1)};
    if (r0.find(otop, &v) || r1.find(otop, &v)) max_dlogit = std::max(max_dlogit, std::fabs(static_cast<double>(v - tl[0])));
    if (out[0] != gen[s]) {
      ++tf_bad;
      const bool clear = margin > 0.25f;
      tf_bad_clear += clear;
      std::printf("  step %3d: engine %d, oracle %d (oracle top1-top2 margin %.4g)%s\n", s, out[0], gen[s], margin,
                  clear ? "  <-- not a near-tie" : "");
    }
  }
  std::printf("teacher-forced decode: %d / %zu steps differ, %d of them with an oracle margin > 0.25; "
              "max |logit(oracle top) - oracle| = %.4g\n",
              tf_bad, gen.size() - 1, tf_bad_clear, max_dlogit);
  fails += tf_bad_clear;

  // ---- 3. free-running greedy ----
  eng.reset();
  int tok;
  if (use_prefill) {
    eng.prefill(input.data(), T - 1, input[T - 1]);
    eng.step(&input[T - 1], 1, greedy, out);
    tok = out[0];
  } else {
    for (int r0 = 0; r0 < T; r0 += 8) eng.step(input.data() + r0, std::min(8, T - r0), greedy, out);
    tok = out[(T - 1) % 8];
  }
  int same = 0;
  t0 = std::chrono::steady_clock::now();
  int steps = 0;
  for (int s = 0; s < static_cast<int>(gen.size()); ++s) {
    if (tok != gen[s]) break;
    ++same;
    if (s + 1 == static_cast<int>(gen.size())) break;
    eng.step(&tok, 1, greedy, out);
    ++steps;
    tok = out[0];
  }
  const double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("free-running greedy: first %d of %zu tokens identical to the oracle (%.1f tok/s eager)\n", same,
              gen.size(), steps / std::max(dec_s, 1e-9));
  return fails;
}

// prefill() against the 8-row step path on one long prompt (text from `file`, cut to n tokens, then a
// question): timing of both, the final-layer stream of every prompt row, the next-token candidates,
// a greedy continuation, and speculative decoding after each (its drafts read the MTP caches the
// prefill wrote). With profile (a profiling cluster) also the device time of one prefill() by section.
int run_prefill_check(model::Qwen4& eng, const std::string& model_dir, int n, const std::string& file, int gen_n,
                      bool profile) {
  constexpr int S = D::kStream;
  auto tk = tok::Tokenizer::from_dir(model_dir);
  const std::string text = oracle::slurp(file);
  std::vector<int32_t> body;
  while (static_cast<int>(body.size()) < n) {
    const auto t = tk.encode(text, false);
    body.insert(body.end(), t.begin(), t.end());
  }
  body.resize(n);
  tok::ChatMessage msg;
  msg.role = "user";
  msg.content = {tk.decode(body) + "\n\nSummarize the text above in three sentences."};
  tok::ChatOptions copt;
  copt.reasoning_effort = "off";
  const auto ids = tok::render_chat_tokens(tk, {msg}, copt);
  const int P = static_cast<int>(ids.size());
  std::printf("prompt %d tokens (%s)\n", P, file.c_str());
  LmSampleParams greedy;
  greedy.temperature = 0;
  eng.set_mtp(true);
  int32_t out[8];
  // the server's two ways to run all but the last token
  int step_rows = 8;
  auto steps = [&] {
    for (int r0 = 0; r0 < P - 1; r0 += step_rows) eng.step(ids.data() + r0, std::min(step_rows, P - 1 - r0), greedy, out);
  };
  auto pre = [&] { eng.prefill(ids.data(), P - 1, ids[P - 1]); };
  auto timed = [&](const std::function<void()>& f) {
    eng.reset();
    const auto t0 = std::chrono::steady_clock::now();
    f();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  };
  timed(pre);  // warm-up
  const double ts = timed(steps), tp = timed(pre);
  std::printf("time: 8-row steps %.3f s (%.0f tok/s), prefill() %.3f s (%.0f tok/s), %.1fx\n", ts, (P - 1) / ts, tp,
              (P - 1) / tp, ts / tp);

  // final-layer streams of every prompt row, the first token's candidates and a greedy continuation
  struct Run {
    std::vector<uint16_t> fin;
    std::vector<uint32_t> rec[2];
    std::vector<int32_t> gen;
  } run[3];
  // 0: 8-row steps, 1: prefill(), 2: 4-row steps (the noise between two step shapes, for scale)
  for (int k = 0; k < 3; ++k) {
    auto& R = run[k];
    step_rows = k == 2 ? 4 : 8;
    R.fin.assign(static_cast<size_t>(P) * S, 0);
    eng.set_layer_hook([&](int l, int pos0, int M, const uint16_t* h, sycl::queue& q) {
      if (l != D::kLayers - 1 || pos0 >= P) return;
      q.memcpy(R.fin.data() + static_cast<size_t>(pos0) * S, h, static_cast<size_t>(std::min(M, P - pos0)) * S * 2).wait();
    });
    eng.reset();
    k == 1 ? pre() : steps();
    eng.step(&ids[P - 1], 1, greedy, out);
    for (int r = 0; r < 2; ++r) R.rec[r].assign(eng.records(r), eng.records(r) + kLmRecordWords);
    eng.set_layer_hook(nullptr);
    R.gen.push_back(out[0]);
    for (int g = 1; g < gen_n; ++g) {
      eng.step(&R.gen.back(), 1, greedy, out);
      R.gen.push_back(out[0]);
    }
  }
  // final-layer streams against the 8-row steps, overall and per block of 256 positions
  for (int k : {1, 2}) {
    Err all, last;
    std::vector<Err> blk((P + 255) / 256);
    std::vector<std::pair<double, int>> worst;
    for (int i = 0; i < P; ++i) {
      const size_t o = static_cast<size_t>(i) * S;
      Err row;
      row.add(run[k].fin.data() + o, run[0].fin.data() + o, S);
      all.add(run[k].fin.data() + o, run[0].fin.data() + o, S);
      blk[i / 256].add(run[k].fin.data() + o, run[0].fin.data() + o, S);
      if (i == P - 1) last = row;
      worst.emplace_back(row.rel(), i);
    }
    std::sort(worst.rbegin(), worst.rend());
    std::printf("final-layer stream, %s vs 8-row steps: rel_rms %.2e (max abs %.4g) over %d rows; last row %.2e\n",
                k == 1 ? "prefill()" : "4-row steps", all.rel(), all.maxabs, P, last.rel());
    std::printf("  per 256 positions:");
    for (auto& b : blk) std::printf(" %.2e", b.rel());
    std::printf("\n  worst rows:");
    for (int i = 0; i < 6 && i < P; ++i) std::printf(" %d (%.2e)", worst[i].second, worst[i].first);
    std::printf("\n");
  }
  {
    RecView a0{run[0].rec[0].data()}, a1{run[0].rec[1].data()}, b0{run[1].rec[0].data()}, b1{run[1].rec[1].data()};
    auto top = [](RecView x, RecView y, int32_t* id) {
      const bool second = y.value(0) > x.value(0);
      *id = second ? y.id(0) : x.id(0);
      return second ? y.value(0) : x.value(0);
    };
    int32_t ia, ib;
    const float va = top(a0, a1, &ia), vb = top(b0, b1, &ib);
    std::printf("next token: steps %d (logit %.4f), prefill %d (logit %.4f)  %s\n", ia, va, ib, vb,
                ia == ib ? "same" : "DIFFERENT");
  }
  int same = 0, same4 = 0;
  while (same < gen_n && run[0].gen[same] == run[1].gen[same]) ++same;
  while (same4 < gen_n && run[0].gen[same4] == run[2].gen[same4]) ++same4;
  std::printf("greedy continuation: prefill() first %d of %d tokens as the 8-row steps (4-row steps: %d)\n", same,
              gen_n, same4);
  std::printf("  steps  : %s\n", tk.decode(std::vector<int32_t>(run[0].gen.begin(), run[0].gen.begin() + std::min(gen_n, 48))).c_str());
  if (same < gen_n)
    std::printf("  prefill: %s\n", tk.decode(std::vector<int32_t>(run[1].gen.begin(), run[1].gen.begin() + std::min(gen_n, 48))).c_str());

  // speculative decoding right after each (MTP caches of the prompt)
  model::Qwen4::SpecConfig sc;
  for (int k = 0; k < 2; ++k) {
    eng.reset();
    k == 0 ? steps() : pre();
    eng.step(&ids[P - 1], 1, greedy, out);
    std::vector<int32_t> g{out[0]};
    const auto st = eng.spec_generate(out[0], 255, sc, g, &greedy);
    std::printf("spec after %-7s: %.2f tokens/cycle, drafts %d accepted %d (%.3f)\n", k == 0 ? "steps" : "prefill",
                255.0 / st.cycles, st.drafted, st.accepted, st.drafted ? double(st.accepted) / st.drafted : 0.0);
  }
  if (profile) {
    eng.reset();
    eng.set_profile(true);
    eng.take_profile(0), eng.take_profile(1);
    pre();
    eng.set_profile(false);
    for (int r = 0; r < eng.cards(); ++r) {
      std::map<std::string, std::pair<double, int>> agg;
      double total = 0;
      for (auto& [k, v] : eng.take_profile(r)) agg[k].first += v, agg[k].second++, total += v;
      std::vector<std::pair<double, std::string>> rows;
      for (auto& [k, v] : agg) rows.emplace_back(v.first, k);
      std::sort(rows.rbegin(), rows.rend());
      std::printf("rank %d: prefill device time %.1f ms (%.0f tok/s)\n", r, total, (P - 1) / total * 1e3);
      for (auto& [t, k] : rows)
        std::printf("  %-16s %8.2f ms  %5.1f%%  (%d calls, %.1f us each)\n", k.c_str(), t, 100 * t / total,
                    agg[k].second, 1000 * t / agg[k].second);
    }
  }
  return same == gen_n ? 0 : 1;
}

// Teacher-forced NLL of a plain text (no chat template), like qwen4-xpu/ppl_check.py with vLLM
// prompt_logprobs: mean -log p(t_i | t_<i) over i >= 1.
int run_ppl(model::Qwen4& eng, const std::string& model_dir, const std::string& path) {
  auto tk = tok::Tokenizer::from_dir(model_dir);
  const auto ids = tk.encode(oracle::slurp(path), false);
  LmSampleParams greedy;
  greedy.temperature = 0;
  eng.reset();
  int32_t out[8];
  float lp[8];
  double nll = 0;
  long n = 0;
  auto t0 = std::chrono::steady_clock::now();
  for (size_t r0 = 0; r0 < ids.size(); r0 += 8) {
    const int M = static_cast<int>(std::min<size_t>(8, ids.size() - r0));
    int32_t tgt[8];
    for (int m = 0; m < M; ++m) tgt[m] = r0 + m + 1 < ids.size() ? ids[r0 + m + 1] : 0;
    eng.set_scoring(tgt, lp);
    eng.step(ids.data() + r0, M, greedy, out);
    for (int m = 0; m < M; ++m)
      if (r0 + m + 1 < ids.size()) nll -= lp[m], ++n;
  }
  const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("PPL %s tokens %ld nll %.4f ppl %.3f  (%.1f s)\n", path.c_str(), n, nll / n, std::exp(nll / n), s);
  return 0;
}

// Decode N tokens after a short prompt with per-call device profiling; prints ms per token by label.
int run_profile(model::Qwen4& eng, int n) {
  LmSampleParams greedy;
  greedy.temperature = 0;
  eng.reset();
  int32_t tok = 9707, out[8];
  for (int i = 0; i < 8; ++i) eng.step(&tok, 1, greedy, out), tok = out[0];
  eng.set_profile(true);
  eng.take_profile(0), eng.take_profile(1);
  for (int i = 0; i < n; ++i) eng.step(&tok, 1, greedy, out), tok = out[0];
  eng.set_profile(false);
  for (int r = 0; r < eng.cards(); ++r) {
    std::map<std::string, std::pair<double, int>> agg;
    double total = 0;
    for (auto& [k, v] : eng.take_profile(r)) agg[k].first += v, agg[k].second++, total += v;
    std::vector<std::pair<double, std::string>> rows;
    for (auto& [k, v] : agg) rows.emplace_back(v.first, k);
    std::sort(rows.rbegin(), rows.rend());
    std::printf("rank %d: device time %.3f ms per token\n", r, total / n);
    for (auto& [t, k] : rows)
      std::printf("  %-16s %7.3f ms  %5.1f%%  (%d calls/token, %.1f us each)\n", k.c_str(), t / n, 100 * t / total,
                  agg[k].second / n, 1000 * t / agg[k].second);
  }
  return 0;
}

// Graph-mode decode timing without text: n greedy steps after an 8-token warm-up.
// Steps of M tokens each (M > 1: the cost of a speculative verify step of M rows).
// Prefill throughput over prompt sizes (plain text tokens), with micro-batch pairing off and at a few
// split thresholds: best of 3 runs each.
int run_prefill_bench(model::Qwen4& eng, const std::string& model_dir, const std::string& sizes, const std::string& file) {
  auto tk = tok::Tokenizer::from_dir(model_dir);
  const std::string text = oracle::slurp(file);
  std::vector<int32_t> ids;
  std::vector<int> ns;
  for (size_t a = 0; a < sizes.size();) {
    size_t b = sizes.find(',', a);
    if (b == std::string::npos) b = sizes.size();
    ns.push_back(std::stoi(sizes.substr(a, b - a)));
    a = b + 1;
  }
  const int need = *std::max_element(ns.begin(), ns.end()) + 1;
  while (static_cast<int>(ids.size()) < need) {
    const auto t = tk.encode(text, false);
    ids.insert(ids.end(), t.begin(), t.end());
  }
  // split thresholds to compare (CROCINFER_PF_BENCH_SPLITS, 0: unpaired)
  std::vector<int> splits;
  const std::string sl = std::getenv("CROCINFER_PF_BENCH_SPLITS") ? std::getenv("CROCINFER_PF_BENCH_SPLITS") : "0,128,160,256";
  for (size_t a = 0; a < sl.size();) {
    size_t b = sl.find(',', a);
    if (b == std::string::npos) b = sl.size();
    splits.push_back(std::stoi(sl.substr(a, b - a)));
    a = b + 1;
  }
  std::printf("prefill tok/s  ");
  for (int sp : splits) std::printf(" %9s", sp ? ("split" + std::to_string(sp)).c_str() : "one");
  std::printf("\n");
  for (int n : ns) {
    std::printf("  n=%-6d     ", n);
    for (int sp : splits) {
      eng.set_prefill_pairing(sp > 0, sp);
      double best = 1e30;
      for (int rep = 0; rep < 3; ++rep) {
        eng.reset();
        const auto t0 = std::chrono::steady_clock::now();
        eng.prefill(ids.data(), n, ids[n]);
        best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
      }
      std::printf(" %9.0f", n / best);
    }
    std::printf("\n");
  }
  eng.set_prefill_pairing(true, 160);
  return 0;
}

int run_decode_bench(model::Qwen4& eng, int n, int M) {
  LmSampleParams greedy;
  greedy.temperature = 0;
  eng.reset();
  int32_t tok[8] = {9707, 11, 1879, 13, 576, 323, 264, 1352}, out[8];
  auto next = [&] {
    tok[0] = out[0] % 200000;
    for (int m = 1; m < M; ++m) tok[m] = out[m - 1] % 200000;
  };
  for (int i = 0; i < 8; ++i) eng.step(tok, M, greedy, out), next();
  std::vector<double> ms(n);
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < n; ++i) {
    const auto ts = std::chrono::steady_clock::now();
    eng.step(tok, M, greedy, out), next();
    ms[i] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts).count();
    if (ms[i] > 50)
      std::fprintf(stderr, "slow decode step %d: %.1f ms (ended at unix %.3f)\n", i, ms[i],
                   std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count());
  }
  const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::vector<double> sorted = ms;
  std::sort(sorted.begin(), sorted.end());
  if (M == 1)
    std::printf("decode %d steps: %.3f ms/token, %.1f tok/s (median step %.3f ms, max %.1f ms)\n", n, 1e3 * s / n,
                n / s, sorted[n / 2], sorted[n - 1]);
  else
    std::printf("decode %d steps of M=%d: %.3f ms/step (median %.3f ms, max %.1f ms)\n", n, M, 1e3 * s / n,
                sorted[n / 2], sorted[n - 1]);
  return 0;
}

// MTP check: greedy-generate n tokens for each of three prompts (en / zh / code, as the plugin's
// lang_bench), keep the main model's final stream at every position, then run the MTP layer
// teacher-forced over the whole sequence (rows of 8) and count how often its draft for position
// i + 2 equals the main model's token there (first-draft acceptance, generated region only).
int run_mtp_check(model::Qwen4& eng, const std::string& model_dir, int n_gen) {
  auto tk = tok::Tokenizer::from_dir(model_dir);
  const std::pair<const char*, const char*> prompts[] = {
      {"en", "Write a long, detailed story about a lighthouse keeper who finds a message in a bottle."},
      {"zh", "請用繁體中文寫一篇很長的故事，主角是一位在燈塔工作的守塔人，某天撿到一個漂流瓶。"},
      {"code", "Write a complete Python implementation of a red-black tree with insert, delete and search, with comments."},
  };
  LmSampleParams greedy;
  greedy.temperature = 0;
  constexpr int S = 8192;
  for (const auto& [name, text] : prompts) {
    tok::ChatMessage msg;
    msg.role = "user";
    msg.content = {text};
    tok::ChatOptions opt;
    opt.reasoning_effort = "off";
    std::vector<int32_t> seq = tok::render_chat_tokens(tk, {msg}, opt);
    const int P = static_cast<int>(seq.size());
    std::vector<uint16_t> hid(static_cast<size_t>(P + n_gen) * S);
    eng.reset();
    int32_t out[8], next = 0;
    for (int r0 = 0; r0 < P; r0 += 8) {
      const int M = std::min(8, P - r0);
      eng.step(seq.data() + r0, M, greedy, out);
      eng.last_hidden(hid.data() + static_cast<size_t>(r0) * S, M);
      next = out[M - 1];
    }
    for (int g = 0; g < n_gen; ++g) {
      seq.push_back(next);
      eng.step(&next, 1, greedy, out);
      eng.last_hidden(hid.data() + static_cast<size_t>(P + g) * S, 1);
      next = out[0];
    }
    seq.push_back(next);  // the main model's token after the last position
    const int T = P + n_gen;  // positions with a stream
    int hit = 0, total = 0;
    std::string shown;
    for (int i0 = 0; i0 + 1 < T; i0 += 8) {
      const int M = std::min(8, T - 1 - i0);
      int32_t dr[8];
      eng.mtp_step(hid.data() + static_cast<size_t>(i0) * S, seq.data() + i0 + 1, i0, M, dr);
      for (int m = 0; m < M; ++m) {
        const int i = i0 + m;
        if (i + 2 < P) continue;
        ++total;
        hit += dr[m] == seq[i + 2];
      }
    }
    std::printf("mtp check %-4s: prompt %d, generated %d, first-draft acceptance %.3f (%d / %d)\n", name, P, n_gen,
                total ? double(hit) / total : 0.0, hit, total);
    std::fflush(stdout);
  }
  return 0;
}

// Speculative decoding bench on the lang_bench prompts: n greedy tokens each (EOS ignored), two
// rounds, the second timed. With compare, also decodes without drafts and reports the first token
// where the two outputs part (verify steps run M > 1 kernels, so late divergence is expected).
int run_spec_bench(model::Qwen4& eng, const std::string& model_dir, int n, const model::Qwen4::SpecConfig& cfg,
                   bool compare, bool text, float temp) {
  auto tk = tok::Tokenizer::from_dir(model_dir);
  const std::pair<const char*, const char*> prompts[] = {
      {"en", "Write a long, detailed story about a lighthouse keeper who finds a message in a bottle."},
      {"zh", "請用繁體中文寫一篇很長的故事，主角是一位在燈塔工作的守塔人，某天撿到一個漂流瓶。"},
      {"code", "Write a complete Python implementation of a red-black tree with insert, delete and search, with comments."},
  };
  LmSampleParams greedy;
  greedy.temperature = 0;
  // --spec-temp T > 0: sampled speculation (top-k 20, top-p 0.95, a fixed seed)
  LmSampleParams sp = greedy;
  if (temp > 0) sp = LmSampleParams{}, sp.temperature = temp, sp.seed = 1;
  auto prefill = [&](const std::vector<int32_t>& ids) {
    eng.reset();
    int32_t out[8], last = 0;
    for (size_t r0 = 0; r0 < ids.size(); r0 += 8) {
      const int M = static_cast<int>(std::min<size_t>(8, ids.size() - r0));
      eng.step(ids.data() + r0, M, sp, out);
      last = out[M - 1];
    }
    return last;
  };
  for (int round = 0; round < 2; ++round) {
    for (const auto& [name, text] : prompts) {
      tok::ChatMessage msg;
      msg.role = "user";
      msg.content = {text};
      tok::ChatOptions opt;
      opt.reasoning_effort = "off";
      const auto ids = tok::render_chat_tokens(tk, {msg}, opt);
      eng.set_mtp(true);
      const int32_t first = prefill(ids);
      std::vector<int32_t> gen{first};
      const auto t0 = std::chrono::steady_clock::now();
      const auto st = eng.spec_generate(first, n - 1, cfg, gen, &sp);
      const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      if (round == 0) continue;
      std::printf("spec %-4s: %d tokens %.1f tok/s | %d cycles, %.2f tokens/cycle, drafts %d accepted %d (%.3f), %d draft steps\n",
                  name, n, (n - 1) / s, st.cycles, double(n - 1) / st.cycles, st.drafted, st.accepted,
                  st.drafted ? double(st.accepted) / st.drafted : 0.0, st.draft_steps);
      if (text) {
        std::vector<int32_t> head(gen.begin(), gen.begin() + std::min<size_t>(gen.size(), 40));
        std::printf("      text: %s\n", tk.decode(head).c_str());
      }
      if (compare && temp <= 0) {
        eng.set_mtp(false);
        int32_t t = prefill(ids), o[8];
        int diverge = -1;
        for (int i = 0; i < n; ++i) {
          if (t != gen[i]) {
            diverge = i;
            break;
          }
          eng.step(&t, 1, greedy, o);
          t = o[0];
        }
        std::printf("      plain decode: %s\n", diverge < 0 ? "identical" : ("first difference at token " + std::to_string(diverge)).c_str());
      }
      std::fflush(stdout);
    }
  }
  return 0;
}

// --bench-prompts DIR: the prompts in DIR/{en,zh,code}.txt (user messages, reasoning off), timed as
// --spec-bench times them: 8-row steps over the prompt, n greedy tokens (EOS ignored), two rounds per
// drafts value with the second timed. drafts 0: plain steps; else MTP speculation with max_draft =
// drafts (the adaptive draft count of sc otherwise). One result line per prompt and drafts value.
int run_prompts_bench(model::Qwen4& eng, const std::string& model_dir, const std::string& dir, int n,
                      const std::vector<int>& drafts, model::Qwen4::SpecConfig sc) {
  auto tk = tok::Tokenizer::from_dir(model_dir);
  LmSampleParams greedy;
  greedy.temperature = 0;
  std::vector<std::pair<std::string, std::vector<int32_t>>> prompts;
  for (auto& [name, text] : tools::bench_prompts(dir)) {
    tok::ChatMessage msg;
    msg.role = "user";
    msg.content = {text};
    tok::ChatOptions opt;
    opt.reasoning_effort = "off";
    prompts.emplace_back(name, tok::render_chat_tokens(tk, {msg}, opt));
  }
  std::printf("prompt bench: %d greedy tokens per prompt, EOS ignored, reasoning off; second of two rounds\n", n);
  std::map<std::string, std::vector<int32_t>> plain;
  for (int d : drafts) {
    const bool spec = d > 0;
    sc.max_draft = d;
    for (int round = 0; round < 2; ++round) {
      for (const auto& [name, ids] : prompts) {
        eng.set_mtp(spec);
        eng.reset();
        int32_t out[8];
        const auto tp = std::chrono::steady_clock::now();
        for (size_t r0 = 0; r0 < ids.size(); r0 += 8)
          eng.step(ids.data() + r0, static_cast<int>(std::min<size_t>(8, ids.size() - r0)), greedy, out);
        const double pre_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp).count();
        const int32_t first = out[(ids.size() - 1) % 8];
        std::vector<int32_t> gen{first};
        model::Qwen4::SpecStats st;
        const auto t0 = std::chrono::steady_clock::now();
        if (spec) {
          st = eng.spec_generate(first, n - 1, sc, gen, &greedy);
        } else {
          int32_t t = first;
          for (int i = 1; i < n; ++i) {
            eng.step(&t, 1, greedy, out);
            t = out[0];
            gen.push_back(t);
          }
        }
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (round == 0) continue;
        tools::BenchResult r;
        r.prompt = name;
        r.drafts = d;
        r.prompt_tokens = static_cast<int>(ids.size());
        r.prefill_s = pre_s;
        r.decode_tokens = n - 1;
        r.decode_s = s;
        r.cycles = st.cycles, r.drafted = st.drafted, r.accepted = st.accepted;
        if (!spec) {
          plain[name] = gen;
        } else if (auto it = plain.find(name); it != plain.end()) {
          const size_t m = std::min(it->second.size(), gen.size());
          size_t eq = 0;
          while (eq < m && it->second[eq] == gen[eq]) ++eq;
          r.plain_match = static_cast<int>(eq), r.compared = static_cast<int>(m);
        }
        std::vector<int32_t> head(gen.begin(), gen.begin() + std::min<size_t>(gen.size(), 40));
        std::printf("=== %s, %s: %s\n", name.c_str(), spec ? ("max " + std::to_string(d) + " drafts").c_str() : "plain decoding",
                    tk.decode(head).c_str());
        tools::print_result(r);
      }
    }
  }
  return 0;
}

int run_prompt(model::Qwen4& eng, const std::string& model_dir, const std::string& prompt, int max_new, float temp) {
  auto tk = tok::Tokenizer::from_dir(model_dir);
  tok::ChatMessage msg;
  msg.role = "user";
  msg.content = {prompt};
  tok::ChatOptions opt;
  opt.reasoning_effort = "off";
  const auto ids = tok::render_chat_tokens(tk, {msg}, opt);
  LmSampleParams sp;
  sp.temperature = temp;
  sp.seed = 1;
  eng.reset();
  int32_t out[8];
  auto t0 = std::chrono::steady_clock::now();
  for (size_t r0 = 0; r0 < ids.size(); r0 += 8)
    eng.step(ids.data() + r0, static_cast<int>(std::min<size_t>(8, ids.size() - r0)), sp, out);
  const double pre_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  int tok = out[(ids.size() - 1) % 8];
  std::vector<int32_t> gen;
  t0 = std::chrono::steady_clock::now();
  for (int s = 0; s < max_new; ++s) {
    gen.push_back(tok);
    if (tok == tk.eos_id() || tok == tk.pad_id()) break;
    const auto ts = std::chrono::steady_clock::now();
    eng.step(&tok, 1, sp, out);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts).count();
    if (ms > 50) std::fprintf(stderr, "slow decode step %d: %.1f ms\n", s, ms);
    tok = out[0];
  }
  const double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("%s\n", tk.decode(gen).c_str());
  std::printf("--- prompt %zu tokens, prefill %.2f s (%.1f tok/s); %zu tokens generated, %.1f tok/s decode\n",
              ids.size(), pre_s, ids.size() / pre_s, gen.size(), (gen.size() - 1) / std::max(dec_s, 1e-9));
  return 0;
}

}  // namespace

// Image prompt against ref/oracle/run_vision_oracle.py's dump: its expanded token ids and image features
// (or this engine's own, later), M-RoPE layout, prefill(), then teacher-forced greedy steps along the
// oracle's tokens, comparing the next token and the engine's logit of the oracle's top token.
int run_image_check(model::Qwen4& eng, const std::string& dir, const std::string& model_dir) {
  auto slurp = [](const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + path);
    std::string d;
    char buf[1 << 16];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) d.append(buf, n);
    std::fclose(f);
    return d;
  };
  const json::Value meta = json::parse(slurp(dir + "/meta.json"));
  std::vector<int32_t> ids;
  for (const auto& v : meta.at("input_ids").as_array()) ids.push_back(static_cast<int32_t>(v.as_int()));
  const int slot = static_cast<int>(meta.at("image_span")[0].as_int()), count = static_cast<int>(meta.at("image_span")[1].as_int());
  const auto& g = meta.at("grid_thw")[0];
  const int gh = static_cast<int>(g[1].as_int()) / 2, gw = static_cast<int>(g[2].as_int()) / 2;
  if (gh * gw != count) throw std::runtime_error("image grid and span disagree");
  const std::string feats = slurp(dir + "/image_embeds.bf16");
  if (feats.size() != static_cast<size_t>(count) * 2048 * 2) throw std::runtime_error("image_embeds.bf16 has the wrong size");
  std::vector<int32_t> gen;
  if (const json::Value* g2 = meta.find("generated"))
    for (const auto& v : g2->as_array()) gen.push_back(static_cast<int32_t>(v.as_int()));

  eng.reset();
  eng.set_image_layout({{slot, gh, gw}});
  for (int r = 0; r < eng.cards(); ++r) eng.image_buffer_upload(r, feats.data(), feats.size());
  eng.set_image_features({{slot, count, 0}});
  LmSampleParams greedy;
  int32_t out[8];
  const int L = static_cast<int>(ids.size());
  const auto t0 = std::chrono::steady_clock::now();
  eng.prefill(ids.data(), L - 1, ids[L - 1]);
  eng.step(&ids[L - 1], 1, greedy, out);
  const double pre_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("image prompt: %d tokens (image %d..%d, grid %dx%d), prefill + step %.3f s\n", L, slot, slot + count - 1, gh, gw,
              pre_s);
  if (gen.empty()) {  // no oracle tokens: free-running greedy
    const auto tk = tok::Tokenizer::from_dir(model_dir);
    std::vector<int32_t> mine{out[0]};
    for (int s = 1; s < 48 && mine.back() != tk.eos_id(); ++s) {
      eng.step(&mine.back(), 1, greedy, out);
      mine.push_back(out[0]);
    }
    std::printf("engine text: %s\n", tk.decode(mine).c_str());
    eng.set_image_features({});
    eng.set_image_layout({});
    return 0;
  }
  const auto& top20 = meta.at("top20");
  int bad = 0, bad_clear = 0;
  double max_dl = 0;
  std::vector<int32_t> eng_gen;
  for (size_t s = 0; s < gen.size(); ++s) {
    if (s > 0) eng.step(&gen[s - 1], 1, greedy, out);
    eng_gen.push_back(out[0]);
    const auto& t = top20[s];
    const int32_t otop = static_cast<int32_t>(t.at("ids")[0].as_int());
    const float l0 = static_cast<float>(t.at("logits")[0].as_double()), l1 = static_cast<float>(t.at("logits")[1].as_double());
    float v;
    RecView r0{eng.records(0)}, r1{eng.records(1)};
    if (r0.find(otop, &v) || r1.find(otop, &v)) max_dl = std::max(max_dl, std::fabs(static_cast<double>(v - l0)));
    if (out[0] != gen[s]) {
      ++bad;
      bad_clear += l0 - l1 > 0.25f;
      std::printf("  step %2zu: engine %d, oracle %d (oracle margin %.3g)\n", s, out[0], gen[s], l0 - l1);
    }
  }
  std::printf("teacher-forced: %d / %zu steps differ (%d with margin > 0.25), max |logit(oracle top) - oracle| = %.4g\n", bad,
              gen.size(), bad_clear, max_dl);
  std::printf("oracle text: %s\n", meta.at("generated_text").as_string().c_str());
  eng.set_image_features({});
  eng.set_image_layout({});
  return bad_clear > 0 ? 1 : 0;
}

int main(int argc, char** argv) {
  const std::string packs = arg(argc, argv, "--packs");
  if (packs.empty()) {
    std::fprintf(stderr, "usage: crocinfer-run --packs DIR (--oracle DUMPDIR/<prompt> | --model DIR --prompt TEXT)\n"
                         "       (Qwen4-35B-A3B, or NemoChonk Nano when --model / --packs hold it: see src/tools/run_nano.cpp)\n");
    return 2;
  }
  try {
    if (tools::is_nano(packs, arg(argc, argv, "--model"))) return tools::run_nano(argc, argv);
    const int prof_n = std::stoi(arg(argc, argv, "--profile", "0"));
    const bool pf_prof = arg(argc, argv, "--prefill-profile", "0") != "0";
    // one or two cards, as the packs were made (crocinfer-pack --world)
    rt::Cluster cl(io::require_pack_set(packs, "qwen4-35b-a3b"), prof_n > 0 || pf_prof);
    model::Qwen4Options opt;
    opt.capacity = std::stoi(arg(argc, argv, "--capacity", "8192"));
    opt.prefill_chunk = std::stoi(arg(argc, argv, "--prefill-chunk", std::to_string(opt.prefill_chunk)));
    model::Qwen4 eng(cl, packs, opt);
    std::printf("loaded in %.1f s\n", eng.load_seconds());
    eng.set_use_graphs(arg(argc, argv, "--graphs", "1") != "0");
    const std::string odir = arg(argc, argv, "--oracle");
    if (!odir.empty()) {
      const int f = run_oracle(eng, odir, arg(argc, argv, "--prefill", "0") != "0");
      std::printf(f ? "ORACLE CHECK: FAILED\n" : "ORACLE CHECK: passed\n");
      return f ? 1 : 0;
    }
    if (prof_n > 0) return run_profile(eng, prof_n);
    const std::string img_dir = arg(argc, argv, "--image-check");
    if (!img_dir.empty()) return run_image_check(eng, img_dir, arg(argc, argv, "--model"));
    const int pf_n = std::stoi(arg(argc, argv, "--prefill-check", "0"));
    if (pf_n > 0)
      return run_prefill_check(eng, arg(argc, argv, "--model"), pf_n, arg(argc, argv, "--text-file", "bench/prompts/prefill.txt"),
                               std::stoi(arg(argc, argv, "--gen", "64")), pf_prof);
    const std::string pf_sizes = arg(argc, argv, "--prefill-bench", "");
    const std::string bench_dir = arg(argc, argv, "--bench-prompts");
    if (!bench_dir.empty()) {
      model::Qwen4::SpecConfig sc;
      sc.first_prob = std::stof(arg(argc, argv, "--first-prob", std::to_string(sc.first_prob)));
      sc.min_cum = std::stof(arg(argc, argv, "--min-cum", std::to_string(sc.min_cum)));
      sc.run_cum = std::stof(arg(argc, argv, "--run-cum", std::to_string(sc.run_cum)));
      const auto drafts = tools::parse_int_list(arg(argc, argv, "--spec", std::to_string(sc.max_draft)));
      for (int d : drafts)
        if (d < 0 || d > 7) throw std::runtime_error("--spec takes 0..7 drafts per cycle");
      int rc = run_prompts_bench(eng, arg(argc, argv, "--model"), bench_dir, std::stoi(arg(argc, argv, "--max-new", "300")),
                                 drafts, sc);
      if (!pf_sizes.empty())
        rc |= run_prefill_bench(eng, arg(argc, argv, "--model"), pf_sizes, arg(argc, argv, "--text-file", "bench/prompts/prefill.txt"));
      return rc;
    }
    if (!pf_sizes.empty())
      return run_prefill_bench(eng, arg(argc, argv, "--model"), pf_sizes, arg(argc, argv, "--text-file", "bench/prompts/prefill.txt"));
    const int dec_n = std::stoi(arg(argc, argv, "--decode-bench", "0"));
    if (dec_n > 0) return run_decode_bench(eng, dec_n, std::stoi(arg(argc, argv, "--decode-m", "1")));
    const int spec_n = std::stoi(arg(argc, argv, "--spec-bench", "0"));
    if (spec_n > 0) {
      model::Qwen4::SpecConfig sc;
      sc.max_draft = std::stoi(arg(argc, argv, "--max-draft", std::to_string(sc.max_draft)));
      sc.first_prob = std::stof(arg(argc, argv, "--first-prob", std::to_string(sc.first_prob)));
      sc.min_cum = std::stof(arg(argc, argv, "--min-cum", std::to_string(sc.min_cum)));
      sc.run_cum = std::stof(arg(argc, argv, "--run-cum", std::to_string(sc.run_cum)));
      return run_spec_bench(eng, arg(argc, argv, "--model"), spec_n, sc, arg(argc, argv, "--compare", "0") != "0",
                            arg(argc, argv, "--text", "0") != "0", std::stof(arg(argc, argv, "--spec-temp", "0")));
    }
    const int mtp_n = std::stoi(arg(argc, argv, "--mtp-check", "0"));
    if (mtp_n > 0) return run_mtp_check(eng, arg(argc, argv, "--model"), mtp_n);
    const int bench_m = std::stoi(arg(argc, argv, "--bench-sections", "0"));
    if (bench_m > 0) {
      for (auto& [k, v] : eng.bench_sections(bench_m)) std::printf("  %-14s %8.2f us\n", k.c_str(), v);
      return 0;
    }
    const std::string ppl = arg(argc, argv, "--ppl");
    if (!ppl.empty()) {
      size_t a = 0;
      while (a <= ppl.size()) {
        size_t b = ppl.find(',', a);
        if (b == std::string::npos) b = ppl.size();
        run_ppl(eng, arg(argc, argv, "--model"), ppl.substr(a, b - a));
        a = b + 1;
      }
      return 0;
    }
    return run_prompt(eng, arg(argc, argv, "--model"), arg(argc, argv, "--prompt", "Hello"),
                      std::stoi(arg(argc, argv, "--max-new", "128")), std::stof(arg(argc, argv, "--temp", "0")));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}

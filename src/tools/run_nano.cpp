// SPDX-License-Identifier: Apache-2.0
// crocinfer-run for NemoChonk-Nano-95B-A7B (Mistral 5 Nano) on both cards. run.cpp's main() hands over
// here when --model holds params.json + tekken.json (no config.json), or, without --model, when
// --packs holds the Nano packs.
//
//   crocinfer-run --packs DIR --model DIR [--prompt TEXT | --prompt-file FILE] [--system TEXT]
//           [--reasoning-effort low|high|max] [--max-new 1024] [--spec 2] [--ignore-eos]
//           [--temperature 1] [--top-p 1] [--min-p 0.005] [--seed 1] [--greedy] [--print-prompt]
//       A chat turn: the prompt is one user message (after an optional system message) rendered
//       like vLLM's mistral tokenizer mode (tokenizer/chat_mistral.h). Prints the reasoning and the
//       answer separately, then a result line (prefill and decode speed). --spec D: MTP drafts per
//       cycle (0..3; 0 = plain decoding). A list (--spec 0,1,2,3) runs the prompt once per value.
//       --print-prompt prints the prompt's token ids and exits without loading the model.
//   crocinfer-run --packs DIR --model DIR --bench-prompts DIR [options above]
//       The same for every DIR/{en,zh,code}.txt (the file's text is the user message).
//   crocinfer-run --packs DIR [--model DIR] --decode-bench N [--decode-m 1]
//       N plain decode steps of M rows after an 8-step warm-up, no text.
//   crocinfer-run --packs DIR --model DIR --prefill-bench 1024,8192,32768 [--text-file bench/prompts/prefill.txt]
//       prefill() of a prompt of N tokens (the text file's tokens, repeated), best of two runs; with
//       --spec > 0 (the default) the MTP layer's cache rows are written too, as crocinfer-serve does.
//       Runs before --bench-prompts when both are given.
//   crocinfer-run --packs DIR --model DIR --bench-prompts DIR --batch-check N [--slots 4]
//       Batched decoding: every slot (--slots, 2..8) takes one of the prompts (cycling, each with
//       its own system line), and runs N decode steps alone, then again together in step_batch;
//       slot 0 decodes greedily, the others sample (--temperature ..., seed 100 + slot). The two
//       runs must give the same tokens; prints the step times.
//   Common: --capacity 8192 (per slot) (a multiple of 64; prompt + output must fit), --prefill-chunk 1024.
//
// Sampling defaults are the model card's: temperature 1, top-p 1, min-p 0.005 (no top-k);
// --greedy is temperature 0. Speculation never changes greedy output (checked against plain
// decoding when a list holds 0), and sampled speculation follows the plain sampling distribution.
#include "tools/run_nano.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "io/json.h"
#include "model/nano.h"
#include "tokenizer/chat_mistral.h"
#include "tokenizer/tokenizer.h"

namespace crocinfer::tools {

namespace {

using model::Nano;
using model::NanoDims;
using clk = std::chrono::steady_clock;

std::string arg(int argc, char** argv, const std::string& key, const std::string& def = "") {
  for (int i = 1; i + 1 < argc; ++i)
    if (key == argv[i]) return argv[i + 1];
  return def;
}

bool file_exists(const std::string& p) { return static_cast<bool>(std::ifstream(p)); }

std::string slurp(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

double secs(clk::time_point a, clk::time_point b) { return std::chrono::duration<double>(b - a).count(); }

std::vector<int32_t> render_prompt(const tok::MistralChat& chat, const std::string& system, const std::string& user,
                                   const std::string& effort) {
  std::string m = "[";
  if (!system.empty()) m += "{\"role\":\"system\",\"content\":" + json::quote(system) + "},";
  m += "{\"role\":\"user\",\"content\":" + json::quote(user) + "}]";
  tok::MistralChatOptions o;
  o.reasoning_effort = json::Value::make_string(effort);
  return chat.tokens(chat.render(json::parse(m), o), {});
}

struct Gen {
  std::vector<int32_t> tokens;  // generated (the first from the prompt's last step), cut after </s>
  double prefill_s = 0, decode_s = 0;
  int produced = 0;  // tokens generated in total (a cycle may run past max_new or </s>)
  Nano::SpecStats st;
};

// prefill() of all but the last prompt token, step() of the last one (its next token is the first
// output), then plain steps or speculative cycles (drafts > 0) until max_new tokens or </s>.
Gen generate(Nano& nano, const std::vector<int32_t>& prompt, int max_new, int drafts, const LmSampleParams* sp,
             bool ignore_eos) {
  Gen g;
  nano.reset();
  nano.set_mtp(drafts > 0);
  const int body = static_cast<int>(prompt.size()) - 1;
  int32_t cur = prompt[body], nx = 0;
  const auto t0 = clk::now();
  if (body > 0) nano.prefill(prompt.data(), body, cur);
  nano.step(&cur, 1, &nx, nullptr, sp);
  const auto t1 = clk::now();
  g.prefill_s = secs(t0, t1);
  std::vector<int32_t>& out = g.tokens;
  out.push_back(nx);
  size_t scanned = 0;
  auto done = [&] {
    if (static_cast<int>(out.size()) >= max_new) return true;
    if (ignore_eos) return false;
    for (; scanned < out.size(); ++scanned)
      if (out[scanned] == NanoDims::kEos) return true;
    return false;
  };
  if (drafts > 0) {
    Nano::SpecConfig sc;
    sc.drafts = drafts;
    nano.spec_start(nx, sc, sp);
    while (!done()) nano.spec_cycle(out);
    g.st = nano.spec_stats();
  } else {
    while (!done()) {
      cur = out.back();
      nano.step(&cur, 1, &nx, nullptr, sp);
      out.push_back(nx);
    }
  }
  g.decode_s = secs(t1, clk::now());
  g.produced = static_cast<int>(out.size());
  if (!ignore_eos) {
    const auto e = std::find(out.begin(), out.end(), NanoDims::kEos);
    if (e != out.end()) out.erase(e + 1, out.end());
  }
  if (static_cast<int>(out.size()) > max_new) out.resize(max_new);
  return g;
}

// The reasoning ([THINK] .. [/THINK]) and the answer of a generation, control tokens left out
// (</s> is shown only when generation went on past it).
void print_text(const tok::MistralChat& chat, const std::vector<int32_t>& toks) {
  const auto& tk = chat.tokenizer();
  std::vector<int32_t> reasoning, answer;
  bool in_think = false, any_think = false;
  std::string ans_text;
  auto flush_answer = [&] {
    ans_text += tk.decode(answer);
    answer.clear();
  };
  for (size_t i = 0; i < toks.size(); ++i) {
    const int32_t t = toks[i];
    if (t == chat.think) {
      in_think = any_think = true;
    } else if (t == chat.think_end) {
      in_think = false;
    } else if (t == chat.eos) {
      if (i + 1 < toks.size()) flush_answer(), ans_text += "</s>";
    } else if (!tk.is_special(t)) {
      (in_think ? reasoning : answer).push_back(t);
    }
  }
  flush_answer();
  if (any_think) std::printf("--- reasoning\n%s\n", tk.decode(reasoning).c_str());
  std::printf("--- answer\n%s\n", ans_text.c_str());
}

int batch_check(Nano& nano, const std::vector<std::vector<int32_t>>& prompts, int n, const LmSampleParams& base) {
  const int S = nano.slots();
  std::vector<LmSampleParams> sp(S, base);
  sp[0].temperature = 0.0f;
  for (int s = 1; s < S; ++s) sp[s].seed = 100 + s;
  // the prompt, then its first token from a step of the slot alone
  auto start = [&](int s) {
    const auto& ids = prompts[s];
    nano.select(s);
    nano.reset();
    nano.set_mtp(false);
    nano.prefill(ids.data(), static_cast<int>(ids.size()) - 1);
    int32_t t;
    nano.step(&ids.back(), 1, &t, nullptr, &sp[s]);
    return t;
  };
  std::vector<std::vector<int32_t>> alone(S), batch(S);
  double t_alone = 0, t_batch = 0;
  for (int s = 0; s < S; ++s) {
    int32_t t = start(s);
    alone[s].push_back(t);
    const auto t0 = clk::now();
    for (int i = 1; i < n; ++i) nano.step(&t, 1, &t, nullptr, &sp[s]), alone[s].push_back(t);
    t_alone += secs(t0, clk::now());
  }
  std::vector<int> slots(S);
  std::vector<int32_t> tok(S), out(S);
  for (int s = 0; s < S; ++s) slots[s] = s, tok[s] = start(s), batch[s].push_back(tok[s]);
  const auto t0 = clk::now();
  for (int i = 1; i < n; ++i) {
    nano.step_batch(slots.data(), tok.data(), S, out.data(), sp.data());
    for (int s = 0; s < S; ++s) tok[s] = out[s], batch[s].push_back(out[s]);
  }
  t_batch = secs(t0, clk::now());
  int bad = 0;
  for (int s = 0; s < S; ++s) {
    int first = -1;
    for (int i = 0; i < n && first < 0; ++i)
      if (alone[s][i] != batch[s][i]) first = i;
    std::printf("slot %d (%s, prompt %zu tokens): %s\n", s, s == 0 ? "greedy" : "sampled", prompts[s].size(),
                first < 0 ? "same tokens" : ("differs from token " + std::to_string(first)).c_str());
    bad += first >= 0;
  }
  const double ms_alone = 1e3 * t_alone / (S * (n - 1)), ms_batch = 1e3 * t_batch / (n - 1);
  std::printf("alone %.2f ms/token (%.1f tok/s); batch of %d: %.2f ms/step, %.1f tok/s in all (%.2fx)\n", ms_alone,
              1e3 / ms_alone, S, ms_batch, S * 1e3 / ms_batch, S * ms_alone / ms_batch);
  std::printf(bad ? "FAILED\n" : "ALL OK\n");
  return bad ? 1 : 0;
}

int decode_bench(Nano& nano, int n, int M) {
  if (M < 1 || M > NanoDims::kMaxM) throw std::runtime_error("--decode-m must be 1..8");
  nano.reset();
  nano.set_mtp(false);
  int32_t tok[NanoDims::kMaxM] = {1, 3, 1784, 1263, 4, 1073, 2731, 1376}, out[NanoDims::kMaxM];
  auto next = [&] {
    tok[0] = out[0];
    for (int m = 1; m < M; ++m) tok[m] = out[m - 1];
  };
  for (int i = 0; i < 8; ++i) nano.step(tok, M, out), next();
  std::vector<double> ms(n);
  const auto t0 = clk::now();
  for (int i = 0; i < n; ++i) {
    const auto ts = clk::now();
    nano.step(tok, M, out), next();
    ms[i] = 1e3 * secs(ts, clk::now());
  }
  const double s = secs(t0, clk::now());
  std::sort(ms.begin(), ms.end());
  if (M == 1)
    std::printf("decode %d steps: %.3f ms/token, %.1f tok/s (median step %.3f ms, max %.1f ms)\n", n, 1e3 * s / n, n / s,
                ms[n / 2], ms[n - 1]);
  else
    std::printf("decode %d steps of M=%d: %.3f ms/step (median %.3f ms, max %.1f ms)\n", n, M, 1e3 * s / n, ms[n / 2],
                ms[n - 1]);
  return 0;
}

int prefill_bench(Nano& nano, const tok::Tokenizer& tk, const std::vector<int>& sizes, const std::string& file,
                  bool mtp, int capacity) {
  std::string text;
  if (file_exists(file)) {
    text = slurp(file);
  } else {
    std::fprintf(stderr, "(%s not found: a built-in paragraph is repeated instead)\n", file.c_str());
    text = "The lighthouse keeper climbed the spiral stairs every evening, counting the steps, checking the lamp, "
           "and writing the weather into a book that nobody else would ever read.\n";
  }
  const int need = *std::max_element(sizes.begin(), sizes.end()) + 1;
  if (need > capacity) throw std::runtime_error("--prefill-bench needs --capacity of at least " + std::to_string(need));
  std::vector<int32_t> ids{1};  // <s>
  const auto t = tk.encode(text, false);
  if (t.empty()) throw std::runtime_error(file + ": no tokens");
  while (static_cast<int>(ids.size()) < need) ids.insert(ids.end(), t.begin(), t.end());
  nano.set_mtp(mtp);
  std::printf("prefill tok/s%s (best of 2)\n", mtp ? " with the MTP rows" : "");
  for (int n : sizes) {
    double best = 1e30;
    for (int rep = 0; rep < 2; ++rep) {
      nano.reset();
      const auto t0 = clk::now();
      nano.prefill(ids.data(), n, ids[n]);
      best = std::min(best, secs(t0, clk::now()));
    }
    std::printf("  n=%-6d  %9.0f   (%.3f s)\n", n, n / best, best);
    std::fflush(stdout);
  }
  nano.reset();
  return 0;
}

}  // namespace

bool has_flag(int argc, char** argv, const char* flag) {
  for (int i = 1; i < argc; ++i)
    if (std::strcmp(argv[i], flag) == 0) return true;
  return false;
}

std::vector<int> parse_int_list(const std::string& s) {
  std::vector<int> v;
  std::string cur;
  for (size_t i = 0; i <= s.size(); ++i) {
    const char c = i < s.size() ? s[i] : ',';
    if (c == ',' || c == ' ') {
      if (!cur.empty()) v.push_back(std::stoi(cur)), cur.clear();
    } else {
      cur += c;
    }
  }
  if (v.empty()) throw std::runtime_error("empty number list: '" + s + "'");
  return v;
}

std::string read_prompt_file(const std::string& path) {
  std::string s = slurp(path);
  while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
  return s;
}

std::vector<std::pair<std::string, std::string>> bench_prompts(const std::string& dir) {
  std::vector<std::pair<std::string, std::string>> v;
  for (const char* name : {"en", "zh", "code"}) {
    const std::string p = dir + "/" + name + ".txt";
    if (file_exists(p)) v.emplace_back(name, read_prompt_file(p));
  }
  if (v.empty()) throw std::runtime_error(dir + ": no en.txt, zh.txt or code.txt");
  return v;
}

void print_result(const BenchResult& r) {
  char tpc[32] = "1.00", acc[32] = "-", pm[48] = "-";
  if (r.drafts > 0) {
    std::snprintf(tpc, sizeof tpc, "%.2f", r.cycles ? static_cast<double>(r.decode_tokens) / r.cycles : 0.0);
    std::snprintf(acc, sizeof acc, "%.3f", r.drafted ? static_cast<double>(r.accepted) / r.drafted : 0.0);
  }
  if (r.plain_match >= 0) std::snprintf(pm, sizeof pm, "%d/%d", r.plain_match, r.compared);
  std::printf("result prompt=%s drafts=%d prompt_tokens=%d prefill_tok_s=%.0f decode_tokens=%d decode_s=%.3f tok_s=%.1f "
              "tokens_per_cycle=%s acceptance=%s plain_match=%s\n",
              r.prompt.c_str(), r.drafts, r.prompt_tokens, r.prompt_tokens / std::max(r.prefill_s, 1e-9), r.decode_tokens,
              r.decode_s, r.decode_tokens / std::max(r.decode_s, 1e-9), tpc, acc, pm);
  std::fflush(stdout);
}

bool is_nano(const std::string& pack_dir, const std::string& model_dir) {
  if (!model_dir.empty()) {
    const auto has = [&](const char* f) { return file_exists(model_dir + "/" + f); };
    return !has("config.json") && has("params.json") && has("tekken.json");
  }
  return file_exists(pack_dir + "/nano-95b-a7b.rank0.b70pack");
}

int run_nano(int argc, char** argv) {
  const std::string packs = arg(argc, argv, "--packs"), model_dir = arg(argc, argv, "--model");
  const int dec_n = std::stoi(arg(argc, argv, "--decode-bench", "0"));
  const std::string pf_sizes = arg(argc, argv, "--prefill-bench");
  const std::string bench_dir = arg(argc, argv, "--bench-prompts");
  const std::vector<int> spec = parse_int_list(arg(argc, argv, "--spec", "2"));
  for (int d : spec)
    if (d < 0 || d > 3) throw std::runtime_error("--spec takes 0..3 drafts per cycle");
  const int max_spec = *std::max_element(spec.begin(), spec.end());

  // tokenizer and prompts first: rendering errors show before the model loads
  std::unique_ptr<tok::Tokenizer> tk;
  std::unique_ptr<tok::MistralChat> chat;
  std::vector<std::pair<std::string, std::vector<int32_t>>> prompts;
  const bool want_prompts = dec_n <= 0 && (pf_sizes.empty() || !bench_dir.empty());
  if (!model_dir.empty()) {
    tk = std::make_unique<tok::Tokenizer>(tok::Tokenizer::from_dir(model_dir));
    chat = std::make_unique<tok::MistralChat>(tok::MistralChat::from_dir(*tk, model_dir));
  } else if (dec_n <= 0) {
    throw std::runtime_error("--model DIR (the checkpoint: tekken.json, params.json) is needed for prompts");
  }
  if (want_prompts) {
    const std::string system = arg(argc, argv, "--system");
    const std::string effort = arg(argc, argv, "--reasoning-effort", "high");
    if (!bench_dir.empty()) {
      for (auto& [name, text] : bench_prompts(bench_dir)) prompts.emplace_back(name, render_prompt(*chat, system, text, effort));
    } else {
      const std::string pfile = arg(argc, argv, "--prompt-file");
      const std::string text = pfile.empty() ? arg(argc, argv, "--prompt", "Hello") : read_prompt_file(pfile);
      prompts.emplace_back("prompt", render_prompt(*chat, system, text, effort));
    }
    if (has_flag(argc, argv, "--print-prompt")) {
      for (auto& [name, ids] : prompts) {
        std::printf("%s: %zu tokens:", name.c_str(), ids.size());
        for (auto t : ids) std::printf(" %d", t);
        std::printf("\n");
      }
      return 0;
    }
  }

  LmSampleParams sp;
  sp.temperature = std::stof(arg(argc, argv, "--temperature", "1"));
  sp.top_p = std::stof(arg(argc, argv, "--top-p", "1"));
  sp.min_p = std::stof(arg(argc, argv, "--min-p", "0.005"));
  sp.top_k = std::stoi(arg(argc, argv, "--top-k", "0"));
  sp.seed = std::stoull(arg(argc, argv, "--seed", "1"));
  if (has_flag(argc, argv, "--greedy")) sp.temperature = 0;
  if (sp.temperature < 1e-5f) sp.temperature = 0;
  if (!(sp.top_p > 0) || sp.top_p > 1 || !(sp.min_p >= 0) || sp.min_p > 1 || sp.temperature < 0)
    throw std::runtime_error("temperature >= 0, 0 < top-p <= 1, 0 <= min-p <= 1");
  const bool greedy = sp.greedy();
  const LmSampleParams* spp = greedy ? nullptr : &sp;  // greedy: the engine's argmax path
  const bool ignore_eos = has_flag(argc, argv, "--ignore-eos");

  rt::Cluster cl(2, false);
  model::NanoOptions opt;
  opt.capacity = std::stoi(arg(argc, argv, "--capacity", "8192"));
  opt.prefill_chunk = std::stoi(arg(argc, argv, "--prefill-chunk", std::to_string(opt.prefill_chunk)));
  const int batch_n = std::stoi(arg(argc, argv, "--batch-check", "0"));
  if (batch_n > 0) opt.slots = std::stoi(arg(argc, argv, "--slots", "4"));
  Nano nano(cl, packs, opt);
  std::printf("NemoChonk Nano: loaded in %.1f s (capacity %d; %s)\n", nano.load_seconds(), opt.capacity,
              cl.free_summary().c_str());
  std::fflush(stdout);

  if (dec_n > 0) return decode_bench(nano, dec_n, std::stoi(arg(argc, argv, "--decode-m", "1")));
  if (batch_n > 0) {
    if (opt.slots < 2 || prompts.empty()) throw std::runtime_error("--batch-check needs --slots 2..8 and prompts");
    std::vector<std::vector<int32_t>> ps;
    for (int s = 0; s < opt.slots; ++s) {  // the prompts in turn, each slot with a system line of its own
      const auto& text = bench_dir.empty() ? std::string("Hello") : bench_prompts(bench_dir)[s % prompts.size()].second;
      ps.push_back(render_prompt(*chat, "You are assistant number " + std::to_string(s) + ".", text,
                                 arg(argc, argv, "--reasoning-effort", "high")));
    }
    return batch_check(nano, ps, batch_n, sp);
  }
  if (!pf_sizes.empty()) {
    prefill_bench(nano, *tk, parse_int_list(pf_sizes), arg(argc, argv, "--text-file", "bench/prompts/prefill.txt"), max_spec > 0,
                  opt.capacity);
    if (bench_dir.empty()) return 0;
  }

  const int max_new_arg = std::stoi(arg(argc, argv, "--max-new", "1024"));
  if (max_new_arg < 1) throw std::runtime_error("--max-new must be positive");
  char samp[160] = "greedy";
  if (!greedy)
    std::snprintf(samp, sizeof samp, "temperature %g, top-p %g, min-p %g, seed %llu", sp.temperature, sp.top_p, sp.min_p,
                  static_cast<unsigned long long>(sp.seed));
  std::printf("sampling: %s; reasoning effort %s%s\n", samp, arg(argc, argv, "--reasoning-effort", "high").c_str(),
              ignore_eos ? "; </s> ignored" : "");
  for (auto& [name, ids] : prompts) {
    const int P = static_cast<int>(ids.size());
    if (P >= opt.capacity) throw std::runtime_error(name + ": the prompt has " + std::to_string(P) + " tokens, --capacity is " +
                                                    std::to_string(opt.capacity));
    const int max_new = std::min(max_new_arg, opt.capacity - P);
    std::vector<int32_t> plain;  // the drafts-0 tokens, for the greedy comparison
    std::vector<int32_t> first_text;
    for (int d : spec) {
      const Gen g = generate(nano, ids, max_new, d, spp, ignore_eos);
      std::printf("=== %s, %s: %d prompt tokens, %zu generated\n", name.c_str(),
                  d ? (std::to_string(d) + " draft" + (d > 1 ? "s" : "") + " per cycle").c_str() : "plain decoding", P,
                  g.tokens.size());
      if (!first_text.empty() && g.tokens == first_text) std::printf("(text identical to the first run)\n");
      else print_text(*chat, g.tokens);
      if (first_text.empty()) first_text = g.tokens;
      BenchResult r;
      r.prompt = name;
      r.drafts = d;
      r.prompt_tokens = P;
      r.prefill_s = g.prefill_s;
      r.decode_tokens = g.produced - 1;
      r.decode_s = g.decode_s;
      if (d > 0) {
        r.cycles = g.st.cycles, r.drafted = g.st.drafted, r.accepted = g.st.accepted;
        std::printf("speculation: %d cycles, %.2f tokens per cycle, draft acceptance %.1f%%;", g.st.cycles,
                    static_cast<double>(g.produced - 1) / std::max(1, g.st.cycles), 100.0 * g.st.accepted / std::max(1, g.st.drafted));
        for (int i = 0; i < d; ++i) std::printf(" depth %d %d/%d", i + 1, g.st.depth_ok[i], g.st.depth_tried[i]);
        std::printf("\n");
        if (greedy && !plain.empty()) {
          const size_t n = std::min(plain.size(), g.tokens.size());
          size_t eq = 0;
          while (eq < n && plain[eq] == g.tokens[eq]) ++eq;
          r.plain_match = static_cast<int>(eq), r.compared = static_cast<int>(n);
        }
      } else if (greedy) {
        plain = g.tokens;
      }
      std::printf("--- prompt %d tokens in %.3f s (%.0f tok/s); %d tokens decoded in %.3f s = %.1f tok/s\n", P, g.prefill_s,
                  P / std::max(g.prefill_s, 1e-9), g.produced - 1, g.decode_s, (g.produced - 1) / std::max(g.decode_s, 1e-9));
      print_result(r);
    }
  }
  return 0;
}

}  // namespace crocinfer::tools

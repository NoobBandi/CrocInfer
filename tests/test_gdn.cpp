// SPDX-License-Identifier: Apache-2.0
// crocinfer::gdn_forward against a CPU reference written from the HF math (Qwen3_5GatedDeltaNet with
// torch_recurrent_gated_delta_rule, causal_conv1d_update / causal_conv1d_fn, Qwen3NextRMSNormGated
// with a sigmoid gate), with the reference's bf16 roundings. Per-rank shapes of Qwen4-35B-A3B at
// TP = 2: Hk = 8, Hv = 16, head dims 128, 4096 conv channels.
//
//   test_gdn check            correctness: decode steps, a verify batch with per-token states, prefill
//   test_gdn time [iters]     decode timing T = 1..8 for NS = 1..16 (30 layer-sized state buffers)

#include "crocinfer/gdn.h"
#include "test_util.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int D = 128;

float bf16f(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
uint16_t fbf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}
float rbf(float v) { return bf16f(fbf16(v)); }

struct Weights {
  std::vector<uint16_t> conv_w, A_log, dt_bias, norm_w;
};
struct Inputs {
  int T;
  std::vector<uint16_t> qkv, z, a, b;  // [T][C], [T][Hv*D], [T][Hv], [T][Hv]
};
struct State {
  std::vector<uint16_t> conv;  // [3][C]
  std::vector<float> S;        // ours: [Hv][v][k]
};

// HF reference, token by token. Fills out [T][Hv*D] (bf16), advances st; optional per-token states.
void reference(const crocinfer::GdnShape& s, const Weights& w, const Inputs& in, State& st, std::vector<uint16_t>& out,
               std::vector<State>* per_token = nullptr) {
  const int C = crocinfer::gdn_channels(s), Hk = s.Hk, Hv = s.Hv, T = in.T;
  out.assign(static_cast<size_t>(T) * Hv * D, 0);
  std::vector<float> x(C);
  for (int t = 0; t < T; ++t) {
    // causal_conv1d_update: cat(state, x) in bf16, conv in weight dtype, silu
    for (int c = 0; c < C; ++c) {
      float acc = 0.f;
      for (int j = 0; j < 3; ++j) acc += bf16f(w.conv_w[c * 4 + j]) * bf16f(st.conv[static_cast<size_t>(j) * C + c]);
      acc += bf16f(w.conv_w[c * 4 + 3]) * bf16f(in.qkv[static_cast<size_t>(t) * C + c]);
      const float y = rbf(acc);
      x[c] = rbf(y / (1.0f + std::exp(-y)));
    }
    for (int c = 0; c < C; ++c) {
      st.conv[c] = st.conv[C + c];
      st.conv[C + c] = st.conv[2 * C + c];
      st.conv[2 * C + c] = in.qkv[static_cast<size_t>(t) * C + c];
    }
    // l2norm (fp32), q / sqrt(d)
    std::vector<float> q(Hk * D), k(Hk * D);
    for (int hk = 0; hk < Hk; ++hk) {
      float sq = 0.f, sk = 0.f;
      for (int e = 0; e < D; ++e) {
        sq += x[hk * D + e] * x[hk * D + e];
        sk += x[Hk * D + hk * D + e] * x[Hk * D + hk * D + e];
      }
      const float rq = 1.0f / std::sqrt(sq + 1e-6f), rk = 1.0f / std::sqrt(sk + 1e-6f);
      for (int e = 0; e < D; ++e) {
        q[hk * D + e] = x[hk * D + e] * rq / std::sqrt(static_cast<float>(D));
        k[hk * D + e] = x[Hk * D + hk * D + e] * rk;
      }
    }
    for (int h = 0; h < Hv; ++h) {
      const int hk = h / (Hv / Hk);
      const float beta = rbf(1.0f / (1.0f + std::exp(-bf16f(in.b[static_cast<size_t>(t) * Hv + h]))));
      const float aa = bf16f(in.a[static_cast<size_t>(t) * Hv + h]) + bf16f(w.dt_bias[h]);
      const float sp = aa > 20.f ? aa : std::log1p(std::exp(aa));
      const float g = -std::exp(bf16f(w.A_log[h])) * sp;
      const float dec = std::exp(g);
      float* S = &st.S[static_cast<size_t>(h) * D * D];  // [v][k]
      std::vector<float> o(D);
      for (int v = 0; v < D; ++v) {
        float* sv = S + v * D;
        float kv = 0.f;
        for (int e = 0; e < D; ++e) {
          sv[e] *= dec;
          kv += sv[e] * k[hk * D + e];
        }
        const float delta = (x[2 * Hk * D + h * D + v] - kv) * beta;
        float ov = 0.f;
        for (int e = 0; e < D; ++e) {
          sv[e] += k[hk * D + e] * delta;
          ov += sv[e] * q[hk * D + e];
        }
        o[v] = rbf(ov);
      }
      float var = 0.f;
      for (int v = 0; v < D; ++v) var += o[v] * o[v];
      var /= D;
      const float r = 1.0f / std::sqrt(var + s.eps);
      for (int v = 0; v < D; ++v) {
        const float zz = bf16f(in.z[static_cast<size_t>(t) * Hv * D + h * D + v]);
        const float y = rbf(bf16f(w.norm_w[v]) * rbf(o[v] * r)) * (1.0f / (1.0f + std::exp(-zz)));
        out[static_cast<size_t>(t) * Hv * D + h * D + v] = fbf16(y);
      }
    }
    if (per_token) per_token->push_back(st);
  }
}

struct Dev {
  sycl::queue& q;
  char* pool = nullptr;  // timing runs: one big allocation (as the engine's static memory plan)
  size_t off = 0, cap = 0;
  void make_pool(size_t bytes) {
    pool = static_cast<char*>(sycl::malloc_device(bytes, q));
    cap = bytes;
  }
  template <typename T>
  T* alloc(size_t n) {
    if (!pool) return sycl::malloc_device<T>(n, q);
    T* p = reinterpret_cast<T*>(pool + off);
    off += (n * sizeof(T) + 4095) & ~size_t(4095);
    if (off > cap) std::abort();
    return p;
  }
  template <typename T>
  T* up(const std::vector<T>& v) {
    T* p = alloc<T>(v.size());
    q.memcpy(p, v.data(), v.size() * sizeof(T)).wait();
    return p;
  }
  template <typename T>
  std::vector<T> down(const T* p, size_t n) {
    std::vector<T> v(n);
    q.memcpy(v.data(), p, n * sizeof(T)).wait();
    return v;
  }
};

Inputs make_inputs(const crocinfer::GdnShape& s, int T, std::mt19937& g) {
  const int C = crocinfer::gdn_channels(s);
  std::normal_distribution<float> nd(0.f, 1.f);
  Inputs in;
  in.T = T;
  in.qkv.resize(static_cast<size_t>(T) * C);
  in.z.resize(static_cast<size_t>(T) * s.Hv * D);
  in.a.resize(static_cast<size_t>(T) * s.Hv);
  in.b.resize(static_cast<size_t>(T) * s.Hv);
  for (auto& v : in.qkv) v = fbf16(nd(g));
  for (auto& v : in.z) v = fbf16(nd(g));
  for (auto& v : in.a) v = fbf16(nd(g) * 2.f);
  for (auto& v : in.b) v = fbf16(nd(g) * 2.f);
  return in;
}

struct Err {
  double max_abs = 0, max_ref = 0, num = 0, den = 0;
  size_t n_bad = 0;
  void add(double gpu, double ref, double tol) {
    const double d = std::fabs(gpu - ref);
    max_abs = std::max(max_abs, d);
    max_ref = std::max(max_ref, std::fabs(ref));
    num += d * d;
    den += ref * ref;
    if (!(d <= tol)) ++n_bad;
  }
  double rel() const { return std::sqrt(num / std::max(den, 1e-30)); }
};

// Runs one gdn_forward call and the reference on the same inputs; compares out / state / conv state.
extern int g_dec_lpc;
int g_dec_lpc = 0;  // > 0: run_case uses gdn_decode with this LPC

bool run_case(sycl::queue& q, const crocinfer::GdnShape& s0, int T, int steps, bool per_token, std::mt19937& g,
              const char* name) {
  crocinfer::GdnShape s = s0;
  s.T = T;
  const int C = crocinfer::gdn_channels(s), Hv = s.Hv;
  Dev dev{q};
  std::uniform_real_distribution<float> uni(-1.f, 1.f);
  Weights w;
  w.conv_w.resize(static_cast<size_t>(C) * 4);
  for (auto& v : w.conv_w) v = fbf16(uni(g) * 0.6f);
  w.A_log.resize(Hv), w.dt_bias.resize(Hv), w.norm_w.resize(D);
  std::uniform_real_distribution<float> au(0.01f, 16.f);
  for (auto& v : w.A_log) v = fbf16(std::log(au(g)));
  for (auto& v : w.dt_bias) v = fbf16(uni(g) * 2.f);
  for (auto& v : w.norm_w) v = fbf16(1.0f + 0.5f * uni(g));
  State st;
  st.conv.resize(static_cast<size_t>(3) * C);
  for (auto& v : st.conv) v = fbf16(uni(g) * 2.f);
  st.S.resize(static_cast<size_t>(Hv) * D * D);
  for (auto& v : st.S) v = uni(g) * 0.05f;

  auto* d_conv_w = dev.up(w.conv_w);
  auto* d_alog = dev.up(w.A_log);
  auto* d_dtb = dev.up(w.dt_bias);
  auto* d_nw = dev.up(w.norm_w);
  auto* d_conv = dev.up(st.conv);
  auto* d_S = dev.up(st.S);
  auto* d_out = sycl::malloc_device<uint16_t>(static_cast<size_t>(T) * Hv * D, q);
  float* d_sall = per_token ? sycl::malloc_device<float>(static_cast<size_t>(T) * Hv * D * D, q) : nullptr;
  uint16_t* d_call = per_token ? sycl::malloc_device<uint16_t>(static_cast<size_t>(T) * 3 * C, q) : nullptr;
  void* d_ws = sycl::malloc_device(std::max(crocinfer::gdn_workspace_bytes(s), crocinfer::gdn_decode_workspace_bytes(s)), q);
  q.memset(d_ws, 0, crocinfer::gdn_counter_bytes(s)).wait();

  bool ok = true;
  Err eo, es;
  size_t conv_mismatch = 0;
  for (int step = 0; step < steps; ++step) {
    Inputs in = make_inputs(s, T, g);
    auto* d_qkv = dev.up(in.qkv);
    auto* d_z = dev.up(in.z);
    auto* d_a = dev.up(in.a);
    auto* d_b = dev.up(in.b);
    crocinfer::GdnArgs a{};
    a.qkv = d_qkv, a.ld_qkv = C;
    a.z = d_z, a.ld_z = Hv * D;
    a.a = d_a, a.ld_a = Hv;
    a.b = d_b, a.ld_b = Hv;
    a.conv_w = d_conv_w, a.A_log = d_alog, a.dt_bias = d_dtb, a.norm_w = d_nw;
    a.conv_state = d_conv, a.state = d_S;
    a.out = d_out, a.ld_out = Hv * D;
    a.state_all = d_sall, a.conv_state_all = d_call;
    a.workspace = d_ws;
    if (g_dec_lpc > 0) crocinfer::gdn_decode(q, s, a, g_dec_lpc).wait();
    else crocinfer::gdn_forward(q, s, a).wait();

    std::vector<uint16_t> ref_out;
    std::vector<State> pts;
    reference(s, w, in, st, ref_out, per_token ? &pts : nullptr);
    auto out = dev.down(d_out, ref_out.size());
    for (size_t i = 0; i < out.size(); ++i) eo.add(bf16f(out[i]), bf16f(ref_out[i]), 0.02 + 0.02 * std::fabs(bf16f(ref_out[i])));
    auto S = dev.down(d_S, st.S.size());
    for (size_t i = 0; i < S.size(); ++i) es.add(S[i], st.S[i], 1e-3 + 1e-3 * std::fabs(st.S[i]));
    auto cv = dev.down(d_conv, st.conv.size());
    for (size_t i = 0; i < cv.size(); ++i) conv_mismatch += cv[i] != st.conv[i];
    if (per_token) {
      auto sall = dev.down(d_sall, static_cast<size_t>(T) * st.S.size());
      auto call = dev.down(d_call, static_cast<size_t>(T) * st.conv.size());
      // gdn_decode leaves the last token's snapshot out (the live state is it)
      for (int t = 0; t < (g_dec_lpc > 0 ? T - 1 : T); ++t) {
        for (size_t i = 0; i < st.S.size(); ++i)
          es.add(sall[t * st.S.size() + i], pts[t].S[i], 1e-3 + 1e-3 * std::fabs(pts[t].S[i]));
        for (size_t i = 0; i < st.conv.size(); ++i) conv_mismatch += call[t * st.conv.size() + i] != pts[t].conv[i];
      }
    }
    sycl::free(d_qkv, q), sycl::free(d_z, q), sycl::free(d_a, q), sycl::free(d_b, q);
  }
  ok = eo.n_bad == 0 && es.n_bad == 0 && conv_mismatch == 0;
  std::printf("%-28s T=%-4d NS=%-2d steps=%d  out: max abs %.3g (|ref| max %.3g) rel %.2e bad %zu | state: max abs %.3g rel %.2e bad %zu | conv mismatches %zu  %s\n",
              name, T, s.NS, steps, eo.max_abs, eo.max_ref, eo.rel(), eo.n_bad, es.max_abs, es.rel(), es.n_bad,
              conv_mismatch, ok ? "OK" : "FAIL");
  for (void* p : {static_cast<void*>(d_conv_w), static_cast<void*>(d_alog), static_cast<void*>(d_dtb),
                  static_cast<void*>(d_nw), static_cast<void*>(d_conv), static_cast<void*>(d_S),
                  static_cast<void*>(d_out), d_ws})
    sycl::free(p, q);
  if (d_sall) sycl::free(d_sall, q);
  if (d_call) sycl::free(d_call, q);
  return ok;
}

// Layer 0 of the HF oracle (tests/oracle/export_cases.py): both ranks, decode1 (T = 1, state from
// the dump) and the prompt prefill (T = 34, zero state). Also runs the CPU reference on the same
// inputs, so a mismatch can be told apart as kernel vs reference math.
int oracle(sycl::queue& q, const std::string& dir) {
  bool ok = true;
  crocinfer::GdnShape s{};
  const int C = crocinfer::gdn_channels(s), Hv = s.Hv;
  for (const char* step : {"decode1", "prefill"}) {
    for (int r = 0; r < 2; ++r) {
      const std::string d = dir + "/gdn_" + step + "/r" + std::to_string(r) + "/";
      int T = 0;
      {
        FILE* f = std::fopen((d + "meta.txt").c_str(), "r");
        if (!f || std::fscanf(f, "%d", &T) != 1) return std::fprintf(stderr, "no %smeta.txt\n", d.c_str()), 2;
        std::fclose(f);
      }
      s.T = T;
      Weights w;
      w.conv_w = tu::read_file<uint16_t>(d + "conv_w.bin", static_cast<size_t>(C) * 4);
      w.A_log = tu::read_file<uint16_t>(d + "A_log.bin", Hv);
      w.dt_bias = tu::read_file<uint16_t>(d + "dt_bias.bin", Hv);
      w.norm_w = tu::read_file<uint16_t>(d + "norm_w.bin", D);
      Inputs in;
      in.T = T;
      in.qkv = tu::read_file<uint16_t>(d + "qkv.bin", static_cast<size_t>(T) * C);
      in.z = tu::read_file<uint16_t>(d + "z.bin", static_cast<size_t>(T) * Hv * D);
      in.a = tu::read_file<uint16_t>(d + "a.bin", static_cast<size_t>(T) * Hv);
      in.b = tu::read_file<uint16_t>(d + "b.bin", static_cast<size_t>(T) * Hv);
      State st;
      st.conv = tu::read_file<uint16_t>(d + "conv_state.bin", static_cast<size_t>(3) * C);
      st.S = tu::read_file<float>(d + "state.bin", static_cast<size_t>(Hv) * D * D);
      auto e_out = tu::read_file<uint16_t>(d + "exp_out.bin", static_cast<size_t>(T) * Hv * D);
      auto e_S = tu::read_file<float>(d + "exp_state.bin", static_cast<size_t>(Hv) * D * D);
      auto e_conv = tu::read_file<uint16_t>(d + "exp_conv_state.bin", static_cast<size_t>(3) * C);

      for (int NS : {2, 8, 16}) {
        s.NS = NS;
        auto* d_qkv = tu::upload(q, in.qkv);
        auto* d_z = tu::upload(q, in.z);
        auto* d_a = tu::upload(q, in.a);
        auto* d_b = tu::upload(q, in.b);
        auto* d_cw = tu::upload(q, w.conv_w);
        auto* d_al = tu::upload(q, w.A_log);
        auto* d_dt = tu::upload(q, w.dt_bias);
        auto* d_nw = tu::upload(q, w.norm_w);
        auto* d_conv = tu::upload(q, st.conv);
        auto* d_S = tu::upload(q, st.S);
        auto* d_out = sycl::malloc_device<uint16_t>(e_out.size(), q);
        void* d_ws = sycl::malloc_device(crocinfer::gdn_workspace_bytes(s), q);
        q.memset(d_ws, 0, crocinfer::gdn_counter_bytes(s)).wait();
        crocinfer::GdnArgs a{};
        a.qkv = d_qkv, a.ld_qkv = C, a.z = d_z, a.ld_z = Hv * D, a.a = d_a, a.ld_a = Hv, a.b = d_b, a.ld_b = Hv;
        a.conv_w = d_cw, a.A_log = d_al, a.dt_bias = d_dt, a.norm_w = d_nw;
        a.conv_state = d_conv, a.state = d_S, a.out = d_out, a.ld_out = Hv * D, a.workspace = d_ws;
        crocinfer::gdn_forward(q, s, a).wait();
        auto out = tu::download(q, d_out, e_out.size());
        auto S = tu::download(q, d_S, e_S.size());
        auto cv = tu::download(q, d_conv, e_conv.size());
        double smax = 0;
        for (float v : e_S) smax = std::max(smax, static_cast<double>(std::fabs(v)));
        tu::Cmp co, cs;
        size_t cbad = 0, oexact = 0;
        for (size_t i = 0; i < out.size(); ++i) {
          co.add(bf16f(out[i]), bf16f(e_out[i]), 0.02, 0.02);
          oexact += out[i] == e_out[i];
        }
        for (size_t i = 0; i < S.size(); ++i) cs.add(S[i], e_S[i], 1e-4 * smax, 1e-3);
        for (size_t i = 0; i < cv.size(); ++i) cbad += cv[i] != e_conv[i];
        std::printf("oracle gdn %-7s rank %d NS %2d T %2d: out bit-exact %zu / %zu, conv state mismatches %zu (state |max| %.3g)\n",
                    step, r, NS, T, oexact, out.size(), cbad, smax);
        co.print("out (norm_out)");
        cs.print("state");
        ok &= co.ok() && cs.ok() && cbad == 0;
        for (void* p : {static_cast<void*>(d_qkv), static_cast<void*>(d_z), static_cast<void*>(d_a),
                        static_cast<void*>(d_b), static_cast<void*>(d_cw), static_cast<void*>(d_al),
                        static_cast<void*>(d_dt), static_cast<void*>(d_nw), static_cast<void*>(d_conv),
                        static_cast<void*>(d_S), static_cast<void*>(d_out), d_ws})
          sycl::free(p, q);
      }
      // CPU reference on the same inputs vs the oracle.
      std::vector<uint16_t> ref_out;
      State st2 = st;
      reference(s, w, in, st2, ref_out);
      tu::Cmp ro, rs;
      double smax = 0;
      for (float v : e_S) smax = std::max(smax, static_cast<double>(std::fabs(v)));
      for (size_t i = 0; i < ref_out.size(); ++i) ro.add(bf16f(ref_out[i]), bf16f(e_out[i]), 0.02, 0.02);
      for (size_t i = 0; i < e_S.size(); ++i) rs.add(st2.S[i], e_S[i], 1e-4 * smax, 1e-3);
      std::printf("  CPU reference vs oracle:\n");
      ro.print("out (norm_out)");
      rs.print("state");
    }
  }
  std::printf(ok ? "ORACLE OK\n" : "ORACLE FAILED\n");
  return ok ? 0 : 1;
}


int check(sycl::queue& q) {
  std::mt19937 g(42);
  crocinfer::GdnShape s{1};
  bool ok = true;
  for (int ns : {2, 4, 8, 16}) {
    s.NS = ns;
    ok &= run_case(q, s, 1, 4, false, g, "decode");
    ok &= run_case(q, s, 5, 2, true, g, "verify + per-token states");
    ok &= run_case(q, s, 8, 1, true, g, "verify + per-token states");
  }
  for (int lpc : {4, 8, 16}) {
    g_dec_lpc = lpc;
    char nm[64];
    std::snprintf(nm, sizeof nm, "gdn_decode LPC %d", lpc);
    ok &= run_case(q, s, 1, 6, false, g, nm);
    ok &= run_case(q, s, 2, 3, true, g, (std::string(nm) + " verify").c_str());
    ok &= run_case(q, s, 5, 2, true, g, (std::string(nm) + " verify").c_str());
    ok &= run_case(q, s, 8, 2, false, g, nm);
  }
  g_dec_lpc = 0;
  for (int ns : {2, 16}) {
    s.NS = ns;
    ok &= run_case(q, s, 2, 1, true, g, "short (conv from old state)");
  }
  // T > 8 takes the chunked path (64-token chunks); CROCINFER_GDN_CHUNKED=0 checks the recurrent kernel
  s.NS = 8;
  for (int T : {9, 63, 64, 65, 203})
    ok &= run_case(q, s, T, 2, false, g, "prefill");
  ok &= run_case(q, s, 1024, 1, false, g, "prefill");
  std::printf("%s\n", ok ? "ALL OK" : "SOME FAILED");
  return ok ? 0 : 2;
}

// CROCINFER_FLUSH=1: write a 192 MB buffer before every measured call so state, inputs and weights come
// from DRAM, as in a real decode step (where 39 other layers run between two calls of one layer).
void l2_flush(sycl::queue& q) {
  static uint32_t* sbuf = nullptr;
  constexpr size_t n = (size_t(192) << 20) / 4;
  if (!sbuf) sbuf = sycl::malloc_device<uint32_t>(n, q);
  uint32_t* buf = sbuf;
  q.parallel_for(sycl::range<1>(n / 4), [=](sycl::id<1> i) {
    reinterpret_cast<sycl::uint4*>(buf)[i] = sycl::uint4(static_cast<uint32_t>(i[0]));
  });
}
const bool kFlush = std::getenv("CROCINFER_FLUSH") != nullptr;

int timing(sycl::queue& q, int iters) {
  constexpr int L = 30;  // distinct layers so the states stream from memory, not L2
  crocinfer::GdnShape s{8};
  const int C = crocinfer::gdn_channels(s), Hv = s.Hv;
  std::mt19937 g(7);
  Dev dev{q};
  if (std::getenv("CROCINFER_POOL")) dev.make_pool(size_t(64) << 20);
  Inputs in = make_inputs(s, 8, g);
  std::vector<uint16_t> cw(static_cast<size_t>(C) * 4, fbf16(0.1f)), al(Hv, fbf16(0.5f)), dt(Hv, fbf16(0.f)),
      nw(D, fbf16(1.f)), cs(static_cast<size_t>(3) * C, fbf16(0.1f));
  std::vector<float> S0(static_cast<size_t>(Hv) * D * D);
  std::uniform_real_distribution<float> uni(-0.05f, 0.05f);
  for (auto& v : S0) v = uni(g);
  auto* d_qkv = dev.up(in.qkv);
  auto* d_z = dev.up(in.z);
  auto* d_a = dev.up(in.a);
  auto* d_b = dev.up(in.b);
  auto* d_cw = dev.up(cw);
  auto* d_al = dev.up(al);
  auto* d_dt = dev.up(dt);
  auto* d_nw = dev.up(nw);
  std::vector<float*> d_S(L);
  std::vector<uint16_t*> d_cs(L);
  for (int i = 0; i < L; ++i) d_S[i] = dev.up(S0), d_cs[i] = dev.up(cs);
  auto* d_out = dev.alloc<uint16_t>(static_cast<size_t>(8) * Hv * D);
  void* d_ws = dev.alloc<char>(crocinfer::gdn_workspace_bytes(s));
  q.memset(d_ws, 0, crocinfer::gdn_counter_bytes(s)).wait();
  {  // ramp the clocks: ~0.3 s of back-to-back work before measuring
    s.T = 1, s.NS = 8;
    crocinfer::GdnArgs a{};
    a.qkv = d_qkv, a.ld_qkv = C, a.z = d_z, a.ld_z = Hv * D, a.a = d_a, a.ld_a = Hv, a.b = d_b, a.ld_b = Hv;
    a.conv_w = d_cw, a.A_log = d_al, a.dt_bias = d_dt, a.norm_w = d_nw;
    a.out = d_out, a.ld_out = Hv * D, a.workspace = d_ws;
    const auto t_end = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);
    while (std::chrono::steady_clock::now() < t_end) {
      for (int i = 0; i < 64; ++i) {
        a.conv_state = d_cs[i % L], a.state = d_S[i % L];
        crocinfer::gdn_forward(q, s, a);
      }
      q.wait();
    }
  }
  std::printf("decode GDN per layer per rank (device time, mean of %d x %d layers), us:\n", iters, L);
  std::printf("  T  ");
  for (int ns : {2, 4, 8, 16}) std::printf("  NS=%-3d", ns);
  std::printf("\n");
  for (int T = 1; T <= 8; ++T) {
    std::printf("  %d  ", T);
    for (int ns : {2, 4, 8, 16}) {
      s.T = T, s.NS = ns;
      auto mk = [&](int layer) {
        crocinfer::GdnArgs a{};
        a.qkv = d_qkv, a.ld_qkv = C, a.z = d_z, a.ld_z = Hv * D, a.a = d_a, a.ld_a = Hv, a.b = d_b, a.ld_b = Hv;
        a.conv_w = d_cw, a.A_log = d_al, a.dt_bias = d_dt, a.norm_w = d_nw;
        a.conv_state = d_cs[layer], a.state = d_S[layer], a.out = d_out, a.ld_out = Hv * D, a.workspace = d_ws;
        return a;
      };
      for (int i = 0; i < L; ++i) crocinfer::gdn_forward(q, s, mk(i));
      q.wait();
      std::vector<sycl::event> ev;
      ev.reserve(static_cast<size_t>(iters) * L);
      for (int it = 0; it < iters; ++it)
        for (int i = 0; i < L; ++i) {
          if (kFlush) l2_flush(q);
          ev.push_back(crocinfer::gdn_forward(q, s, mk(i)));
        }
      q.wait();
      double tot = 0;
      for (auto& e : ev)
        tot += (e.get_profiling_info<sycl::info::event_profiling::command_end>() -
                e.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-3;
      std::printf("  %6.2f", tot / ev.size());
    }
    std::printf("\n");
  }
  return 0;
}

// Per-phase clocks (median over work-groups of the ticks since the group's start), last layer of 30.
// gdn_decode vs gdn_forward (NS = 8) at T tokens (CROCINFER_T, default 1; T > 1 with the per-token
// snapshots of a verify step) over 30 layer-sized states (CROCINFER_FLUSH as above).
int dtiming(sycl::queue& q, int iters) {
  const int L = 30;
  const int T = std::getenv("CROCINFER_T") ? std::atoi(std::getenv("CROCINFER_T")) : 1;
  crocinfer::GdnShape s{T};
  const int C = crocinfer::gdn_channels(s), Hv = s.Hv;
  std::mt19937 g(7);
  Dev dev{q};
  Inputs in = make_inputs(s, T, g);
  std::vector<uint16_t> cw(static_cast<size_t>(C) * 4, fbf16(0.1f)), al(Hv, fbf16(0.5f)), dt(Hv, fbf16(0.f)),
      nw(D, fbf16(1.f)), cs(static_cast<size_t>(3) * C, fbf16(0.1f));
  std::vector<float> S0(static_cast<size_t>(Hv) * D * D, 0.01f);
  auto *d_qkv = dev.up(in.qkv), *d_z = dev.up(in.z), *d_a = dev.up(in.a), *d_b = dev.up(in.b);
  auto *d_cw = dev.up(cw), *d_al = dev.up(al), *d_dt = dev.up(dt), *d_nw = dev.up(nw);
  std::vector<float*> d_S(L);
  std::vector<uint16_t*> d_cs(L);
  for (int i = 0; i < L; ++i) d_S[i] = dev.up(S0), d_cs[i] = dev.up(cs);
  auto* d_out = dev.alloc<uint16_t>(static_cast<size_t>(T) * Hv * D);
  void* d_ws = dev.alloc<char>(crocinfer::gdn_counter_bytes(s) + std::max(crocinfer::gdn_workspace_bytes(s), crocinfer::gdn_decode_workspace_bytes(s)));
  q.memset(d_ws, 0, crocinfer::gdn_counter_bytes(s)).wait();
  float* d_sall = T > 1 ? dev.alloc<float>(static_cast<size_t>(T) * Hv * D * D) : nullptr;
  uint16_t* d_call = T > 1 ? dev.alloc<uint16_t>(static_cast<size_t>(T) * 3 * C) : nullptr;
  auto mk = [&](int layer) {
    crocinfer::GdnArgs a{};
    a.qkv = d_qkv, a.ld_qkv = C, a.z = d_z, a.ld_z = Hv * D, a.a = d_a, a.ld_a = Hv, a.b = d_b, a.ld_b = Hv;
    a.conv_w = d_cw, a.A_log = d_al, a.dt_bias = d_dt, a.norm_w = d_nw;
    a.conv_state = d_cs[layer], a.state = d_S[layer], a.out = d_out, a.ld_out = Hv * D, a.workspace = d_ws;
    a.state_all = d_sall, a.conv_state_all = d_call;
    return a;
  };
  // wall time per call inside a graph: what the engine sees (several kernels per call)
  namespace syclex = sycl::ext::oneapi::experimental;
  for (int variant : {0, 4, 8, 16}) {
    syclex::command_graph<syclex::graph_state::modifiable> gr(q.get_context(), q.get_device());
    gr.begin_recording(q);
    for (int it = 0; it < iters; ++it)
      for (int i = 0; i < L; ++i) {
        if (kFlush) l2_flush(q);
        if (variant == 0) {
          s.NS = 8;
          crocinfer::gdn_forward(q, s, mk(i));
        } else {
          auto a = mk(i);
          a.workspace = static_cast<char*>(d_ws) + crocinfer::gdn_counter_bytes(s);
          crocinfer::gdn_decode(q, s, a, variant);
        }
      }
    gr.end_recording(q);
    auto ex = gr.finalize();
    q.ext_oneapi_graph(ex).wait();
    double flush_us = 0;
    if (kFlush) {  // subtract the flushes, timed alone
      syclex::command_graph<syclex::graph_state::modifiable> gf(q.get_context(), q.get_device());
      gf.begin_recording(q);
      for (int i = 0; i < iters * L; ++i) l2_flush(q);
      gf.end_recording(q);
      auto exf = gf.finalize();
      q.ext_oneapi_graph(exf).wait();
      auto t0 = std::chrono::steady_clock::now();
      q.ext_oneapi_graph(exf).wait();
      flush_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    }
    auto t0 = std::chrono::steady_clock::now();
    q.ext_oneapi_graph(ex).wait();
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    std::printf("T=%d %-22s %7.2f us per layer (graph wall%s)\n", T, variant ? ("gdn_decode LPC " + std::to_string(variant)).c_str() : "gdn_forward NS 8",
                (us - flush_us) / (iters * L), kFlush ? ", flush subtracted" : "");
  }
  return 0;
}

int phases(sycl::queue& q, int T, int NS) {
  const int L = std::getenv("CROCINFER_L") ? std::atoi(std::getenv("CROCINFER_L")) : 30;
  crocinfer::GdnShape s{T};
  s.NS = NS;
  const int C = crocinfer::gdn_channels(s), Hv = s.Hv;
  std::mt19937 g(7);
  Dev dev{q};
  if (std::getenv("CROCINFER_POOL")) dev.make_pool(size_t(64) << 20);
  Inputs in = make_inputs(s, T, g);
  std::vector<uint16_t> cw(static_cast<size_t>(C) * 4, fbf16(0.1f)), al(Hv, fbf16(0.5f)), dt(Hv, fbf16(0.f)),
      nw(D, fbf16(1.f)), cs(static_cast<size_t>(3) * C, fbf16(0.1f));
  std::vector<float> S0(static_cast<size_t>(Hv) * D * D, 0.01f);
  auto* d_qkv = dev.up(in.qkv);
  auto* d_z = dev.up(in.z);
  auto* d_a = dev.up(in.a);
  auto* d_b = dev.up(in.b);
  auto* d_cw = dev.up(cw);
  auto* d_al = dev.up(al);
  auto* d_dt = dev.up(dt);
  auto* d_nw = dev.up(nw);
  std::vector<float*> d_S(L);
  std::vector<uint16_t*> d_cs(L);
  for (int i = 0; i < L; ++i) d_S[i] = dev.up(S0), d_cs[i] = dev.up(cs);
  auto* d_out = dev.alloc<uint16_t>(static_cast<size_t>(T) * Hv * D);
  void* d_ws = dev.alloc<char>(crocinfer::gdn_workspace_bytes(s));
  q.memset(d_ws, 0, crocinfer::gdn_counter_bytes(s)).wait();
  const int nwg = s.Hk * NS;
  auto* d_ts = sycl::malloc_device<uint64_t>(static_cast<size_t>(nwg) * 16, q);
  std::vector<std::vector<double>> acc(16);
  for (int rep = 0; rep < 200; ++rep) {
    for (int i = 0; i < L; ++i) {
      crocinfer::GdnArgs a{};
      a.qkv = d_qkv, a.ld_qkv = C, a.z = d_z, a.ld_z = Hv * D, a.a = d_a, a.ld_a = Hv, a.b = d_b, a.ld_b = Hv;
      a.conv_w = d_cw, a.A_log = d_al, a.dt_bias = d_dt, a.norm_w = d_nw;
      a.conv_state = d_cs[i], a.state = d_S[i], a.out = d_out, a.ld_out = Hv * D, a.workspace = d_ws;
      if (i == L - 1 && rep >= 100) {
        q.memset(d_ts, 0, static_cast<size_t>(nwg) * 16 * 8);
        a.debug_ts = d_ts;
      }
      if (kFlush) l2_flush(q);
      crocinfer::gdn_forward(q, s, a);
    }
    q.wait();
    if (rep < 100) continue;
    std::vector<uint64_t> h(static_cast<size_t>(nwg) * 16);
    q.memcpy(h.data(), d_ts, h.size() * 8).wait();
    for (int i = 1; i < 16; ++i) {
      std::vector<double> v;
      for (int w = 0; w < nwg; ++w)
        if (h[w * 16 + i]) v.push_back(static_cast<double>(h[w * 16 + i] - h[w * 16]));
      if (v.empty()) continue;
      std::sort(v.begin(), v.end());
      acc[i].push_back(v[v.size() / 2]);
    }
  }
  std::printf("T=%d NS=%d: median ticks since WG start: ", T, NS);
  const char* names[16] = {"", "loads", "A", "B", "C1", "C2", "D", "E", "conv-out", "arrive", "norm", "conv-done", "issued", "stamp2", "pre-loop", ""};
  for (int i = 1; i < 16; ++i) {
    if (acc[i].empty()) continue;
    std::sort(acc[i].begin(), acc[i].end());
    std::printf(" %s %.0f", names[i], acc[i][acc[i].size() / 2]);
  }
  std::printf("\n");
  return 0;
}

}  // namespace

// Prefill timing: gdn_forward at T tokens, chunked vs recurrent (CROCINFER_GDN_CHUNKED=0), device time.
int ptiming(sycl::queue& q) {
  for (int T : {16, 64, 256, 1024, 4096}) {
    crocinfer::GdnShape s{T};
    const int C = crocinfer::gdn_channels(s), Hv = s.Hv;
    std::vector<uint16_t> hq(static_cast<size_t>(T) * C), hz(static_cast<size_t>(T) * Hv * D), ha(static_cast<size_t>(T) * Hv),
        hw(static_cast<size_t>(C) * 4), hv(Hv), hn(D), hcs(static_cast<size_t>(3) * C);
    std::mt19937 g(7);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    for (auto* v : {&hq, &hz, &ha, &hcs}) for (auto& x : *v) x = fbf16(u(g));
    for (auto& x : hw) x = fbf16(u(g) * 0.6f);
    for (auto& x : hv) x = fbf16(u(g));
    for (auto& x : hn) x = fbf16(1.f);
    Dev dev{q};
    auto* qkv = dev.up(hq);
    auto* z = dev.up(hz);
    auto* ab = dev.up(ha);
    auto* cw = dev.up(hw);
    auto* vv = dev.up(hv);
    auto* nw = dev.up(hn);
    auto* cs = dev.up(hcs);
    float* S = sycl::malloc_device<float>(static_cast<size_t>(Hv) * D * D, q);
    q.memset(S, 0, static_cast<size_t>(Hv) * D * D * 4);
    auto* out = sycl::malloc_device<uint16_t>(static_cast<size_t>(T) * Hv * D, q);
    void* ws = sycl::malloc_device(crocinfer::gdn_workspace_bytes(s), q);
    q.memset(ws, 0, crocinfer::gdn_counter_bytes(s)).wait();
    crocinfer::GdnArgs a{};
    a.qkv = qkv, a.ld_qkv = C, a.z = z, a.ld_z = Hv * D, a.a = ab, a.ld_a = Hv, a.b = ab, a.ld_b = Hv;
    a.conv_w = cw, a.A_log = vv, a.dt_bias = vv, a.norm_w = nw, a.conv_state = cs, a.state = S;
    a.out = out, a.ld_out = Hv * D, a.workspace = ws;
    std::printf("T=%-5d", T);
    for (const char* mode : {"1", "0"}) {
      setenv("CROCINFER_GDN_CHUNKED", mode, 1);
      if (mode[0] == '0' && T > 1024) { std::printf("  recurrent  (skipped)"); continue; }
      crocinfer::gdn_forward(q, s, a).wait();
      const int iters = 10;
      auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < iters; ++i) crocinfer::gdn_forward(q, s, a);
      q.wait();
      const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
      std::printf("  %s %8.1f us (%6.0f tok/s per layer)", mode[0] == '1' ? "chunked  " : "recurrent", us, T / us * 1e6);
    }
    std::printf("\n");
    unsetenv("CROCINFER_GDN_CHUNKED");
    for (void* p : {static_cast<void*>(qkv), static_cast<void*>(z), static_cast<void*>(ab), static_cast<void*>(cw),
                    static_cast<void*>(vv), static_cast<void*>(nw), static_cast<void*>(cs), static_cast<void*>(S),
                    static_cast<void*>(out), ws})
      sycl::free(p, q);
  }
  return 0;
}

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "check";
  sycl::queue q(sycl::gpu_selector_v, {sycl::property::queue::in_order(), sycl::property::queue::enable_profiling()});
  std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
  if (mode == "oracle") return oracle(q, argc > 2 ? argv[2] : "build/oracle");
  if (mode == "time") return timing(q, argc > 2 ? std::atoi(argv[2]) : 20);
  if (mode == "dtime") return dtiming(q, argc > 2 ? std::atoi(argv[2]) : 10);
  if (mode == "clock") {  // sub-group clock ticks per ns: one work-item spins 1e6 ticks (~0.4 ms)
    namespace sx = sycl::ext::oneapi::experimental;
    sycl::event e;
    for (int r = 0; r < 200; ++r) {
      e = q.single_task([=]() {
        const uint64_t t0 = sx::clock<sx::clock_scope::sub_group>();
        while (sx::clock<sx::clock_scope::sub_group>() - t0 < 1000000) {
        }
      });
    }
    e.wait();
    const double ns = (e.get_profiling_info<sycl::info::event_profiling::command_end>() -
                       e.get_profiling_info<sycl::info::event_profiling::command_start>());
    std::printf("1e6 ticks in %.0f ns: %.3f ticks/ns\n", ns, 1e6 / ns);
    return 0;
  }
  if (mode == "latency") {  // first-touch load latency inside a kernel: 3 dependent loads, pages apart
    namespace sx = sycl::ext::oneapi::experimental;
    const size_t n = size_t(64) << 20;
    auto* buf = sycl::malloc_device<uint32_t>(n / 4, q);
    q.memset(buf, 0, n).wait();
    auto* out = sycl::malloc_device<uint64_t>(8, q);
    for (int rep = 0; rep < 2000; ++rep) {
      const size_t off = (static_cast<size_t>(rep) * 7919 * 4096) % (n / 4 - 3 * 65536);
      q.parallel_for(sycl::nd_range<1>(16, 16), [=](sycl::nd_item<1> it) {
        const uint32_t* b = buf + off;
        const uint64_t t0 = sx::clock<sx::clock_scope::sub_group>();
        uint32_t v = b[it.get_local_id(0)];
        const uint64_t t1 = sx::clock<sx::clock_scope::sub_group>() + v;
        v = b[16 + it.get_local_id(0) + v];  // same page
        const uint64_t t2 = sx::clock<sx::clock_scope::sub_group>() + v;
        v = b[65536 + it.get_local_id(0) + v];  // next 256 KiB
        const uint64_t t3 = sx::clock<sx::clock_scope::sub_group>() + v;
        if (it.get_local_id(0) == 0) out[0] = t1 - t0, out[1] = t2 - t1, out[2] = t3 - t2;
      });
      if (rep % 200 == 199) {
        uint64_t h[3];
        q.memcpy(h, out, 24).wait();
        std::printf("first load %llu ticks, same page %llu, other page %llu\n", (unsigned long long)h[0],
                    (unsigned long long)h[1], (unsigned long long)h[2]);
      }
    }
    return 0;
  }
  if (mode == "ptime") return ptiming(q);
  if (mode == "phases") return phases(q, argc > 2 ? std::atoi(argv[2]) : 1, argc > 3 ? std::atoi(argv[3]) : 8);
  return check(q);
}

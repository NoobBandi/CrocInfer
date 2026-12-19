// SPDX-License-Identifier: Apache-2.0
// crocinfer::gdp_decode / gdp_prefill (Gated DeltaProduct core of NemoChonk-Nano, include/crocinfer/gdp.h)
// against a float64 CPU implementation of docs/NANO_ARCH.md section 5: the token recurrence with the
// three Householder steps exactly as ref/nano/nano_ref.py gdp_recurrent, bf16 inputs.
//
//   test_gdp check                     random inputs at the dumps' scales: decode T = 1..8 with
//                                      snapshots, decode chains, prefill T = 1 .. 2500, split prefills,
//                                      prefill + decode, decode vs prefill
//   test_gdp dumps <dumps> <model>     the reference dumps (ref/dumps/nano: en, zh, code, long) of
//                                      blocks 0 and 4 for both TP = 2 ranks, inputs from the dumped
//                                      pre-conv activations, weights from the checkpoint
//   test_gdp time [iters]              decode per layer per rank (T = 1..8, device time and graph wall
//                                      over 64 layer-sized states; CROCINFER_FLUSH=1 flushes L2 first,
//                                      CROCINFER_H=24 times the whole layer on one card)
//   test_gdp ptime                     prefill tokens/s per layer per rank
//
// Metric: rel_rms = sqrt(sum (x - ref)^2 / sum ref^2). The bf16 output alone costs ~1.6e-3 (round to
// nearest of 8 mantissa bits), so y also counts the values further than one bf16 ulp (+ 1e-4) from
// the reference.

#include "crocinfer/gdp.h"
#include "oracle_io.h"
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

constexpr int DK = 128, DV = 64, NH = 3;
using tu::bf;
using tu::tobf;

struct Weights {
  int H;
  std::vector<uint16_t> conv_w, A_log, dt_bias, o_norm;  // [C][4], [H], [H], [H*64]
};
struct Inputs {
  int T;
  std::vector<uint16_t> qkv, gate, a, bl;  // dense rows: C, 64 H, H, 3 H
};
struct CpuState {
  std::vector<uint16_t> conv;  // [3][C]
  std::vector<double> S;       // [H][64][128]
};

int chans(int H) { return crocinfer::gdp_channels(H); }

double silu(double x) { return x / (1.0 + std::exp(-x)); }

// The reference recurrence. Appends T rows of y (H*64, unrounded) and, if wanted, the states after
// every token.
void reference(const Weights& w, const Inputs& in, CpuState& st, std::vector<double>& y, double eps,
               std::vector<CpuState>* per_token = nullptr) {
  const int H = w.H, C = chans(H), T = in.T;
  y.assign(static_cast<size_t>(T) * H * DV, 0.0);
  std::vector<double> x(C);
  for (int t = 0; t < T; ++t) {
    const uint16_t* row = &in.qkv[static_cast<size_t>(t) * C];
    for (int c = 0; c < C; ++c) {
      double acc = 0;
      for (int j = 0; j < 3; ++j) acc += static_cast<double>(bf(w.conv_w[c * 4 + j])) * bf(st.conv[static_cast<size_t>(j) * C + c]);
      acc += static_cast<double>(bf(w.conv_w[c * 4 + 3])) * bf(row[c]);
      x[c] = silu(acc);
    }
    for (int c = 0; c < C; ++c) {
      st.conv[c] = st.conv[C + c];
      st.conv[C + c] = st.conv[2 * C + c];
      st.conv[2 * C + c] = row[c];
    }
    for (int h = 0; h < H; ++h) {
      double q[DK], k[NH][DK], v[NH][DV];
      double sq = 0;
      for (int e = 0; e < DK; ++e) q[e] = x[h * DK + e], sq += q[e] * q[e];
      const double rq = 1.0 / std::sqrt(sq + 1e-6) / std::sqrt(static_cast<double>(DK));
      for (int e = 0; e < DK; ++e) q[e] *= rq;
      for (int j = 0; j < NH; ++j) {
        double sk = 0;
        const int kc = H * DK + (h * NH + j) * DK;
        for (int e = 0; e < DK; ++e) k[j][e] = x[kc + e], sk += k[j][e] * k[j][e];
        const double rk = 1.0 / std::sqrt(sk + 1e-6);
        for (int e = 0; e < DK; ++e) k[j][e] *= rk;
        const int vc = H * DK * (1 + NH) + (h * NH + j) * DV;
        for (int e = 0; e < DV; ++e) v[j][e] = x[vc + e];
      }
      const double xa = static_cast<double>(bf(in.a[static_cast<size_t>(t) * H + h])) + bf(w.dt_bias[h]);
      const double sp = xa > 20.0 ? xa : std::log1p(std::exp(xa));
      const double g = -std::exp(static_cast<double>(bf(w.A_log[h]))) * sp;
      const double eg = std::exp(g);
      double* S = &st.S[static_cast<size_t>(h) * DV * DK];
      for (size_t i = 0; i < static_cast<size_t>(DV) * DK; ++i) S[i] *= eg;
      for (int j = 0; j < NH; ++j) {
        const double b = 1.0 / (1.0 + std::exp(-static_cast<double>(bf(in.bl[static_cast<size_t>(t) * H * NH + h * NH + j]))));
        for (int vv = 0; vv < DV; ++vv) {
          double* s = S + vv * DK;
          double sk = 0;
          for (int e = 0; e < DK; ++e) sk += s[e] * k[j][e];
          const double u = b * (v[j][vv] - sk);
          for (int e = 0; e < DK; ++e) s[e] += u * k[j][e];
        }
      }
      double o[DV], z[DV], ss = 0;
      for (int vv = 0; vv < DV; ++vv) {
        double acc = 0;
        for (int e = 0; e < DK; ++e) acc += S[vv * DK + e] * q[e];
        o[vv] = acc;
        z[vv] = o[vv] * silu(bf(in.gate[static_cast<size_t>(t) * H * DV + h * DV + vv]));
        ss += z[vv] * z[vv];
      }
      const double r = 1.0 / std::sqrt(ss / DV + eps);
      for (int vv = 0; vv < DV; ++vv)
        y[(static_cast<size_t>(t) * H + h) * DV + vv] = z[vv] * r * bf(w.o_norm[h * DV + vv]);
    }
    if (per_token) per_token->push_back(st);
  }
}

struct Rel {  // rel_rms and the max abs error
  double num = 0, den = 0, max_abs = 0;
  size_t far = 0, n = 0;  // bf16 outputs: values further than add_bf16 allows
  void add(double x, double ref) {
    const double d = x - ref;
    num += d * d, den += ref * ref, max_abs = std::max(max_abs, std::fabs(d));
    ++n;
  }
  // bf16 output: beyond one bf16 ulp (2^-8 relative) plus an absolute 1e-4 (y is O(1); the fp32
  // core differs from fp64 by ~1e-6 absolute, more than an ulp of a value near zero)
  void add_bf16(uint16_t got, double ref) {
    add(bf(got), ref);
    if (!(std::fabs(bf(got) - ref) <= std::fabs(ref) * 0x1p-8 + 1e-4)) ++far;
  }
  double rel() const { return std::sqrt(num / std::max(den, 1e-300)); }
};

struct Dev {
  sycl::queue& q;
  std::vector<void*> ptrs;
  ~Dev() {
    for (void* p : ptrs) sycl::free(p, q);
  }
  template <typename T>
  T* alloc(size_t n) {
    T* p = sycl::malloc_device<T>(std::max<size_t>(n, 1), q);
    ptrs.push_back(p);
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

// ---- random inputs at the scales of the Nano dumps (blocks 0 and 4) --------------------------------
Weights make_weights(int H, std::mt19937& g) {
  Weights w;
  w.H = H;
  const int C = chans(H);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::uniform_real_distribution<float> u(0.f, 1.f);
  w.conv_w.resize(static_cast<size_t>(C) * 4);
  for (auto& v : w.conv_w) v = tobf(nd(g) * 0.04f);
  w.A_log.resize(H), w.dt_bias.resize(H), w.o_norm.resize(static_cast<size_t>(H) * DV);
  for (int h = 0; h < H; ++h) {
    w.A_log[h] = tobf(-2.f + 5.f * u(g));
    w.dt_bias[h] = tobf(-8.f + 11.f * u(g));
  }
  // head 0: decays from -1e-2 down to ~ -7e3 inside one chunk (layer 0 has -3e4 next to -1e-7)
  w.A_log[0] = tobf(7.8f), w.dt_bias[0] = tobf(-12.f);
  for (auto& v : w.o_norm) v = tobf(0.2f + 4.f * u(g));
  return w;
}

Inputs make_inputs(int H, int T, std::mt19937& g, int t_base = 0) {
  Inputs in;
  in.T = T;
  const int C = chans(H);
  std::normal_distribution<float> nd(0.f, 1.f);
  in.qkv.resize(static_cast<size_t>(T) * C);
  in.gate.resize(static_cast<size_t>(T) * H * DV);
  in.a.resize(static_cast<size_t>(T) * H);
  in.bl.resize(static_cast<size_t>(T) * H * NH);
  for (auto& v : in.qkv) v = tobf(nd(g) * 2.2f);
  for (auto& v : in.gate) v = tobf(0.3f + nd(g) * 2.1f);
  for (int t = 0; t < T; ++t)
    for (int h = 0; h < H; ++h) {
      float a = nd(g) * 2.f;
      if (h == 0 && (t + t_base) % 7 == 3) a = 14.f;  // a strong decay every 7th token of head 0
      in.a[static_cast<size_t>(t) * H + h] = tobf(a);
    }
  for (auto& v : in.bl) v = tobf(0.6f + nd(g) * 1.5f);
  return in;
}

CpuState make_state(int H, std::mt19937& g) {
  CpuState st;
  std::normal_distribution<float> nd(0.f, 1.f);
  st.conv.resize(static_cast<size_t>(3) * chans(H));
  for (auto& v : st.conv) v = tobf(nd(g) * 2.2f);
  st.S.resize(static_cast<size_t>(H) * DV * DK);
  for (auto& v : st.S) v = static_cast<float>(nd(g) * 0.02f);  // fp32-representable start
  return st;
}

Inputs slice_rows(const Inputs& in, int H, int t0, int n) {
  Inputs o;
  o.T = n;
  const int C = chans(H);
  auto cut = [&](const std::vector<uint16_t>& v, int w) {
    return std::vector<uint16_t>(v.begin() + static_cast<size_t>(t0) * w, v.begin() + static_cast<size_t>(t0 + n) * w);
  };
  o.qkv = cut(in.qkv, C), o.gate = cut(in.gate, H * DV), o.a = cut(in.a, H), o.bl = cut(in.bl, H * NH);
  return o;
}

// Device side of one layer: weights, state, scratch.
struct GpuLayer {
  Dev& dev;
  int H, C, Tmax;
  uint16_t *conv_w, *A_log, *dt_bias, *o_norm, *conv_state;
  float* state;
  uint16_t *qkv, *gate, *a, *bl, *y;
  float* state_all;
  uint16_t* conv_all;
  void* ws;
  GpuLayer(Dev& d, const Weights& w, const CpuState& st, int tmax) : dev(d), H(w.H), C(chans(w.H)), Tmax(tmax) {
    conv_w = dev.up(w.conv_w), A_log = dev.up(w.A_log), dt_bias = dev.up(w.dt_bias), o_norm = dev.up(w.o_norm);
    conv_state = dev.up(st.conv);
    std::vector<float> s32(st.S.begin(), st.S.end());
    state = dev.up(s32);
    qkv = dev.alloc<uint16_t>(static_cast<size_t>(tmax) * C);
    gate = dev.alloc<uint16_t>(static_cast<size_t>(tmax) * H * DV);
    a = dev.alloc<uint16_t>(static_cast<size_t>(tmax) * H);
    bl = dev.alloc<uint16_t>(static_cast<size_t>(tmax) * H * NH);
    y = dev.alloc<uint16_t>(static_cast<size_t>(tmax) * H * DV);
    state_all = dev.alloc<float>(static_cast<size_t>(crocinfer::kGdpMaxDecodeT) * H * DV * DK);
    conv_all = dev.alloc<uint16_t>(static_cast<size_t>(crocinfer::kGdpMaxDecodeT) * 3 * C);
    crocinfer::GdpShape s{tmax, H};
    ws = dev.alloc<char>(crocinfer::gdp_prefill_workspace_bytes(s));
  }
  // decode: snapshots on request; prefill otherwise
  void run(const Inputs& in, bool decode, bool snaps, double eps) {
    sycl::queue& q = dev.q;
    q.memcpy(qkv, in.qkv.data(), in.qkv.size() * 2);
    q.memcpy(gate, in.gate.data(), in.gate.size() * 2);
    q.memcpy(a, in.a.data(), in.a.size() * 2);
    q.memcpy(bl, in.bl.data(), in.bl.size() * 2).wait();
    crocinfer::GdpShape s{in.T, H, static_cast<float>(eps)};
    crocinfer::GdpArgs g{};
    g.qkv = qkv, g.ld_qkv = C, g.gate = gate, g.ld_gate = H * DV, g.a = a, g.ld_a = H, g.bl = bl, g.ld_bl = H * NH;
    g.conv_w = conv_w, g.A_log = A_log, g.dt_bias = dt_bias, g.o_norm = o_norm;
    g.state = state, g.conv_state = conv_state, g.y = y, g.ld_y = H * DV;
    if (snaps) g.state_all = state_all, g.conv_state_all = conv_all;
    g.workspace = ws;
    (decode ? crocinfer::gdp_decode(q, s, g) : crocinfer::gdp_prefill(q, s, g)).wait();
  }
  std::vector<uint16_t> get_y(int T) { return dev.down(y, static_cast<size_t>(T) * H * DV); }
  std::vector<float> get_S() { return dev.down(state, static_cast<size_t>(H) * DV * DK); }
  std::vector<uint16_t> get_conv() { return dev.down(conv_state, static_cast<size_t>(3) * C); }
  void set_state(const CpuState& st) {
    std::vector<float> s32(st.S.begin(), st.S.end());
    dev.q.memcpy(state, s32.data(), s32.size() * 4);
    dev.q.memcpy(conv_state, st.conv.data(), st.conv.size() * 2).wait();
  }
};

struct Report {
  Rel y, S;
  size_t conv_bad = 0;
  void add_y(const std::vector<uint16_t>& got, const std::vector<double>& ref) {
    for (size_t i = 0; i < ref.size(); ++i) y.add_bf16(got[i], ref[i]);
  }
  void add_S(const float* got, const std::vector<double>& ref) {
    for (size_t i = 0; i < ref.size(); ++i) S.add(got[i], ref[i]);
  }
  void add_conv(const uint16_t* got, const std::vector<uint16_t>& ref) {
    for (size_t i = 0; i < ref.size(); ++i) conv_bad += got[i] != ref[i];
  }
  bool ok(double ytol = 3e-3, double stol = 1e-5) const {
    return y.rel() < ytol && y.far == 0 && S.rel() < stol && conv_bad == 0;
  }
  void print(const char* name) const {
    std::printf("  %-40s y rel_rms %.2e (max abs %.2e, >1 ulp %zu / %zu)  state rel_rms %.2e (max abs %.2e)  conv %s  %s\n",
                name, y.rel(), y.max_abs, y.far, y.n, S.rel(), S.max_abs, conv_bad ? "MISMATCH" : "exact",
                ok() ? "OK" : "FAIL");
  }
};

constexpr double kEps = 1e-5;

bool check(sycl::queue& q) {
  const int H = 12;
  std::mt19937 g(1234);
  bool ok = true;
  Weights w = make_weights(H, g);
  const CpuState st0 = make_state(H, g);
  std::printf("decode, T = 1..8 from the same state, snapshots after tokens 0..T-2:\n");
  for (int T = 1; T <= 8; ++T) {
    Dev dev{q};
    GpuLayer L(dev, w, st0, 8);
    Inputs in = make_inputs(H, T, g);
    CpuState st = st0;
    std::vector<double> y;
    std::vector<CpuState> pts;
    reference(w, in, st, y, kEps, &pts);
    L.run(in, true, true, kEps);
    Report r;
    r.add_y(L.get_y(T), y);
    auto S = L.get_S();
    r.add_S(S.data(), st.S);
    auto cv = L.get_conv();
    r.add_conv(cv.data(), st.conv);
    if (T > 1) {
      auto sall = dev.down(L.state_all, static_cast<size_t>(T - 1) * S.size());
      auto call = dev.down(L.conv_all, static_cast<size_t>(T - 1) * cv.size());
      for (int t = 0; t + 1 < T; ++t) {
        r.add_S(sall.data() + t * S.size(), pts[t].S);
        r.add_conv(call.data() + t * cv.size(), pts[t].conv);
      }
    }
    char name[64];
    std::snprintf(name, sizeof name, "decode T=%d (+%d snapshots)", T, T - 1);
    r.print(name);
    ok &= r.ok();
  }
  {
    std::printf("decode chains (state carried on the device):\n");
    for (int T : {1, 3, 8}) {
      Dev dev{q};
      GpuLayer L(dev, w, st0, 8);
      CpuState st = st0;
      Report r;
      const int steps = T == 1 ? 48 : 12;
      for (int i = 0; i < steps; ++i) {
        Inputs in = make_inputs(H, T, g, i * T);
        std::vector<double> y;
        reference(w, in, st, y, kEps);
        L.run(in, true, false, kEps);
        r.add_y(L.get_y(T), y);
      }
      auto S = L.get_S();
      r.add_S(S.data(), st.S);
      auto cv = L.get_conv();
      r.add_conv(cv.data(), st.conv);
      char name[64];
      std::snprintf(name, sizeof name, "decode %d x T=%d", steps, T);
      r.print(name);
      ok &= r.ok();
    }
  }
  std::printf("prefill, one call from a random state:\n");
  for (int T : {1, 2, 3, 7, 16, 17, 33, 48, 100, 1000, 1024, 1025, 2500}) {
    Dev dev{q};
    GpuLayer L(dev, w, st0, T);
    Inputs in = make_inputs(H, T, g);
    CpuState st = st0;
    std::vector<double> y;
    reference(w, in, st, y, kEps);
    L.run(in, false, false, kEps);
    Report r;
    r.add_y(L.get_y(T), y);
    auto S = L.get_S();
    r.add_S(S.data(), st.S);
    auto cv = L.get_conv();
    r.add_conv(cv.data(), st.conv);
    char name[64];
    std::snprintf(name, sizeof name, "prefill T=%d", T);
    r.print(name);
    ok &= r.ok();
  }
  {
    std::printf("split calls continuing the state, against one reference pass:\n");
    const int T = 2500;
    Inputs in = make_inputs(H, T, g);
    CpuState st = st0;
    std::vector<double> y;
    reference(w, in, st, y, kEps);
    struct Piece {
      int n;
      bool decode;
    };
    const std::vector<std::vector<Piece>> plans = {
        {{700, false}, {1, false}, {3, false}, {1796, false}},
        {{1, true}, {2, true}, {1023, false}, {8, true}, {5, true}, {1461, false}},
        {{600, false}, {8, true}, {1, true}, {7, true}, {64, false}, {1820, false}},
    };
    const char* names[] = {"prefill 700+1+3+1796", "dec 1+2, pf 1023, dec 8+5, pf 1461",
                           "pf 600, dec 8+1+7, pf 64+1820"};
    for (size_t pi = 0; pi < plans.size(); ++pi) {
      Dev dev{q};
      GpuLayer L(dev, w, st0, T);
      Report r;
      int t0 = 0;
      for (const Piece& pc : plans[pi]) {
        Inputs part = slice_rows(in, H, t0, pc.n);
        L.run(part, pc.decode, false, kEps);
        auto yy = L.get_y(pc.n);
        for (size_t i = 0; i < yy.size(); ++i) r.y.add_bf16(yy[i], y[static_cast<size_t>(t0) * H * DV + i]);
        t0 += pc.n;
      }
      auto S = L.get_S();
      r.add_S(S.data(), st.S);
      auto cv = L.get_conv();
      r.add_conv(cv.data(), st.conv);
      r.print(names[pi]);
      ok &= r.ok();
    }
  }
  {
    std::printf("decode vs prefill on the same inputs (device against device):\n");
    for (int T : {1, 4, 8}) {
      Dev dev{q};
      GpuLayer A(dev, w, st0, 8), B(dev, w, st0, 8);
      Inputs in = make_inputs(H, T, g);
      A.run(in, true, false, kEps);
      B.run(in, false, false, kEps);
      auto ya = A.get_y(T), yb = B.get_y(T);
      auto sa = A.get_S(), sb = B.get_S();
      Rel ry, rs;
      size_t ydiff = 0;
      for (size_t i = 0; i < ya.size(); ++i) ry.add(bf(ya[i]), bf(yb[i])), ydiff += ya[i] != yb[i];
      for (size_t i = 0; i < sa.size(); ++i) rs.add(sa[i], sb[i]);
      const bool good = ry.rel() < 2e-3 && rs.rel() < 1e-5 && A.get_conv() == B.get_conv();
      std::printf("  T=%d: y rel_rms %.2e (%zu of %zu bf16 values differ)  state rel_rms %.2e  conv %s  %s\n", T, ry.rel(),
                  ydiff, ya.size(), rs.rel(), A.get_conv() == B.get_conv() ? "identical" : "DIFFER", good ? "OK" : "FAIL");
      ok &= good;
    }
  }
  std::printf("%s\n", ok ? "ALL OK" : "SOME FAILED");
  return ok;
}

// ---- reference dumps --------------------------------------------------------------------------------
// Nano: 24 heads; rank r of TP = 2 owns heads 12 r .. 12 r + 11.
constexpr int kHAll = 24, kHR = 12;
int glob_ch(int H_all, int r, int c_local) {  // rank-local conv channel -> checkpoint channel
  const int Hr = H_all / 2, q = Hr * DK, k = Hr * NH * DK;
  if (c_local < q) return r * q + c_local;
  if (c_local < q + k) return H_all * DK + r * k + (c_local - q);
  return H_all * DK * (1 + NH) + r * Hr * NH * DV + (c_local - q - k);
}

struct LayerW {  // full checkpoint tensors of one GDP layer
  std::vector<uint16_t> conv_w, A_log, dt_bias, o_norm, w_decay, w_beta;  // conv [16896][4]
};

LayerW load_layer(oracle::Checkpoint& ck, int L) {
  LayerW w;
  const std::string p = "layers." + std::to_string(L) + ".attention.";
  for (const char* n : {"q_conv1d", "k_conv1d", "v_conv1d"}) {
    auto t = ck.bf16(p + n + ".weight");
    w.conv_w.insert(w.conv_w.end(), t.begin(), t.end());
  }
  w.A_log = ck.bf16(p + "decay.A_log"), w.dt_bias = ck.bf16(p + "decay.dt_bias"), w.o_norm = ck.bf16(p + "o_norm.weight");
  w.w_decay = ck.bf16(p + "w_decay.weight"), w.w_beta = ck.bf16(p + "w_beta.weight");
  return w;
}

int dumps(sycl::queue& q, const std::string& root, const std::string& model) {
  oracle::Checkpoint ck(model, "consolidated.safetensors.index.json");
  const int CA = chans(kHAll), CR = chans(kHR), D = 3072;
  bool ok = true;
  struct Blk {
    int b, layer;
  };
  const Blk blocks[] = {{0, 0}, {4, 7}};
  std::vector<LayerW> lw;
  for (const Blk& b : blocks) lw.push_back(load_layer(ck, b.layer));
  std::printf("rows: prompt/phase B<block> r<rank> (T): kernel vs dump | kernel vs CPU fp64 on the same bf16 inputs\n");
  for (const char* prompt : {"en", "zh", "code", "long/long"}) {
    for (const char* phase : {"prefill", "decode1", "decode2", "decode64"}) {
      const std::string dir = root + "/" + prompt + "/" + phase + "/";
      for (size_t bi = 0; bi < 2; ++bi) {
        const std::string pre = dir + "B0" + std::to_string(blocks[bi].b) + ".gdp.";
        if (!oracle::exists(pre + "qkv.npy")) continue;
        auto A_qkv = oracle::load_npy(pre + "qkv.npy");
        const int T = static_cast<int>(A_qkv.shape[0]);
        auto qkv = oracle::to_float(A_qkv);
        auto gate = oracle::to_float(oracle::load_npy(pre + "gate.npy"));
        auto xin = oracle::to_float(oracle::load_npy(dir + "B0" + std::to_string(blocks[bi].b) + ".mixer_in.npy"));
        auto cs_in = oracle::to_float(oracle::load_npy(pre + "conv_state_in.npy"));
        auto S_in = oracle::to_float(oracle::load_npy(pre + "state_in.npy"));
        auto y_ref = oracle::to_float(oracle::load_npy(pre + "norm_out.npy"));
        auto S_ref = oracle::to_float(oracle::load_npy(pre + "state.npy"));
        auto cs_ref = oracle::to_float(oracle::load_npy(pre + "conv_state.npy"));
        auto g_ref = oracle::to_float(oracle::load_npy(pre + "g.npy"));
        auto b_ref = oracle::to_float(oracle::load_npy(pre + "beta.npy"));
        const int Tx = static_cast<int>(xin.size() / D);
        // a prefill dump of a long prompt keeps only its last rows (the recorder's row subset)
        const bool subset = std::string(phase) == "prefill" &&
                            oracle::load_npy(root + "/" + prompt + "/input_ids.npy").numel() != T;
        if (subset || Tx != T || static_cast<int>(y_ref.size()) != T * kHAll * DV) {
          std::printf("  %s/%s B0%d: rows of the dump are a subset (qkv %d, mixer_in %d): skipped\n", prompt, phase,
                      blocks[bi].b, T, Tx);
          continue;
        }
        const LayerW& W = lw[bi];
        // a = w_decay x, bl = w_beta x (the GEMV the model code runs), then bf16
        std::vector<float> a_all(static_cast<size_t>(T) * kHAll), bl_all(static_cast<size_t>(T) * kHAll * NH);
        for (int t = 0; t < T; ++t) {
          for (int o = 0; o < kHAll; ++o) {
            double acc = 0;
            for (int i = 0; i < D; ++i) acc += static_cast<double>(bf(W.w_decay[static_cast<size_t>(o) * D + i])) * xin[static_cast<size_t>(t) * D + i];
            a_all[static_cast<size_t>(t) * kHAll + o] = static_cast<float>(acc);
          }
          for (int o = 0; o < kHAll * NH; ++o) {
            double acc = 0;
            for (int i = 0; i < D; ++i) acc += static_cast<double>(bf(W.w_beta[static_cast<size_t>(o) * D + i])) * xin[static_cast<size_t>(t) * D + i];
            bl_all[static_cast<size_t>(t) * kHAll * NH + o] = static_cast<float>(acc);
          }
        }
        // sanity: g and beta from the fp32 projections against the dump
        double gmax = 0, bmax = 0;
        for (int t = 0; t < T; ++t)
          for (int h = 0; h < kHAll; ++h) {
            const double x = a_all[t * kHAll + h] + static_cast<double>(bf(W.dt_bias[h]));
            const double g = -std::exp(static_cast<double>(bf(W.A_log[h]))) * (x > 20 ? x : std::log1p(std::exp(x)));
            const double gr = g_ref[t * kHAll + h];
            gmax = std::max(gmax, std::fabs(g - gr) / std::max(std::fabs(gr), 1e-3));
            for (int j = 0; j < NH; ++j) {
              const double b = 1 / (1 + std::exp(-static_cast<double>(bl_all[(t * kHAll + h) * NH + j])));
              bmax = std::max(bmax, std::fabs(b - b_ref[(t * kHAll + h) * NH + j]));
            }
          }
        for (int r = 0; r < 2; ++r) {
          Weights w;
          w.H = kHR;
          w.conv_w.resize(static_cast<size_t>(CR) * 4);
          for (int c = 0; c < CR; ++c)
            for (int j = 0; j < 4; ++j) w.conv_w[c * 4 + j] = W.conv_w[static_cast<size_t>(glob_ch(kHAll, r, c)) * 4 + j];
          w.A_log.assign(W.A_log.begin() + r * kHR, W.A_log.begin() + (r + 1) * kHR);
          w.dt_bias.assign(W.dt_bias.begin() + r * kHR, W.dt_bias.begin() + (r + 1) * kHR);
          w.o_norm.assign(W.o_norm.begin() + r * kHR * DV, W.o_norm.begin() + (r + 1) * kHR * DV);
          Inputs in;
          in.T = T;
          in.qkv.resize(static_cast<size_t>(T) * CR), in.gate.resize(static_cast<size_t>(T) * kHR * DV);
          in.a.resize(static_cast<size_t>(T) * kHR), in.bl.resize(static_cast<size_t>(T) * kHR * NH);
          for (int t = 0; t < T; ++t) {
            for (int c = 0; c < CR; ++c) in.qkv[static_cast<size_t>(t) * CR + c] = tobf(qkv[static_cast<size_t>(t) * CA + glob_ch(kHAll, r, c)]);
            for (int i = 0; i < kHR * DV; ++i) in.gate[static_cast<size_t>(t) * kHR * DV + i] = tobf(gate[static_cast<size_t>(t) * kHAll * DV + r * kHR * DV + i]);
            for (int i = 0; i < kHR; ++i) in.a[static_cast<size_t>(t) * kHR + i] = tobf(a_all[static_cast<size_t>(t) * kHAll + r * kHR + i]);
            for (int i = 0; i < kHR * NH; ++i) in.bl[static_cast<size_t>(t) * kHR * NH + i] = tobf(bl_all[static_cast<size_t>(t) * kHAll * NH + r * kHR * NH + i]);
          }
          CpuState st;
          st.conv.resize(static_cast<size_t>(3) * CR);
          for (int j = 0; j < 3; ++j)
            for (int c = 0; c < CR; ++c) st.conv[static_cast<size_t>(j) * CR + c] = tobf(cs_in[static_cast<size_t>(j) * CA + glob_ch(kHAll, r, c)]);
          const size_t hs = static_cast<size_t>(DV) * DK;
          st.S.assign(S_in.begin() + r * kHR * hs, S_in.begin() + (r + 1) * kHR * hs);
          // CPU fp64 on the same bf16 inputs
          CpuState cst = st;
          std::vector<double> ycpu;
          reference(w, in, cst, ycpu, kEps);
          // the kernel: prefill dumps through gdp_prefill and through decode steps of <= 8 tokens;
          // decode dumps through gdp_decode and gdp_prefill (T = 1)
          for (int path = 0; path < 2; ++path) {
            const bool pf_dump = std::string(phase) == "prefill";
            const bool use_pf = pf_dump ? path == 0 : path == 1;
            Dev dev{q};
            GpuLayer Lg(dev, w, st, T);
            std::vector<uint16_t> ygpu;
            if (use_pf) {
              Lg.run(in, false, false, kEps);
              ygpu = Lg.get_y(T);
            } else {
              for (int t0 = 0; t0 < T; t0 += 8) {
                const int n = std::min(8, T - t0);
                Lg.run(slice_rows(in, kHR, t0, n), true, false, kEps);
                auto yy = Lg.get_y(n);
                ygpu.insert(ygpu.end(), yy.begin(), yy.end());
              }
            }
            auto S = Lg.get_S();
            auto cv = Lg.get_conv();
            Rel dy, ds, dc, cy, cs2;
            for (int t = 0; t < T; ++t)
              for (int i = 0; i < kHR * DV; ++i) {
                const size_t li = static_cast<size_t>(t) * kHR * DV + i;
                dy.add(bf(ygpu[li]), y_ref[static_cast<size_t>(t) * kHAll * DV + r * kHR * DV + i]);
                cy.add_bf16(ygpu[li], ycpu[li]);
              }
            for (size_t i = 0; i < S.size(); ++i) ds.add(S[i], S_ref[r * kHR * hs + i]), cs2.add(S[i], cst.S[i]);
            for (int j = 0; j < 3; ++j)
              for (int c = 0; c < CR; ++c)
                dc.add(bf(cv[static_cast<size_t>(j) * CR + c]), cs_ref[static_cast<size_t>(j) * CA + glob_ch(kHAll, r, c)]);
            const bool conv_exact = cv == cst.conv;
            const bool good = dy.rel() < 1e-2 && ds.rel() < 1e-2 && cy.rel() < 3e-3 && cy.far == 0 && cs2.rel() < 1e-5 && conv_exact;
            ok &= good;
            std::printf("  %-9s %-8s B0%d r%d T=%-3d %-8s dump: y %.2e state %.2e conv %.2e | cpu: y %.2e (>1ulp %zu) state %.2e conv %s  %s\n",
                        prompt, phase, blocks[bi].b, r, T, use_pf ? "prefill" : "decode", dy.rel(), ds.rel(), dc.rel(), cy.rel(), cy.far,
                        cs2.rel(), conv_exact ? "exact" : "DIFF", good ? "OK" : "FAIL");
          }
        }
        std::printf("    (g from the bf16-free projections vs dump: max rel %.1e; beta max abs %.1e)\n", gmax, bmax);
      }
    }
  }
  std::printf("%s\n", ok ? "ALL OK" : "SOME FAILED");
  return ok ? 0 : 1;
}

// ---- timing -----------------------------------------------------------------------------------------
void l2_flush(sycl::queue& q) {
  static uint32_t* sbuf = nullptr;
  constexpr size_t n = (size_t(192) << 20) / 4;
  if (!sbuf) sbuf = sycl::malloc_device<uint32_t>(n, q);
  uint32_t* buf = sbuf;
  q.parallel_for(sycl::range<1>(n / 4), [=](sycl::id<1> i) { reinterpret_cast<sycl::uint4*>(buf)[i] = sycl::uint4(static_cast<uint32_t>(i[0])); });
}

int timing(sycl::queue& q, int iters) {
  namespace syclex = sycl::ext::oneapi::experimental;
  const bool flush = std::getenv("CROCINFER_FLUSH") != nullptr;
  const int H = std::getenv("CROCINFER_H") ? std::atoi(std::getenv("CROCINFER_H")) : 12, C = chans(H), L = 64;  // 64 x 393 KB: more than L2
  std::mt19937 g(7);
  Weights w = make_weights(H, g);
  Inputs in = make_inputs(H, 8, g);
  Dev dev{q};
  auto *qkv = dev.up(in.qkv), *gate = dev.up(in.gate), *a = dev.up(in.a), *bl = dev.up(in.bl);
  auto *cw = dev.up(w.conv_w), *al = dev.up(w.A_log), *dt = dev.up(w.dt_bias), *nw = dev.up(w.o_norm);
  std::vector<float*> S(L);
  std::vector<uint16_t*> cs(L);
  CpuState st = make_state(H, g);
  std::vector<float> s32(st.S.begin(), st.S.end());
  for (int i = 0; i < L; ++i) S[i] = dev.up(s32), cs[i] = dev.up(st.conv);
  auto* y = dev.alloc<uint16_t>(static_cast<size_t>(8) * H * DV);
  auto* sall = dev.alloc<float>(static_cast<size_t>(8) * H * DV * DK);
  auto* call = dev.alloc<uint16_t>(static_cast<size_t>(8) * 3 * C);
  auto mk = [&](int i, bool snaps) {
    crocinfer::GdpArgs g{};
    g.qkv = qkv, g.ld_qkv = C, g.gate = gate, g.ld_gate = H * DV, g.a = a, g.ld_a = H, g.bl = bl, g.ld_bl = H * NH;
    g.conv_w = cw, g.A_log = al, g.dt_bias = dt, g.o_norm = nw, g.state = S[i], g.conv_state = cs[i], g.y = y, g.ld_y = H * DV;
    if (snaps) g.state_all = sall, g.conv_state_all = call;
    return g;
  };
  tu::warm_up(q);
  std::printf("gdp_decode per layer per rank (H = 12, %d distinct layers%s), us:\n", L, flush ? ", L2 flushed before each" : "");
  std::printf("  T  snapshots  device(mean)  graph wall\n");
  for (int T = 1; T <= 8; ++T) {
    crocinfer::GdpShape s{T, H};
    const bool snaps = T > 1;
    // device time per call
    std::vector<sycl::event> ev;
    for (int it = 0; it < iters; ++it)
      for (int i = 0; i < L; ++i) {
        if (flush) l2_flush(q);
        ev.push_back(crocinfer::gdp_decode(q, s, mk(i, snaps)));
      }
    q.wait();
    double dsum = 0;
    for (auto& e : ev) dsum += tu::event_us(e);
    // wall per call inside a graph (what the engine sees)
    syclex::command_graph<syclex::graph_state::modifiable> gr(q.get_context(), q.get_device());
    gr.begin_recording(q);
    for (int it = 0; it < iters; ++it)
      for (int i = 0; i < L; ++i) {
        if (flush) l2_flush(q);
        crocinfer::gdp_decode(q, s, mk(i, snaps));
      }
    gr.end_recording(q);
    auto ex = gr.finalize();
    q.ext_oneapi_graph(ex).wait();
    double flush_us = 0;
    if (flush) {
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
    std::printf("  %d  %-9s  %8.2f      %8.2f\n", T, snaps ? "yes" : "no", dsum / ev.size(), (us - flush_us) / (iters * L));
  }
  {  // T = 8 without snapshots, for the cost of the snapshot writes
    crocinfer::GdpShape s{8, H};
    std::vector<sycl::event> ev;
    for (int it = 0; it < iters; ++it)
      for (int i = 0; i < L; ++i) ev.push_back(crocinfer::gdp_decode(q, s, mk(i, false)));
    q.wait();
    double dsum = 0;
    for (auto& e : ev) dsum += tu::event_us(e);
    std::printf("  8  no         %8.2f\n", dsum / ev.size());
  }
  return 0;
}

int ptiming(sycl::queue& q) {
  const int H = 12, C = chans(H);
  tu::warm_up(q);
  std::printf("gdp_prefill per layer per rank (H = 12): device time of the kernels, wall per call\n");
  for (int T : {16, 64, 256, 1024, 4096, 16384}) {
    std::mt19937 g(7);
    Weights w = make_weights(H, g);
    Inputs in = make_inputs(H, T, g);
    CpuState st = make_state(H, g);
    Dev dev{q};
    GpuLayer L(dev, w, st, T);
    q.memcpy(L.qkv, in.qkv.data(), in.qkv.size() * 2);
    q.memcpy(L.gate, in.gate.data(), in.gate.size() * 2);
    q.memcpy(L.a, in.a.data(), in.a.size() * 2);
    q.memcpy(L.bl, in.bl.data(), in.bl.size() * 2).wait();
    crocinfer::GdpShape s{T, H};
    crocinfer::GdpArgs ga{};
    ga.qkv = L.qkv, ga.ld_qkv = C, ga.gate = L.gate, ga.ld_gate = H * DV, ga.a = L.a, ga.ld_a = H, ga.bl = L.bl, ga.ld_bl = H * NH;
    ga.conv_w = L.conv_w, ga.A_log = L.A_log, ga.dt_bias = L.dt_bias, ga.o_norm = L.o_norm;
    ga.state = L.state, ga.conv_state = L.conv_state, ga.y = L.y, ga.ld_y = H * DV, ga.workspace = L.ws;
    crocinfer::gdp_prefill(q, s, ga).wait();
    const int iters = T >= 4096 ? 5 : 20;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) crocinfer::gdp_prefill(q, s, ga);
    q.wait();
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
    std::printf("  T=%-6d %9.1f us  %8.0f tok/s   (workspace %.1f MB)\n", T, us, T / us * 1e6,
                crocinfer::gdp_prefill_workspace_bytes(s) / 1e6);
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "check";
  sycl::queue q(sycl::gpu_selector_v, {sycl::property::queue::in_order(), sycl::property::queue::enable_profiling()});
  std::printf("device: %s (local mem %zu B)\n", q.get_device().get_info<sycl::info::device::name>().c_str(),
              static_cast<size_t>(q.get_device().get_info<sycl::info::device::local_mem_size>()));
  if (mode == "dumps") {
    if (argc < 4) return std::fprintf(stderr, "usage: test_gdp dumps <dumps dir> <model dir>\n"), 2;
    return dumps(q, argv[2], argv[3]);
  }
  if (mode == "time") return timing(q, argc > 2 ? std::atoi(argv[2]) : 20);
  if (mode == "ptime") return ptiming(q);
  return check(q) ? 0 : 1;
}

// SPDX-License-Identifier: Apache-2.0
// probe_trellis_quality: how much error mul1 trellis requantization adds to Nano's MXFP4 experts (host only).
// W (MXFP4 decoded) -> random signs + 128-point Hadamard on both sides -> per-row RMS scale -> tail-biting
// Viterbi (MSE) with the mul1 codebook over 256-weight tiles of a row. Reports the relative squared error
// sum (W' - What')^2 / sum W'^2 for K = 2, 3, 4 bits, and, as a yardstick, the error of MXFP4-quantizing
// the rotated W' (the size of error MXFP4 itself introduces on such data).
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include "io/pack_reader.h"

using namespace crocinfer;
static float CB[65536];
static const float E2M1[8] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};

static void fwht128(float* v) {
  for (int h = 1; h < 128; h *= 2)
    for (int i = 0; i < 128; i += 2 * h)
      for (int j = i; j < i + h; ++j) { float a = v[j], b = v[j + h]; v[j] = a + b; v[j + h] = a - b; }
  for (int i = 0; i < 128; ++i) v[i] *= 0.08838834764831845f;
}

// Viterbi over one 256-weight tile, u normalized (codebook RMS ~1). Returns the squared error; q = decoded.
template <int K>
static double viterbi(const float* u, float g, float* q, std::vector<float>& c0, std::vector<float>& c1,
                      std::vector<uint8_t>& bt) {
  constexpr int NQ = 1 << (16 - K), NH = 1 << K;
  auto pass = [&](int init) {
    for (int s = 0; s < 65536; ++s) c0[s] = (init < 0 || s == init) ? 0.f : 1e30f;
    for (int t = 0; t < 256; ++t) {
      uint8_t* b = &bt[(size_t)t * NQ];
      for (int qq = 0; qq < NQ; ++qq) {  // min over predecessors (qq | h << (16-K))
        float m = c0[qq]; int hb = 0;
        for (int h = 1; h < NH; ++h) { float c = c0[qq | (h << (16 - K))]; if (c < m) m = c, hb = h; }
        b[qq] = (uint8_t)hb;
        const float ut = u[t];
        for (int lo = 0; lo < NH; ++lo) { const int s = (qq << K) | lo; const float d = ut - g * CB[s]; c1[s] = m + d * d; }
      }
      std::swap(c0, c1);
    }
  };
  pass(-1);
  int best = (int)(std::min_element(c0.begin(), c0.end()) - c0.begin());
  pass(best);  // tail-biting: start in the end state, end in it too
  double err = c0[best];
  int s = best;
  for (int t = 255; t >= 0; --t) {
    q[t] = g * CB[s];
    const int qq = s >> K;
    const int h = bt[(size_t)t * NQ + qq];
    s = qq | (h << (16 - K));
  }
  return err;
}

int main(int argc, char** argv) {
  if (argc < 3) { std::fprintf(stderr, "usage: qt RANK0_PACK TILES_PER_MATRIX\n"); return 2; }
  for (uint32_t s = 0; s < 65536; ++s) {
    uint32_t p = s * 0x83DCD12Du;
    CB[s] = (int((p & 255) + ((p >> 8) & 255) + ((p >> 16) & 255) + (p >> 24)) - 510) / 147.7f;
  }
  io::PackFile pk(argv[1]);
  const int ntiles = std::atoi(argv[2]);
  const char* mats[] = {"b3.w1", "b3.w2", "b20.w1", "b20.w2", "b36.w1", "b36.w2"};
  const int experts[] = {0, 177, 411};
  double tot[3] = {0, 0, 0}, totmx = 0, totsig = 0;
  for (const char* mn : mats)
    for (int e : experts) {
      const auto& w = pk.get(mn);
      const auto& sc = pk.get(std::string(mn) + "_scale");
      const int N = (int)w.dim(1), Kd = (int)w.dim(2) * 2;
      std::vector<float> W((size_t)N * Kd);
      const uint8_t* wb = w.data + (size_t)e * N * Kd / 2;
      const uint8_t* sb = sc.data + (size_t)e * N * Kd / 32;
      for (int n = 0; n < N; ++n)
        for (int k = 0; k < Kd; ++k) {
          const uint8_t byte = wb[(size_t)n * Kd / 2 + k / 2];
          const int nib = k & 1 ? byte >> 4 : byte & 15;
          const float v = E2M1[nib & 7] * (nib & 8 ? -1.f : 1.f);
          W[(size_t)n * Kd + k] = v * std::ldexp(1.f, (int)sb[(size_t)n * Kd / 32 + k / 32] - 127);
        }
      // incoherence: signs + Hadamard-128 along k (rows) and along n (columns)
      std::mt19937 rng(e * 131 + N);
      std::vector<float> su(Kd), sv(N);
      for (auto& v : su) v = rng() & 1 ? 1.f : -1.f;
      for (auto& v : sv) v = rng() & 1 ? 1.f : -1.f;
#pragma omp parallel for
      for (int n = 0; n < N; ++n) {
        float* r = &W[(size_t)n * Kd];
        for (int k = 0; k < Kd; ++k) r[k] *= su[k] * sv[n];
        for (int b = 0; b < Kd; b += 128) fwht128(r + b);
      }
#pragma omp parallel for
      for (int k = 0; k < Kd; ++k) {
        float col[128];
        for (int b = 0; b < N; b += 128) {
          for (int i = 0; i < 128; ++i) col[i] = W[(size_t)(b + i) * Kd + k];
          fwht128(col);
          for (int i = 0; i < 128; ++i) W[(size_t)(b + i) * Kd + k] = col[i];
        }
      }
      // sample tiles
      const int tpr = Kd / 256;
      std::vector<int> pick(ntiles);
      for (auto& v : pick) v = rng() % (N * tpr);
      double sig = 0, mx = 0, er[3] = {0, 0, 0};
#pragma omp parallel reduction(+ : sig, mx) reduction(+ : er[:3])
      {
        std::vector<float> c0(65536), c1(65536), u(256), q(256);
        std::vector<uint8_t> bt((size_t)256 * 16384);
#pragma omp for schedule(dynamic)
        for (int i = 0; i < ntiles; ++i) {
          const int n = pick[i] / tpr, t = pick[i] % tpr;
          const float* row = &W[(size_t)n * Kd];
          double rs = 0;
          for (int k = 0; k < Kd; ++k) rs += (double)row[k] * row[k];
          const float scale = (float)std::sqrt(rs / Kd);
          const float* x = row + t * 256;
          for (int k = 0; k < 256; ++k) u[k] = x[k] / scale, sig += (double)x[k] * x[k];
          // yardstick: MXFP4 of the rotated tile (OCP scale 2^(floor(log2 amax) - 2), nearest E2M1)
          for (int b = 0; b < 256; b += 32) {
            float am = 0;
            for (int j = 0; j < 32; ++j) am = std::max(am, std::fabs(x[b + j]));
            const float s = am > 0 ? std::ldexp(1.f, (int)std::floor(std::log2(am)) - 2) : 1.f;
            for (int j = 0; j < 32; ++j) {
              const float a = std::fabs(x[b + j]) / s;
              float bv = 0, bd = 1e30f;
              for (float c : E2M1) if (std::fabs(a - c) < bd) bd = std::fabs(a - c), bv = c;
              const float d = x[b + j] - std::copysign(bv * s, x[b + j]);
              mx += (double)d * d;
            }
          }
          const double s2 = (double)scale * scale;
          er[0] += viterbi<2>(u.data(), 1.f, q.data(), c0, c1, bt) * s2;
          er[1] += viterbi<3>(u.data(), 1.f, q.data(), c0, c1, bt) * s2;
          er[2] += viterbi<4>(u.data(), 1.f, q.data(), c0, c1, bt) * s2;
        }
      }
      std::printf("%-7s e%-3d [%d x %d]  rel err  K2 %.4f  K3 %.4f  K4 %.4f   MXFP4(rotated) %.4f\n", mn, e, N, Kd,
                  er[0] / sig, er[1] / sig, er[2] / sig, mx / sig);
      std::fflush(stdout);
      for (int j = 0; j < 3; ++j) tot[j] += er[j];
      totmx += mx, totsig += sig;
    }
  std::printf("ALL  rel err  K2 %.4f  K3 %.4f  K4 %.4f   MXFP4(rotated) %.4f\n", tot[0] / totsig, tot[1] / totsig,
              tot[2] / totsig, totmx / totsig);
}

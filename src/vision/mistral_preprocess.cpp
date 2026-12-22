// SPDX-License-Identifier: Apache-2.0
// Re-implements mistral_common's ImageEncoder and OpenCV's INTER_CUBIC resize for float32 images
// (both Apache-2.0); see NOTICE and vision/mistral_preprocess.h.
#include "vision/mistral_preprocess.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace crocinfer::vision {
namespace {

// OpenCV interpolateCubic (imgproc/src/resize.cpp), A = -0.75, in float.
void cubic_coeffs(float x, float* c) {
  const float A = -0.75f;
  c[0] = ((A * (x + 1) - 5 * A) * (x + 1) + 8 * A) * (x + 1) - 4 * A;
  c[1] = ((A + 2) * x - (A + 3)) * x * x + 1;
  c[2] = ((A + 2) * (1 - x) - (A + 3)) * (1 - x) * (1 - x) + 1;
  c[3] = 1.f - c[0] - c[1] - c[2];
}

// Per output coordinate: the first of its 4 source taps (sx - 1) and their weights, as cv::resize
// computes them (fx in float, sx = floor(fx)).
struct Taps {
  std::vector<int> first;
  std::vector<float> w;  // [n][4]
};
Taps taps(int in, int out) {
  Taps t;
  t.first.resize(out);
  t.w.resize(static_cast<size_t>(out) * 4);
  const double scale = 1. / (static_cast<double>(out) / in);
  for (int d = 0; d < out; ++d) {
    float f = static_cast<float>((d + 0.5) * scale - 0.5);
    const int s = static_cast<int>(std::floor(f));
    f -= static_cast<float>(s);
    t.first[d] = s - 1;
    cubic_coeffs(f, &t.w[static_cast<size_t>(d) * 4]);
  }
  return t;
}

inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

}  // namespace

void resize_cubic_cv(const Image& in, int out_w, int out_h, std::vector<float>& out) {
  const int W = in.width, H = in.height;
  out.assign(static_cast<size_t>(out_w) * out_h * 3, 0.f);
  if (out_w == W && out_h == H) {
    for (size_t i = 0; i < out.size(); ++i) out[i] = static_cast<float>(in.rgb[i]);
    return;
  }
  const Taps tx = taps(W, out_w), ty = taps(H, out_h);
  // horizontal pass of every source row: hrow[y][dx][c]
  std::vector<float> hrows(static_cast<size_t>(H) * out_w * 3);
  for (int y = 0; y < H; ++y) {
    const uint8_t* S = in.rgb.data() + static_cast<size_t>(y) * W * 3;
    float* D = hrows.data() + static_cast<size_t>(y) * out_w * 3;
    for (int dx = 0; dx < out_w; ++dx) {
      const float* a = &tx.w[static_cast<size_t>(dx) * 4];
      int sx[4];
      for (int j = 0; j < 4; ++j) sx[j] = clampi(tx.first[dx] + j, 0, W - 1) * 3;
      for (int c = 0; c < 3; ++c)
        D[dx * 3 + c] = static_cast<float>(S[sx[0] + c]) * a[0] + static_cast<float>(S[sx[1] + c]) * a[1] +
                        static_cast<float>(S[sx[2] + c]) * a[2] + static_cast<float>(S[sx[3] + c]) * a[3];
    }
  }
  const size_t rw = static_cast<size_t>(out_w) * 3;
  for (int dy = 0; dy < out_h; ++dy) {
    const float* b = &ty.w[static_cast<size_t>(dy) * 4];
    const float* R[4];
    for (int k = 0; k < 4; ++k) R[k] = hrows.data() + static_cast<size_t>(clampi(ty.first[dy] + k, 0, H - 1)) * rw;
    float* D = out.data() + static_cast<size_t>(dy) * rw;
    for (size_t x = 0; x < rw; ++x) D[x] = b[0] * R[0][x] + b[1] * R[1][x] + b[2] * R[2][x] + b[3] * R[3][x];
  }
}

void mistral_patches(const Image& img, int out_w, int out_h, std::vector<uint16_t>& patches, std::vector<float>* pixels) {
  static const float kMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
  static const float kStd[3] = {0.26862954f, 0.26130258f, 0.27577711f};
  std::vector<float> hwc;
  resize_cubic_cv(img, out_w, out_h, hwc);
  const size_t plane = static_cast<size_t>(out_w) * out_h;
  for (size_t i = 0; i < plane; ++i)
    for (int c = 0; c < 3; ++c) {
      float v = hwc[i * 3 + c] / 255.0f;
      v -= kMean[c];
      v /= kStd[c];
      hwc[i * 3 + c] = v;
    }
  if (pixels) {
    pixels->resize(plane * 3);
    for (size_t i = 0; i < plane; ++i)
      for (int c = 0; c < 3; ++c) (*pixels)[c * plane + i] = hwc[i * 3 + c];
  }
  const int gh = out_h / kNanoPatch, gw = out_w / kNanoPatch;
  patches.assign(static_cast<size_t>(gh) * gw * kNanoPatchK, 0);
  for (int py = 0; py < gh; ++py)
    for (int px = 0; px < gw; ++px) {
      uint16_t* row = patches.data() + (static_cast<size_t>(py) * gw + px) * kNanoPatchK;
      for (int c = 0; c < 3; ++c)
        for (int ky = 0; ky < kNanoPatch; ++ky)
          for (int kx = 0; kx < kNanoPatch; ++kx) {
            const size_t src = (static_cast<size_t>(py * kNanoPatch + ky) * out_w + px * kNanoPatch + kx) * 3 + c;
            row[(c * kNanoPatch + ky) * kNanoPatch + kx] = float_to_bf16(hwc[src]);
          }
    }
}

}  // namespace crocinfer::vision

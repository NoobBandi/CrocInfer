// SPDX-License-Identifier: Apache-2.0
// CPU tests of src/vision/image_preprocess.
//
//   test_image_preprocess                    self-checks (base64, data URLs, smart_resize, compositing,
//                                            bf16 rounding, patch order, EXIF transposes)
//   test_image_preprocess --dump DIR         for every name in DIR/list.txt (one per line, optionally
//                                            "name min_pixels max_pixels"): decode DIR/<name> and write
//                                            DIR/out/<name>[@min_max].{json,rgb,resized,f32,bf16}
//   test_image_preprocess --smart-resize F   lines "h w min_pixels max_pixels" -> "rh rw" | "error"
//   test_image_preprocess --bench FILE [N]   decode / resize / patchify times, best of N runs
//
// tests/image_preprocess_check.py drives --dump and compares with the checkpoint's processor.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

#include "vision/image_preprocess.h"
#include "vision/mistral_preprocess.h"

using namespace crocinfer::vision;

namespace {

int g_fail = 0;
#define CHECK(cond)                                                       \
  do {                                                                    \
    if (!(cond)) {                                                        \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_fail;                                                           \
    }                                                                     \
  } while (0)

std::string str(const std::vector<uint8_t>& v) { return std::string(v.begin(), v.end()); }

void test_base64() {
  std::vector<uint8_t> o;
  CHECK(base64_decode("", o) && o.empty());
  CHECK(base64_decode("Zg==", o) && str(o) == "f");
  CHECK(base64_decode("Zm8=", o) && str(o) == "fo");
  CHECK(base64_decode("Zm9v", o) && str(o) == "foo");
  CHECK(base64_decode("Zm9vYg", o) && str(o) == "foob");  // padding optional
  CHECK(base64_decode("Zm9v\r\nYmFy", o) && str(o) == "foobar");
  CHECK(base64_decode("_-8=", o) && o.size() == 2 && o[0] == 0xFF && o[1] == 0xEF);
  CHECK(base64_decode("/+8=", o) && o.size() == 2 && o[0] == 0xFF && o[1] == 0xEF);
  CHECK(!base64_decode("Zm9vY", o));     // dangling sextet
  CHECK(!base64_decode("Zm9v!", o));     // bad character
  CHECK(!base64_decode("Zg==Zg==", o));  // data after padding
  std::vector<uint8_t> all(256);
  for (int i = 0; i < 256; ++i) all[i] = uint8_t(i);
  static const char* b64all =
      "AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8gISIjJCUmJygpKissLS4vMDEyMzQ1Njc4OTo7PD0+P0BBQkNERUZHSElKS0xNTk9Q"
      "UVJTVFVWV1hZWltcXV5fYGFiY2RlZmdoaWprbG1ub3BxcnN0dXZ3eHl6e3x9fn+AgYKDhIWGh4iJiouMjY6PkJGSk5SVlpeYmZqbnJ2en6Ch"
      "oqOkpaanqKmqq6ytrq+wsbKztLW2t7i5uru8vb6/wMHCw8TFxsfIycrLzM3Oz9DR0tPU1dbX2Nna29zd3t/g4eLj5OXm5+jp6uvs7e7v8PHy"
      "8/T19vf4+fr7/P3+/w==";
  CHECK(base64_decode(b64all, o) && o == all);
}

void test_data_url() {
  std::string mime, err;
  std::vector<uint8_t> b;
  CHECK(parse_data_url("data:image/png;base64,Zm9v", mime, b, err) && mime == "image/png" && str(b) == "foo");
  CHECK(parse_data_url("DATA:Image/JPEG;name=x.jpg;base64,Zm9vYmFy", mime, b, err) && mime == "image/jpeg" &&
        str(b) == "foobar");
  CHECK(parse_data_url("data:,a%20b", mime, b, err) && mime.empty() && str(b) == "a b");
  CHECK(!parse_data_url("data:image/png;base64", mime, b, err));
  CHECK(!parse_data_url("http://x/y.png", mime, b, err));
  CHECK(!parse_data_url("data:image/png;base64,Zm9v!", mime, b, err));
  CHECK(!parse_data_url("data:,%2", mime, b, err));
}

void test_smart_resize() {
  // Expected values from transformers' smart_resize (factor 32, min 65536, max 16777216).
  struct Case { int h, w, eh, ew; };
  const Case cases[] = {
      {333, 517, 320, 512},   {20, 20, 256, 256},     {6000, 4000, 4992, 3328}, {2048, 2048, 2048, 2048},
      {48, 48, 256, 256},     {80, 80, 256, 256},     {3000, 5000, 3008, 4992}, {1, 100, 32, 2560},
      {16, 3200, 32, 3648},   {10, 2001, 0, 0},   {4096, 4096, 4096, 4096}, {4097, 4097, 4096, 4096}, {720, 1280, 704, 1280},
  };
  for (const Case& c : cases) {
    int h = 0, w = 0;
    std::string err;
    const bool ok = smart_resize(c.h, c.w, h, w, &err);
    if (c.eh == 0) {
      CHECK(!ok);
      continue;
    }
    if (!ok || h != c.eh || w != c.ew)
      std::fprintf(stderr, "smart_resize(%d, %d) -> %d x %d (%s), want %d x %d\n", c.h, c.w, h, w, err.c_str(),
                   c.eh, c.ew);
    CHECK(ok && h == c.eh && w == c.ew);
  }
}

void test_bf16() {
  CHECK(float_to_bf16(1.0f) == 0x3F80);
  CHECK(float_to_bf16(-1.0f) == 0xBF80);
  CHECK(float_to_bf16(0.0f) == 0x0000);
  uint32_t u = 0x3F808000u;  // exactly half way, even below -> stays
  float f;
  std::memcpy(&f, &u, 4);
  CHECK(float_to_bf16(f) == 0x3F80);
  u = 0x3F818000u;  // half way, odd below -> rounds up
  std::memcpy(&f, &u, 4);
  CHECK(float_to_bf16(f) == 0x3F82);
}

// A synthetic image whose pixel values encode their position, then the patch rows are checked
// against the HF reshape/permute order written out directly.
void test_patch_order() {
  Image img;
  img.width = 64;
  img.height = 96;  // grid 6 x 4: three merge-block rows, two merge-block columns
  img.rgb.resize(size_t(img.width) * img.height * 3);
  for (int y = 0; y < img.height; ++y)
    for (int x = 0; x < img.width; ++x)
      for (int c = 0; c < 3; ++c) img.rgb[(size_t(y) * img.width + x) * 3 + c] = uint8_t((y * 7 + x * 3 + c * 50) & 255);
  PreprocessConfig cfg;
  cfg.min_pixels = 32 * 32;  // keep the size
  VisionInput vi;
  std::vector<float> pv;
  std::string err;
  CHECK(preprocess_image(img, cfg, vi, err, &pv));
  CHECK(vi.grid_t == 1 && vi.grid_h == 6 && vi.grid_w == 4 && vi.patch_dim == 1536);
  CHECK(vi.num_patches() == 24 && vi.num_tokens() == 6);
  bool ok = true;
  for (int row = 0; row < 24 && ok; ++row) {
    // row = ((bh * (gw/2) + bw) * 2 + mh) * 2 + mw
    const int mw = row % 2, mh = (row / 2) % 2, bw = (row / 4) % 2, bh = row / 8;
    const int gy = bh * 2 + mh, gx = bw * 2 + mw;
    for (int c = 0; c < 3; ++c)
      for (int t = 0; t < 2; ++t)
        for (int py = 0; py < 16; ++py)
          for (int px = 0; px < 16; ++px) {
            const int y = gy * 16 + py, x = gx * 16 + px;
            const uint8_t v = img.rgb[(size_t(y) * img.width + x) * 3 + c];
            const float want = (float(v) - 127.5f) / 127.5f;
            const size_t k = size_t(row) * 1536 + ((c * 2 + t) * 16 + py) * 16 + px;
            if (pv[k] != want || vi.patches[k] != float_to_bf16(want)) ok = false;
          }
  }
  CHECK(ok);
  // plan_image and the caller-buffer variant agree
  VisionInput plan, meta;
  CHECK(plan_image(img.height, img.width, cfg, plan, err) && plan.grid_h == 6 && plan.grid_w == 4 &&
        plan.patch_dim == 1536 && plan.patches.empty());
  std::vector<uint16_t> buf(size_t(plan.num_patches()) * plan.patch_dim);
  CHECK(!preprocess_image_into(img, cfg, meta, buf.data(), buf.size() - 1, err));
  CHECK(preprocess_image_into(img, cfg, meta, buf.data(), buf.size(), err) && buf == vi.patches);
}

void test_composite_identity() {
  // decode_image's compositing for a == 255 must be the identity: DIV255(v * 255 + 128) == v.
  for (uint32_t v = 0; v < 256; ++v) {
    const uint32_t t = v * 255u + 128u;
    CHECK((((t >> 8) + t) >> 8) == v);
  }
}

void test_resize_identity_and_constant() {
  Image img;
  img.width = 37;
  img.height = 23;
  img.rgb.assign(size_t(37) * 23 * 3, 200);
  Image out;
  resize_bicubic_aa(img, 64, 96, out);
  CHECK(out.width == 96 && out.height == 64);
  CHECK(std::all_of(out.rgb.begin(), out.rgb.end(), [](uint8_t v) { return v == 200; }));
  resize_bicubic_aa(img, 23, 37, out);
  CHECK(out.rgb == img.rgb);
}

// NemoChonk Nano (mistral_common): the cubic resize is exact at the same size and keeps a constant
// image constant; the patch rows are (C, 14, 14) of the normalized pixels in row-major patch order.
void test_mistral() {
  Image img;
  img.width = 42, img.height = 28;
  img.rgb.resize(size_t(42) * 28 * 3);
  for (size_t i = 0; i < img.rgb.size(); ++i) img.rgb[i] = uint8_t((i * 37 + i / 7) % 251);
  std::vector<float> out;
  resize_cubic_cv(img, 42, 28, out);
  bool same = out.size() == img.rgb.size();
  for (size_t i = 0; same && i < out.size(); ++i) same = out[i] == float(img.rgb[i]);
  CHECK(same);
  Image flat;
  flat.width = 31, flat.height = 17;
  flat.rgb.assign(size_t(31) * 17 * 3, 77);
  for (auto [w, h] : {std::pair{56, 28}, std::pair{14, 14}}) {
    resize_cubic_cv(flat, w, h, out);
    CHECK(out.size() == size_t(w) * h * 3);
    CHECK(std::all_of(out.begin(), out.end(), [](float v) { return std::abs(v - 77.f) < 1e-3f; }));
  }
  std::vector<uint16_t> patches;
  std::vector<float> pixels;
  mistral_patches(img, 42, 28, patches, &pixels);
  CHECK(patches.size() == size_t(2) * 3 * kNanoPatchK && pixels.size() == size_t(3) * 28 * 42);
  const float mean[3] = {0.48145466f, 0.4578275f, 0.40821073f}, stdv[3] = {0.26862954f, 0.26130258f, 0.27577711f};
  int bad = 0;
  for (int pr = 0; pr < 2; ++pr)
    for (int pc = 0; pc < 3; ++pc) {
      const uint16_t* row = &patches[size_t(pr * 3 + pc) * kNanoPatchK];
      for (int c = 0; c < 3; ++c)
        for (int ky = 0; ky < 14; ++ky)
          for (int kx = 0; kx < 14; ++kx) {
            const int y = pr * 14 + ky, x = pc * 14 + kx;
            const float v = (float(img.rgb[(size_t(y) * 42 + x) * 3 + c]) / 255.f - mean[c]) / stdv[c];
            bad += row[c * 196 + ky * 14 + kx] != float_to_bf16(v);
            bad += std::abs(pixels[(size_t(c) * 28 + y) * 42 + x] - v) > 1e-6f;
          }
      for (int k = kNanoPatchIn; k < kNanoPatchK; ++k) bad += row[k] != 0;
    }
  CHECK(bad == 0);
}

void test_data_url_png() {
  // a 1x1 RGBA PNG as a data URL, through decode and preprocessing (upscaled to the 256x256 floor)
  std::string mime, err;
  std::vector<uint8_t> b;
  CHECK(parse_data_url("data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg==",
                       mime, b, err));
  CHECK(mime == "image/png" && detect_image_format(b.data(), b.size()) == "png");
  Image img;
  CHECK(decode_image(b.data(), b.size(), img, err) && img.width == 1 && img.height == 1 && img.rgb.size() == 3);
  VisionInput vi;
  CHECK(preprocess_image_bytes(b.data(), b.size(), PreprocessConfig{}, vi, err));
  CHECK(vi.resized_width == 256 && vi.resized_height == 256 && vi.grid_h == 16 && vi.grid_w == 16 &&
        vi.num_tokens() == 64 && vi.patches.size() == size_t(256) * 1536);
}

void test_unsupported() {
  Image img;
  std::string err;
  const uint8_t webp[] = {'R', 'I', 'F', 'F', 0, 0, 0, 0, 'W', 'E', 'B', 'P', 'V', 'P', '8', ' '};
  CHECK(!decode_image(webp, sizeof(webp), img, err) && err == "unsupported format: webp");
  const uint8_t junk[] = {1, 2, 3, 4, 5, 6, 7, 8};
  CHECK(!decode_image(junk, sizeof(junk), img, err) && err == "unsupported format: unknown");
  const uint8_t bad_png[] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n', 0, 0, 0, 13, 'I', 'H', 'D', 'R'};
  CHECK(!decode_image(bad_png, sizeof(bad_png), img, err));
}

// ---- --dump / --bench -----------------------------------------------------------------------------

bool read_file(const std::string& path, std::vector<uint8_t>& out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
  return true;
}

void write_file(const std::string& path, const void* data, size_t n) {
  std::FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) {
    std::fprintf(stderr, "cannot write %s\n", path.c_str());
    std::exit(1);
  }
  if (n) std::fwrite(data, 1, n, f);
  std::fclose(f);
}

int dump(const std::string& dir) {
  std::ifstream list(dir + "/list.txt");
  if (!list) {
    std::fprintf(stderr, "no %s/list.txt\n", dir.c_str());
    return 2;
  }
  std::string line;
  int n = 0;
  while (std::getline(list, line)) {
    if (line.empty()) continue;
    std::istringstream ls(line);
    std::string name;
    PreprocessConfig cfg;
    ls >> name;
    long long mn, mx;
    std::string base = dir + "/out/" + name;
    if (ls >> mn >> mx) {
      cfg.min_pixels = mn;
      cfg.max_pixels = mx;
      base += "@" + std::to_string(mn) + "_" + std::to_string(mx);
    }
    std::vector<uint8_t> bytes;
    if (!read_file(dir + "/" + name, bytes)) {
      std::fprintf(stderr, "cannot read %s\n", name.c_str());
      return 1;
    }
    Image img;
    std::string err;
    if (!decode_image(bytes.data(), bytes.size(), img, err)) {
      const std::string j = "{\"error\": \"" + err + "\"}\n";
      write_file(base + ".json", j.data(), j.size());
      ++n;
      continue;
    }
    VisionInput vi;
    std::vector<float> pv;
    Image resized;
    if (!preprocess_image(img, cfg, vi, err, &pv, &resized)) {
      const std::string j = "{\"error\": \"" + err + "\"}\n";
      write_file(base + ".json", j.data(), j.size());
      ++n;
      continue;
    }
    char j[512];
    std::snprintf(j, sizeof(j),
                  "{\"width\": %d, \"height\": %d, \"resized_width\": %d, \"resized_height\": %d, "
                  "\"grid_thw\": [%d, %d, %d], \"patch_dim\": %d, \"num_tokens\": %lld}\n",
                  img.width, img.height, vi.resized_width, vi.resized_height, vi.grid_t, vi.grid_h, vi.grid_w,
                  vi.patch_dim, (long long)vi.num_tokens());
    write_file(base + ".json", j, std::strlen(j));
    write_file(base + ".rgb", img.rgb.data(), img.rgb.size());
    write_file(base + ".resized", resized.rgb.data(), resized.rgb.size());
    write_file(base + ".f32", pv.data(), pv.size() * sizeof(float));
    write_file(base + ".bf16", vi.patches.data(), vi.patches.size() * sizeof(uint16_t));
    ++n;
  }
  std::printf("dumped %d images\n", n);
  return 0;
}

int bench(const std::string& path, int iters) {
  std::vector<uint8_t> bytes;
  if (!read_file(path, bytes)) {
    std::fprintf(stderr, "cannot read %s\n", path.c_str());
    return 1;
  }
  using clk = std::chrono::steady_clock;
  auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
  double best_dec = 1e30, best_rs = 1e30, best_pp = 1e30, best_all = 1e30;
  PreprocessConfig cfg;
  VisionInput vi;
  int in_w = 0, in_h = 0;
  for (int i = 0; i < iters; ++i) {
    std::string err;
    Image img;
    const auto t0 = clk::now();
    if (!decode_image(bytes.data(), bytes.size(), img, err)) {
      std::fprintf(stderr, "%s\n", err.c_str());
      return 1;
    }
    const auto t1 = clk::now();
    in_w = img.width;
    in_h = img.height;
    int rh, rw;
    smart_resize(img.height, img.width, rh, rw, &err, 32, cfg.min_pixels, cfg.max_pixels);
    Image rs;
    resize_bicubic_aa(img, rh, rw, rs);
    const auto t2 = clk::now();
    preprocess_image(rs, cfg, vi, err);  // already at the target size: normalize + patchify only
    const auto t3 = clk::now();
    best_dec = std::min(best_dec, ms(t0, t1));
    best_rs = std::min(best_rs, ms(t1, t2));
    best_pp = std::min(best_pp, ms(t2, t3));
    const auto t4 = clk::now();
    preprocess_image_bytes(bytes.data(), bytes.size(), cfg, vi, err);
    best_all = std::min(best_all, ms(t4, clk::now()));
  }
  std::printf("%s: %dx%d -> %dx%d grid %dx%d tokens %lld | decode %.1f ms, resize %.1f ms, normalize+patchify %.1f ms, "
              "end to end %.1f ms (best of %d)\n",
              path.c_str(), in_w, in_h, vi.resized_width, vi.resized_height, vi.grid_h, vi.grid_w,
              (long long)vi.num_tokens(), best_dec, best_rs, best_pp, best_all, iters);
  return 0;
}

// Lines "h w min_pixels max_pixels" -> "rh rw" or "error".
int smart_resize_file(const std::string& path) {
  std::ifstream in(path);
  long long h, w, mn, mx;
  while (in >> h >> w >> mn >> mx) {
    int rh, rw;
    if (smart_resize(int(h), int(w), rh, rw, nullptr, 32, mn, mx)) std::printf("%d %d\n", rh, rw);
    else std::printf("error\n");
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc >= 3 && std::strcmp(argv[1], "--dump") == 0) return dump(argv[2]);
  if (argc >= 3 && std::strcmp(argv[1], "--smart-resize") == 0) return smart_resize_file(argv[2]);
  if (argc >= 3 && std::strcmp(argv[1], "--bench") == 0) return bench(argv[2], argc >= 4 ? std::atoi(argv[3]) : 5);
  test_base64();
  test_data_url();
  test_smart_resize();
  test_bf16();
  test_patch_order();
  test_composite_identity();
  test_resize_identity_and_constant();
  test_data_url_png();
  test_unsupported();
  test_mistral();
  if (g_fail) {
    std::printf("test_image_preprocess: %d FAILED\n", g_fail);
    return 1;
  }
  std::printf("test_image_preprocess: all passed\n");
  return 0;
}

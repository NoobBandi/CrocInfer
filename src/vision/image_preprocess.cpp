// SPDX-License-Identifier: Apache-2.0
// Re-implements Hugging Face Transformers' Qwen2-VL image preprocessing (Apache-2.0,
// Copyright The HuggingFace Inc. team); see NOTICE.
#include "vision/image_preprocess.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>

#include "io/json.h"
#include "stb/stb_image.h"

namespace crocinfer::vision {

// ---- base64 / data URLs ---------------------------------------------------------------------------

bool base64_decode(std::string_view in, std::vector<uint8_t>& out) {
  out.clear();
  out.reserve(in.size() / 4 * 3 + 3);
  uint32_t acc = 0;
  int bits = 0;
  bool padding = false;
  size_t sextets = 0;
  for (const char ch : in) {
    const unsigned char c = static_cast<unsigned char>(ch);
    if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v') continue;
    if (c == '=') {
      padding = true;
      continue;
    }
    if (padding) return false;  // data after '='
    int v;
    if (c >= 'A' && c <= 'Z') v = c - 'A';
    else if (c >= 'a' && c <= 'z') v = c - 'a' + 26;
    else if (c >= '0' && c <= '9') v = c - '0' + 52;
    else if (c == '+' || c == '-') v = 62;
    else if (c == '/' || c == '_') v = 63;
    else return false;
    acc = (acc << 6) | uint32_t(v);
    bits += 6;
    ++sextets;
    if (bits >= 8) {
      bits -= 8;
      out.push_back(uint8_t(acc >> bits));
      acc &= (1u << bits) - 1u;
    }
  }
  return sextets % 4 != 1;
}

namespace {
int hex_value(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}
bool iequals_prefix(std::string_view s, std::string_view prefix) {
  if (s.size() < prefix.size()) return false;
  for (size_t i = 0; i < prefix.size(); ++i)
    if (std::tolower(static_cast<unsigned char>(s[i])) != prefix[i]) return false;
  return true;
}
}  // namespace

bool parse_data_url(std::string_view url, std::string& mime, std::vector<uint8_t>& bytes, std::string& err) {
  mime.clear();
  bytes.clear();
  while (!url.empty() && (url.front() == ' ' || url.front() == '\t' || url.front() == '\n' || url.front() == '\r'))
    url.remove_prefix(1);
  if (!iequals_prefix(url, "data:")) {
    err = "not a data URL";
    return false;
  }
  url.remove_prefix(5);
  const size_t comma = url.find(',');
  if (comma == std::string_view::npos) {
    err = "data URL without ','";
    return false;
  }
  std::string_view meta = url.substr(0, comma);
  const std::string_view payload = url.substr(comma + 1);
  bool is_base64 = false;
  {
    size_t pos = 0;
    bool first = true;
    while (pos <= meta.size()) {
      size_t semi = meta.find(';', pos);
      if (semi == std::string_view::npos) semi = meta.size();
      std::string_view part = meta.substr(pos, semi - pos);
      while (!part.empty() && part.front() == ' ') part.remove_prefix(1);
      while (!part.empty() && part.back() == ' ') part.remove_suffix(1);
      if (first) {
        for (const char c : part) mime.push_back(char(std::tolower(static_cast<unsigned char>(c))));
        first = false;
      } else if (part.size() == 6 && iequals_prefix(part, "base64")) {
        is_base64 = true;
      }
      pos = semi + 1;
    }
  }
  if (is_base64) {
    if (!base64_decode(payload, bytes)) {
      bytes.clear();
      err = "invalid base64 in data URL";
      return false;
    }
    return true;
  }
  bytes.reserve(payload.size());
  for (size_t i = 0; i < payload.size(); ++i) {
    if (payload[i] != '%') {
      bytes.push_back(uint8_t(payload[i]));
      continue;
    }
    const int hi = i + 2 < payload.size() ? hex_value(payload[i + 1]) : -1;
    const int lo = i + 2 < payload.size() ? hex_value(payload[i + 2]) : -1;
    if (hi < 0 || lo < 0) {
      bytes.clear();
      err = "invalid percent-encoding in data URL";
      return false;
    }
    bytes.push_back(uint8_t(hi * 16 + lo));
    i += 2;
  }
  return true;
}

// ---- format detection -----------------------------------------------------------------------------

std::string detect_image_format(const uint8_t* p, size_t n) {
  auto starts = [&](const char* m, size_t len, size_t off = 0) {
    return n >= off + len && std::memcmp(p + off, m, len) == 0;
  };
  if (starts("\x89PNG\r\n\x1a\n", 8)) return "png";
  if (starts("\xff\xd8\xff", 3)) return "jpeg";
  if (starts("GIF87a", 6) || starts("GIF89a", 6)) return "gif";
  if (starts("BM", 2)) return "bmp";
  if (starts("RIFF", 4) && starts("WEBP", 4, 8)) return "webp";
  if (starts("II*\0", 4) || starts("MM\0*", 4)) return "tiff";
  if (starts("ftyp", 4, 4) && n >= 12) {
    const std::string brand(reinterpret_cast<const char*>(p + 8), 4);
    if (brand == "avif" || brand == "avis") return "avif";
    if (brand == "heic" || brand == "heix" || brand == "hevc" || brand == "heim" || brand == "heis" ||
        brand == "mif1" || brand == "msf1")
      return "heic";
  }
  if (starts("\0\0\0\x0cjP  ", 8) || starts("\xff\x4f\xff\x51", 4)) return "jpeg2000";
  if (starts("qoif", 4)) return "qoi";
  if (starts("8BPS", 4)) return "psd";
  if (starts("\0\0\1\0", 4)) return "ico";
  if (starts("<svg", 4) || starts("<?xml", 5)) return "svg";
  return "unknown";
}

// ---- EXIF orientation (PIL ImageOps.exif_transpose) -----------------------------------------------

namespace {

uint32_t be16(const uint8_t* p) { return uint32_t(p[0]) << 8 | p[1]; }
uint32_t be32(const uint8_t* p) { return uint32_t(p[0]) << 24 | uint32_t(p[1]) << 16 | uint32_t(p[2]) << 8 | p[3]; }

// Orientation tag of a TIFF structure's IFD0, 0 when absent.
int tiff_orientation(const uint8_t* p, size_t n) {
  if (n >= 6 && std::memcmp(p, "Exif\0\0", 6) == 0) {
    p += 6;
    n -= 6;
  }
  if (n < 8) return 0;
  const bool le = p[0] == 'I' && p[1] == 'I';
  if (!le && !(p[0] == 'M' && p[1] == 'M')) return 0;
  auto r16 = [&](size_t o) -> uint32_t { return le ? (uint32_t(p[o + 1]) << 8 | p[o]) : be16(p + o); };
  auto r32 = [&](size_t o) -> uint32_t {
    return le ? (uint32_t(p[o + 3]) << 24 | uint32_t(p[o + 2]) << 16 | uint32_t(p[o + 1]) << 8 | p[o]) : be32(p + o);
  };
  if (r16(2) != 42) return 0;
  const size_t ifd = r32(4);
  if (ifd > n || n - ifd < 2) return 0;
  const size_t count = r16(ifd);
  for (size_t i = 0; i < count; ++i) {
    const size_t e = ifd + 2 + 12 * i;
    if (e + 12 > n) break;
    if (r16(e) != 0x0112) continue;
    const uint32_t type = r16(e + 2);
    if (type == 3) return int(r16(e + 8));   // SHORT
    if (type == 4) return int(r32(e + 8));   // LONG
    if (type == 1) return int(p[e + 8]);     // BYTE
    return 0;
  }
  return 0;
}

// Pillow's XMP fallback: re.search(r'tiff:Orientation(="|>)([0-9])', xmp)
int xmp_orientation(const uint8_t* p, size_t n) {
  static const char key[] = "tiff:Orientation";
  const size_t kl = sizeof(key) - 1;
  for (size_t i = 0; i + kl < n; ++i) {
    if (std::memcmp(p + i, key, kl) != 0) continue;
    const uint8_t* q = p + i + kl;
    const size_t rest = n - i - kl;
    auto digit = [](uint8_t c) { return c >= '0' && c <= '9'; };
    if (rest >= 3 && q[0] == '=' && q[1] == '"' && digit(q[2])) return q[2] - '0';
    if (rest >= 2 && q[0] == '>' && digit(q[1])) return q[1] - '0';
  }
  return 0;
}

int exif_orientation(const uint8_t* p, size_t n, const std::string& fmt) {
  int exif = 0, xmp = 0;
  bool have_exif = false, have_xmp = false;
  if (fmt == "jpeg") {
    size_t i = 2;
    while (i + 4 <= n) {
      if (p[i] != 0xFF) break;
      const uint8_t m = p[i + 1];
      if (m == 0xFF) {
        ++i;
        continue;
      }
      if (m == 0xD8 || m == 0x01 || (m >= 0xD0 && m <= 0xD7)) {
        i += 2;
        continue;
      }
      if (m == 0xDA || m == 0xD9) break;
      const size_t len = be16(p + i + 2);
      if (len < 2 || i + 2 + len > n) break;
      const uint8_t* seg = p + i + 4;
      const size_t sl = len - 2;
      if (m == 0xE1) {
        if (!have_exif && sl >= 6 && std::memcmp(seg, "Exif\0\0", 6) == 0) {
          have_exif = true;
          exif = tiff_orientation(seg, sl);
        } else if (!have_xmp && sl >= 29 && std::memcmp(seg, "http://ns.adobe.com/xap/1.0/\0", 29) == 0) {
          have_xmp = true;
          xmp = xmp_orientation(seg + 29, sl - 29);
        }
      }
      i += 2 + len;
    }
  } else if (fmt == "png") {
    size_t i = 8;
    while (i + 12 <= n) {
      const size_t len = be32(p + i);
      if (len > n - i - 12) break;
      const uint8_t* type = p + i + 4;
      const uint8_t* d = p + i + 8;
      if (std::memcmp(type, "eXIf", 4) == 0 && !have_exif) {
        have_exif = true;
        exif = tiff_orientation(d, len);
      } else if (std::memcmp(type, "iTXt", 4) == 0 && !have_xmp) {
        // keyword \0 compression_flag compression_method language \0 translated \0 text
        static const char kw[] = "XML:com.adobe.xmp";
        if (len > sizeof(kw) + 1 && std::memcmp(d, kw, sizeof(kw)) == 0 && d[sizeof(kw)] == 0) {
          have_xmp = true;
          xmp = xmp_orientation(d + sizeof(kw), len - sizeof(kw));
        }
      } else if (std::memcmp(type, "IEND", 4) == 0) {
        break;
      }
      i += 12 + len;
    }
  }
  if (exif != 0) return exif;
  return xmp;
}

// PIL transpose methods for orientations 2..8.
void apply_orientation(int orientation, int& w, int& h, std::vector<uint8_t>& px) {
  if (orientation < 2 || orientation > 8) return;
  const int W = w, H = h;
  const bool swap = orientation >= 5;
  const int ow = swap ? H : W, oh = swap ? W : H;
  std::vector<uint8_t> out(px.size());
  for (int y = 0; y < oh; ++y) {
    for (int x = 0; x < ow; ++x) {
      int sx, sy;
      switch (orientation) {
        case 2: sx = W - 1 - x; sy = y; break;          // FLIP_LEFT_RIGHT
        case 3: sx = W - 1 - x; sy = H - 1 - y; break;  // ROTATE_180
        case 4: sx = x; sy = H - 1 - y; break;          // FLIP_TOP_BOTTOM
        case 5: sx = y; sy = x; break;                  // TRANSPOSE
        case 6: sx = y; sy = H - 1 - x; break;          // ROTATE_270 (clockwise)
        case 7: sx = W - 1 - y; sy = H - 1 - x; break;  // TRANSVERSE
        default: sx = W - 1 - y; sy = x; break;         // 8: ROTATE_90 (counter-clockwise)
      }
      std::memcpy(&out[(size_t(y) * ow + x) * 3], &px[(size_t(sy) * W + sx) * 3], 3);
    }
  }
  px.swap(out);
  w = ow;
  h = oh;
}

}  // namespace

// ---- decode ---------------------------------------------------------------------------------------

bool decode_image(const uint8_t* data, size_t size, Image& out, std::string& err, const DecodeOptions& opt) {
  out = Image{};
  if (data == nullptr || size == 0) {
    err = "empty image data";
    return false;
  }
  const std::string fmt = detect_image_format(data, size);
  if (fmt != "png" && fmt != "jpeg" && fmt != "gif" && fmt != "bmp") {
    err = "unsupported format: " + fmt;
    return false;
  }
  if (size > size_t(INT32_MAX)) {
    err = "image data too large";
    return false;
  }
  int w = 0, h = 0, comp = 0;
  if (!stbi_info_from_memory(data, int(size), &w, &h, &comp) || w <= 0 || h <= 0) {
    const char* why = stbi_failure_reason();
    err = "cannot decode " + fmt + (why ? std::string(": ") + why : std::string());
    return false;
  }
  if (int64_t(w) * h > opt.max_pixels) {
    err = "image too large: " + std::to_string(w) + "x" + std::to_string(h);
    return false;
  }
  const size_t npx = size_t(w) * size_t(h);
  out.rgb.resize(npx * 3);

  // Pillow opens a 16-bit grayscale PNG as mode I;16 and its RGB conversion clips at 255 (not >> 8).
  const bool gray16 = fmt == "png" && size >= 26 && data[24] == 16 && data[25] == 0;
  if (gray16) {
    int x, y, c;
    stbi_us* g = stbi_load_16_from_memory(data, int(size), &x, &y, &c, 1);
    if (!g || x != w || y != h) {
      if (g) stbi_image_free(g);
      const char* why = stbi_failure_reason();
      err = "cannot decode png" + (why ? std::string(": ") + why : std::string());
      out = Image{};
      return false;
    }
    for (size_t i = 0; i < npx; ++i) {
      const uint8_t v = uint8_t(std::min<unsigned>(g[i], 255u));
      out.rgb[i * 3] = out.rgb[i * 3 + 1] = out.rgb[i * 3 + 2] = v;
    }
    stbi_image_free(g);
  } else {
    int x, y, c;
    stbi_uc* rgba = stbi_load_from_memory(data, int(size), &x, &y, &c, 4);
    if (!rgba || x != w || y != h) {
      if (rgba) stbi_image_free(rgba);
      const char* why = stbi_failure_reason();
      err = "cannot decode " + fmt + (why ? std::string(": ") + why : std::string());
      out = Image{};
      return false;
    }
    // Pillow reads a 32-bit BI_RGB bitmap as BGRX: the fourth byte is not alpha.
    bool ignore_alpha = false;
    if (fmt == "bmp" && size >= 34) {
      const uint32_t bpp = uint32_t(data[28]) | uint32_t(data[29]) << 8;
      const uint32_t compression = uint32_t(data[30]) | uint32_t(data[31]) << 8 | uint32_t(data[32]) << 16 |
                                   uint32_t(data[33]) << 24;
      ignore_alpha = bpp == 32 && compression == 0;
    }
    // Transparency composited onto opaque white, PIL alpha_composite with integer math:
    // out = DIV255(v * a + 255 * (255 - a) + 128), exact (and the identity for a == 255).
    for (size_t i = 0; i < npx; ++i) {
      const uint32_t a = ignore_alpha ? 255u : rgba[i * 4 + 3];
      for (int k = 0; k < 3; ++k) {
        const uint32_t v = rgba[i * 4 + k];
        if (a == 255u) {
          out.rgb[i * 3 + k] = uint8_t(v);
        } else {
          const uint32_t t = v * a + 255u * (255u - a) + 128u;
          out.rgb[i * 3 + k] = uint8_t(((t >> 8) + t) >> 8);
        }
      }
    }
    stbi_image_free(rgba);
  }
  out.width = w;
  out.height = h;
  if (opt.apply_exif_orientation) apply_orientation(exif_orientation(data, size, fmt), out.width, out.height, out.rgb);
  return true;
}

// ---- smart_resize ---------------------------------------------------------------------------------

bool smart_resize(int height, int width, int& out_height, int& out_width, std::string* err, int factor,
                  int64_t min_pixels, int64_t max_pixels) {
  if (height <= 0 || width <= 0 || factor <= 0) {
    if (err) *err = "empty image";
    return false;
  }
  const double ratio = double(std::max(height, width)) / double(std::min(height, width));
  if (ratio > 200.0) {
    if (err) *err = "absolute aspect ratio must be smaller than 200, got " + std::to_string(ratio);
    return false;
  }
  // Python round() rounds half to even, as nearbyint in the default rounding mode.
  int64_t h_bar = int64_t(std::nearbyint(double(height) / factor)) * factor;
  int64_t w_bar = int64_t(std::nearbyint(double(width) / factor)) * factor;
  if (h_bar * w_bar > max_pixels) {
    const double beta = std::sqrt(double(int64_t(height) * width) / double(max_pixels));
    h_bar = std::max<int64_t>(factor, int64_t(std::floor(double(height) / beta / factor)) * factor);
    w_bar = std::max<int64_t>(factor, int64_t(std::floor(double(width) / beta / factor)) * factor);
  } else if (h_bar * w_bar < min_pixels) {
    const double beta = std::sqrt(double(min_pixels) / double(int64_t(height) * width));
    h_bar = int64_t(std::ceil(double(height) * beta / factor)) * factor;
    w_bar = int64_t(std::ceil(double(width) * beta / factor)) * factor;
  }
  if (h_bar <= 0 || w_bar <= 0 || h_bar > INT32_MAX || w_bar > INT32_MAX) {
    if (err) *err = "invalid resize target";
    return false;
  }
  out_height = int(h_bar);
  out_width = int(w_bar);
  return true;
}

// ---- antialiased bicubic resize (torch uint8 CPU kernel) ------------------------------------------

namespace {

struct AxisWeights {
  int ksize = 0;              // stride of w
  unsigned precision = 0;     // fixed-point bits
  std::vector<int32_t> xmin, xsize;
  std::vector<int16_t> w;     // [out][ksize]
};

// HelperInterpCubic::aa_filter: Keys cubic with a = -0.5 (PIL's).
inline double aa_cubic(double x) {
  constexpr double a = -0.5;
  x = std::abs(x);
  if (x < 1.0) return ((a + 2) * x - (a + 3)) * x * x + 1;
  if (x < 2.0) return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a;
  return 0.0;
}

// HelperInterpBase::_compute_index_ranges_weights (antialias) + compute_index_ranges_int16_weights.
AxisWeights axis_weights(int64_t in_size, int64_t out_size) {
  constexpr int interp_size = 4;
  const double scale = double(in_size) / double(out_size);  // area_pixel_compute_scale, no scale given
  const double support = (scale >= 1.0) ? (interp_size * 0.5) * scale : interp_size * 0.5;
  const int max_interp = int(std::ceil(support)) * 2 + 1;
  AxisWeights aw;
  aw.ksize = max_interp;
  aw.xmin.resize(out_size);
  aw.xsize.resize(out_size);
  std::vector<double> wd(size_t(out_size) * max_interp, 0.0);
  double wt_max = 0.0;
  const double invscale = (scale >= 1.0) ? 1.0 / scale : 1.0;
  for (int64_t i = 0; i < out_size; ++i) {
    const double center = scale * (double(i) + 0.5);
    const int64_t xmin = std::max(static_cast<int64_t>(center - support + 0.5), int64_t(0));
    int64_t xsize = std::min(static_cast<int64_t>(center + support + 0.5), in_size) - xmin;
    xsize = std::clamp(xsize, int64_t(0), int64_t(max_interp));
    double* wt = &wd[size_t(i) * max_interp];
    double total = 0.0;
    for (int64_t j = 0; j < xsize; ++j) {
      const double w = aa_cubic((double(j + xmin) - center + 0.5) * invscale);
      wt[j] = w;
      total += w;
    }
    if (total != 0.0) {
      for (int64_t j = 0; j < xsize; ++j) {
        wt[j] /= total;
        wt_max = std::max(wt_max, wt[j]);
      }
    }
    aw.xmin[i] = int32_t(xmin);
    aw.xsize[i] = int32_t(xsize);
  }
  unsigned prec = 0;
  for (prec = 0; prec < 22; ++prec) {
    const int next = int(0.5 + wt_max * double(1 << (prec + 1)));
    if (next >= (1 << 15)) break;
  }
  aw.precision = prec;
  aw.w.resize(wd.size());
  for (size_t k = 0; k < wd.size(); ++k) {
    const double v = wd[k] * double(1 << prec);
    aw.w[k] = int16_t((v < 0) ? int(-0.5 + v) : int(0.5 + v));
  }
  return aw;
}

inline uint8_t clamp_shift(int32_t acc, unsigned prec) {
  const int32_t v = acc >> prec;  // arithmetic shift, like _mm_srai_epi32
  return uint8_t(v < 0 ? 0 : (v > 255 ? 255 : v));
}

// The two passes are integer loops the compiler vectorizes; with an AVX2 clone where the target supports
// function multiversioning (results are identical either way).
#if defined(__x86_64__) && (defined(__clang__) || defined(__GNUC__)) && defined(__linux__)
#define CROCINFER_VEC_CLONES __attribute__((target_clones("avx2", "default")))
#else
#define CROCINFER_VEC_CLONES
#endif

// Horizontal pass over a block of kRows rows transposed to columns: col[x][r * 3 + c], so every tap is
// one contiguous multiply-add over kRows * 3 lanes.
constexpr int kRows = 16;
constexpr int kLanes = kRows * 3;

CROCINFER_VEC_CLONES
void hblock(const int16_t* col, int nrows, uint8_t* out, int wout, const int16_t* weights, int ksize,
            const int32_t* xmin, const int32_t* xsize, unsigned prec) {
  const int32_t init = int32_t(1) << (prec - 1);
  const size_t ostride = size_t(wout) * 3;
  for (int x = 0; x < wout; ++x) {
    int32_t acc[kLanes];
    for (int l = 0; l < kLanes; ++l) acc[l] = init;
    const int16_t* k = weights + size_t(x) * ksize;
    const int16_t* s = col + size_t(xmin[x]) * kLanes;
    for (int j = 0; j < xsize[x]; ++j, s += kLanes) {
      const int32_t w = k[j];
      for (int l = 0; l < kLanes; ++l) acc[l] += int32_t(s[l]) * w;
    }
    for (int r = 0; r < nrows; ++r)
      for (int c = 0; c < 3; ++c) out[r * ostride + size_t(x) * 3 + c] = clamp_shift(acc[r * 3 + c], prec);
  }
}

void resize_horizontal(const uint8_t* in, int win, int h, uint8_t* out, int wout, const AxisWeights& aw) {
  std::vector<int16_t> col(size_t(win) * kLanes, 0);
  for (int y0 = 0; y0 < h; y0 += kRows) {
    const int nr = std::min(kRows, h - y0);
    for (int r = 0; r < nr; ++r) {
      const uint8_t* src = in + size_t(y0 + r) * win * 3;
      int16_t* d = col.data() + r * 3;
      for (int x = 0; x < win; ++x, d += kLanes, src += 3) {
        d[0] = src[0];
        d[1] = src[1];
        d[2] = src[2];
      }
    }
    hblock(col.data(), nr, out + size_t(y0) * wout * 3, wout, aw.w.data(), aw.ksize, aw.xmin.data(), aw.xsize.data(),
           aw.precision);
  }
}

// Cloned kernels touch only raw pointers (no library templates inside a target_clones function).
CROCINFER_VEC_CLONES
void vrow(const uint8_t* in, size_t n, int32_t* acc, uint8_t* orow, int32_t init, const int16_t* k, int ymin,
          int ysize, unsigned prec) {
  for (size_t i = 0; i < n; ++i) acc[i] = init;
  for (int j = 0; j < ysize; ++j) {
    const int32_t wt = k[j];
    const uint8_t* src = in + size_t(ymin + j) * n;
    for (size_t i = 0; i < n; ++i) acc[i] += int32_t(src[i]) * wt;
  }
  for (size_t i = 0; i < n; ++i) orow[i] = clamp_shift(acc[i], prec);
}

void resize_vertical(const uint8_t* in, int w, uint8_t* out, int hout, const AxisWeights& aw) {
  const size_t n = size_t(w) * 3;
  const int32_t init = int32_t(1) << (aw.precision - 1);
  std::vector<int32_t> acc(n);
  for (int y = 0; y < hout; ++y)
    vrow(in, n, acc.data(), out + size_t(y) * n, init, &aw.w[size_t(y) * aw.ksize], aw.xmin[y], aw.xsize[y],
         aw.precision);
}

}  // namespace

void resize_bicubic_aa(const Image& in, int out_height, int out_width, Image& out) {
  if (out_height == in.height && out_width == in.width) {
    out = in;
    return;
  }
  std::vector<uint8_t> tmp;
  const uint8_t* src = in.rgb.data();
  int cur_w = in.width;
  if (out_width != in.width) {
    const AxisWeights aw = axis_weights(in.width, out_width);
    tmp.resize(size_t(in.height) * out_width * 3);
    resize_horizontal(src, in.width, in.height, tmp.data(), out_width, aw);
    src = tmp.data();
    cur_w = out_width;
  }
  Image r;
  r.width = out_width;
  r.height = out_height;
  if (out_height != in.height) {
    const AxisWeights aw = axis_weights(in.height, out_height);
    r.rgb.resize(size_t(out_height) * cur_w * 3);
    resize_vertical(src, cur_w, r.rgb.data(), out_height, aw);
  } else {
    r.rgb = std::move(tmp);
  }
  out = std::move(r);
}

// ---- config ---------------------------------------------------------------------------------------

PreprocessConfig config_from_json(const json::Value& v) {
  PreprocessConfig c;
  if (const json::Value* size = v.find("size"); size && size->is_object()) {
    if (const json::Value* s = size->find("shortest_edge"); s && s->is_number()) c.min_pixels = s->as_int();
    if (const json::Value* s = size->find("longest_edge"); s && s->is_number()) c.max_pixels = s->as_int();
  }
  if (const json::Value* s = v.find("min_pixels"); s && s->is_number()) c.min_pixels = s->as_int();
  if (const json::Value* s = v.find("max_pixels"); s && s->is_number()) c.max_pixels = s->as_int();
  if (const json::Value* s = v.find("patch_size"); s && s->is_number()) c.patch_size = int(s->as_int());
  if (const json::Value* s = v.find("merge_size"); s && s->is_number()) c.merge_size = int(s->as_int());
  if (const json::Value* s = v.find("temporal_patch_size"); s && s->is_number())
    c.temporal_patch_size = int(s->as_int());
  if (const json::Value* s = v.find("rescale_factor"); s && s->is_number()) c.rescale_factor = s->as_double();
  auto triple = [&](const char* key, float* dst) {
    const json::Value* a = v.find(key);
    if (!a) return;
    if (a->is_number()) {
      dst[0] = dst[1] = dst[2] = float(a->as_double());
    } else if (a->is_array() && a->size() == 3) {
      for (int i = 0; i < 3; ++i) dst[i] = float((*a)[i].as_double());
    }
  };
  triple("image_mean", c.image_mean);
  triple("image_std", c.image_std);
  return c;
}

// ---- normalize + patchify -------------------------------------------------------------------------

bool plan_image(int height, int width, const PreprocessConfig& cfg, VisionInput& out, std::string& err) {
  out = VisionInput{};
  const int P = cfg.patch_size, M = cfg.merge_size, T = cfg.temporal_patch_size;
  if (P <= 0 || M <= 0 || T <= 0) {
    err = "invalid preprocessor config";
    return false;
  }
  int rh = 0, rw = 0;
  if (!smart_resize(height, width, rh, rw, &err, P * M, cfg.min_pixels, cfg.max_pixels)) return false;
  out.grid_t = 1;
  out.grid_h = rh / P;
  out.grid_w = rw / P;
  out.resized_height = rh;
  out.resized_width = rw;
  out.patch_dim = 3 * T * P * P;
  out.merge_size = M;
  return true;
}

bool preprocess_image_into(const Image& img, const PreprocessConfig& cfg, VisionInput& meta, uint16_t* patches,
                           size_t capacity, std::string& err, float* pixel_values, Image* resized_out) {
  if (img.width <= 0 || img.height <= 0 || img.rgb.size() != size_t(img.width) * img.height * 3) {
    err = "invalid image";
    return false;
  }
  if (!plan_image(img.height, img.width, cfg, meta, err)) return false;
  const size_t npatch = size_t(meta.num_patches());
  if (capacity < npatch * meta.patch_dim) {
    err = "patch buffer too small";
    return false;
  }
  const int P = cfg.patch_size, M = cfg.merge_size, T = cfg.temporal_patch_size;
  const int rh = meta.resized_height, rw = meta.resized_width;

  Image resized_local;
  const Image* rs = &img;
  if (rh != img.height || rw != img.width) {
    resize_bicubic_aa(img, rh, rw, resized_local);
    rs = &resized_local;
  }

  // TorchvisionBackend fuses rescale and normalize: mean' = mean * (1 / rf), std' = std * (1 / rf) as
  // float32 tensors, then (float(x) - mean') / std'. One table entry per byte value and channel.
  float lut_f[3][256];
  uint16_t lut_b[3][256];
  const float inv_rf = float(1.0 / cfg.rescale_factor);
  for (int c = 0; c < 3; ++c) {
    const float mean = cfg.image_mean[c] * inv_rf;
    const float stdv = cfg.image_std[c] * inv_rf;
    for (int v = 0; v < 256; ++v) {
      lut_f[c][v] = (float(v) - mean) / stdv;  // built with -fp-model=precise: two float32 roundings
      lut_b[c][v] = float_to_bf16(lut_f[c][v]);
    }
  }

  const int gh = meta.grid_h, gw = meta.grid_w;
  const size_t patch_dim = size_t(meta.patch_dim);

  // One strip of merge_size patch rows at a time: deinterleave + normalize into planar [3][M*P][rw]
  // buffers (L2-sized), then every patch row is 3 * P contiguous runs of P values plus T - 1 copies.
  const uint8_t* px = rs->rgb.data();
  const size_t strip_rows = size_t(M) * P;
  std::vector<uint16_t> sb(3 * strip_rows * rw);
  std::vector<float> sf(pixel_values ? 3 * strip_rows * rw : 0);
  const size_t plane = strip_rows * rw;
  const size_t pp = size_t(P) * P;
  size_t row = 0;
  for (int bh = 0; bh < gh / M; ++bh) {
    for (size_t y = 0; y < strip_rows; ++y) {
      const uint8_t* src = px + (size_t(bh) * strip_rows + y) * rw * 3;
      uint16_t* d0 = &sb[y * rw];
      uint16_t* d1 = d0 + plane;
      uint16_t* d2 = d1 + plane;
      for (int x = 0; x < rw; ++x) {
        d0[x] = lut_b[0][src[x * 3]];
        d1[x] = lut_b[1][src[x * 3 + 1]];
        d2[x] = lut_b[2][src[x * 3 + 2]];
      }
      if (pixel_values) {
        float* f0 = &sf[y * rw];
        for (int x = 0; x < rw; ++x) {
          f0[x] = lut_f[0][src[x * 3]];
          f0[x + plane] = lut_f[1][src[x * 3 + 1]];
          f0[x + 2 * plane] = lut_f[2][src[x * 3 + 2]];
        }
      }
    }
    for (int bw = 0; bw < gw / M; ++bw) {
      for (int mh = 0; mh < M; ++mh) {
        for (int mw = 0; mw < M; ++mw, ++row) {
          const size_t x0 = size_t(bw * M + mw) * P;
          uint16_t* dst = patches + row * patch_dim;
          float* fdst = pixel_values ? pixel_values + row * patch_dim : nullptr;
          for (int c = 0; c < 3; ++c) {
            const size_t o_c = size_t(c) * T * pp;
            const size_t s0 = c * plane + size_t(mh) * P * rw + x0;
            for (int py = 0; py < P; ++py)
              std::memcpy(dst + o_c + size_t(py) * P, &sb[s0 + size_t(py) * rw], sizeof(uint16_t) * P);
            for (int t = 1; t < T; ++t) std::memcpy(dst + o_c + t * pp, dst + o_c, sizeof(uint16_t) * pp);
            if (fdst) {
              for (int py = 0; py < P; ++py)
                std::memcpy(fdst + o_c + size_t(py) * P, &sf[s0 + size_t(py) * rw], sizeof(float) * P);
              for (int t = 1; t < T; ++t) std::memcpy(fdst + o_c + t * pp, fdst + o_c, sizeof(float) * pp);
            }
          }
        }
      }
    }
  }
  if (resized_out) *resized_out = (rs == &img) ? img : std::move(resized_local);
  return true;
}

bool preprocess_image(const Image& img, const PreprocessConfig& cfg, VisionInput& out, std::string& err,
                      std::vector<float>* pixel_values, Image* resized_out) {
  std::vector<uint16_t> patches = std::move(out.patches);  // reuse the caller's capacity
  if (!plan_image(img.height, img.width, cfg, out, err)) return false;
  const size_t n = size_t(out.num_patches()) * out.patch_dim;
  patches.resize(n);
  if (pixel_values) pixel_values->resize(n);
  if (!preprocess_image_into(img, cfg, out, patches.data(), n, err, pixel_values ? pixel_values->data() : nullptr,
                             resized_out))
    return false;
  out.patches = std::move(patches);
  return true;
}

bool preprocess_image_bytes(const uint8_t* data, size_t size, const PreprocessConfig& cfg, VisionInput& out,
                            std::string& err, const DecodeOptions& opt) {
  Image img;
  if (!decode_image(data, size, img, err, opt)) return false;
  return preprocess_image(img, cfg, out, err);
}

}  // namespace crocinfer::vision

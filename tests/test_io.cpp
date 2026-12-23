// SPDX-License-Identifier: Apache-2.0
// Host-side unit tests: JSON parser, CRC-32C (hardware vs table, combine, parallel), safetensors reader,
// FP8 e4m3 encoder (the packer's --dense-fp8).
// Run: build/test_io (no GPU, no model needed).
#include <cstdio>
#include <fcntl.h>
#include <unistd.h>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "io/crc32c.h"
#include "io/parallel_read.h"
#include "io/fp8.h"
#include "io/json.h"
#include "io/safetensors.h"

using namespace crocinfer;

static int g_fail = 0;
#define CHECK(c)                                                       \
  do {                                                                 \
    if (!(c)) {                                                        \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
      ++g_fail;                                                        \
    }                                                                  \
  } while (0)

static void test_json() {
  auto v = json::parse(R"({"a": [1, -2, 3.5, true, false, null], "b": {"c": "x\"y\\né😀"}, "big": 9007199254740993})");
  CHECK(v.at("a").size() == 6);
  CHECK(v.at("a")[0].as_int() == 1);
  CHECK(v.at("a")[1].as_int() == -2);
  CHECK(v.at("a")[2].as_double() == 3.5);
  CHECK(v.at("a")[3].as_bool());
  CHECK(v.at("a")[5].is_null());
  CHECK(v.at("b").at("c").as_string() == "x\"y\\n\xc3\xa9\xf0\x9f\x98\x80");
  CHECK(v.at("big").as_int() == 9007199254740993LL);
  auto w = json::parse(json::dump(v));
  CHECK(json::dump(w) == json::dump(v));
  bool threw = false;
  try {
    json::parse("{\"a\": }");
  } catch (const std::exception&) {
    threw = true;
  }
  CHECK(threw);
}

static void test_crc() {
  const char* s = "123456789";
  CHECK(crc32c(s, 9) == 0xE3069283u);
  CHECK(crc32c_sw(s, 9) == 0xE3069283u);
  std::mt19937_64 rng(1);
  std::vector<uint8_t> buf(300u << 20);
  for (auto& b : buf) b = static_cast<uint8_t>(rng());
  for (size_t n : {0, 1, 7, 8, 9, 31, 32, 33, 1000, 65537}) {
    for (size_t off : {0, 1, 3, 5}) {
      CHECK(crc32c(buf.data() + off, n) == crc32c_sw(buf.data() + off, n));
      // running CRC == one-shot
      size_t h = n / 3;
      CHECK(crc32c(buf.data() + off + h, n - h, crc32c(buf.data() + off, h)) == crc32c(buf.data() + off, n));
      CHECK(crc32c_combine(crc32c(buf.data() + off, h), crc32c(buf.data() + off + h, n - h), n - h) ==
            crc32c(buf.data() + off, n));
    }
  }
  CHECK(crc32c_parallel(buf.data(), buf.size(), 8) == crc32c(buf.data(), buf.size()));
  CHECK(crc32c_parallel(buf.data() + 3, buf.size() - 77, 5) == crc32c(buf.data() + 3, buf.size() - 77));
}

static void test_safetensors() {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / ("crocinfer_test_io_" + std::to_string(::getpid()));
  fs::create_directories(dir);
  // Two tensors: a BF16 [2, 3] and an I64 [2].
  std::string header = R"({"__metadata__":{"format":"pt"},"w":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,12]},)"
                       R"("i":{"dtype":"I64","shape":[2],"data_offsets":[16,32]}})";
  while ((8 + header.size()) % 8) header += ' ';
  std::vector<uint8_t> data(32, 0);
  for (int k = 0; k < 6; ++k) data[2 * k] = static_cast<uint8_t>(k + 1);
  int64_t iv[2] = {7, -9};
  std::memcpy(data.data() + 16, iv, 16);
  {
    std::ofstream f(dir / "model.safetensors", std::ios::binary);
    uint64_t n = header.size();
    f.write(reinterpret_cast<const char*>(&n), 8);
    f.write(header.data(), header.size());
    f.write(reinterpret_cast<const char*>(data.data()), data.size());
  }
  io::SafetensorsModel m(dir.string());
  CHECK(m.tensors().size() == 2);
  const auto& w = m.get("w");
  CHECK(w.dtype == io::DType::BF16);
  CHECK(w.shape == (std::vector<int64_t>{2, 3}));
  CHECK(w.nbytes == 12);
  CHECK(w.data[4] == 3);
  const auto& i = m.get("i");
  int64_t got[2];
  std::memcpy(got, i.data, 16);
  CHECK(got[0] == 7 && got[1] == -9);
  CHECK(m.find("nope") == nullptr);
  // Copies read through pread match the mapping, for each tensor alone and both together.
  for (int threads : {1, 4}) {
    io::TensorCopies both(m, {&i, &w, &w}, threads);
    CHECK(both.bytes() == 32);  // one range: w, the 4-byte gap, i
    CHECK(std::memcmp(both.get(w), w.data, 12) == 0);
    CHECK(std::memcmp(both.get(i), i.data, 16) == 0);
    io::TensorCopies one(m, {&i}, threads);
    CHECK(one.bytes() == 16 && std::memcmp(one.get(i), i.data, 16) == 0);
    bool threw = false;
    try {
      one.get(w);
    } catch (const std::exception&) {
      threw = true;
    }
    CHECK(threw);
  }
  fs::remove_all(dir);
}

// parallel_read: any piece size and thread count gives the same bytes; reading past the end throws.
static void test_parallel_read() {
  namespace fs = std::filesystem;
  const fs::path path = fs::temp_directory_path() / ("crocinfer_test_pread_" + std::to_string(::getpid()));
  std::vector<uint8_t> data(1 << 20);
  std::mt19937 rng(7);
  for (auto& b : data) b = static_cast<uint8_t>(rng());
  { std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(data.data()), data.size()); }
  const int fd = ::open(path.c_str(), O_RDONLY);
  CHECK(fd >= 0);
  for (size_t piece : {size_t(4096), size_t(65536), size_t(1) << 22})
    for (int threads : {1, 3, 16}) {
      std::vector<uint8_t> got(data.size() - 1000);
      io::parallel_read(fd, got.data(), got.size(), 777, threads, piece);
      CHECK(std::memcmp(got.data(), data.data() + 777, got.size()) == 0);
    }
  std::vector<uint8_t> past(4096);
  bool threw = false;
  try {
    io::parallel_read(fd, past.data(), past.size(), data.size() - 100);
  } catch (const std::exception&) {
    threw = true;
  }
  CHECK(threw);
  ::close(fd);
  fs::remove(path);
}

// e4m3 encoder vs a brute-force nearest search over all finite codes (ties to the even code, i.e.
// the even mantissa), on every code, every midpoint, and random values over the whole range.
static void test_fp8() {
  std::vector<float> val(127);
  for (int c = 0; c < 127; ++c) val[c] = fp8::e4m3_to_float(static_cast<uint8_t>(c));
  CHECK(val[0x7E] == 448.0f && val[1] == std::ldexp(1.0f, -9) && val[0x08] == std::ldexp(1.0f, -6));
  auto brute = [&](float f) -> uint8_t {
    const uint8_t s = std::signbit(f) ? 0x80 : 0;
    const float a = std::fabs(f);
    if (a >= 448.0f) return s | 0x7E;
    int best = 0;
    for (int c = 1; c < 127; ++c) {
      const float d = std::fabs(val[c] - a), db = std::fabs(val[best] - a);
      if (d < db || (d == db && (c & 1) == 0 && (best & 1) == 1)) best = c;
    }
    return s | static_cast<uint8_t>(best);
  };
  int bad = 0;
  for (int c = 0; c < 127; ++c) {
    bad += fp8::e4m3_from_float(val[c]) != c;
    bad += fp8::e4m3_from_float(-val[c]) != (0x80 | c);
    if (c < 126) {
      const float mid = 0.5f * (val[c] + val[c + 1]);
      bad += fp8::e4m3_from_float(mid) != brute(mid);
      bad += fp8::e4m3_from_float(std::nextafter(mid, 0.f)) != c;
      bad += fp8::e4m3_from_float(std::nextafter(mid, 1e9f)) != c + 1;
    }
  }
  std::mt19937 rng(5);
  std::uniform_real_distribution<float> ex(-14.f, 9.5f), sg(-1.f, 1.f);
  for (int i = 0; i < 200000; ++i) {
    const float f = std::copysign(std::exp2(ex(rng)), sg(rng));
    bad += fp8::e4m3_from_float(f) != brute(f);
  }
  CHECK(fp8::e4m3_from_float(1000.f) == 0x7E && fp8::e4m3_from_float(-1000.f) == 0xFE);
  CHECK(fp8::e4m3_from_float(-0.0f) == 0x80 && fp8::e4m3_from_float(NAN) == 0x7F);
  CHECK(bad == 0);
}

int main() {
  test_json();
  test_fp8();
  test_crc();
  test_safetensors();
  test_parallel_read();
  if (g_fail) {
    std::printf("test_io: %d failure(s)\n", g_fail);
    return 1;
  }
  std::printf("test_io: all passed\n");
  return 0;
}

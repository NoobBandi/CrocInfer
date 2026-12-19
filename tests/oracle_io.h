// SPDX-License-Identifier: Apache-2.0
// Readers for the oracle checks: numpy .npy (format 1.0, little endian, C order; bf16 stored as
// uint16) and safetensors checkpoints (model.safetensors.index.json + shards), header parsing just
// sufficient for those files.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace oracle {

struct Array {
  std::string dtype;           // numpy descr, e.g. "<u2", "<f4", "<i8", "<i4"
  std::vector<int64_t> shape;
  std::vector<uint8_t> data;
  int64_t numel() const {
    int64_t n = 1;
    for (auto s : shape) n *= s;
    return n;
  }
  template <typename T>
  const T* as() const { return reinterpret_cast<const T*>(data.data()); }
};

inline std::string slurp(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

inline bool exists(const std::string& path) { return static_cast<bool>(std::ifstream(path)); }

inline Array load_npy(const std::string& path) {
  const std::string s = slurp(path);
  if (s.size() < 10 || s.compare(1, 5, "NUMPY") != 0) throw std::runtime_error("not npy: " + path);
  const int major = static_cast<uint8_t>(s[6]);
  size_t hl, off;
  if (major == 1) {
    hl = static_cast<uint8_t>(s[8]) | (static_cast<uint8_t>(s[9]) << 8);
    off = 10;
  } else {
    hl = static_cast<uint32_t>(static_cast<uint8_t>(s[8]) | (static_cast<uint8_t>(s[9]) << 8) |
                               (static_cast<uint8_t>(s[10]) << 16) | (static_cast<uint8_t>(s[11]) << 24));
    off = 12;
  }
  const std::string h = s.substr(off, hl);
  Array a;
  auto q = h.find("'descr':");
  auto q1 = h.find('\'', q + 8), q2 = h.find('\'', q1 + 1);
  a.dtype = h.substr(q1 + 1, q2 - q1 - 1);
  if (h.find("'fortran_order': True") != std::string::npos) throw std::runtime_error("fortran order: " + path);
  auto p1 = h.find('(', h.find("'shape':")), p2 = h.find(')', p1);
  std::string sh = h.substr(p1 + 1, p2 - p1 - 1);
  std::stringstream ss(sh);
  std::string tok;
  while (std::getline(ss, tok, ','))
    if (tok.find_first_of("0123456789") != std::string::npos) a.shape.push_back(std::stoll(tok));
  a.data.assign(s.begin() + static_cast<long>(off + hl), s.end());
  return a;
}

// bf16 / f32 arrays as float
inline std::vector<float> to_float(const Array& a) {
  std::vector<float> o(static_cast<size_t>(a.numel()));
  if (a.dtype == "<u2" || a.dtype == "<i2") {
    for (size_t i = 0; i < o.size(); ++i) {
      uint32_t u = static_cast<uint32_t>(a.as<uint16_t>()[i]) << 16;
      std::memcpy(&o[i], &u, 4);
    }
  } else if (a.dtype == "<f4") {
    std::memcpy(o.data(), a.data.data(), o.size() * 4);
  } else {
    throw std::runtime_error("to_float: dtype " + a.dtype);
  }
  return o;
}
inline std::vector<int64_t> to_i64(const Array& a) {
  std::vector<int64_t> o(static_cast<size_t>(a.numel()));
  for (size_t i = 0; i < o.size(); ++i)
    o[i] = a.dtype == "<i8" ? a.as<int64_t>()[i] : static_cast<int64_t>(a.as<int32_t>()[i]);
  return o;
}

// safetensors checkpoint directory
class Checkpoint {
 public:
  // index: the shard index file ("consolidated.safetensors.index.json" for Mistral checkpoints)
  explicit Checkpoint(std::string dir, const std::string& index = "model.safetensors.index.json")
      : dir_(std::move(dir)) {
    const std::string idx = slurp(dir_ + "/" + index);
    auto wm = idx.find("\"weight_map\"");
    size_t p = idx.find('{', wm);
    for (;;) {
      auto k1 = idx.find('"', p + 1);
      if (k1 == std::string::npos) break;
      auto k2 = idx.find('"', k1 + 1);
      auto v1 = idx.find('"', k2 + 1), v2 = idx.find('"', v1 + 1);
      if (v2 == std::string::npos) break;
      map_[idx.substr(k1 + 1, k2 - k1 - 1)] = idx.substr(v1 + 1, v2 - v1 - 1);
      p = v2;
      auto nx = idx.find_first_of(",}", p + 1);
      if (nx == std::string::npos || idx[nx] == '}') break;
      p = nx;
    }
  }
  struct Tensor {
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> data;
  };
  // reads bytes [row_begin, row_end) of the first dimension (whole tensor by default)
  Tensor get(const std::string& name, int64_t row_begin = 0, int64_t row_end = -1) {
    auto it = map_.find(name);
    if (it == map_.end()) throw std::runtime_error("no tensor " + name);
    const std::string path = dir_ + "/" + it->second;
    auto& hdr = header(path);
    const std::string key = "\"" + name + "\"";
    auto k = hdr.text.find(key);
    if (k == std::string::npos) throw std::runtime_error("not in shard header: " + name);
    Tensor t;
    auto d1 = hdr.text.find("\"dtype\"", k);
    auto d2 = hdr.text.find('"', hdr.text.find(':', d1) + 1);
    t.dtype = hdr.text.substr(d2 + 1, hdr.text.find('"', d2 + 1) - d2 - 1);
    auto s1 = hdr.text.find('[', hdr.text.find("\"shape\"", k)), s2 = hdr.text.find(']', s1);
    std::stringstream ss(hdr.text.substr(s1 + 1, s2 - s1 - 1));
    std::string tok;
    while (std::getline(ss, tok, ','))
      if (tok.find_first_of("0123456789") != std::string::npos) t.shape.push_back(std::stoll(tok));
    auto o1 = hdr.text.find('[', hdr.text.find("\"data_offsets\"", k));
    int64_t a = 0, b = 0;
    std::sscanf(hdr.text.c_str() + o1, "[%ld,%ld]", &a, &b);
    if (row_end < 0) row_end = t.shape.empty() ? 1 : t.shape[0];
    const int64_t rows = t.shape.empty() ? 1 : t.shape[0];
    const int64_t row_bytes = (b - a) / rows;
    t.data.resize(static_cast<size_t>((row_end - row_begin) * row_bytes));
    std::ifstream f(path, std::ios::binary);
    f.seekg(static_cast<std::streamoff>(8 + hdr.len + a + row_begin * row_bytes));
    f.read(reinterpret_cast<char*>(t.data.data()), static_cast<std::streamsize>(t.data.size()));
    if (!f) throw std::runtime_error("short read " + name);
    return t;
  }
  std::vector<uint16_t> bf16(const std::string& name) {
    Tensor t = get(name);
    if (t.dtype != "BF16") throw std::runtime_error(name + " is " + t.dtype);
    std::vector<uint16_t> v(t.data.size() / 2);
    std::memcpy(v.data(), t.data.data(), t.data.size());
    return v;
  }

 private:
  struct Header {
    uint64_t len = 0;
    std::string text;
  };
  Header& header(const std::string& path) {
    auto it = headers_.find(path);
    if (it != headers_.end()) return it->second;
    std::ifstream f(path, std::ios::binary);
    Header h;
    f.read(reinterpret_cast<char*>(&h.len), 8);
    h.text.resize(h.len);
    f.read(h.text.data(), static_cast<std::streamsize>(h.len));
    return headers_[path] = h;
  }
  std::string dir_;
  std::map<std::string, std::string> map_;
  std::map<std::string, Header> headers_;
};

}  // namespace oracle

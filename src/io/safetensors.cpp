// SPDX-License-Identifier: Apache-2.0
#include "io/safetensors.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>

#include "io/json.h"
#include "io/parallel_read.h"

namespace crocinfer::io {

DType dtype_from_name(std::string_view s) {
  if (s == "F8_E4M3") return DType::F8_E4M3;
  if (s == "BF16") return DType::BF16;
  if (s == "F32") return DType::F32;
  if (s == "I64") return DType::I64;
  if (s == "F16") return DType::F16;
  if (s == "I32") return DType::I32;
  if (s == "U8") return DType::U8;
  return DType::Unknown;
}

const char* dtype_name(DType d) {
  switch (d) {
    case DType::F8_E4M3: return "F8_E4M3";
    case DType::BF16: return "BF16";
    case DType::F32: return "F32";
    case DType::I64: return "I64";
    case DType::F16: return "F16";
    case DType::I32: return "I32";
    case DType::U8: return "U8";
    default: return "UNKNOWN";
  }
}

size_t dtype_size(DType d) {
  switch (d) {
    case DType::F8_E4M3:
    case DType::U8: return 1;
    case DType::BF16:
    case DType::F16: return 2;
    case DType::F32:
    case DType::I32: return 4;
    case DType::I64: return 8;
    default: return 0;
  }
}

int64_t TensorView::numel() const {
  int64_t n = 1;
  for (int64_t d : shape) n *= d;
  return n;
}

std::string TensorView::shape_str() const {
  std::string s = "[";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i) s += ", ";
    s += std::to_string(shape[i]);
  }
  return s + "]";
}

std::string read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

SafetensorsFile::SafetensorsFile(const std::string& path) : path_(path) {
  fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd_ < 0) throw std::runtime_error("open " + path + ": " + std::strerror(errno));
  struct stat st {};
  if (::fstat(fd_, &st) != 0) throw std::runtime_error("stat " + path + ": " + std::strerror(errno));
  size_ = static_cast<size_t>(st.st_size);
  if (size_ < 8) throw std::runtime_error(path + ": too small for a safetensors file");
  map_ = ::mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd_, 0);
  if (map_ == MAP_FAILED) {
    map_ = nullptr;
    throw std::runtime_error("mmap " + path + ": " + std::strerror(errno));
  }
  const uint8_t* base = static_cast<const uint8_t*>(map_);
  uint64_t hlen = 0;
  std::memcpy(&hlen, base, 8);  // little-endian host assumed (x86-64)
  if (hlen > size_ - 8 || hlen > (uint64_t(100) << 20))
    throw std::runtime_error(path + ": bad header length " + std::to_string(hlen));
  const size_t data_start = 8 + hlen;
  const size_t data_size = size_ - data_start;
  json::Value h = json::parse(std::string_view(reinterpret_cast<const char*>(base + 8), hlen));
  if (!h.is_object()) throw std::runtime_error(path + ": header is not an object");
  for (const auto& [name, v] : h.as_object()) {
    if (name == "__metadata__") {
      metadata_ = json::dump(v);
      continue;
    }
    TensorView t;
    t.name = name;
    t.dtype_str = v.at("dtype").as_string();
    t.dtype = dtype_from_name(t.dtype_str);
    for (const auto& d : v.at("shape").as_array()) {
      if (d.as_int() < 0) throw std::runtime_error(path + ": negative dim in " + name);
      t.shape.push_back(d.as_int());
    }
    const auto& off = v.at("data_offsets").as_array();
    if (off.size() != 2) throw std::runtime_error(path + ": bad data_offsets for " + name);
    const int64_t b = off[0].as_int(), e = off[1].as_int();
    if (b < 0 || e < b || static_cast<uint64_t>(e) > data_size)
      throw std::runtime_error(path + ": data_offsets out of range for " + name);
    t.data = base + data_start + b;
    t.nbytes = static_cast<size_t>(e - b);
    if (t.dtype != DType::Unknown && t.nbytes != static_cast<size_t>(t.numel()) * dtype_size(t.dtype))
      throw std::runtime_error(path + ": size mismatch for " + name);
    tensors_.push_back(std::move(t));
  }
  std::sort(tensors_.begin(), tensors_.end(),
            [](const TensorView& a, const TensorView& b) { return a.data < b.data; });
}

SafetensorsFile::~SafetensorsFile() {
  if (map_) ::munmap(map_, size_);
  if (fd_ >= 0) ::close(fd_);
}

SafetensorsModel::SafetensorsModel(const std::string& dir) : dir_(dir) {
  namespace fs = std::filesystem;
  std::vector<std::string> shards;
  const fs::path index = fs::path(dir) / "model.safetensors.index.json";
  if (fs::exists(index)) {
    json::Value idx = json::parse(read_file(index.string()));
    std::set<std::string> uniq;
    for (const auto& [name, file] : idx.at("weight_map").as_object()) uniq.insert(file.as_string());
    shards.assign(uniq.begin(), uniq.end());
  } else {
    for (const auto& e : fs::directory_iterator(dir))
      if (e.is_regular_file() && e.path().extension() == ".safetensors") shards.push_back(e.path().filename().string());
    std::sort(shards.begin(), shards.end());
  }
  if (shards.empty()) throw std::runtime_error("no safetensors files in " + dir);
  for (const auto& s : shards) {
    files_.push_back(std::make_unique<SafetensorsFile>((fs::path(dir) / s).string()));
    const int fi = static_cast<int>(files_.size()) - 1;
    for (const auto& t : files_.back()->tensors()) {
      const_cast<TensorView&>(t).file = fi;
      if (!by_name_.emplace(t.name, &t).second) throw std::runtime_error("duplicate tensor " + t.name + " in " + s);
      order_.push_back(&t);
    }
  }
}

bool SafetensorsModel::has(std::string_view name) const { return find(name) != nullptr; }

const TensorView* SafetensorsModel::find(std::string_view name) const {
  auto it = by_name_.find(std::string(name));
  return it == by_name_.end() ? nullptr : it->second;
}

const TensorView& SafetensorsModel::get(std::string_view name) const {
  const TensorView* t = find(name);
  if (!t) throw std::runtime_error("tensor not found: " + std::string(name));
  return *t;
}

size_t SafetensorsModel::total_bytes() const {
  size_t n = 0;
  for (const auto* t : order_) n += t->nbytes;
  return n;
}

TensorCopies::TensorCopies(const SafetensorsModel& m, const std::vector<const TensorView*>& tensors, int threads) {
  // Ranges of one file each: tensors in file order, joined when the gap between them is small (the
  // gap is read too, which costs less than another request).
  constexpr size_t kJoin = 1 << 20;
  std::vector<const TensorView*> ts(tensors);
  std::sort(ts.begin(), ts.end(), [](const TensorView* a, const TensorView* b) {
    return a->file != b->file ? a->file < b->file : a->data < b->data;
  });
  ts.erase(std::unique(ts.begin(), ts.end()), ts.end());
  struct Range {
    int file;
    size_t off, len, at;  // file offset, bytes, offset in buf_
  };
  std::vector<Range> ranges;
  for (const TensorView* t : ts) {
    const SafetensorsFile& f = *m.files().at(static_cast<size_t>(t->file));
    const size_t off = f.offset_of(*t);
    Range* r = ranges.empty() ? nullptr : &ranges.back();
    if (r && r->file == t->file && off >= r->off + r->len && off - (r->off + r->len) <= kJoin) {
      r->len = off + t->nbytes - r->off;
    } else {
      const size_t at = r ? r->at + r->len : 0;
      ranges.push_back({t->file, off, t->nbytes, at});
      r = &ranges.back();
    }
    at_[t] = r->at + (off - r->off);
  }
  bytes_ = ranges.empty() ? 0 : ranges.back().at + ranges.back().len;
  buf_ = std::make_unique_for_overwrite<uint8_t[]>(std::max<size_t>(bytes_, 1));
  for (const Range& r : ranges) {
    try {
      parallel_read(m.files()[static_cast<size_t>(r.file)]->fd(), buf_.get() + r.at, r.len, r.off, threads);
    } catch (const std::exception& e) {
      throw std::runtime_error(m.files()[static_cast<size_t>(r.file)]->path() + ": " + e.what());
    }
  }
}

const uint8_t* TensorCopies::get(const TensorView& t) const {
  auto it = at_.find(&t);
  if (it == at_.end()) throw std::runtime_error("TensorCopies: " + t.name + " was not read");
  return buf_.get() + it->second;
}

}  // namespace crocinfer::io

// SPDX-License-Identifier: Apache-2.0
#include "io/pack_reader.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <stdexcept>

#include "io/crc32c.h"

namespace crocinfer::pack {

const char* layout_name(Layout l) {
  switch (l) {
    case Layout::RowMajor: return "row_major";
    case Layout::KN: return "kn";
    case Layout::KNBlockScale: return "kn_block_scale";
    case Layout::EKN: return "ekn";
    case Layout::EKNBlockScale: return "ekn_block_scale";
    case Layout::KNColScale: return "kn_col_scale";
  }
  return "?";
}

const char* split_name(Split s) {
  switch (s) {
    case Split::Replicated: return "replicated";
    case Split::Column: return "column";
    case Split::Row: return "row";
    case Split::Host: return "host";
  }
  return "?";
}

}  // namespace crocinfer::pack

namespace crocinfer::io {

int64_t PackTensor::numel() const {
  int64_t n = 1;
  for (int64_t d : shape) n *= d;
  return n;
}

std::string PackTensor::shape_str() const {
  std::string s = "[";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i) s += ", ";
    s += std::to_string(shape[i]);
  }
  return s + "]";
}

PackFile::PackFile(const std::string& path) : path_(path) {
  auto fail = [&](const std::string& what) { throw std::runtime_error(path + ": " + what); };
  fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd_ < 0) fail(std::string("open: ") + std::strerror(errno));
  struct stat st {};
  if (::fstat(fd_, &st) != 0) fail(std::string("stat: ") + std::strerror(errno));
  size_ = static_cast<size_t>(st.st_size);
  if (size_ < pack::kHeaderBytes) fail("too small for a pack file");
  map_ = ::mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd_, 0);
  if (map_ == MAP_FAILED) {
    map_ = nullptr;
    fail(std::string("mmap: ") + std::strerror(errno));
  }
  const uint8_t* base = static_cast<const uint8_t*>(map_);
  std::memcpy(&header_, base, sizeof(header_));
  if (std::memcmp(header_.magic, pack::kMagic, sizeof(pack::kMagic)) != 0) fail("bad magic");
  if (header_.version != pack::kVersion) fail("unsupported version " + std::to_string(header_.version));
  {
    pack::PackHeader h = header_;
    h.header_crc32c = 0;
    if (crc32c(&h, sizeof(h)) != header_.header_crc32c) fail("header checksum mismatch");
  }
  if (header_.entry_bytes != sizeof(pack::PackEntry)) fail("unexpected entry size");
  if (header_.file_bytes != size_) fail("file size " + std::to_string(size_) + " != header " + std::to_string(header_.file_bytes) + " (truncated?)");
  if (header_.dir_bytes != header_.n_tensors * header_.entry_bytes) fail("directory size mismatch");
  if (header_.dir_offset + header_.dir_bytes > size_ || header_.meta_offset + header_.meta_bytes > size_ ||
      header_.data_offset + header_.data_bytes > size_)
    fail("region out of bounds");
  if (crc32c(base + header_.dir_offset, header_.dir_bytes) != header_.dir_crc32c) fail("directory checksum mismatch");
  if (crc32c(base + header_.meta_offset, header_.meta_bytes) != header_.meta_crc32c) fail("metadata checksum mismatch");
  meta_.assign(reinterpret_cast<const char*>(base + header_.meta_offset), header_.meta_bytes);

  tensors_.reserve(header_.n_tensors);
  for (uint64_t i = 0; i < header_.n_tensors; ++i) {
    pack::PackEntry e;
    std::memcpy(&e, base + header_.dir_offset + i * sizeof(e), sizeof(e));
    PackTensor t;
    t.name.assign(e.name, strnlen(e.name, pack::kNameBytes));
    if (t.name.size() == pack::kNameBytes) fail("unterminated tensor name at entry " + std::to_string(i));
    t.dtype = static_cast<DType>(e.dtype);
    t.layout = static_cast<pack::Layout>(e.layout);
    t.split = static_cast<pack::Split>(e.split);
    if (e.ndim < 1 || e.ndim > 4) fail("bad ndim for " + t.name);
    for (int d = 0; d < e.ndim; ++d) t.shape.push_back(e.shape[d]);
    t.offset = e.offset;
    t.nbytes = e.nbytes;
    t.crc32c = e.crc32c;
    if (t.offset % header_.alignment != 0) fail("misaligned tensor " + t.name);
    if (t.offset < header_.data_offset || t.offset + t.nbytes > header_.data_offset + header_.data_bytes)
      fail("tensor out of the data region: " + t.name);
    if (dtype_size(t.dtype) == 0 || static_cast<uint64_t>(t.numel()) * dtype_size(t.dtype) != t.nbytes)
      fail("size/shape mismatch for " + t.name);
    t.data = base + t.offset;
    if (!by_name_.emplace(t.name, tensors_.size()).second) fail("duplicate tensor " + t.name);
    tensors_.push_back(std::move(t));
  }
}

PackFile::~PackFile() {
  if (map_) ::munmap(map_, size_);
  if (fd_ >= 0) ::close(fd_);
}

bool PackFile::has(std::string_view name) const { return find(name) != nullptr; }

const PackTensor* PackFile::find(std::string_view name) const {
  auto it = by_name_.find(std::string(name));
  return it == by_name_.end() ? nullptr : &tensors_[it->second];
}

const PackTensor& PackFile::get(std::string_view name) const {
  const PackTensor* t = find(name);
  if (!t) throw std::runtime_error(path_ + ": no tensor " + std::string(name));
  return *t;
}

const PackTensor& PackFile::get(std::string_view name, pack::Layout layout, DType dtype) const {
  const PackTensor& t = get(name);
  if (t.layout != layout || t.dtype != dtype)
    throw std::runtime_error(path_ + ": tensor " + t.name + " is " + dtype_name(t.dtype) + "/" + pack::layout_name(t.layout) +
                             ", expected " + dtype_name(dtype) + "/" + pack::layout_name(layout));
  return t;
}

bool PackFile::verify(const PackTensor& t, int threads) const {
  return crc32c_parallel(t.data, t.nbytes, threads) == t.crc32c;
}

int require_pack_set(const std::string& dir, const std::string& stem) {
  namespace fs = std::filesystem;
  const std::string make = "; make them with crocinfer-pack --model CKPT_DIR --out " + dir + " (scripts/pack.sh)";
  std::error_code ec;
  if (!fs::is_directory(dir, ec))
    throw std::runtime_error("pack directory " + dir + " not found (expected " + stem +
                             ".{rank0,rank1,host}.b70pack in it)" + make);
  // rank0's header names the world the set was made for (1: one card, 2: two)
  int world = 2;
  const fs::path r0 = fs::path(dir) / (stem + ".rank0.b70pack");
  if (fs::is_regular_file(r0, ec)) world = std::max(1, PackFile(r0.string()).world());
  std::vector<std::string> parts;
  for (int r = 0; r < world; ++r) parts.push_back("rank" + std::to_string(r));
  parts.push_back("host");
  std::string expected = stem + ".{", missing;
  for (size_t i = 0; i < parts.size(); ++i) expected += (i ? "," : "") + parts[i];
  expected += "}.b70pack";
  for (const auto& part : parts) {
    const std::string f = stem + "." + part + ".b70pack";
    if (!fs::is_regular_file(fs::path(dir) / f, ec)) missing += (missing.empty() ? "" : ", ") + f;
  }
  if (missing.empty()) return world;
  std::vector<std::string> found;
  for (const auto& e : fs::directory_iterator(dir, ec))
    if (e.path().extension() == ".b70pack") found.push_back(e.path().filename().string());
  std::sort(found.begin(), found.end());
  std::string have;
  for (const auto& f : found) have += (have.empty() ? "" : ", ") + f;
  throw std::runtime_error("packs: " + dir + " lacks " + missing + " (expected " + expected + "; found " +
                           (have.empty() ? std::string("no .b70pack files") : have) + ")" + make);
}

std::vector<std::string> PackFile::verify_all(int threads) const {
  std::vector<std::string> bad;
  for (const auto& t : tensors_)
    if (!verify(t, threads)) bad.push_back(t.name);
  return bad;
}

}  // namespace crocinfer::io

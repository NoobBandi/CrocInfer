// SPDX-License-Identifier: Apache-2.0
// Host-side reader of a b70 pack file (format: src/io/pack_format.h, docs/PACK.md). The file is
// mmapped read-only; tensors are handed out by name as pointers into the mapping together with their
// dtype, shape, layout and split tags. Uploading to device memory is the runtime's job.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "io/pack_format.h"

namespace crocinfer::io {

struct PackTensor {
  std::string name;
  DType dtype = DType::Unknown;
  pack::Layout layout = pack::Layout::RowMajor;
  pack::Split split = pack::Split::Replicated;
  std::vector<int64_t> shape;
  const uint8_t* data = nullptr;  // into the mapping, 4 KiB aligned
  uint64_t offset = 0;            // file offset
  uint64_t nbytes = 0;
  uint32_t crc32c = 0;

  int64_t numel() const;
  int64_t dim(int i) const { return shape.at(i < 0 ? shape.size() + i : i); }
  std::string shape_str() const;
};

class PackFile {
 public:
  // Maps the file and validates header, directory and metadata checksums and every entry's bounds.
  // Data checksums are only checked by verify().
  explicit PackFile(const std::string& path);
  ~PackFile();
  PackFile(const PackFile&) = delete;
  PackFile& operator=(const PackFile&) = delete;

  const std::string& path() const { return path_; }
  int rank() const { return header_.rank; }  // pack::kHostRank for the host file
  int world() const { return static_cast<int>(header_.world); }
  const pack::PackHeader& header() const { return header_; }
  const std::string& metadata_json() const { return meta_; }
  const std::vector<PackTensor>& tensors() const { return tensors_; }
  int fd() const { return fd_; }

  bool has(std::string_view name) const;
  const PackTensor* find(std::string_view name) const;  // nullptr when absent
  const PackTensor& get(std::string_view name) const;   // throws when absent
  // get() plus checks that the tensor has the expected layout and dtype (throws with a clear message).
  const PackTensor& get(std::string_view name, pack::Layout layout, DType dtype) const;

  // Recomputes the CRC-32C of one tensor's data / of all tensors (threads > 1 splits large tensors).
  // Returns the names that failed (empty: all good).
  bool verify(const PackTensor& t, int threads = 1) const;
  std::vector<std::string> verify_all(int threads = 8) const;

 private:
  std::string path_;
  int fd_ = -1;
  void* map_ = nullptr;
  size_t size_ = 0;
  pack::PackHeader header_{};
  std::string meta_;
  std::vector<PackTensor> tensors_;
  std::unordered_map<std::string, size_t> by_name_;
};

// Checks that `dir` holds every file of one model's pack set, <stem>.rank<r>.b70pack for each rank of
// the world rank0 was packed for, plus <stem>.host.b70pack (stem nano-95b-a7b or qwen4-35b-a3b), and
// returns that world (cards). Throws naming the missing files and the packs that are there.
int require_pack_set(const std::string& dir, const std::string& stem);

}  // namespace crocinfer::io

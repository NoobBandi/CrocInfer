// SPDX-License-Identifier: Apache-2.0
// Read-only safetensors access: every shard is mmapped once, headers are parsed, and tensors are
// handed out as (dtype, shape, pointer into the mapping). Nothing is copied.
//
// File format (https://github.com/huggingface/safetensors): u64 little-endian header length N,
// N bytes of JSON {name: {"dtype", "shape", "data_offsets": [begin, end]}, "__metadata__": {...}},
// then the data region; offsets are relative to the start of the data region.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace crocinfer::io {

// Element types the engine handles. Other safetensors dtypes are reported as Unknown (the reader
// still exposes their bytes).
enum class DType : uint8_t { Unknown = 0, F8_E4M3 = 1, BF16 = 2, F32 = 3, I64 = 4, F16 = 5, I32 = 6, U8 = 7 };

DType dtype_from_name(std::string_view s);  // safetensors spelling, e.g. "F8_E4M3"
const char* dtype_name(DType d);
size_t dtype_size(DType d);  // 0 for Unknown

struct TensorView {
  std::string name;
  DType dtype = DType::Unknown;
  std::string dtype_str;        // as written in the header
  std::vector<int64_t> shape;
  const uint8_t* data = nullptr;  // into the mmapped file
  size_t nbytes = 0;
  int file = -1;                  // index into SafetensorsModel::files()

  int64_t numel() const;
  int64_t dim(int i) const { return shape.at(i < 0 ? shape.size() + i : i); }
  std::string shape_str() const;  // "[a, b]"
};

// One mmapped .safetensors file.
class SafetensorsFile {
 public:
  explicit SafetensorsFile(const std::string& path);
  ~SafetensorsFile();
  SafetensorsFile(const SafetensorsFile&) = delete;
  SafetensorsFile& operator=(const SafetensorsFile&) = delete;

  const std::string& path() const { return path_; }
  size_t size() const { return size_; }
  const std::vector<TensorView>& tensors() const { return tensors_; }
  const std::string& metadata_json() const { return metadata_; }
  int fd() const { return fd_; }
  // Where a tensor of this file starts in it.
  size_t offset_of(const TensorView& t) const { return static_cast<size_t>(t.data - static_cast<const uint8_t*>(map_)); }

 private:
  std::string path_;
  int fd_ = -1;
  void* map_ = nullptr;
  size_t size_ = 0;
  std::vector<TensorView> tensors_;
  std::string metadata_;
};

// A model directory: model.safetensors.index.json if present (all shards it names), else every
// *.safetensors file in the directory. Tensor names must be unique across shards.
class SafetensorsModel {
 public:
  explicit SafetensorsModel(const std::string& dir);

  const std::string& dir() const { return dir_; }
  const std::vector<std::unique_ptr<SafetensorsFile>>& files() const { return files_; }
  // Every tensor, in file order then header order.
  const std::vector<const TensorView*>& tensors() const { return order_; }
  bool has(std::string_view name) const;
  const TensorView* find(std::string_view name) const;  // nullptr when absent
  const TensorView& get(std::string_view name) const;   // throws when absent
  size_t total_bytes() const;

 private:
  std::string dir_;
  std::vector<std::unique_ptr<SafetensorsFile>> files_;
  std::vector<const TensorView*> order_;
  std::unordered_map<std::string, const TensorView*> by_name_;
};

// Copies of some tensors' bytes, read with io::parallel_read rather than faulted in through the
// mapping (see parallel_read.h; Nano's 3.3 GB of vision weights out of the page cache: 9-13 s through
// the map, 2.6 s this way). Neighbouring tensors are read as one range.
class TensorCopies {
 public:
  TensorCopies(const SafetensorsModel& m, const std::vector<const TensorView*>& tensors, int threads = 32);
  const uint8_t* get(const TensorView& t) const;  // throws for a tensor that was not asked for
  size_t bytes() const { return bytes_; }

 private:
  std::unique_ptr<uint8_t[]> buf_;
  size_t bytes_ = 0;
  std::unordered_map<const TensorView*, size_t> at_;
};

// Reads a whole (small) file into a string; throws on failure.
std::string read_file(const std::string& path);

}  // namespace crocinfer::io

// SPDX-License-Identifier: Apache-2.0
// On-disk layout of a b70 pack file (see docs/PACK.md). All integers little-endian.
//
//   [0, 4096)            PackHeader (zero padded)
//   [data_offset, ...)   tensor data, every tensor starting on a 4 KiB boundary, zero padding between
//   [dir_offset, ...)    n_tensors x PackEntry (256 bytes each)
//   [meta_offset, ...)   UTF-8 JSON metadata (model config, split description)
//
// A pack is written by crocinfer-pack (src/tools/pack.cpp) and read by io::PackFile (src/io/pack_reader.h).
#pragma once

#include <cstddef>
#include <cstdint>

#include "io/safetensors.h"  // DType (same numeric codes in the pack)

namespace crocinfer::pack {

inline constexpr char kMagic[8] = {'B', '7', '0', 'P', 'A', 'C', 'K', '\0'};
inline constexpr uint32_t kVersion = 1;
inline constexpr uint32_t kAlign = 4096;
inline constexpr uint32_t kHeaderBytes = 4096;
inline constexpr int32_t kHostRank = -1;
inline constexpr size_t kNameBytes = 160;

// How a tensor's bytes are arranged. Kernels assert the tag before using a tensor.
enum class Layout : uint8_t {
  RowMajor = 0,       // logical source shape, C order (norm weights, conv [C, k], embeddings [V, H], buffers)
  KN = 1,             // dense projection stored transposed: W[K, N] row major, y = x @ W (gemv_small)
  KNBlockScale = 2,   // fp32 [K/128, N/128] block scales of an FP8 KN weight
  EKN = 3,            // expert-stacked weights [E, K, N] row major (moe_decode w13 / w2)
  EKNBlockScale = 4,  // fp32 [E, K/128, N/128] block scales of an EKN weight
  KNColScale = 5,     // fp32 [N] per-output-column scales of an FP8 KN weight: w[k, n] = fp8 * scale[n]
};

// How the tensor relates to the unsplit model tensor.
enum class Split : uint8_t {
  Replicated = 0,  // identical on every rank
  Column = 1,      // output features (N) split across ranks
  Row = 2,         // input features (K) split across ranks; the ranks' outputs are summed (all-reduce)
  Host = 3,        // lives in the host file only
};

const char* layout_name(Layout l);
const char* split_name(Split s);

#pragma pack(push, 1)
struct PackHeader {
  char magic[8];            // "B70PACK\0"
  uint32_t version;         // kVersion
  uint32_t header_bytes;    // kHeaderBytes
  int32_t rank;             // 0 .. world-1, or kHostRank for the host file
  uint32_t world;           // tensor-parallel ranks the pack was split for
  uint32_t alignment;       // kAlign: every tensor offset is a multiple of this
  uint32_t entry_bytes;     // sizeof(PackEntry)
  uint64_t n_tensors;
  uint64_t data_offset;     // first byte of the data region (== header_bytes)
  uint64_t data_bytes;      // data region size, padding included
  uint64_t dir_offset;      // tensor directory
  uint64_t dir_bytes;       // n_tensors * entry_bytes
  uint64_t meta_offset;     // JSON metadata
  uint64_t meta_bytes;
  uint64_t file_bytes;      // total file size
  uint32_t dir_crc32c;      // CRC-32C of the directory bytes
  uint32_t meta_crc32c;     // CRC-32C of the metadata bytes
  uint32_t data_crc_kind;   // 1: every entry carries the CRC-32C of its nbytes data bytes
  uint32_t header_crc32c;   // CRC-32C of this struct with header_crc32c set to 0
};

struct PackEntry {
  char name[kNameBytes];    // NUL terminated, NUL padded
  uint8_t dtype;            // io::DType
  uint8_t layout;           // Layout
  uint8_t split;            // Split
  uint8_t ndim;             // 1 .. 4
  uint32_t reserved0;
  int64_t shape[4];         // unused dims are 0
  uint64_t offset;          // absolute file offset, multiple of alignment
  uint64_t nbytes;          // product(shape) * dtype size
  uint32_t crc32c;          // CRC-32C of the nbytes data bytes
  uint32_t reserved1;
  uint8_t reserved2[32];
};
#pragma pack(pop)

static_assert(sizeof(PackHeader) == 112, "PackHeader layout");
static_assert(sizeof(PackEntry) == 256, "PackEntry layout");

inline uint64_t align_up(uint64_t x, uint64_t a = kAlign) { return (x + a - 1) / a * a; }

}  // namespace crocinfer::pack

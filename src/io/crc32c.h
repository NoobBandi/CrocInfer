// SPDX-License-Identifier: Apache-2.0
// CRC-32C (Castagnoli, reflected polynomial 0x82F63B78, init and final xor 0xFFFFFFFF), the
// checksum used by the pack format. Uses the SSE4.2 crc32 instruction (three interleaved streams)
// when the CPU has it, else a slicing-by-8 table. crc32c("123456789") == 0xE3069283.
#pragma once

#include <cstddef>
#include <cstdint>

namespace crocinfer {

// Continues a running CRC: crc32c(b, n2, crc32c(a, n1)) == crc32c(a ++ b). Start with crc = 0.
uint32_t crc32c(const void* data, size_t n, uint32_t crc = 0);

// Portable implementation (tests compare both).
uint32_t crc32c_sw(const void* data, size_t n, uint32_t crc = 0);

// Multi-threaded CRC of a large buffer: splits into chunks, combines with crc32c_combine.
uint32_t crc32c_parallel(const void* data, size_t n, int threads);

// CRC of A ++ B from crc(A), crc(B) and len(B).
uint32_t crc32c_combine(uint32_t crc_a, uint32_t crc_b, size_t len_b);

}  // namespace crocinfer

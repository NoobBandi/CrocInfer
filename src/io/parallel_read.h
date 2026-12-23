// SPDX-License-Identifier: Apache-2.0
// Reading a file region with large preads on several threads.
//
// Weights not in the page cache arrive at the rate the reader asks for them. Faulting them in
// through a mapping, or copying out of one, asks for a few pages at a time and got ~320 MB/s from
// the NVMe drive the B70 box runs on: 189 s for Nano's 55 GB of packs, 9-13 s for its 3.3 GB of
// vision weights. Pieces of 8 MiB on 32 threads keep enough requests in flight: 1.5 GB/s from the
// same drive for 256 MiB calls (64 MiB calls on 16 threads of 4 MiB: 1.07; O_DIRECT dd: 1.5-2.0).
// When the data is cached they are parallel memcpys.
#pragma once

#include <cstddef>
#include <cstdint>

namespace crocinfer::io {

// Reads n bytes at file offset off into dst; throws on an error or a short file.
void parallel_read(int fd, void* dst, size_t n, uint64_t off, int threads = 32, size_t piece = 8 << 20);

}  // namespace crocinfer::io

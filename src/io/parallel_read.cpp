// SPDX-License-Identifier: Apache-2.0
#include "io/parallel_read.h"

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace crocinfer::io {

void parallel_read(int fd, void* dst, size_t n, uint64_t off, int threads, size_t piece) {
  if (n == 0) return;
  piece = std::max<size_t>(piece, 4096);
  const size_t pieces = (n + piece - 1) / piece;
  std::atomic<size_t> next{0};
  std::atomic<int> err{0};
  auto work = [&] {
    for (size_t i; !err && (i = next++) < pieces;) {
      const size_t b = i * piece, len = std::min(piece, n - b);
      for (size_t done = 0; done < len;) {
        const ssize_t got = ::pread(fd, static_cast<uint8_t*>(dst) + b + done, len - done, static_cast<off_t>(off + b + done));
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) {
          err = got < 0 ? errno : EIO;  // 0: the file ends before the region does
          break;
        }
        done += static_cast<size_t>(got);
      }
    }
  };
  const int nt = static_cast<int>(std::min<size_t>(std::max(1, threads), pieces));
  std::vector<std::thread> th;
  for (int i = 1; i < nt; ++i) th.emplace_back(work);
  work();
  for (auto& t : th) t.join();
  if (err) throw std::runtime_error(std::string("read: ") + std::strerror(err));
}

}  // namespace crocinfer::io

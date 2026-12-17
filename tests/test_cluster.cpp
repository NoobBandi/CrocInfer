// SPDX-License-Identifier: Apache-2.0
// Two-card runtime test.
//   test_cluster                      all-reduce: bit-exact vs CPU over many steps x sites, then timing
//   test_cluster --packs <dir>        also uploads rank0/rank1/host packs and spot-checks CRCs on device
// Needs both cards: CARDS=0,1 scripts/run.sh "build/test_cluster".
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <thread>
#include <random>
#include <string>
#include <vector>

#include "io/crc32c.h"
#include "runtime/cluster.h"

using namespace b70;

static uint16_t f2bf(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

static int test_allreduce(rt::Cluster& cl) {
  rt::AllReduce ar(cl, 8 * 2048, 96);
  ar.set_max_spins(1u << 18);
  const int sizes[] = {2048, 4 * 2048, 8 * 2048, 1024};
  const int sites = 80, steps = 3;
  std::mt19937 rng(1);
  std::normal_distribution<float> nd(0.f, 3.f);
  int fails = 0;
  float* in[2];
  float* outf[2];
  uint16_t* outb[2];
  for (int r = 0; r < 2; ++r) {
    in[r] = sycl::malloc_device<float>(static_cast<size_t>(sites) * 16384, cl.dev[r], cl.ctx);
    outf[r] = sycl::malloc_device<float>(static_cast<size_t>(sites) * 16384, cl.dev[r], cl.ctx);
    outb[r] = sycl::malloc_device<uint16_t>(static_cast<size_t>(sites) * 16384, cl.dev[r], cl.ctx);
  }
  for (int step = 0; step < steps; ++step) {
    const int n = sizes[step % 4];
    std::vector<float> h[2];
    for (int r = 0; r < 2; ++r) {
      h[r].resize(static_cast<size_t>(sites) * n);
      for (auto& v : h[r]) v = nd(rng);
      cl.q[r].memcpy(in[r], h[r].data(), h[r].size() * 4).wait();
    }
    for (int s = 0; s < sites; ++s)
      for (int r = 0; r < 2; ++r)
        ar.run(r, s, in[r] + static_cast<size_t>(s) * n, outf[r] + static_cast<size_t>(s) * n,
               outb[r] + static_cast<size_t>(s) * n, n);
    for (int r = 0; r < 2; ++r) ar.end_step(r);
    for (int r = 0; r < 2; ++r) cl.q[r].wait();
    ar.check();
    for (int r = 0; r < 2; ++r) {
      std::vector<float> of(h[r].size());
      std::vector<uint16_t> ob(h[r].size());
      cl.q[r].memcpy(of.data(), outf[r], of.size() * 4).wait();
      cl.q[r].memcpy(ob.data(), outb[r], ob.size() * 2).wait();
      for (size_t i = 0; i < of.size(); ++i) {
        const float want = h[0][i] + h[1][i];
        if (of[i] != want || ob[i] != f2bf(want)) {
          if (fails < 5)
            std::printf("  mismatch step %d rank %d i %zu: got %g want %g\n", step, r, i, of[i], want);
          ++fails;
        }
      }
    }
    std::printf("allreduce step %d: n=%d x %d sites, %s\n", step, n, sites, fails ? "FAIL" : "bit-exact");
  }
  // bf16 partials (run_bf16in: bf16 on the link, fp32 sum)
  {
    const int n = 8 * 2048;
    std::vector<uint16_t> hb[2];
    uint16_t* inb[2];
    for (int r = 0; r < 2; ++r) {
      hb[r].resize(static_cast<size_t>(sites) * n);
      for (auto& v : hb[r]) v = f2bf(nd(rng));
      inb[r] = sycl::malloc_device<uint16_t>(hb[r].size(), cl.dev[r], cl.ctx);
      cl.q[r].memcpy(inb[r], hb[r].data(), hb[r].size() * 2).wait();
    }
    for (int s = 0; s < sites; ++s)
      for (int r = 0; r < 2; ++r)
        ar.run_bf16in(r, s, inb[r] + static_cast<size_t>(s) * n, outf[r] + static_cast<size_t>(s) * n,
                      outb[r] + static_cast<size_t>(s) * n, n);
    for (int r = 0; r < 2; ++r) ar.end_step(r);
    for (int r = 0; r < 2; ++r) cl.q[r].wait();
    ar.check();
    int bad = 0;
    for (int r = 0; r < 2; ++r) {
      std::vector<float> of(hb[r].size());
      std::vector<uint16_t> ob(hb[r].size());
      cl.q[r].memcpy(of.data(), outf[r], of.size() * 4).wait();
      cl.q[r].memcpy(ob.data(), outb[r], ob.size() * 2).wait();
      for (size_t i = 0; i < of.size(); ++i) {
        uint32_t a = static_cast<uint32_t>(hb[0][i]) << 16, b = static_cast<uint32_t>(hb[1][i]) << 16;
        float fa, fb;
        std::memcpy(&fa, &a, 4);
        std::memcpy(&fb, &b, 4);
        const float want = fa + fb;
        bad += of[i] != want || ob[i] != f2bf(want);
      }
      sycl::free(inb[r], cl.ctx);
    }
    fails += bad;
    std::printf("allreduce bf16 partials: n=%d x %d sites, %s\n", n, sites, bad ? "FAIL" : "bit-exact");
  }
  // Timing: one decode step = 80 sites, both ranks submitted from two threads.
  for (int n : {2048, 8 * 2048}) {
    const int iters = 20;
    auto t0 = std::chrono::steady_clock::now();
    std::thread th[2];
    for (int r = 0; r < 2; ++r)
      th[r] = std::thread([&, r] {
        for (int it = 0; it < iters; ++it) {
          for (int s = 0; s < sites; ++s) ar.run(r, s, in[r], outf[r], outb[r], n);
          ar.end_step(r);
        }
        cl.q[r].wait();
      });
    for (auto& t : th) t.join();
    ar.check();
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    std::printf("allreduce timing n=%d (%d KiB fp32): %.2f us per call (eager, %d calls per rank)\n", n,
                n * 4 / 1024, us / (iters * sites), iters * sites);
  }
  for (int r = 0; r < 2; ++r) {
    sycl::free(in[r], cl.ctx);
    sycl::free(outf[r], cl.ctx);
    sycl::free(outb[r], cl.ctx);
  }
  return fails;
}

static int test_packs(rt::Cluster& cl, const std::string& dir) {
  int fails = 0;
  std::vector<std::unique_ptr<rt::Weights>> w;
  for (int r = 0; r < 2; ++r) {
    w.push_back(std::make_unique<rt::Weights>(cl, dir + "/qwen4-35b-a3b.rank" + std::to_string(r) + ".b70pack", r));
    std::printf("rank %d: %.2f GB uploaded in %.1f s (%.2f GB/s)\n", r, w.back()->bytes() / 1e9,
                w.back()->upload_seconds(), w.back()->bytes() / 1e9 / w.back()->upload_seconds());
  }
  auto host = std::make_unique<rt::Weights>(cl, dir + "/qwen4-35b-a3b.host.b70pack", -1);
  std::printf("host: %.2f GB copied to host USM in %.1f s\n", host->bytes() / 1e9, host->upload_seconds());
  // Spot-check: copy a handful of tensors back from device memory and compare CRCs with the pack.
  for (int r = 0; r < 2; ++r) {
    const auto& ts = w[r]->pack().tensors();
    for (size_t i = 0; i < ts.size(); i += ts.size() / 23) {
      const auto& t = ts[i];
      std::vector<uint8_t> buf(t.nbytes);
      cl.q[r].memcpy(buf.data(), w[r]->get(t.name).ptr, t.nbytes).wait();
      if (crc32c(buf.data(), buf.size()) != t.crc32c) {
        std::printf("  CRC mismatch rank %d %s\n", r, t.name.c_str());
        ++fails;
      }
    }
  }
  std::printf("pack upload spot-check: %s\n", fails ? "FAIL" : "ok");
  return fails;
}

int main(int argc, char** argv) {
  std::string packs;
  for (int i = 1; i < argc; ++i)
    if (std::string(argv[i]) == "--packs" && i + 1 < argc) packs = argv[++i];
  rt::Cluster cl(2);
  for (int r = 0; r < 2; ++r)
    std::printf("rank %d: %s\n", r, cl.dev[r].get_info<sycl::info::device::name>().c_str());
  int fails = test_allreduce(cl);
  if (!packs.empty()) fails += test_packs(cl, packs);
  std::printf(fails ? "test_cluster: FAILED\n" : "test_cluster: all passed\n");
  return fails ? 1 : 0;
}

// SPDX-License-Identifier: Apache-2.0
// Probe: two recorded SYCL graphs (one per card) that rendezvous through rt::AllReduce.
#include <sycl/sycl.hpp>
#include <chrono>
#include <cstdio>
#include <thread>
#include "runtime/cluster.h"
namespace syclex = sycl::ext::oneapi::experimental;
int main(int argc, char** argv) {
  const int variant = argc > 1 ? std::atoi(argv[1]) : 0;
  crocinfer::rt::Cluster cl(2);
  crocinfer::rt::AllReduce ar(cl, 16384, 4);
  ar.set_max_spins(1u << 22);
  float* buf[2];
  for (int r = 0; r < 2; ++r) {
    buf[r] = sycl::malloc_device<float>(16384, cl.q[r]);
    cl.q[r].fill(buf[r], 1.f + r, 16384).wait();
  }
  std::vector<syclex::command_graph<syclex::graph_state::executable>> ex;
  for (int r = 0; r < 2; ++r) {
    syclex::command_graph g(cl.q[r].get_context(), cl.q[r].get_device());
    g.begin_recording(cl.q[r]);
    if (variant == 1) cl.q[r].single_task([] {});
    else ar.run(r, 0, buf[r], buf[r], nullptr, 2048);
    ar.end_step(r);
    g.end_recording(cl.q[r]);
    ex.push_back(g.finalize());
  }
  for (int it = 0; it < 3; ++it) {
    auto t0 = std::chrono::steady_clock::now();
    cl.q[0].ext_oneapi_graph(ex[0]);
    auto t1 = std::chrono::steady_clock::now();
    cl.q[1].ext_oneapi_graph(ex[1]);
    auto t2 = std::chrono::steady_clock::now();
    cl.q[0].wait();
    cl.q[1].wait();
    std::printf("iter %d: submit0 %.3f ms submit1 %.3f ms\n", it, std::chrono::duration<double, std::milli>(t1 - t0).count(),
                std::chrono::duration<double, std::milli>(t2 - t1).count());
  }
  try { ar.check(); std::printf("ok\n"); } catch (std::exception& e) { std::printf("%s\n", e.what()); }
}

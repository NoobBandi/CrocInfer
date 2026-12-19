// SPDX-License-Identifier: Apache-2.0
// crocinfer::rmsnorm against the CPU reference (HF zero-centred RMSNorm) for the three Qwen4 uses, plus
// device timing at decode shapes.
//
//   test_rmsnorm [iters]
#include "crocinfer/rmsnorm.h"

#include "ref_util.h"

#include <cstdlib>
#include <string>

namespace {

bool run_case(sycl::queue& q, const char* name, int rows, int n, int group, int w_len, int iters, bool inplace) {
  std::mt19937 g(rows * 7919 + n + group);
  auto x = ref::randn_bf16(g, static_cast<size_t>(rows) * n, 1.5f);
  auto w = ref::randn_bf16(g, w_len, 0.3f);
  std::vector<float> xf = ref::to_f(x), wf = ref::to_f(w), want(static_cast<size_t>(rows) * n);
  std::vector<float> wg(group);
  for (int rr = 0; rr < rows; ++rr)
    for (int k0 = 0; k0 < n; k0 += group) {
      for (int j = 0; j < group; ++j) wg[j] = wf[(k0 + j) % w_len];
      ref::rmsnorm_group(&xf[static_cast<size_t>(rr) * n + k0], wg.data(), &want[static_cast<size_t>(rr) * n + k0], group);
    }
  uint16_t* dx = ref::to_dev(q, x);
  uint16_t* dw = ref::to_dev(q, w);
  uint16_t* dout = inplace ? dx : sycl::malloc_device<uint16_t>(x.size(), q);
  crocinfer::RmsNormDesc d;
  d.rows = rows;
  d.n = n;
  d.group = group;
  d.x = dx;
  d.ldx = n;
  d.out = dout;
  d.ldo = n;
  d.w = dw;
  d.w_len = w_len;
  if (std::string(crocinfer::rmsnorm_check(d)) != "") {
    std::printf("%s: unsupported: %s\n", name, crocinfer::rmsnorm_check(d));
    return false;
  }
  crocinfer::rmsnorm(q, d).wait();
  auto got = ref::from_dev(q, dout, x.size());
  ref::Err e;
  for (size_t i = 0; i < got.size(); ++i) e.add(ref::bf(got[i]), want[i]);
  std::printf("%s rows=%d n=%d group=%d w_len=%d%s\n", name, rows, n, group, w_len, inplace ? " (in place)" : "");
  e.print("out vs ref");
  const bool ok = e.max_rel < 1.6e-2 && e.ulp_gt1 * 1000 <= e.n;  // a rare 1-ulp flip from the sum order
  if (!inplace) {
    auto t = ref::time_it(q, iters, [&](std::vector<sycl::event>& ev) { ev.push_back(crocinfer::rmsnorm(q, d)); });
    std::printf("  time %.2f us\n", t.kernels_us);
  }
  sycl::free(dx, q);
  sycl::free(dw, q);
  if (!inplace) sycl::free(dout, q);
  std::printf("  %s\n", ok ? "OK" : "FAIL");
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  const int iters = argc > 1 ? std::atoi(argv[1]) : 200;
  sycl::queue q = ref::make_queue();
  bool ok = true;
  for (int M : {1, 4, 8}) {
    ok &= run_case(q, "plain", M, 2048, 2048, 2048, iters, false);
    ok &= run_case(q, "grouped hc", M, 8192, 2048, 8192, iters, false);
    ok &= run_case(q, "q_norm per head", M, 8 * 256, 256, 256, iters, false);
    ok &= run_case(q, "k_norm per head", M, 256, 256, 256, iters, false);
    ok &= run_case(q, "indexer q per head", M, 4 * 128, 128, 128, iters, false);
  }
  ok &= run_case(q, "plain 8192", 3, 8192, 8192, 8192, iters, false);
  ok &= run_case(q, "grouped in place", 5, 8192, 2048, 8192, iters, true);
  ok &= run_case(q, "prefill q_norm", 1000, 8 * 256, 256, 256, 20, false);
  std::printf("%s\n", ok ? "ALL OK" : "SOME FAILED");
  return ok ? 0 : 1;
}

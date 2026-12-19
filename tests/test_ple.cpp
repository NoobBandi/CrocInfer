// SPDX-License-Identifier: Apache-2.0
// Per-Layer Embedding (crocinfer::ple_forward) against a CPU reference of Qwen4ExpTextPLELayer.
//   1. hash parameters derived like HF vs the values stored in the Qwen4-35B-A3B-FP8 checkpoint
//      (layer_multipliers, ngram_heads_vocab_sizes / offsets, padded rows);
//   2. n-gram ids (host reference and device kernel) vs ids printed by the HF module (torch, CPU)
//      for three sequences with eos segments, also split across two calls (context hand-off);
//   3. the full layer at real shapes (key/value projections 2048 -> 8192 / 2048, grouped norms, gate,
//      dilated conv with state) on a reduced n-gram vocabulary (small table in host USM), run as a
//      sequence of decode steps of 1..8 tokens and compared with the whole-sequence reference
//      (zero conv state and eos context at the start, as HF prefill);
// plus decode timings (the table gather reads host memory over PCIe).
//
//   test_ple [iters]
#include "crocinfer/ple.h"

#include "ref_util.h"

#include <cstdlib>

namespace {

using ref::r;
constexpr int W = 8192, D = crocinfer::kPleDim, NH = crocinfer::kPleHeads, HD = crocinfer::kPleHeadDim;

// HF Qwen4ExpTextNGramEmbedding ids (torch 2.15, transformers qwen4_exp), real config, ctx = eos eos
const int32_t kEos = 248044;
const int32_t kSeqA[] = {11, 22, 33, 44, 55};
const int32_t kSeqB[] = {kEos, 7, kEos, kEos, 9, 10, 248319};
const int32_t kSeqC[] = {5, 6, kEos, 8, 9};
const int64_t kIdsA[5][16] = {
    {9914934, 12222182, 25697930, 33511629, 43645369, 54544310, 69023514, 75818022, 86578273, 94321759, 106966955, 114320395, 128417820, 135795474, 142915504, 155106914},
    {6454038, 19644855, 22927286, 37891542, 42857657, 52298582, 64472416, 78885334, 86546763, 97174469, 107686748, 114067451, 124812415, 131839109, 143171628, 153570875},
    {9354835, 10859972, 29481105, 30953936, 42432972, 54820064, 68245020, 72128912, 85966914, 95622128, 104591002, 114248688, 123793145, 133225191, 141418598, 159407326},
    {6892852, 10700605, 24234793, 34389574, 44547901, 55676963, 61486308, 72784058, 86376442, 95892221, 104440702, 113957561, 129980548, 132509495, 146607248, 153725991},
    {5613055, 16046444, 26262543, 36440663, 46632517, 53321426, 66982832, 73904128, 88092572, 98941249, 101495665, 112350408, 123492341, 134923482, 149530793, 154765085}};
const int64_t kIdsB[7][16] = {
    {1179884, 18354432, 27190838, 30055442, 42552116, 57868728, 64784150, 71135977, 87339278, 94072764, 108971965, 118838105, 126544371, 133134963, 144843055, 159640977},
    {5567144, 12260308, 21489151, 38617350, 48065091, 51109898, 65632245, 73885585, 82633313, 96102998, 105926513, 119006284, 120738351, 137660030, 145320703, 151871119},
    {9035993, 15574605, 24721877, 36031353, 45439703, 54392516, 69117386, 70362734, 82526309, 90080042, 105814682, 118750932, 125314337, 130632427, 149433890, 150082413},
    {1179884, 18354432, 27190838, 30055442, 42552116, 57868728, 64784150, 71135977, 87339278, 94072764, 108971965, 118838105, 126544371, 133134963, 144843055, 159640977},
    {8860739, 10738428, 28043032, 38728625, 41734336, 56285792, 61899612, 75219363, 80654532, 99326330, 104755330, 113036709, 128371330, 137295389, 149363243, 157119392},
    {7668031, 18619814, 25003111, 37291633, 49581001, 54279918, 60064974, 77055757, 85652813, 98551452, 105874627, 114525153, 124962698, 139104624, 149200051, 153197914},
    {5591395, 13179963, 26877761, 36649022, 44561097, 58905880, 69171578, 74436921, 88788942, 96003617, 103073364, 117238902, 122717852, 135160789, 140079450, 155941151}};
const int64_t kIdsC[5][16] = {
    {4616835, 15333894, 26176495, 39516527, 45177433, 56690577, 69769714, 72708383, 86541683, 93859977, 105230173, 112158805, 129023389, 132360036, 140551015, 150200405},
    {5777664, 16508759, 20806045, 39031000, 47257418, 59282828, 67638356, 77894697, 80039803, 92843421, 109882572, 118438611, 122083538, 132735142, 145664382, 159105010},
    {7598620, 12180860, 22541975, 37260509, 40076626, 54963656, 62764783, 73348836, 83251937, 91990763, 103604379, 119275012, 120086504, 131683329, 147805883, 152359208},
    {8360601, 17495531, 21700817, 37561284, 45741221, 50867410, 64528598, 73595320, 87593794, 93574668, 100932316, 116523589, 124937783, 132711714, 147100953, 158721686},
    {5469727, 15484933, 23492847, 34499518, 45506783, 57841116, 60520137, 73863348, 81690795, 92631596, 104081648, 110774438, 121935126, 139481116, 142469540, 154723417}};
// stored in the checkpoint (layers.1.ple.ple_embedding.*)
const uint64_t kCkptMult[3] = {23703573157769ull, 20109073645365ull, 8052911324071ull};
const uint64_t kCkptSizes[16] = {10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
                                 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339};
const uint64_t kCkptOffsets[16] = {0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
                                   80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747};

struct Bufs {
  int32_t *tok, *ctx, *ids, *ctx_next;
  uint16_t *h, *conv, *emb, *kv, *gv, *gvn;
  float* part;
  uint32_t* ctr;
};

}  // namespace

int main(int argc, char** argv) {
  const int iters = argc > 1 ? std::atoi(argv[1]) : 100;
  sycl::queue q = ref::make_queue();
  bool ok = true;

  // 1. parameters
  const crocinfer::PleHashParams real = crocinfer::ple_hash_params(248320, 10000000, 512, 1234, 0, kEos);
  {
    bool good = real.rows == 160003584;
    for (int i = 0; i < 3; ++i) good &= real.mult[i] == kCkptMult[i];
    for (int i = 0; i < 16; ++i) good &= real.mod[i] == kCkptSizes[i] && real.off[i] == kCkptOffsets[i];
    std::printf("hash parameters vs checkpoint: %s (rows %lld)\n", good ? "OK" : "FAIL", static_cast<long long>(real.rows));
    ok &= good;
  }

  Bufs b{};
  b.tok = sycl::malloc_device<int32_t>(64, q);
  b.ctx = sycl::malloc_device<int32_t>(2, q);
  b.ids = sycl::malloc_device<int32_t>(8 * NH, q);
  b.ctx_next = sycl::malloc_device<int32_t>(2, q);
  b.h = sycl::malloc_device<uint16_t>(8 * W, q);
  b.conv = sycl::malloc_device<uint16_t>(crocinfer::kPleConvState * W, q);
  b.emb = sycl::malloc_device<uint16_t>(8 * D, q);
  b.kv = sycl::malloc_device<uint16_t>(8 * (W + D), q);
  b.gv = sycl::malloc_device<uint16_t>(8 * W, q);
  b.gvn = sycl::malloc_device<uint16_t>(8 * W, q);
  b.part = sycl::malloc_device<float>(crocinfer::ple_part_floats(), q);
  b.ctr = sycl::malloc_device<uint32_t>(crocinfer::ple_counter_words(), q);
  q.memset(b.ctr, 0, crocinfer::ple_counter_words() * 4).wait();
  crocinfer::PleState st{b.ctx, b.conv};
  crocinfer::PleScratch sc{b.ids, b.ctx_next, b.emb, b.kv, b.gv, b.gvn, b.part, b.ctr};

  // 2. n-gram ids vs HF
  {
    struct S {
      const int32_t* t;
      int n;
      const int64_t (*ids)[16];
    } seqs[3] = {{kSeqA, 5, kIdsA}, {kSeqB, 7, kIdsB}, {kSeqC, 5, kIdsC}};
    long host_bad = 0, dev_bad = 0;
    for (const S& s : seqs) {
      const int32_t ctx0[2] = {kEos, kEos};
      std::vector<int64_t> hid(static_cast<size_t>(s.n) * NH);
      crocinfer::ple_ngram_ids_host(real, ctx0, s.t, s.n, hid.data());
      for (int t = 0; t < s.n; ++t)
        for (int hh = 0; hh < NH; ++hh) host_bad += hid[t * NH + hh] != s.ids[t][hh];
      // device, in two calls: first `split` tokens, then the rest with the handed-over context
      for (int split : {s.n, 2, 1}) {
        q.memcpy(b.ctx, ctx0, 8);
        crocinfer::PleWeights none{};
        std::vector<int32_t> got;
        for (int start = 0; start < s.n; start += split) {
          const int M = std::min(split, s.n - start);
          q.memcpy(b.tok, s.t + start, M * 4).wait();
          crocinfer::ple_forward(q, M, b.tok, b.h, none, real, st, sc).wait();
          auto ids = ref::from_dev(q, b.ids, static_cast<size_t>(M) * NH);
          got.insert(got.end(), ids.begin(), ids.end());
          q.memcpy(b.ctx, b.ctx_next, 8).wait();
        }
        for (int t = 0; t < s.n; ++t)
          for (int hh = 0; hh < NH; ++hh) dev_bad += got[t * NH + hh] != s.ids[t][hh];
      }
    }
    std::printf("n-gram ids vs HF: host %ld mismatches, device %ld mismatches %s\n", host_bad, dev_bad,
                host_bad == 0 && dev_bad == 0 ? "OK" : "FAIL");
    ok &= host_bad == 0 && dev_bad == 0;
  }

  // 3. full layer, reduced n-gram vocabulary
  const crocinfer::PleHashParams small = crocinfer::ple_hash_params(248320, 1000, 512, 1234, 0, kEos);
  std::mt19937 g(5);
  std::vector<uint8_t> table(static_cast<size_t>(small.rows) * HD);
  for (auto& x : table) {
    do x = static_cast<uint8_t>(g()); while ((x & 0x7F) == 0x7F);
  }
  const float scale = ref::bf(0x3ba8);  // the checkpoint's weight_scale 0.005126953125
  uint8_t* h_table = sycl::malloc_host<uint8_t>(table.size(), q);
  std::memcpy(h_table, table.data(), table.size());
  auto kp = ref::randn_bf16(g, static_cast<size_t>(W) * D, 0.06f);
  auto vp = ref::randn_bf16(g, static_cast<size_t>(D) * D, 0.06f);
  auto nk = ref::randn_bf16(g, W, 0.2f), nq = ref::randn_bf16(g, W, 0.2f), nc = ref::randn_bf16(g, W, 0.2f);
  auto cw = ref::randn_bf16(g, static_cast<size_t>(W) * 4, 0.5f);
  crocinfer::PleWeights wts;
  wts.table = h_table;
  wts.scale = scale;
  wts.key_proj = ref::to_dev(q, kp);
  wts.value_proj = ref::to_dev(q, vp);
  wts.norm_key = ref::to_dev(q, nk);
  wts.norm_query = ref::to_dev(q, nq);
  wts.norm_conv = ref::to_dev(q, nc);
  wts.conv_w = ref::to_dev(q, cw);

  const int T = 40;
  std::vector<int32_t> toks(T);
  for (int t = 0; t < T; ++t) toks[t] = (t % 11 == 6) ? kEos : static_cast<int32_t>(g() % 248320);
  auto h0 = ref::randn_bf16(g, static_cast<size_t>(T) * W, 1.0f);
  // reference over the whole sequence
  std::vector<float> want(static_cast<size_t>(T) * W);
  std::vector<int64_t> rid(static_cast<size_t>(T) * NH);
  {
    const int32_t ctx0[2] = {kEos, kEos};
    crocinfer::ple_ngram_ids_host(small, ctx0, toks.data(), T, rid.data());
    const auto kpf = ref::to_f(kp), vpf = ref::to_f(vp), nkf = ref::to_f(nk), nqf = ref::to_f(nq), ncf = ref::to_f(nc),
               cwf = ref::to_f(cw), hf = ref::to_f(h0);
    std::vector<float> gv(static_cast<size_t>(T) * W), gvn(static_cast<size_t>(T) * W);
    for (int t = 0; t < T; ++t) {
      std::vector<float> emb(D), key(W), val(D), kn(W), qn(W);
      for (int hh = 0; hh < NH; ++hh)
        for (int i = 0; i < HD; ++i)
          emb[hh * HD + i] = r(ref::e4m3(table[static_cast<size_t>(rid[t * NH + hh]) * HD + i]) * scale);
      for (int n = 0; n < W; ++n) {
        double a = 0;
        for (int k = 0; k < D; ++k) a += static_cast<double>(emb[k]) * kpf[static_cast<size_t>(n) * D + k];
        key[n] = r(static_cast<float>(a));
      }
      for (int n = 0; n < D; ++n) {
        double a = 0;
        for (int k = 0; k < D; ++k) a += static_cast<double>(emb[k]) * vpf[static_cast<size_t>(n) * D + k];
        val[n] = r(static_cast<float>(a));
      }
      for (int s = 0; s < 4; ++s) {
        ref::rmsnorm_group(&key[s * D], &nkf[s * D], &kn[s * D], D);
        ref::rmsnorm_group(&hf[static_cast<size_t>(t) * W + s * D], &nqf[s * D], &qn[s * D], D);
        double dot = 0;
        for (int j = 0; j < D; ++j) dot += r(kn[s * D + j] * qn[s * D + j]);
        float gt = r(r(static_cast<float>(dot)) / std::sqrt(2048.0f));
        const float ga = r(std::sqrt(std::max(std::fabs(gt), ref::bf(ref::tobf(1e-6f)))));
        gt = gt > 0 ? ga : (gt < 0 ? -ga : 0.f);
        const float sg = r(ref::sigm(gt));
        for (int j = 0; j < D; ++j) gv[static_cast<size_t>(t) * W + s * D + j] = r(sg * val[j]);
        ref::rmsnorm_group(&gv[static_cast<size_t>(t) * W + s * D], &ncf[s * D], &gvn[static_cast<size_t>(t) * W + s * D], D);
      }
    }
    for (int t = 0; t < T; ++t)
      for (int c = 0; c < W; ++c) {
        double a = 0;
        for (int k = 0; k < 4; ++k) {
          const int src = t - 9 + 3 * k;
          if (src >= 0) a += static_cast<double>(cwf[static_cast<size_t>(c) * 4 + k]) * gvn[static_cast<size_t>(src) * W + c];
        }
        const float cv = r(ref::silu(r(static_cast<float>(a))));
        const size_t i = static_cast<size_t>(t) * W + c;
        want[i] = r(hf[i] + r(gv[i] + cv));
      }
  }
  // device: decode steps of varying size, state carried
  {
    const int32_t ctx0[2] = {kEos, kEos};
    q.memcpy(b.ctx, ctx0, 8);
    q.memset(b.conv, 0, static_cast<size_t>(crocinfer::kPleConvState) * W * 2).wait();
    std::vector<uint16_t> got(static_cast<size_t>(T) * W);
    long id_bad = 0;
    const int steps[] = {8, 1, 3, 5, 8, 2, 7, 6};
    int t0 = 0;
    int32_t hctx[2] = {kEos, kEos};
    long emb_bad = 0;
    for (int M : steps) {
      q.memcpy(b.tok, toks.data() + t0, M * 4);
      q.memcpy(b.h, h0.data() + static_cast<size_t>(t0) * W, static_cast<size_t>(M) * W * 2).wait();
      crocinfer::ple_forward(q, M, b.tok, b.h, wts, small, st, sc).wait();
      {  // the host gather must give the device gather's embedding bit for bit
        std::vector<uint16_t> he(static_cast<size_t>(M) * D);
        crocinfer::ple_gather_host(small, table.data(), scale, hctx, toks.data() + t0, M, he.data());
        auto de = ref::from_dev(q, b.emb, static_cast<size_t>(M) * D);
        for (size_t i = 0; i < he.size(); ++i) emb_bad += he[i] != de[i];
      }
      auto o = ref::from_dev(q, b.h, static_cast<size_t>(M) * W);
      std::copy(o.begin(), o.end(), got.begin() + static_cast<size_t>(t0) * W);
      auto ids = ref::from_dev(q, b.ids, static_cast<size_t>(M) * NH);
      for (int i = 0; i < M * NH; ++i) id_bad += ids[i] != rid[static_cast<size_t>(t0) * NH + i];
      t0 += M;
    }
    ref::Err e;
    for (size_t i = 0; i < got.size(); ++i) e.add(ref::bf(got[i]), want[i]);
    std::printf("PLE layer, %d tokens in steps 8,1,3,5,8,2,7,6 (reduced vocab, real shapes): ids %ld mismatches, "
                "host gather %ld emb mismatches\n", T, id_bad, emb_bad);
    e.print("h + ple(h)");
    const bool good = id_bad == 0 && emb_bad == 0 && e.rel_rms() < 2e-3 && e.max_abs < 0.07;
    std::printf("  %s\n", good ? "OK" : "FAIL");
    ok &= good;
  }
  // prefill: the same sequence in two batched calls (17 + 23 tokens), state carried
  const int PM = 1024;  // rows of the prefill buffers (timing size)
  uint16_t* kv_kn = sycl::malloc_device<uint16_t>(static_cast<size_t>(D) * (W + D), q);
  crocinfer::ple_kv_kn(q, wts, kv_kn).wait();
  crocinfer::PleScratch psc = sc;
  psc.emb = sycl::malloc_device<uint16_t>(static_cast<size_t>(PM) * D, q);
  psc.kv = sycl::malloc_device<uint16_t>(static_cast<size_t>(PM) * (W + D), q);
  psc.gv = sycl::malloc_device<uint16_t>(static_cast<size_t>(PM) * W, q);
  psc.gvn = sycl::malloc_device<uint16_t>(static_cast<size_t>(PM) * W, q);
  uint16_t* ph = sycl::malloc_device<uint16_t>(static_cast<size_t>(PM) * W, q);
  {
    q.memset(b.conv, 0, static_cast<size_t>(crocinfer::kPleConvState) * W * 2).wait();
    std::vector<uint16_t> emb(static_cast<size_t>(T) * D);
    int32_t hctx[2] = {kEos, kEos};
    crocinfer::ple_gather_host(small, table.data(), scale, hctx, toks.data(), T, emb.data());
    std::vector<uint16_t> got(static_cast<size_t>(T) * W);
    std::string why;
    int t0 = 0;
    for (int M : {17, 23}) {
      q.memcpy(psc.emb, emb.data() + static_cast<size_t>(t0) * D, static_cast<size_t>(M) * D * 2);
      q.memcpy(ph, h0.data() + static_cast<size_t>(t0) * W, static_cast<size_t>(M) * W * 2).wait();
      if (why.empty()) why = crocinfer::ple_prefill_check(M, kv_kn, psc);
      crocinfer::ple_apply_prefill(q, M, ph, wts, kv_kn, st, psc).wait();
      auto o = ref::from_dev(q, ph, static_cast<size_t>(M) * W);
      std::copy(o.begin(), o.end(), got.begin() + static_cast<size_t>(t0) * W);
      t0 += M;
    }
    ref::Err e;
    for (size_t i = 0; i < got.size(); ++i) e.add(ref::bf(got[i]), want[i]);
    std::printf("PLE prefill, %d tokens in calls of 17 and 23: check %s\n", T, why.empty() ? "ok" : why.c_str());
    e.print("h + ple(h)");
    const bool good = why.empty() && e.rel_rms() < 2e-3 && e.max_abs < 0.07;
    std::printf("  %s\n", good ? "OK" : "FAIL");
    ok &= good;
  }
  {
    std::vector<uint16_t> rnd(static_cast<size_t>(PM) * W);
    for (auto& x : rnd) x = ref::tobf(0.5f * std::sin(0.001f * static_cast<float>(&x - rnd.data())));
    q.memcpy(ph, rnd.data(), rnd.size() * 2);
    q.memcpy(psc.emb, rnd.data(), static_cast<size_t>(PM) * D * 2).wait();
    auto tp = ref::time_it(q, iters, [&](std::vector<sycl::event>& e) {
      crocinfer::ple_apply_prefill(q, PM, ph, wts, kv_kn, st, psc, 1e-6f, &e);
    });
    auto ts = ref::time_it(q, std::max(1, iters / 10), [&](std::vector<sycl::event>& e) {
      for (int m0 = 0; m0 < PM; m0 += 8) {
        crocinfer::PleScratch s8 = sc;
        crocinfer::ple_apply(q, 8, ph + static_cast<size_t>(m0) * W, wts, st, s8, false, 1e-6f, &e);
      }
    });
    std::printf("M=%d prefill: key|value GEMM %.1f + gate/norms %.1f + conv %.1f + state %.1f = %.1f us; "
                "8-row slices %.1f us\n", PM, tp.per_kernel[0], tp.per_kernel[1], tp.per_kernel[2], tp.per_kernel[3],
                tp.kernels_us, ts.kernels_us);
  }
  for (int M : {1, 2, 4, 8}) {
    auto t = ref::time_it(q, iters, [&](std::vector<sycl::event>& e) {
      crocinfer::ple_forward(q, M, b.tok, b.h, wts, small, st, sc, 1e-6f, &e);
    });
    std::printf("M=%d time: hash+gather(host) %.1f + key|value proj %.1f + gate/norms %.1f + conv %.1f = %.1f us (span %.1f)\n",
                M, t.per_kernel[0], t.per_kernel[1], t.per_kernel[2], t.per_kernel[3], t.kernels_us, t.span_us);
  }
  std::printf("%s\n", ok ? "ALL OK" : "SOME FAILED");
  return ok ? 0 : 1;
}

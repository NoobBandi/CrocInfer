// SPDX-License-Identifier: Apache-2.0
// Layer kernels against the HF oracle dumps (ref/oracle, ref/dumps/<prompt>) with the real BF16
// weights of the checkpoint:
//   - hyper-connections of all 40 layers (attn_hc / mlp_hc normed, mixed_input, injection weights,
//     both combines) and the final mixer, for every dumped forward (prefill, decode1, decode2, decode64);
//   - PLE (layer 1): n-gram ids, the dequantised embedding (gathered on the host from the shards),
//     gated value and output for prefill -> decode1 -> decode2 with the state carried;
//   - layer 3 attention (both ranks) and QSA indexer: q/k/v and index_qk projections are computed on
//     the CPU from the dumped mixer input (they are not in this kernel set); checked are q_rope,
//     k_rope, the caches, the gated attention output, indexer q, raw keys, block scores and the
//     selection (everything below 2048 tokens).
// Paths come from the environment: CROCINFER_DUMPS = one prompt directory, CROCINFER_MODEL = checkpoint dir.
//
//   CROCINFER_DOCKER_ARGS="-v $MODEL:/model:ro -v $DUMPS:/dumps:ro" \
//     scripts/run.sh "CROCINFER_MODEL=/model CROCINFER_DUMPS=/dumps/en ./build/test_oracle_layers"
#include "crocinfer/attention.h"
#include "crocinfer/hyper_connection.h"
#include "crocinfer/ple.h"
#include "crocinfer/qsa.h"

#include "oracle_io.h"
#include "ref_util.h"

#include <cstdlib>
#include <map>
#include <numeric>
#include <string>

namespace {

using oracle::Array;
using ref::r;
constexpr int W = crocinfer::kHcWidth, H = crocinfer::kHcHidden;
const std::string kPre = "model.language_model.";

std::string g_dumps;
oracle::Checkpoint* g_ck = nullptr;

Array npy(const std::string& step, const std::string& name) { return oracle::load_npy(g_dumps + "/" + step + "/" + name + ".npy"); }
bool has(const std::string& step, const std::string& name) { return oracle::exists(g_dumps + "/" + step + "/" + name + ".npy"); }
std::vector<uint16_t> bf16_of(const Array& a) {
  if (a.dtype != "<u2" && a.dtype != "<i2") throw std::runtime_error("not bf16: " + a.dtype);
  std::vector<uint16_t> v(static_cast<size_t>(a.numel()));
  std::memcpy(v.data(), a.data.data(), v.size() * 2);
  return v;
}

// y[L, N] = bf16(x[L, K] @ W[N, K]^T), fp32 accumulation (like the CPU bf16 GEMM of the oracle)
std::vector<uint16_t> cpu_linear(const std::vector<uint16_t>& x, int L, int K, const std::vector<uint16_t>& w, int N) {
  std::vector<float> xf = ref::to_f(x), wf = ref::to_f(w);
  std::vector<uint16_t> y(static_cast<size_t>(L) * N);
  for (int l = 0; l < L; ++l)
    for (int n = 0; n < N; ++n) {
      const float* a = &xf[static_cast<size_t>(l) * K];
      const float* b = &wf[static_cast<size_t>(n) * K];
      float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
      for (int k = 0; k < K; k += 4) {
        s0 += a[k] * b[k];
        s1 += a[k + 1] * b[k + 1];
        s2 += a[k + 2] * b[k + 2];
        s3 += a[k + 3] * b[k + 3];
      }
      y[static_cast<size_t>(l) * N + n] = ref::tobf((s0 + s1) + (s2 + s3));
    }
  return y;
}

struct Tally {
  std::map<std::string, ref::Err> e;
  void add_bf16(const std::string& k, const std::vector<uint16_t>& got, const std::vector<uint16_t>& want) {
    auto& er = e[k];
    for (size_t i = 0; i < got.size(); ++i) er.add(ref::bf(got[i]), ref::bf(want[i]));
  }
  void print() {
    for (auto& [k, v] : e) v.print(k.c_str());
  }
};

struct Steps {
  std::vector<std::string> names;
  std::map<std::string, std::vector<int32_t>> pos, tok;
};

}  // namespace

int main() {
  const char* dumps = std::getenv("CROCINFER_DUMPS");
  const char* model = std::getenv("CROCINFER_MODEL");
  if (!dumps || !model) {
    std::printf("set CROCINFER_DUMPS (a prompt directory of the oracle dumps) and CROCINFER_MODEL (checkpoint dir); skipped\n");
    return 0;
  }
  g_dumps = dumps;
  oracle::Checkpoint ck(model);
  g_ck = &ck;
  sycl::queue q = ref::make_queue();

  // steps: prefill = positions 0..L-1; decode s = token gen[s-1] at L+s-1
  const auto in_ids = oracle::to_i64(oracle::load_npy(g_dumps + "/input_ids.npy"));
  const auto gen = oracle::exists(g_dumps + "/generated_ids.npy") ? oracle::to_i64(oracle::load_npy(g_dumps + "/generated_ids.npy"))
                                                                  : std::vector<int64_t>{};
  const int L = static_cast<int>(in_ids.size());
  Steps st;
  for (const std::string s : {"prefill", "decode1", "decode2", "decode64"}) {
    if (!has(s, "L00.attn_hc.normed")) continue;
    st.names.push_back(s);
    if (s == "prefill") {
      for (int i = 0; i < L; ++i) {
        st.pos[s].push_back(i);
        st.tok[s].push_back(static_cast<int32_t>(in_ids[i]));
      }
    } else {
      const int k = std::stoi(s.substr(6));
      st.pos[s].push_back(L + k - 1);
      st.tok[s].push_back(static_cast<int32_t>(gen.at(k - 1)));
    }
  }
  std::printf("dumps %s: %d prompt tokens, steps:", dumps, L);
  for (auto& s : st.names) std::printf(" %s", s.c_str());
  std::printf("\n");

  // ---- A. hyper-connections ------------------------------------------------------------------
  {
    crocinfer::HcScratch hs;
    hs.normed = sycl::malloc_device<uint16_t>(8 * W, q);
    hs.act = sycl::malloc_device<uint16_t>(8 * 256, q);
    hs.part = sycl::malloc_device<float>(crocinfer::hc_part_floats(), q);
    hs.counters = sycl::malloc_device<uint32_t>(crocinfer::hc_counter_words(), q);
    q.memset(hs.counters, 0, crocinfer::hc_counter_words() * 4).wait();
    uint16_t *d_nw = sycl::malloc_device<uint16_t>(W, q), *d_dn = sycl::malloc_device<uint16_t>(256 * W, q),
             *d_up = sycl::malloc_device<uint16_t>(256 * W, q), *d_ij = sycl::malloc_device<uint16_t>(4 * W, q);
    uint16_t *d_x = sycl::malloc_device<uint16_t>(8 * W, q), *d_y = sycl::malloc_device<uint16_t>(8 * H, q),
             *d_mixed = sycl::malloc_device<uint16_t>(8 * H, q), *d_out = sycl::malloc_device<uint16_t>(8 * W, q);
    float* d_inj = sycl::malloc_device<float>(32, q);
    Tally t;
    // runs one GatedResidual (+ the combine with the dumped mixer output) over the rows of a step
    auto run_hc = [&](const std::string& wname, bool inject, const std::vector<uint16_t>& x, int rows,
                      const std::string& tag, const std::vector<uint16_t>* normed_want, const std::vector<uint16_t>& mixed_want,
                      const std::vector<uint16_t>* inj_want, const std::vector<uint16_t>* mixer_out,
                      const std::vector<uint16_t>* comb_want) {
      q.memcpy(d_nw, ck.bf16(wname + ".hc_norm.weight").data(), W * 2);
      q.memcpy(d_dn, ck.bf16(wname + ".input_mix_weight_down.weight").data(), 256 * W * 2);
      q.memcpy(d_up, ck.bf16(wname + ".input_mix_weight_up.weight").data(), 256 * W * 2);
      if (inject) q.memcpy(d_ij, ck.bf16(wname + ".block_inject_weight.weight").data(), 4 * W * 2);
      q.wait();
      crocinfer::HcWeights w{d_nw, d_dn, d_up, inject ? d_ij : nullptr};
      for (int r0 = 0; r0 < rows; r0 += 8) {
        const int M = std::min(8, rows - r0);
        q.memcpy(d_x, x.data() + static_cast<size_t>(r0) * W, static_cast<size_t>(M) * W * 2).wait();
        crocinfer::hc_forward(q, M, w, d_x, hs, d_mixed, d_inj).wait();
        auto sub = [&](const std::vector<uint16_t>& v, int n) {
          return std::vector<uint16_t>(v.begin() + static_cast<size_t>(r0) * n, v.begin() + static_cast<size_t>(r0 + M) * n);
        };
        if (normed_want) t.add_bf16(tag + " normed", ref::from_dev(q, hs.normed, static_cast<size_t>(M) * W), sub(*normed_want, W));
        t.add_bf16(tag + " mixed", ref::from_dev(q, d_mixed, static_cast<size_t>(M) * H), sub(mixed_want, H));
        if (inject) {
          auto gi = ref::from_dev(q, d_inj, static_cast<size_t>(M) * 4);
          std::vector<uint16_t> g16(gi.size());
          for (size_t i = 0; i < gi.size(); ++i) g16[i] = ref::tobf(gi[i]);
          t.add_bf16(tag + " inj", g16, sub(*inj_want, 4));
          // combine with the dumped injection and mixer output
          std::vector<float> injw(static_cast<size_t>(M) * 4);
          for (int i = 0; i < M * 4; ++i) injw[i] = ref::bf((*inj_want)[static_cast<size_t>(r0) * 4 + i]);
          q.memcpy(d_inj, injw.data(), injw.size() * 4);
          q.memcpy(d_y, mixer_out->data() + static_cast<size_t>(r0) * H, static_cast<size_t>(M) * H * 2).wait();
          crocinfer::hc_combine(q, M, d_x, d_y, d_inj, d_out).wait();
          t.add_bf16(tag + " combine", ref::from_dev(q, d_out, static_cast<size_t>(M) * W), sub(*comb_want, W));
        }
      }
    };
    for (const auto& s : st.names) {
      const int rows = static_cast<int>(st.pos[s].size());
      std::vector<uint16_t> x = bf16_of(npy(s, "L00.layer_in"));
      for (int i = 0; i < 40; ++i) {
        char ln[8];
        std::snprintf(ln, sizeof ln, "L%02d.", i);
        const std::string P = ln;
        if (i == 1) {  // PLE output joins the stream before attn_hc
          auto po = bf16_of(npy(s, "L01.ple.out"));
          for (size_t k = 0; k < x.size(); ++k) x[k] = ref::tobf(ref::bf(x[k]) + ref::bf(po[k]));
        }
        const std::string lw = kPre + "layers." + std::to_string(i);
        auto an = bf16_of(npy(s, P + "attn_hc.normed")), am = bf16_of(npy(s, P + "attn_hc.mixed_input")),
             ai = bf16_of(npy(s, P + "attn_hc.injection_weights")), mo = bf16_of(npy(s, P + "mixer_out")),
             mi = bf16_of(npy(s, P + "mlp_hc.in"));
        run_hc(lw + ".attn_hyper_connection", true, x, rows, "attn_hc", &an, am, &ai, &mo, &mi);
        auto mn = bf16_of(npy(s, P + "mlp_hc.normed")), mm = bf16_of(npy(s, P + "mlp_hc.mixed_input")),
             mj = bf16_of(npy(s, P + "mlp_hc.injection_weights")), me = bf16_of(npy(s, P + "moe.out")),
             lo = bf16_of(npy(s, P + "layer_out"));
        run_hc(lw + ".mlp_hyper_connection", true, mi, rows, "mlp_hc", &mn, mm, &mj, &me, &lo);
        x = lo;
      }
      auto fh = bf16_of(npy(s, "final.hidden"));
      run_hc(kPre + "hyper_connection_mixer", false, x, rows, "final mixer", nullptr, fh, nullptr, nullptr, nullptr);
    }
    std::printf("A. hyper-connections, 40 layers x %zu forwards (+ final mixer):\n", st.names.size());
    t.print();
  }

  // ---- B. PLE (layer 1) ------------------------------------------------------------------------
  {
    const int32_t eos = 248044;
    const crocinfer::PleHashParams hp = crocinfer::ple_hash_params(248320, 10000000, 512, 1234, 0, eos);
    const std::string pw = kPre + "layers.1.ple.";
    auto scale16 = ck.bf16(pw + "ple_embedding.ngram_embedding.weight_scale");
    const float scale = ref::bf(scale16[0]);
    crocinfer::PleWeights w;
    w.scale = scale;
    w.key_proj = ref::to_dev(q, ck.bf16(pw + "key_proj.weight"));
    w.value_proj = ref::to_dev(q, ck.bf16(pw + "value_proj.weight"));
    w.norm_key = ref::to_dev(q, ck.bf16(pw + "norm_key.weight"));
    w.norm_query = ref::to_dev(q, ck.bf16(pw + "norm_query.weight"));
    w.norm_conv = ref::to_dev(q, ck.bf16(pw + "norm_conv.weight"));
    w.conv_w = ref::to_dev(q, ck.bf16(pw + "conv1d.weight"));
    crocinfer::PleState ps{sycl::malloc_device<int32_t>(2, q), sycl::malloc_device<uint16_t>(9 * W, q)};
    crocinfer::PleScratch sc;
    sc.ids = sycl::malloc_device<int32_t>(8 * 16, q);
    sc.ctx_next = sycl::malloc_device<int32_t>(2, q);
    sc.emb = sycl::malloc_device<uint16_t>(8 * 2048, q);
    sc.kv = sycl::malloc_device<uint16_t>(8 * (W + 2048), q);
    sc.gv = sycl::malloc_device<uint16_t>(8 * W, q);
    sc.gvn = sycl::malloc_device<uint16_t>(8 * W, q);
    sc.part = sycl::malloc_device<float>(crocinfer::ple_part_floats(), q);
    sc.counters = sycl::malloc_device<uint32_t>(crocinfer::ple_counter_words(), q);
    q.memset(sc.counters, 0, crocinfer::ple_counter_words() * 4);
    q.memset(ps.conv, 0, 9 * W * 2);
    const int32_t ctx0[2] = {eos, eos};
    q.memcpy(ps.ctx, ctx0, 8).wait();
    int32_t* d_tok = sycl::malloc_device<int32_t>(8, q);
    uint16_t* d_h = sycl::malloc_device<uint16_t>(8 * W, q);
    long id_bad = 0, emb_bad = 0, id_total = 0;
    Tally t;
    bool chain = true;  // apply needs the state of every earlier token: prefill -> decode1 -> decode2
    for (const auto& s : st.names) {
      const auto& toks = st.tok[s];
      const int rows = static_cast<int>(toks.size());
      if (s == "decode64") chain = false;
      const auto want_ids = oracle::to_i64(npy(s, "L01.ple.ngram_ids"));
      const auto want_emb = bf16_of(npy(s, "L01.ple.embed"));
      const auto want_gv = bf16_of(npy(s, "L01.ple.gated_value"));
      const auto want_out = bf16_of(npy(s, "L01.ple.out"));
      const auto hin = bf16_of(npy(s, "L00.layer_out"));
      if (s == "decode64") {  // context = the two tokens before
        const int32_t c[2] = {static_cast<int32_t>(gen.at(61)), static_cast<int32_t>(gen.at(62))};
        q.memcpy(ps.ctx, c, 8).wait();
      }
      for (int r0 = 0; r0 < rows; r0 += 8) {
        const int M = std::min(8, rows - r0);
        q.memcpy(d_tok, toks.data() + r0, M * 4).wait();
        crocinfer::PleWeights none{};
        crocinfer::ple_forward(q, M, d_tok, d_h, none, hp, ps, sc).wait();  // ids only
        q.memcpy(ps.ctx, sc.ctx_next, 8).wait();
        auto ids = ref::from_dev(q, sc.ids, static_cast<size_t>(M) * 16);
        std::vector<uint16_t> emb(static_cast<size_t>(M) * 2048);
        for (int i = 0; i < M * 16; ++i) {
          const int64_t id = ids[i];
          ++id_total;
          id_bad += id != want_ids[static_cast<size_t>(r0) * 16 + i];
          // host gather: 128 row shards of 1,250,028 rows
          auto row = ck.get(pw + "ple_embedding.ngram_embedding.shard_" + std::to_string(id / 1250028) + ".weight",
                            id % 1250028, id % 1250028 + 1);
          for (int j = 0; j < 128; ++j) {
            const uint16_t e = ref::tobf(ref::e4m3(row.data[j]) * scale);
            emb[static_cast<size_t>(i) * 128 + j] = e;
            emb_bad += e != want_emb[(static_cast<size_t>(r0) * 16 + i) * 128 + j];
          }
        }
        if (!chain) continue;
        q.memcpy(sc.emb, emb.data(), emb.size() * 2);
        q.memcpy(d_h, hin.data() + static_cast<size_t>(r0) * W, static_cast<size_t>(M) * W * 2).wait();
        crocinfer::ple_apply(q, M, d_h, w, ps, sc, false).wait();
        std::vector<uint16_t> want_h(static_cast<size_t>(M) * W),
            wgv(want_gv.begin() + static_cast<size_t>(r0) * W, want_gv.begin() + static_cast<size_t>(r0 + M) * W);
        for (size_t k = 0; k < want_h.size(); ++k)
          want_h[k] = ref::tobf(ref::bf(hin[static_cast<size_t>(r0) * W + k]) + ref::bf(want_out[static_cast<size_t>(r0) * W + k]));
        t.add_bf16("ple gated_value", ref::from_dev(q, sc.gv, static_cast<size_t>(M) * W), wgv);
        t.add_bf16("ple h + out", ref::from_dev(q, d_h, static_cast<size_t>(M) * W), want_h);
      }
    }
    std::printf("B. PLE: n-gram ids %ld / %ld mismatches, dequantised embedding %ld mismatches (host gather)\n", id_bad,
                id_total, emb_bad);
    t.print();
  }

  // ---- C/D. layer 3 attention (both ranks) and QSA indexer ----------------------------------------
  {
    const std::string aw = kPre + "layers.3.self_attn.";
    const auto wq = ck.bf16(aw + "q_proj.weight"), wk = ck.bf16(aw + "k_proj.weight"), wv = ck.bf16(aw + "v_proj.weight"),
               wqk = ck.bf16(aw + "indexer.index_qk_proj.weight");
    uint16_t* d_qn = ref::to_dev(q, ck.bf16(aw + "q_norm.weight"));
    uint16_t* d_kn = ref::to_dev(q, ck.bf16(aw + "k_norm.weight"));
    uint16_t* d_iqn = ref::to_dev(q, ck.bf16(aw + "indexer.q_layernorm.weight"));
    uint16_t* d_ikn = ref::to_dev(q, ck.bf16(aw + "indexer.k_layernorm.weight"));
    const int cap = 4096;
    auto rope = crocinfer::rope_table_bf16(cap);
    uint16_t* d_rope = ref::to_dev(q, rope);
    // dumped RoPE tables vs ours
    long rope_bad = 0;
    for (const auto& s : st.names) {
      auto c = bf16_of(npy(s, "rope.cos")), sn = bf16_of(npy(s, "rope.sin"));
      for (size_t l = 0; l < st.pos[s].size(); ++l)
        for (int i = 0; i < 64; ++i) {
          const int p = st.pos[s][l];
          rope_bad += c[l * 64 + i] != rope[static_cast<size_t>(p) * 64 + i % 32];
          rope_bad += sn[l * 64 + i] != rope[static_cast<size_t>(p) * 64 + 32 + i % 32];
        }
    }
    std::printf("C. RoPE table vs dumped rope.cos/sin: %ld mismatches\n", rope_bad);
    uint16_t *d_kc = sycl::malloc_device<uint16_t>(static_cast<size_t>(cap) * 256, q),
             *d_vc = sycl::malloc_device<uint16_t>(static_cast<size_t>(cap) * 256, q);
    uint16_t *d_qg = sycl::malloc_device<uint16_t>(64 * 4096, q), *d_k = sycl::malloc_device<uint16_t>(64 * 256, q),
             *d_v = sycl::malloc_device<uint16_t>(64 * 256, q), *d_q = sycl::malloc_device<uint16_t>(64 * 2048, q),
             *d_o = sycl::malloc_device<uint16_t>(64 * 2048, q);
    int32_t* d_pos = sycl::malloc_device<int32_t>(64, q);
    float* d_scr = sycl::malloc_device<float>(crocinfer::attn_scratch_floats(64, 8), q);
    uint32_t* d_actr = sycl::malloc_device<uint32_t>(crocinfer::attn_counter_words(64), q);
    q.memset(d_actr, 0, crocinfer::attn_counter_words(64) * 4).wait();
    // indexer state
    uint16_t *d_ikeys = sycl::malloc_device<uint16_t>(static_cast<size_t>(cap) * 128, q),
             *d_pool = sycl::malloc_device<uint16_t>(static_cast<size_t>(cap / 4) * 128, q),
             *d_qk = sycl::malloc_device<uint16_t>(8 * 640, q), *d_iq = sycl::malloc_device<uint16_t>(8 * 512, q);
    float* d_sc = sycl::malloc_device<float>(static_cast<size_t>(8) * (cap / 4), q);
    uint32_t *d_hist = sycl::malloc_device<uint32_t>(crocinfer::qsa_hist_words(), q),
             *d_qctr = sycl::malloc_device<uint32_t>(crocinfer::qsa_counter_words(), q);
    int32_t *d_state = sycl::malloc_device<int32_t>(32, q), *d_sel = sycl::malloc_device<int32_t>(8 * 512, q),
            *d_cnt = sycl::malloc_device<int32_t>(8, q);
    q.memset(d_hist, 0, crocinfer::qsa_hist_words() * 4);
    q.memset(d_qctr, 0, crocinfer::qsa_counter_words() * 4).wait();
    auto qdesc = [&](int M) {
      crocinfer::QsaDesc d;
      d.M = M;
      d.pos = d_pos;
      d.qk = d_qk;
      d.ldqk = 640;
      d.q_norm_w = d_iqn;
      d.k_norm_w = d_ikn;
      d.rope = d_rope;
      d.keys = d_ikeys;
      d.pooled = d_pool;
      d.capacity = cap;
      d.s = {d_iq, d_sc, d_hist, d_state, d_qctr};
      d.sel_blocks = d_sel;
      d.sel_ld = 512;
      d.sel_count = d_cnt;
      d.force_scores = true;
      return d;
    };
    Tally t;
    long sel_bad = 0;
    for (const auto& s : st.names) {
      const auto& pos = st.pos[s];
      const int rows = static_cast<int>(pos.size()), p0 = pos[0];
      const auto x = bf16_of(npy(s, "L03.attn_hc.mixed_input"));
      const auto qg = cpu_linear(x, rows, 2048, wq, 8192), kk = cpu_linear(x, rows, 2048, wk, 512),
                 vv = cpu_linear(x, rows, 2048, wv, 512), qk = cpu_linear(x, rows, 2048, wqk, 640);
      const auto kc = npy(s, "L03.attn.k_cache"), vc = npy(s, "L03.attn.v_cache");  // [2, T, 256]
      const int T = static_cast<int>(kc.shape[1]);
      const auto kcb = bf16_of(kc), vcb = bf16_of(vc), qr = bf16_of(npy(s, "L03.attn.q_rope")),
                 kr = bf16_of(npy(s, "L03.attn.k_rope")), go = bf16_of(npy(s, "L03.attn.gated_out"));
      q.memcpy(d_pos, pos.data(), rows * 4).wait();
      // ---- indexer: rebuild the raw-key / pooled caches by replaying the earlier positions in 8-token
      //      chunks (the engine's incremental path), then run this step in chunks of up to 8
      const auto ikeys = bf16_of(npy(s, "L03.indexer.keys"));  // [T, 128]
      std::vector<int32_t> rp(8);
      for (int c0 = 0; c0 < p0; c0 += 8) {
        const int M = std::min(8, p0 - c0);
        std::vector<uint16_t> rq(static_cast<size_t>(M) * 640, 0);
        for (int m = 0; m < M; ++m) {
          rp[m] = c0 + m;
          std::memcpy(&rq[static_cast<size_t>(m) * 640 + 512], &ikeys[static_cast<size_t>(c0 + m) * 128], 256);
        }
        q.memcpy(d_pos, rp.data(), M * 4);
        q.memcpy(d_qk, rq.data(), rq.size() * 2).wait();
        crocinfer::qsa_select(q, qdesc(M)).wait();
      }
      const auto iq = bf16_of(npy(s, "L03.indexer.q"));
      const auto bs = npy(s, "L03.indexer.block_scores");
      const auto bsf = oracle::to_float(bs);
      const int maxb = static_cast<int>(bs.shape[1]);
      for (int r0 = 0; r0 < rows; r0 += 8) {
        const int M = std::min(8, rows - r0);
        q.memcpy(d_pos, pos.data() + r0, M * 4);
        q.memcpy(d_qk, qk.data() + static_cast<size_t>(r0) * 640, static_cast<size_t>(M) * 640 * 2).wait();
        crocinfer::qsa_select(q, qdesc(M)).wait();
        t.add_bf16("indexer q", ref::from_dev(q, d_iq, static_cast<size_t>(M) * 512),
                   std::vector<uint16_t>(iq.begin() + static_cast<size_t>(r0) * 512, iq.begin() + static_cast<size_t>(r0 + M) * 512));
        auto gs = ref::from_dev(q, d_sc, static_cast<size_t>(M) * (cap / 4));
        auto cnt = ref::from_dev(q, d_cnt, M);
        auto sel = ref::from_dev(q, d_sel, static_cast<size_t>(M) * 512);
        for (int m = 0; m < M; ++m) {
          const int nb = (pos[r0 + m] + 1) / 4;
          auto& e = t.e["indexer block scores"];
          for (int b = 0; b < nb && b < maxb; ++b) e.add(gs[static_cast<size_t>(m) * (cap / 4) + b], bsf[static_cast<size_t>(r0 + m) * maxb + b]);
          sel_bad += cnt[m] != nb;
          for (int b = 0; b < nb; ++b) sel_bad += sel[static_cast<size_t>(m) * 512 + b] != b;
        }
      }
      auto gk = ref::from_dev(q, d_ikeys, static_cast<size_t>(pos.back() + 1) * 128);
      t.add_bf16("indexer raw keys", gk, std::vector<uint16_t>(ikeys.begin(), ikeys.begin() + static_cast<size_t>(pos.back() + 1) * 128));
      // ---- attention per rank, with the QSA selection of the last chunk only for decode steps
      q.memcpy(d_pos, pos.data(), rows * 4).wait();
      for (int rk = 0; rk < 2; ++rk) {
        // caches before the step from the dump; this step's rows are written by attn_prep
        q.memcpy(d_kc, kcb.data() + static_cast<size_t>(rk) * T * 256, static_cast<size_t>(p0) * 512);
        q.memcpy(d_vc, vcb.data() + static_cast<size_t>(rk) * T * 256, static_cast<size_t>(p0) * 512);
        std::vector<uint16_t> qgr(static_cast<size_t>(rows) * 4096), kr16(static_cast<size_t>(rows) * 256), vr16(kr16.size());
        for (int l = 0; l < rows; ++l) {
          std::memcpy(&qgr[static_cast<size_t>(l) * 4096], &qg[static_cast<size_t>(l) * 8192 + rk * 4096], 8192);
          std::memcpy(&kr16[static_cast<size_t>(l) * 256], &kk[static_cast<size_t>(l) * 512 + rk * 256], 512);
          std::memcpy(&vr16[static_cast<size_t>(l) * 256], &vv[static_cast<size_t>(l) * 512 + rk * 256], 512);
        }
        q.memcpy(d_qg, qgr.data(), qgr.size() * 2);
        q.memcpy(d_k, kr16.data(), kr16.size() * 2);
        q.memcpy(d_v, vr16.data(), vr16.size() * 2).wait();
        crocinfer::AttnPrepDesc pd;
        pd.M = rows;
        pd.pos = d_pos;
        pd.qg = d_qg;
        pd.ldqg = 4096;
        pd.k = d_k;
        pd.ldk = 256;
        pd.v = d_v;
        pd.ldv = 256;
        pd.q_norm_w = d_qn;
        pd.k_norm_w = d_kn;
        pd.rope = d_rope;
        pd.q_out = d_q;
        pd.k_cache = d_kc;
        pd.v_cache = d_vc;
        crocinfer::attn_prep(q, pd).wait();
        crocinfer::AttnDesc ad;
        ad.M = rows;
        ad.pos = d_pos;
        ad.q = d_q;
        ad.gate = d_qg + 256;
        ad.ldg = 4096;
        ad.k_cache = d_kc;
        ad.v_cache = d_vc;
        crocinfer::AttnSelection sel{d_sel, d_cnt, 512};
        ad.sel = rows == 1 ? &sel : nullptr;  // decode: through the (all-selecting) QSA output
        ad.out = d_o;
        ad.parts = 8;
        ad.scratch = d_scr;
        ad.counters = d_actr;
        crocinfer::attention(q, ad).wait();
        // q_rope [16, L, 256]: heads 8rk..8rk+7
        auto gq = ref::from_dev(q, d_q, static_cast<size_t>(rows) * 2048);
        std::vector<uint16_t> wqv(gq.size());
        for (int l = 0; l < rows; ++l)
          for (int hh = 0; hh < 8; ++hh)
            std::memcpy(&wqv[(static_cast<size_t>(l) * 8 + hh) * 256], &qr[(static_cast<size_t>(rk * 8 + hh) * rows + l) * 256], 512);
        t.add_bf16("attn q_rope", gq, wqv);
        auto gkc = ref::from_dev(q, d_kc, static_cast<size_t>(T) * 256), gvc = ref::from_dev(q, d_vc, static_cast<size_t>(T) * 256);
        std::vector<uint16_t> gkn, wkn, gvn, wvn;
        for (int l = 0; l < rows; ++l) {
          const size_t pr = static_cast<size_t>(pos[l]) * 256;
          gkn.insert(gkn.end(), gkc.begin() + pr, gkc.begin() + pr + 256);
          wkn.insert(wkn.end(), kr.begin() + (static_cast<size_t>(rk) * rows + l) * 256, kr.begin() + (static_cast<size_t>(rk) * rows + l + 1) * 256);
          gvn.insert(gvn.end(), gvc.begin() + pr, gvc.begin() + pr + 256);
          wvn.insert(wvn.end(), vcb.begin() + static_cast<size_t>(rk) * T * 256 + pr, vcb.begin() + static_cast<size_t>(rk) * T * 256 + pr + 256);
        }
        t.add_bf16("attn k_rope (cache row)", gkn, wkn);
        t.add_bf16("attn v cache row", gvn, wvn);
        auto gout = ref::from_dev(q, d_o, static_cast<size_t>(rows) * 2048);
        std::vector<uint16_t> wo(gout.size());
        for (int l = 0; l < rows; ++l) std::memcpy(&wo[static_cast<size_t>(l) * 2048], &go[static_cast<size_t>(l) * 4096 + rk * 2048], 4096);
        t.add_bf16("attn gated_out", gout, wo);
        // host attention from the dumped q_rope / caches and the CPU gate, two models: fp32
        // probabilities, and probabilities rounded to bf16 before P V with an fp32 sum (what torch's
        // CPU flash attention does for bf16; it fits the oracle ~10x better, see the >1ulp counts)
        {
          auto& ed = t.e["attn diag: fp32-softmax model vs device"];
          auto& eo = t.e["attn diag: fp32-softmax model vs oracle"];
          for (int l = 0; l < rows; ++l)
            for (int hh = 0; hh < 8; ++hh) {
              const uint16_t* qq = &qr[(static_cast<size_t>(rk * 8 + hh) * rows + l) * 256];
              std::vector<double> sc(pos[l] + 1);
              double mx = -1e300;
              for (int k2 = 0; k2 <= pos[l]; ++k2) {
                double a = 0;
                for (int d = 0; d < 256; ++d)
                  a += static_cast<double>(ref::bf(qq[d])) * ref::bf(kcb[(static_cast<size_t>(rk) * T + k2) * 256 + d]);
                sc[k2] = a / 16;
                mx = std::max(mx, sc[k2]);
              }
              double lsum = 0;
              for (auto& v : sc) lsum += (v = std::exp(v - mx));
              std::vector<double> pb(sc.size());  // hypothesis: P rounded to bf16 before P @ V
              for (size_t k2 = 0; k2 < sc.size(); ++k2) pb[k2] = r(static_cast<float>(sc[k2]));
              for (int d = 0; d < 256; ++d) {
                double o = 0, ob = 0;
                for (int k2 = 0; k2 <= pos[l]; ++k2) {
                  o += sc[k2] * ref::bf(vcb[(static_cast<size_t>(rk) * T + k2) * 256 + d]);
                  ob += pb[k2] * ref::bf(vcb[(static_cast<size_t>(rk) * T + k2) * 256 + d]);
                }
                const float gt = ref::bf(qg[static_cast<size_t>(l) * 8192 + rk * 4096 + hh * 512 + 256 + d]);
                const float ex = r(r(static_cast<float>(o / lsum)) * r(ref::sigm(gt)));
                const size_t i = static_cast<size_t>(l) * 2048 + hh * 256 + d;
                ed.add(ref::bf(gout[i]), ex);
                eo.add(ref::bf(wo[i]), ex);
                const float exb = r(r(static_cast<float>(ob / lsum)) * r(ref::sigm(gt)));
                t.e["attn diag: bf16-P model vs oracle"].add(ref::bf(wo[i]), exb);
              }
            }
        }
      }
    }
    std::printf("D. layer 3 attention (2 ranks) and indexer; selection mismatches %ld (q/k/v, index_qk from a CPU GEMV)\n",
                sel_bad);
    t.print();
  }
  return 0;
}

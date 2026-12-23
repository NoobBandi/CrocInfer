// SPDX-License-Identifier: Apache-2.0
// Tensor-parallel pack plan for Qwen4-35B-A3B (Qwen4Exp text model + MTP): which source tensors go
// into which pack file, under which name, split and layout. The rules are documented in docs/PACK.md;
// tests/pack_check.py re-implements them independently in numpy and compares the bytes.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "io/json.h"
#include "io/pack_format.h"
#include "io/safetensors.h"

namespace crocinfer::pack {

// Text-model dimensions read from config.json (text_config).
struct ModelDims {
  int hidden = 0, hc_count = 0, hc_lowrank = 0, layers = 0, vocab = 0;
  int heads = 0, kv_heads = 0, head_dim = 0;
  int lin_k_heads = 0, lin_v_heads = 0, lin_k_dim = 0, lin_v_dim = 0, conv_k = 0;
  int experts = 0, moe_inter = 0, shared_inter = 0;
  int block = 128;  // FP8 weight block (quantization_config.weight_block_size)
  std::vector<std::string> layer_types;      // per layer: "linear_attention" / "full_attention"
  std::vector<std::string> mtp_layer_types;  // per MTP layer
  std::vector<int> ple_layers;               // layers that carry a ple.* block (from the checkpoint)
};

ModelDims read_dims(const json::Value& config, const io::SafetensorsModel& model);

struct PlanEntry {
  std::string name;  // pack name
  io::DType dtype = io::DType::Unknown;
  Layout layout = Layout::RowMajor;
  Split split = Split::Replicated;
  std::vector<int64_t> shape;
  uint64_t nbytes = 0;
  std::vector<std::string> sources;  // source tensors read
  // Exactly one of the two producers is set:
  std::vector<std::pair<const uint8_t*, size_t>> spans;  // bytes copied verbatim, concatenated
  std::function<void(uint8_t* dst)> fill;                // writes nbytes into dst
  std::string category;  // for the summary table
};

// Packing options. dense_fp8: every BF16 KN projection that passes the filters below is stored as
// FP8 e4m3 KN (same name) plus `<name>_scale`, fp32 [N] per-output-column scales (layout
// kn_col_scale, w = fp8 * scale), the layout gemv_small reads with Desc::scale_per_col. Scales are
// amax over the rank's K slice / 448 (clamped at 1e-12), the weight w / scale clamped to +-448
// and rounded to nearest even -- the vLLM plugin's dense_fp8.py conversion.
//
// experts_mxfp4: the routed experts (FP8 with 128x128 block scales in the checkpoint) are
// requantized to MXFP4 (io/mxfp4.h) as experts.w1 / w1_scale / w2 / w2_scale in place of
// experts.w13 / s13 / w2 / s2 -- about half the bytes, read by moe_mxfp4 with swiglu.
struct PlanOptions {
  bool experts_mxfp4 = false;
  bool dense_fp8 = false;
  int64_t dense_fp8_min_numel = 0;  // per-rank K * N below this stays BF16
  // Pack names (regex, searched) that stay BF16: the MoE router and the shared-expert gate (routing
  // precision), MTP (the plugin's quality measurement kept it BF16).
  std::string dense_fp8_skip = R"((^|\.)mlp\.gate\.weight$|shared_expert_gate\.weight$|^mtp\.)";
};

// Shapes gemv_small runs with per-column scales (gemv_small::check / choose, XMX path): N >= 64,
// N % 16 == 0, K % 32 == 0. Skinnier projections stay BF16 (gemv_kn).
inline bool dense_fp8_shape_ok(int64_t K, int64_t N) { return N >= 64 && N % 16 == 0 && K % 32 == 0; }

// rank in [0, world) for a device file, kHostRank for the host file. The plan splits for any world
// that divides the head / expert / vocabulary counts; the engines run world 2, and Qwen4 also world 1.
std::vector<PlanEntry> build_plan(const io::SafetensorsModel& model, const ModelDims& dims, int rank, int world,
                                  int threads, const PlanOptions& opt = {});

// Source tensors no plan consumes on purpose (vision tower).
bool ignored_source(const std::string& name);

}  // namespace crocinfer::pack

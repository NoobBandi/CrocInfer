// SPDX-License-Identifier: Apache-2.0
// Tensor-parallel pack plan for NemoChonk-Nano-95B-A7B-Preview (Mistral 5 Nano text model + MTP),
// written by crocinfer-pack when the model directory holds params.json (docs/NANO_ARCH.md, docs/PACK.md).
//
// Names are per block (b<block>.<what>, blocks as in docs/NANO_ARCH.md section 1) and mtp.<what>.
// Layouts:
//   BF16 projections        KN [K, N] (gemv_kn), several sources concatenated along N where they
//                           read the same input;
//   MXFP8 projections       (the checkpoint's BF16 + qscale_weight, quantized exactly as vLLM does:
//                           e4m3_rne(clamp(w / scale, +-448)), docs/NANO_ARCH.md 2.2) as
//                           <name> F8_E4M3 [N, K] row major + <name>_scale U8 [N, K/32] E8M0;
//   MXFP4 experts           as the checkpoint, stacked over the experts: w1 [E, I_r, K/2] + scale
//                           [E, I_r, K/32], w2 [E, K, I_r/2] + scale [E, K, I_r/32] (I_r = this
//                           rank's 2048 of the 4096 expert hidden features);
//   everything else         RowMajor in the source shape.
// Split at TP = 2:
//   GDP: heads (24 -> 12): q | k | v | gate | decay | beta rows of the rank's heads, conv taps,
//        A_log, dt_bias, o_norm; wo by input;
//   sparse MQA: query heads (16 -> 8) for wq and wo (by input); the KV head and the indexer are
//        replicated;
//   MoE: expert hidden split (w1 rows, w2 input columns), shared expert likewise, latent up_proj by
//        input (K halves of the normed latent, so its partial joins the shared expert's in one
//        all-reduce); router, latent down_proj and norms replicated;
//   dense FFN: hidden split; mtp_linear by input (rank 0 the embedding half, rank 1 the hidden half);
//   lm_head (output) by vocabulary rows; tok_embeddings in the host file.
#pragma once

#include <vector>

#include "io/json.h"
#include "io/safetensors.h"
#include "tools/pack_plan.h"

namespace crocinfer::pack {

struct NanoBlock {
  bool gdp = false;  // else sparse MQA
  char ffn = '.';    // '-' dense, 'E' MoE, '.' none
  int mixer_sub = 0, ffn_sub = -1;
};

std::vector<NanoBlock> nano_blocks(const json::Value& params);

std::vector<PlanEntry> build_nano_plan(const io::SafetensorsModel& model, const json::Value& params, int rank, int world,
                                       int threads);

bool nano_ignored_source(const std::string& name);  // vision tower (not packed yet)

}  // namespace crocinfer::pack

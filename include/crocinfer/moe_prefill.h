// SPDX-License-Identifier: Apache-2.0
// Prefill-sized block-FP8 MoE for one rank (hundreds of tokens per call): the same weights, routing
// and output as moe_decode, but the (token, slot) rows are grouped by expert so every expert's
// weights are read once per call instead of once per 8 tokens.
//   plan    : per expert, its rows in (token, slot) order and the 16-row tiles they fill; written on
//             the device (fixed launch sizes, no host synchronisation)
//   gather  : x rows in grouped order -> fp16, in the K order of the weight decode
//   gate_up : per tile, x @ W13[e] on DPAS (fp16 x fp16, fp32 accumulate; e4m3 decoded exactly), the
//             128 x 128 block scales applied per K block; act = bf16(silu(gate) * up) as moe_decode
//   down    : per tile, act @ W2[e] with its block scales, times the routing weight -> y[row] fp32
//   sum     : out[t] = bf16(sum of y over the slots in order + add[t] * add_scale[t])
// Results match moe_decode up to fp32 summation order before the final bf16 rounding. Deterministic.
//
// Core-layer contract: raw device pointers, shapes and a sycl::queue; no allocation inside.
#pragma once

#include <sycl/sycl.hpp>

#include <vector>

#include <cstddef>
#include <cstdint>
#include <string>

#include "crocinfer/moe_decode.h"

namespace crocinfer {

// MoeDecodeShape with any M >= 1 (K, N2 / 2 and H multiples of 128, top-k <= 8).
std::string moe_prefill_check(const MoeDecodeShape& s);
size_t moe_prefill_workspace_bytes(const MoeDecodeShape& s);
// MoeDecodeArgs as for moe_decode except: x is bf16 [M][ldx] (no fp8 input), workspace holds
// moe_prefill_workspace_bytes(s) bytes (64-byte aligned).
// ev (optional) receives the launches' events: count, plan, gather, gate_up, down, combine.
sycl::event moe_prefill(sycl::queue& q, const MoeDecodeShape& s, const MoeDecodeArgs& a, int ldx,
                        std::vector<sycl::event>* ev = nullptr);

}  // namespace crocinfer

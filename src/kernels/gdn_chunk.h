// SPDX-License-Identifier: Apache-2.0
// Chunked gated delta rule for prefill (gdn_forward with T > 8 and no per-token states), see
// gdn_chunk.cpp. Private to src/kernels.
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>

#include "crocinfer/gdn.h"

namespace crocinfer::gdn_chunk {

bool usable(const GdnShape& s, const GdnArgs& a);  // T > 8, no per-token states, not disabled
size_t workspace_bytes(const GdnShape& s);           // after the counters (gdn_counter_bytes)
sycl::event forward(sycl::queue& q, const GdnShape& s, const GdnArgs& a, void* ws);

}  // namespace crocinfer::gdn_chunk

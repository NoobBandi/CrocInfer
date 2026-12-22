// SPDX-License-Identifier: Apache-2.0
// Re-implements mistral_common's ImageEncoder (Apache-2.0, Copyright Mistral AI) and the part of
// OpenCV's cv::resize it calls (INTER_CUBIC on float32 images; Apache-2.0, Copyright OpenCV
// contributors); see NOTICE.
//
// Host-side image preprocessing for NemoChonk Nano's vision encoder (Pixtral-style):
//
//   decode    as PIL Image.open + _convert_to_rgb (alpha composited onto white); no EXIF rotation,
//             mistral_common does not apply it
//   size      mistral_image_grid (tokenizer/chat_mistral.h): each side a multiple of 28 px
//   resize    cv2.resize(float32 HWC RGB, (w, h), INTER_CUBIC): a = -0.75, src = (dst + 0.5) * scale
//             - 0.5, edge pixels replicated, horizontal pass then vertical pass, all in float
//   normalize v / 255, - mean, / std in float32 (CLIP mean / std)
//   patchify  rows of (C, 14, 14) in row-major patch order (the patch convolution's weight order),
//             rounded to bf16, padded with zeros to kNanoPatchK columns for the GEMM
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "vision/image_preprocess.h"

namespace crocinfer::vision {

constexpr int kNanoPatch = 14;
constexpr int kNanoPatchIn = 3 * kNanoPatch * kNanoPatch;  // 588
constexpr int kNanoPatchK = 592;                           // rows padded to a multiple of 16

// cv2.resize(in as float32, (out_w, out_h), interpolation=INTER_CUBIC): out is HWC float32 RGB.
void resize_cubic_cv(const Image& in, int out_w, int out_h, std::vector<float>& out);

// The vision encoder input of an image resized to out_w x out_h (multiples of 28):
// patches [gh * gw][kNanoPatchK] bf16 with gh = out_h / 14, gw = out_w / 14. pixels (optional)
// receives the normalized CHW float32 image (mistral_common's ImageEncoding.image).
void mistral_patches(const Image& img, int out_w, int out_h, std::vector<uint16_t>& patches,
                     std::vector<float>* pixels = nullptr);

}  // namespace crocinfer::vision

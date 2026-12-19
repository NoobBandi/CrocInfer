// SPDX-License-Identifier: Apache-2.0
// Re-implements Hugging Face Transformers' Qwen2-VL image preprocessing (Apache-2.0,
// Copyright The HuggingFace Inc. team); see NOTICE.
// Host-side image preprocessing for the Qwen4 vision tower: encoded image bytes in, the tower's input
// (bf16 patch rows + grid_thw) out. It reproduces what the checkpoint's reference pipeline does:
//
//   decode    PIL Image.open + ImageOps.exif_transpose (vLLM's normalize_image) + convert to RGB with
//             transparency composited onto white (transformers' convert_to_rgb, i.e. PIL alpha_composite;
//             vLLM's paste-with-mask gives the same bytes for a white background)
//   resize    Qwen2VLImageProcessor (transformers 5.23, torchvision backend; preprocessor_config.json
//             names it Qwen2VLImageProcessorFast): smart_resize to multiples of patch*merge, then
//             torchvision resize BICUBIC antialias=True on the uint8 CHW tensor, which on CPU runs
//             torch's uint8 kernel (PIL-style separable filter, int16 fixed-point weights, horizontal
//             pass then vertical, uint8 clamp after each)
//   normalize rescale 1/255 and normalize fused into (x - mean/rf) / (std/rf) in float32, rf = 1/255
//   patchify  rows of (C=3, T=2 copies, 16, 16) in 2x2 spatial-merge-block order, bf16 by RNE
//
// Decoding uses stb_image (PNG, JPEG, GIF first frame, BMP). PNG/GIF/BMP decode to the same pixels as
// Pillow; JPEG differs in the last bit here and there (stb's IDCT/upsampling vs libjpeg-turbo).
// WebP and other formats are refused with "unsupported format: <name>".
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace crocinfer::json {
class Value;
}

namespace crocinfer::vision {

// Interleaved RGB8, row-major: rgb[(y * width + x) * 3 + c].
struct Image {
  int width = 0;
  int height = 0;
  std::vector<uint8_t> rgb;
};

// Standard base64 (RFC 4648; the URL-safe '-' '_' are accepted too). ASCII whitespace is skipped, the
// '=' padding is optional; any other character, or a dangling single sextet, is an error.
bool base64_decode(std::string_view in, std::vector<uint8_t>& out);

// data:[<mime>][;param]*[;base64],<payload>. A payload without ;base64 is percent-decoded. mime is
// lower-cased ("" when absent). Returns false with err set when the URL is malformed.
bool parse_data_url(std::string_view url, std::string& mime, std::vector<uint8_t>& bytes, std::string& err);

// "png", "jpeg", "gif", "bmp", "webp", "tiff", "avif", "heic", ... or "unknown" from the magic bytes.
std::string detect_image_format(const uint8_t* data, size_t size);

struct DecodeOptions {
  bool apply_exif_orientation = true;  // EXIF Orientation of JPEG APP1 / PNG eXIf, as PIL exif_transpose
  int64_t max_pixels = int64_t(1) << 27;  // refuse larger images before decoding (decompression bombs)
};

// Decodes PNG / JPEG / GIF (first frame) / BMP to RGB8. False with err set otherwise.
bool decode_image(const uint8_t* data, size_t size, Image& out, std::string& err, const DecodeOptions& opt = {});

// transformers' Qwen2-VL smart_resize: both sides multiples of factor, pixel count in [min, max],
// aspect ratio kept as far as possible. False (err set) for aspect ratios above 200 or empty images.
bool smart_resize(int height, int width, int& out_height, int& out_width, std::string* err = nullptr,
                  int factor = 32, int64_t min_pixels = 65536, int64_t max_pixels = 16777216);

// torch.nn.functional.interpolate(uint8, mode="bicubic", antialias=True, align_corners=False) on CPU,
// bit-exact. Returns the input unchanged when the size is the same.
void resize_bicubic_aa(const Image& in, int out_height, int out_width, Image& out);

struct PreprocessConfig {
  int64_t min_pixels = 65536;     // preprocessor_config size.shortest_edge
  int64_t max_pixels = 16777216;  // size.longest_edge
  int patch_size = 16;
  int merge_size = 2;
  int temporal_patch_size = 2;
  float image_mean[3] = {0.5f, 0.5f, 0.5f};
  float image_std[3] = {0.5f, 0.5f, 0.5f};
  double rescale_factor = 1.0 / 255.0;
};

// Reads the fields above from a parsed preprocessor_config.json (missing keys keep the defaults).
PreprocessConfig config_from_json(const json::Value& v);

struct VisionInput {
  int grid_t = 1, grid_h = 0, grid_w = 0;  // image_grid_thw
  int resized_height = 0, resized_width = 0;
  int patch_dim = 0;               // 3 * temporal_patch_size * patch_size^2 (1536)
  int merge_size = 2;
  std::vector<uint16_t> patches;   // bf16 bits, [num_patches()][patch_dim], HF pixel_values order

  int64_t num_patches() const { return int64_t(grid_t) * grid_h * grid_w; }
  int64_t num_tokens() const { return num_patches() / (int64_t(merge_size) * merge_size); }
};

// Sizes only (no pixels): resized size, grid_thw, patch_dim, so the caller can count LM tokens and size
// buffers before decoding. patches stays empty.
bool plan_image(int height, int width, const PreprocessConfig& cfg, VisionInput& out, std::string& err);

// Resize + normalize + patchify. pixel_values (optional) receives the float32 rows HF returns as
// pixel_values (same layout as patches); resized (optional) the uint8 image after the resize.
bool preprocess_image(const Image& img, const PreprocessConfig& cfg, VisionInput& out, std::string& err,
                      std::vector<float>* pixel_values = nullptr, Image* resized = nullptr);

// The same, writing into caller memory (e.g. pinned host memory for the upload): patches needs
// capacity >= num_patches * patch_dim elements (see plan_image), pixel_values (optional) as many floats.
// meta receives the sizes; meta.patches is left empty.
bool preprocess_image_into(const Image& img, const PreprocessConfig& cfg, VisionInput& meta, uint16_t* patches,
                           size_t capacity, std::string& err, float* pixel_values = nullptr,
                           Image* resized = nullptr);

// decode_image + preprocess_image.
bool preprocess_image_bytes(const uint8_t* data, size_t size, const PreprocessConfig& cfg, VisionInput& out,
                            std::string& err, const DecodeOptions& opt = {});

inline uint16_t float_to_bf16(float f) {  // round to nearest even; inputs here are finite
  uint32_t u;
  __builtin_memcpy(&u, &f, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return uint16_t(u >> 16);
}

}  // namespace crocinfer::vision

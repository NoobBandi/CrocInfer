// SPDX-License-Identifier: Apache-2.0
// NemoChonk Nano vision encoder (Pixtral-style, 30 blocks of width 2048; see include/crocinfer/pixtral.h
// and ref/nano/vision_ref.py) on one card, with its weights streamed from host memory:
//
//   x = ln_pre(patches @ patch_conv)                                            [N, 2048]
//   30 x { x += wo(attn(rope2d(qkv(norm(x))))); x += w2(silu(w1(n)) * w3(n)), n = norm(x) }
//   features = w_out(gelu_tanh(w_in(merge2x2(pre_mm_norm(x)) @ merging_layer)))  [N / 4, 3072]
//
// The 3.3 GB of BF16 weights stay in pinned host memory, transposed to [K][N] at construction (read
// from the checkpoint's consolidated safetensors). encode() copies each matrix into one of four
// 25 MB device slots on a second queue (the copy engine) while the GEMMs run, so the card holds only
// the slots and the activations: the copies of a block overlap the previous block's compute.
//
// Device memory: activations for max_patches rows (~19 KB a row) plus the slots, ~330 MB at the
// largest image (110 x 110 patches). They are carved out of `borrowed` regions when those are large
// enough (buffers the model needs only while a prompt runs; encode() runs before it) and allocated
// otherwise. A borrowed region marked zero_after is zeroed again at the end of every encode().
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace crocinfer::io {
class SafetensorsModel;
class TensorCopies;
}  // namespace crocinfer::io

namespace crocinfer::model {

// The checkpoint's vision tensors read into memory. Reading them takes seconds when they are not in
// the page cache and needs no card, so a caller can start it while the language model loads.
struct NanoVisionWeights {
  std::unique_ptr<io::SafetensorsModel> ckpt;
  std::unique_ptr<io::TensorCopies> copies;
  NanoVisionWeights();
  NanoVisionWeights(NanoVisionWeights&&) noexcept;
  NanoVisionWeights& operator=(NanoVisionWeights&&) noexcept;
  ~NanoVisionWeights();
  static NanoVisionWeights read(const std::string& model_dir);
};

class NanoVision {
 public:
  struct Region {
    void* p = nullptr;
    size_t bytes = 0;
    bool zero_after = false;
  };
  // q: an in-order queue of the card that runs encode(). model_dir: the checkpoint (params.json and
  // the consolidated safetensors). weights: NanoVisionWeights::read(model_dir) done ahead, or empty
  // to read them here.
  NanoVision(sycl::queue& q, const std::string& model_dir, std::vector<Region> borrowed = {}, int max_patches = 12100,
             NanoVisionWeights weights = {});
  ~NanoVision();
  NanoVision(const NanoVision&) = delete;
  NanoVision& operator=(const NanoVision&) = delete;

  // "" when an image of gh x gw patches can be encoded, else why not.
  std::string check(int gh, int gw) const;
  // patches: host [gh * gw][592] bf16 (vision::mistral_patches); out: host [gh * gw / 4][3072] bf16, the
  // embeddings of the image's [IMG] tokens in prompt order. Blocking.
  void encode(const uint16_t* patches, int gh, int gw, uint16_t* out);

  // Checks: called with device copies (on the queue, after a wait) of "embed", "b00.attn", "bNN",
  // "norm", "merged" and "features" during the next encode() calls; cleared with {}.
  using Tap = std::function<void(const std::string& name, const uint16_t* host, int rows, int cols)>;
  void set_tap(Tap t) { tap_ = std::move(t); }

  int max_patches() const { return max_n_; }
  size_t host_bytes() const { return host_bytes_; }
  size_t device_bytes() const { return dev_bytes_; }     // all buffers, borrowed or not
  size_t own_device_bytes() const { return own_bytes_; }  // the part allocated here
  double last_encode_ms() const { return last_ms_; }

 private:
  struct Use {
    size_t off, bytes;
  };
  class Stream;
  void tap(const char* name, const uint16_t* dev, int rows, int cols);

  sycl::queue& q_;
  sycl::queue qc_;  // copies of the weights into the slots
  int max_n_, ld_;
  uint8_t* host_ = nullptr;  // pinned: every streamed matrix, [K][N] bf16, in use order
  size_t host_bytes_ = 0;
  std::vector<Use> uses_;    // the streamed matrices in the order encode() needs them
  uint16_t* norms_ = nullptr;  // device: ln_pre, 30 x (attention_norm, ffn_norm), pre_mm_projector_norm
  float* rope_ = nullptr;      // device: pixtral::rope_table
  uint16_t *x_ = nullptr, *h_ = nullptr, *o_ = nullptr, *big_ = nullptr;
  uint8_t* slots_[4] = {};
  size_t slot_bytes_ = 0;
  std::vector<Region> zero_after_;
  void* own_ = nullptr;
  size_t dev_bytes_ = 0, own_bytes_ = 0;
  uint16_t* in_host_ = nullptr;   // pinned staging: patches in, features out
  uint16_t* out_host_ = nullptr;
  Tap tap_;
  double last_ms_ = 0;
};

}  // namespace crocinfer::model

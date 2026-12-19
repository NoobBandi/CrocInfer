// SPDX-License-Identifier: Apache-2.0
// Qwen4 tokenizer in C++: tiktoken byte-level BPE (tiktoken.model: "base64(token bytes) rank" per
// line), the pre-tokenisation regex of tokenization_qwen4.py (src/tokenizer/pretokenize.h) and the
// 276 special tokens that follow the base vocabulary (named ones from tokenizer_config.json
// added_tokens_decoder, the rest "<|reserved_token_ID|>"). Matches tiktoken token for token
// (tests/tokenizer_check.py).
//
// The same class reads Mistral's tekken.json (from_tekken): the special tokens take ids
// 0 .. num_special - 1 and the BPE vocabulary follows (id = rank + num_special), with the tekken
// pre-tokenisation pattern. Merges compare ids, which order like ranks either way. As in
// mistral_common, ordinary text never produces special tokens.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace crocinfer::tok {

class Tokenizer {
 public:
  // model_dir holds tiktoken.model and tokenizer_config.json, or tekken.json.
  static Tokenizer from_dir(const std::string& model_dir);
  static Tokenizer from_tekken(const std::string& tekken_path);
  enum class Format { Qwen, Tekken };
  Format format() const { return format_; }
  Tokenizer(const std::string& tiktoken_path, const std::string& tokenizer_config_path);

  // tokenize_segment(text, allow_special): special-token strings become their ids only when
  // allow_special is true; otherwise they are ordinary text.
  std::vector<int32_t> encode(std::string_view text, bool allow_special) const;
  void encode(std::string_view text, bool allow_special, std::vector<int32_t>& out) const;
  // Raw bytes of the tokens (special tokens as their text). May be invalid / partial UTF-8.
  std::string decode_bytes(const std::vector<int32_t>& ids) const;
  // decode_bytes + invalid UTF-8 replaced by U+FFFD (Python bytes.decode("utf-8", "replace")).
  std::string decode(const std::vector<int32_t>& ids) const;

  std::string_view token_bytes(int32_t id) const;  // throws on an unknown id
  int32_t special_id(std::string_view s) const;    // -1 when s is not a special token
  bool is_special(int32_t id) const { return (id < base_lo_ || id >= base_lo_ + num_base_) && id >= 0 && id < vocab_size(); }
  int32_t num_base_tokens() const { return num_base_; }
  int32_t first_base_id() const { return base_lo_; }
  int32_t vocab_size() const { return static_cast<int32_t>(offsets_.size()) - 1; }
  int32_t eos_id() const { return eos_; }  // <|im_end|> (tekken: </s>)
  int32_t pad_id() const { return pad_; }  // <|endoftext|> (tekken: <pad>)

 private:
  Tokenizer() = default;
  int32_t lookup(const uint8_t* p, size_t n) const;  // base vocabulary rank, -1 when absent
  void bpe(const uint8_t* p, size_t n, std::vector<int32_t>& out) const;
  void encode_ordinary(std::string_view text, std::vector<int32_t>& out) const;
  void build_index();

  std::string blob_;              // bytes of every token, id order
  std::vector<uint32_t> offsets_; // token id -> [offsets_[id], offsets_[id + 1]) in blob_
  std::vector<int32_t> table_;    // open-addressing hash of the base tokens' bytes -> id
  uint64_t mask_ = 0;
  int32_t num_base_ = 0;
  int32_t base_lo_ = 0;  // id of rank 0
  Format format_ = Format::Qwen;
  int32_t eos_ = -1, pad_ = -1;
  std::unordered_map<std::string, int32_t> special_;
  std::vector<size_t> special_lens_;  // distinct lengths, longest first
};

// Converts bytes to valid UTF-8, replacing every maximal invalid subpart by U+FFFD (same result as
// Python's bytes.decode("utf-8", "replace")).
std::string utf8_replace_invalid(std::string_view bytes);

// Incremental detokenizer for streaming: push() returns the text that is final so far (bytes of an
// incomplete trailing UTF-8 sequence are held back until the next token completes or breaks them);
// finish() flushes the rest. The concatenation of every push() and finish() equals
// decode(all ids).
class StreamDecoder {
 public:
  explicit StreamDecoder(const Tokenizer& t) : t_(t) {}
  std::string push(int32_t id);
  std::string finish();

 private:
  const Tokenizer& t_;
  std::string pending_;
};

}  // namespace crocinfer::tok

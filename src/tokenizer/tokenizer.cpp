// SPDX-License-Identifier: Apache-2.0 AND MIT
// Tokenizer::bpe's short-piece merge is translated from tiktoken's byte_pair_merge
// (MIT, Copyright (c) 2022 OpenAI, Shantanu Jain; third_party/licenses/tiktoken-MIT.txt).
#include "tokenizer/tokenizer.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <functional>
#include <queue>
#include <stdexcept>
#include <tuple>

#include "io/json.h"
#include "io/safetensors.h"  // read_file
#include "tokenizer/pretokenize.h"

namespace crocinfer::tok {
namespace {

constexpr int32_t kNumReservedSpecial = 276;  // tokenization_qwen4.py num_reserved_special_tokens
constexpr uint32_t kMaxRank = 0xFFFFFFFFu;

inline uint64_t hash_bytes(const uint8_t* p, size_t n) {
  uint64_t h = 1469598103934665603ull;  // FNV-1a
  for (size_t i = 0; i < n; ++i) {
    h ^= p[i];
    h *= 1099511628211ull;
  }
  return h ^ (h >> 29);
}

int b64val(char c) {
  if (c >= 'A' && c <= 'Z') return c - 'A';
  if (c >= 'a' && c <= 'z') return c - 'a' + 26;
  if (c >= '0' && c <= '9') return c - '0' + 52;
  if (c == '+') return 62;
  if (c == '/') return 63;
  return -1;
}

std::string b64decode(std::string_view s) {
  std::string out;
  uint32_t acc = 0;
  int bits = 0;
  for (char c : s) {
    if (c == '=') break;
    int v = b64val(c);
    if (v < 0) throw std::runtime_error("tiktoken.model: bad base64");
    acc = (acc << 6) | static_cast<uint32_t>(v);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out += static_cast<char>((acc >> bits) & 0xFF);
    }
  }
  return out;
}

// Decodes UTF-8 with U+FFFD for every maximal invalid subpart. When !final, an incomplete but so far
// valid sequence at the end is not decoded; *consumed tells how many bytes were.
std::string decode_utf8(std::string_view s, bool final, size_t* consumed) {
  const auto* p = reinterpret_cast<const uint8_t*>(s.data());
  const size_t n = s.size();
  std::string out;
  out.reserve(n);
  static const char kRepl[] = "\xEF\xBF\xBD";
  size_t i = 0;
  while (i < n) {
    const uint8_t b = p[i];
    if (b < 0x80) {
      out += static_cast<char>(b);
      ++i;
      continue;
    }
    int need;
    uint8_t lo = 0x80, hi = 0xBF;
    if (b >= 0xC2 && b <= 0xDF) need = 1;
    else if (b >= 0xE0 && b <= 0xEF) {
      need = 2;
      if (b == 0xE0) lo = 0xA0;
      if (b == 0xED) hi = 0x9F;
    } else if (b >= 0xF0 && b <= 0xF4) {
      need = 3;
      if (b == 0xF0) lo = 0x90;
      if (b == 0xF4) hi = 0x8F;
    } else {
      out += kRepl;
      ++i;
      continue;
    }
    size_t k = 1;
    bool broken = false;
    for (; k <= static_cast<size_t>(need); ++k) {
      if (i + k >= n) break;
      const uint8_t c = p[i + k];
      const bool ok = k == 1 ? (c >= lo && c <= hi) : (c >= 0x80 && c <= 0xBF);
      if (!ok) {
        broken = true;
        break;
      }
    }
    if (!broken && k == static_cast<size_t>(need) + 1) {
      out.append(reinterpret_cast<const char*>(p + i), need + 1);
      i += need + 1;
    } else if (!broken) {
      // ran out of input inside a valid prefix
      if (!final) break;
      out += kRepl;
      i = n;
    } else {
      out += kRepl;
      i += k;  // the lead and the valid continuation bytes before the bad one
    }
  }
  if (consumed) *consumed = i;
  return out;
}

}  // namespace

std::string utf8_replace_invalid(std::string_view bytes) { return decode_utf8(bytes, true, nullptr); }

Tokenizer Tokenizer::from_dir(const std::string& model_dir) {
  namespace fs = std::filesystem;
  if (fs::exists(fs::path(model_dir) / "tekken.json") && !fs::exists(fs::path(model_dir) / "tiktoken.model"))
    return from_tekken((fs::path(model_dir) / "tekken.json").string());
  return Tokenizer((fs::path(model_dir) / "tiktoken.model").string(), (fs::path(model_dir) / "tokenizer_config.json").string());
}

Tokenizer::Tokenizer(const std::string& tiktoken_path, const std::string& config_path) {
  const std::string text = io::read_file(tiktoken_path);
  std::vector<std::string> by_rank;
  size_t pos = 0;
  while (pos < text.size()) {
    size_t eol = text.find('\n', pos);
    if (eol == std::string::npos) eol = text.size();
    std::string_view line(text.data() + pos, eol - pos);
    pos = eol + 1;
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    if (line.empty()) continue;
    const size_t sp = line.find(' ');
    if (sp == std::string_view::npos) throw std::runtime_error("tiktoken.model: bad line");
    const long rank = std::stol(std::string(line.substr(sp + 1)));
    if (rank < 0 || rank > (1 << 24)) throw std::runtime_error("tiktoken.model: bad rank");
    if (static_cast<size_t>(rank) >= by_rank.size()) by_rank.resize(rank + 1);
    by_rank[rank] = b64decode(line.substr(0, sp));
  }
  for (size_t r = 0; r < by_rank.size(); ++r)
    if (by_rank[r].empty()) throw std::runtime_error("tiktoken.model: ranks are not contiguous (missing " + std::to_string(r) + ")");
  num_base_ = static_cast<int32_t>(by_rank.size());

  // Special tokens: ids num_base .. num_base + 275, named from added_tokens_decoder.
  std::unordered_map<int32_t, std::string> known;
  const json::Value cfg = json::parse(io::read_file(config_path));
  if (const json::Value* atd = cfg.find("added_tokens_decoder"))
    for (const auto& [k, v] : atd->as_object()) known[static_cast<int32_t>(std::stol(k))] = v.at("content").as_string();
  std::vector<std::string> specials;
  for (int32_t id = num_base_; id < num_base_ + kNumReservedSpecial; ++id) {
    auto it = known.find(id);
    specials.push_back(it != known.end() ? it->second : "<|reserved_token_" + std::to_string(id) + "|>");
  }

  offsets_.push_back(0);
  for (const auto& t : by_rank) {
    blob_ += t;
    offsets_.push_back(static_cast<uint32_t>(blob_.size()));
  }
  for (size_t i = 0; i < specials.size(); ++i) {
    blob_ += specials[i];
    offsets_.push_back(static_cast<uint32_t>(blob_.size()));
    if (!special_.emplace(specials[i], num_base_ + static_cast<int32_t>(i)).second)
      throw std::runtime_error("duplicate special token " + specials[i]);
    if (std::find(special_lens_.begin(), special_lens_.end(), specials[i].size()) == special_lens_.end())
      special_lens_.push_back(specials[i].size());
  }
  std::sort(special_lens_.rbegin(), special_lens_.rend());
  eos_ = special_id("<|im_end|>");
  pad_ = special_id("<|endoftext|>");
  build_index();
}

Tokenizer Tokenizer::from_tekken(const std::string& path) {
  const json::Value t = json::parse(io::read_file(path));
  const json::Value& cfg = t.at("config");
  const std::string version = cfg.at("version").as_string();
  if (version != "v15") throw std::runtime_error("tekken.json: version " + version + " (only v15 is checked)");
  Tokenizer k;
  k.format_ = Format::Tekken;
  const auto& specials = t.at("special_tokens").as_array();
  const int32_t num_special = static_cast<int32_t>(cfg.at("default_num_special_tokens").as_int());
  const int32_t num_vocab = static_cast<int32_t>(cfg.at("default_vocab_size").as_int()) - num_special;
  if (static_cast<int32_t>(specials.size()) != num_special) throw std::runtime_error("tekken.json: special token count");
  const auto& vocab = t.at("vocab").as_array();
  if (static_cast<int32_t>(vocab.size()) < num_vocab) throw std::runtime_error("tekken.json: vocabulary too small");
  k.offsets_.push_back(0);
  for (int32_t i = 0; i < num_special; ++i) {
    const json::Value& s = specials[i];
    if (s.at("rank").as_int() != i) throw std::runtime_error("tekken.json: special ranks are not 0..n-1");
    const std::string& str = s.at("token_str").as_string();
    k.blob_ += str;
    k.offsets_.push_back(static_cast<uint32_t>(k.blob_.size()));
    if (!k.special_.emplace(str, i).second) throw std::runtime_error("duplicate special token " + str);
  }
  for (int32_t r = 0; r < num_vocab; ++r) {
    if (vocab[r].at("rank").as_int() != r) throw std::runtime_error("tekken.json: vocabulary ranks are not 0..n-1");
    k.blob_ += b64decode(vocab[r].at("token_bytes").as_string());
    k.offsets_.push_back(static_cast<uint32_t>(k.blob_.size()));
  }
  k.base_lo_ = num_special;
  k.num_base_ = num_vocab;
  k.eos_ = k.special_id("</s>");
  k.pad_ = k.special_id("<pad>");
  k.build_index();
  return k;
}

void Tokenizer::build_index() {
  size_t cap = 1;
  while (cap < static_cast<size_t>(num_base_) * 2) cap <<= 1;
  table_.assign(cap, -1);
  mask_ = cap - 1;
  for (int32_t id = base_lo_; id < base_lo_ + num_base_; ++id) {
    const auto* p = reinterpret_cast<const uint8_t*>(blob_.data()) + offsets_[id];
    const size_t n = offsets_[id + 1] - offsets_[id];
    uint64_t h = hash_bytes(p, n) & mask_;
    while (table_[h] >= 0) {
      if (offsets_[table_[h] + 1] - offsets_[table_[h]] == n && std::memcmp(blob_.data() + offsets_[table_[h]], p, n) == 0)
        throw std::runtime_error("tiktoken.model: duplicate token bytes");
      h = (h + 1) & mask_;
    }
    table_[h] = id;
  }
}

int32_t Tokenizer::lookup(const uint8_t* p, size_t n) const {
  uint64_t h = hash_bytes(p, n) & mask_;
  while (true) {
    const int32_t id = table_[h];
    if (id < 0) return -1;
    const uint32_t o = offsets_[id];
    if (offsets_[id + 1] - o == n && std::memcmp(blob_.data() + o, p, n) == 0) return id;
    h = (h + 1) & mask_;
  }
}

std::string_view Tokenizer::token_bytes(int32_t id) const {
  if (id < 0 || id >= vocab_size()) throw std::runtime_error("token id out of range: " + std::to_string(id));
  return std::string_view(blob_.data() + offsets_[id], offsets_[id + 1] - offsets_[id]);
}

int32_t Tokenizer::special_id(std::string_view s) const {
  auto it = special_.find(std::string(s));
  return it == special_.end() ? -1 : it->second;
}

// tiktoken's byte_pair_merge: repeatedly merge the adjacent pair whose concatenation has the lowest
// rank, the leftmost one on ties. Short pieces use tiktoken's own O(n^2) vector form; long pieces a
// heap over a linked list, which picks the same (rank, leftmost) pair every step.
void Tokenizer::bpe(const uint8_t* p, size_t n, std::vector<int32_t>& out) const {
  if (n == 1) {
    out.push_back(lookup(p, 1));
    return;
  }
  auto rank_of = [&](size_t b, size_t e) -> uint32_t {
    const int32_t r = lookup(p + b, e - b);
    return r < 0 ? kMaxRank : static_cast<uint32_t>(r);
  };
  std::vector<size_t> starts;  // part boundaries, ending with n
  if (n <= 256) {
    std::vector<std::pair<size_t, uint32_t>> parts;  // (start, rank of merging with the next part)
    parts.reserve(n + 1);
    std::pair<uint32_t, size_t> min_rank{kMaxRank, SIZE_MAX};
    for (size_t i = 0; i + 1 < n; ++i) {
      const uint32_t r = rank_of(i, i + 2);
      if (r < min_rank.first) min_rank = {r, i};
      parts.emplace_back(i, r);
    }
    parts.emplace_back(n - 1, kMaxRank);
    parts.emplace_back(n, kMaxRank);
    auto get_rank = [&](size_t i) -> uint32_t {
      return i + 3 < parts.size() ? rank_of(parts[i].first, parts[i + 3].first) : kMaxRank;
    };
    while (min_rank.first != kMaxRank) {
      const size_t i = min_rank.second;
      if (i > 0) parts[i - 1].second = get_rank(i - 1);
      parts[i].second = get_rank(i);
      parts.erase(parts.begin() + static_cast<long>(i) + 1);
      min_rank = {kMaxRank, SIZE_MAX};
      for (size_t k = 0; k + 1 < parts.size(); ++k)
        if (parts[k].second < min_rank.first) min_rank = {parts[k].second, k};
    }
    for (const auto& pr : parts) starts.push_back(pr.first);
  } else {
    // Linked list of parts by start offset; heap entries (rank, start, end of the pair) are stale when
    // the pair they describe no longer exists.
    std::vector<size_t> next(n + 1), prev(n + 1);
    std::vector<char> alive(n + 1, 1);
    for (size_t i = 0; i <= n; ++i) {
      next[i] = i + 1;
      prev[i] = i == 0 ? SIZE_MAX : i - 1;
    }
    using E = std::tuple<uint32_t, size_t, size_t>;  // rank, start, end of the merged pair
    std::priority_queue<E, std::vector<E>, std::greater<E>> heap;
    for (size_t i = 0; i + 1 < n; ++i) {
      const uint32_t r = rank_of(i, i + 2);
      if (r != kMaxRank) heap.emplace(r, i, i + 2);
    }
    while (!heap.empty()) {
      const auto [r, s, e] = heap.top();
      heap.pop();
      if (!alive[s]) continue;
      const size_t m = next[s];  // start of the second part
      if (m >= n || next[m] != e) continue;  // pair changed since
      // merge parts s and m
      alive[m] = 0;
      next[s] = e;
      prev[e] = s;
      if (prev[s] != SIZE_MAX) {
        const size_t a = prev[s];
        const uint32_t ra = rank_of(a, e);
        if (ra != kMaxRank) heap.emplace(ra, a, e);
      }
      if (e < n) {
        const size_t f = next[e];
        const uint32_t rb = rank_of(s, f);
        if (rb != kMaxRank) heap.emplace(rb, s, f);
      }
    }
    for (size_t i = 0; i < n; i = next[i]) starts.push_back(i);
    starts.push_back(n);
  }
  for (size_t k = 0; k + 1 < starts.size(); ++k) {
    const int32_t id = lookup(p + starts[k], starts[k + 1] - starts[k]);
    if (id < 0) throw std::runtime_error("bpe: part without a rank (vocabulary lacks a byte?)");
    out.push_back(id);
  }
}

void Tokenizer::encode_ordinary(std::string_view text, std::vector<int32_t>& out) const {
  std::vector<std::pair<size_t, size_t>> pieces;
  if (format_ == Format::Tekken) pretokenize_tekken(text, pieces);
  else pretokenize(text, pieces);
  for (const auto& [b, e] : pieces) {
    const auto* p = reinterpret_cast<const uint8_t*>(text.data()) + b;
    const int32_t id = lookup(p, e - b);
    if (id >= 0) out.push_back(id);
    else bpe(p, e - b, out);
  }
}

void Tokenizer::encode(std::string_view text, bool allow_special, std::vector<int32_t>& out) const {
  if (!allow_special || format_ == Format::Tekken) {
    encode_ordinary(text, out);
    return;
  }
  // Every special token starts with '<'; take the leftmost occurrence (no special token is a prefix of
  // another, so the longest match at a position is the only one).
  size_t start = 0, pos = 0;
  while (true) {
    size_t lt = text.find('<', pos);
    if (lt == std::string_view::npos) break;
    int32_t id = -1;
    size_t len = 0;
    for (size_t l : special_lens_) {
      if (lt + l > text.size()) continue;
      auto it = special_.find(std::string(text.substr(lt, l)));
      if (it != special_.end()) {
        id = it->second;
        len = l;
        break;
      }
    }
    if (id < 0) {
      pos = lt + 1;
      continue;
    }
    encode_ordinary(text.substr(start, lt - start), out);
    out.push_back(id);
    start = pos = lt + len;
  }
  encode_ordinary(text.substr(start), out);
}

std::vector<int32_t> Tokenizer::encode(std::string_view text, bool allow_special) const {
  std::vector<int32_t> out;
  encode(text, allow_special, out);
  return out;
}

std::string Tokenizer::decode_bytes(const std::vector<int32_t>& ids) const {
  std::string out;
  for (int32_t id : ids) out += token_bytes(id);
  return out;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids) const { return utf8_replace_invalid(decode_bytes(ids)); }

std::string StreamDecoder::push(int32_t id) {
  pending_ += t_.token_bytes(id);
  size_t used = 0;
  std::string out = decode_utf8(pending_, false, &used);
  pending_.erase(0, used);
  return out;
}

std::string StreamDecoder::finish() {
  std::string out = decode_utf8(pending_, true, nullptr);
  pending_.clear();
  return out;
}

}  // namespace crocinfer::tok

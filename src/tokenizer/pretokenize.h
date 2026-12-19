// SPDX-License-Identifier: Apache-2.0
// Hand-written matcher for the Qwen4 pre-tokenisation regex (tokenization_qwen4.py, pat_str):
//
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)
//   |[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
//   |\p{N}
//   | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
//   |\s*[\r\n]+
//   |\s+(?!\S)
//   |\s+
//
// with the semantics of tiktoken's Rust engine (fancy-regex over the regex crate): leftmost-first
// alternation, greedy quantifiers with backtracking, \s = Unicode White_Space, \p{..} = general
// categories, case-insensitive (?i:) with simple case folding (so 's also matches U+017F). Every
// position matches some alternative, so the pieces tile the input. A regex engine was not used: no
// PCRE2 headers in the build image, and PCRE2's \s differs from White_Space (U+0085).
//
// Invalid UTF-8 bytes are treated as single "other" characters (class of punctuation).
//
// pretokenize_tekken: the same for the tekken pattern (Mistral, tekken.json config.pattern, v15):
//
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
//   |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
//   |\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))
//   |\p{N}{1,2}
//   | ?[^\s\p{L}\p{N}]+[\r\n/]*
//   |\s*[\r\n]+
//   |\s+(?!\S)
//   |\s+
#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <utility>
#include <vector>

namespace crocinfer::tok {

enum class CharClass : uint8_t { Other = 0, Letter = 1, Mark = 2, Number = 3, Space = 4 };
// Letters split by case for the tekken pattern: Upper = Lu or Lt, Lower = Ll, Caseless = Lm or Lo.
enum class FineClass : uint8_t { Other = 0, Upper = 1, Mark = 2, Number = 3, Space = 4, Lower = 5, Caseless = 6 };

CharClass char_class(uint32_t cp);
FineClass fine_class(uint32_t cp);
bool is_white_space(uint32_t cp);
const char* unicode_version();

// Decodes one UTF-8 character at s[i]; returns its length (1 for an invalid byte, with cp = 0xFFFFFFFF).
size_t utf8_next(std::string_view s, size_t i, uint32_t* cp);

// Appends the [begin, end) byte ranges of the regex pieces of `text` to `out`.
void pretokenize(std::string_view text, std::vector<std::pair<size_t, size_t>>& out);
void pretokenize_tekken(std::string_view text, std::vector<std::pair<size_t, size_t>>& out);

}  // namespace crocinfer::tok

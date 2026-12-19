// SPDX-License-Identifier: Apache-2.0
#include "tokenizer/pretokenize.h"

#include <algorithm>

namespace crocinfer::tok {
namespace {

struct CatRange {
  uint32_t lo, hi;
  uint8_t cls;
};
#include "tokenizer/unicode_tables.inc"

constexpr uint32_t kInvalid = 0xFFFFFFFFu;

struct AsciiTable {
  CharClass c[128];
  constexpr AsciiTable() : c() {
    for (int i = 0; i < 128; ++i) {
      CharClass k = CharClass::Other;
      if ((i >= 'a' && i <= 'z') || (i >= 'A' && i <= 'Z')) k = CharClass::Letter;
      else if (i >= '0' && i <= '9') k = CharClass::Number;
      else if ((i >= 0x09 && i <= 0x0D) || i == 0x20) k = CharClass::Space;
      c[i] = k;
    }
  }
};
constexpr AsciiTable kAscii;

// One decoded character of the segment.
struct Ch {
  uint32_t cp;
  uint32_t off;  // byte offset
  CharClass cls;
};

inline bool is_lm(CharClass c) { return c == CharClass::Letter || c == CharClass::Mark; }
// [^\s\p{L}\p{M}\p{N}]
inline bool is_p(CharClass c) { return c == CharClass::Other; }
inline bool is_nl(uint32_t cp) { return cp == '\r' || cp == '\n'; }

// Whitespace-run alternatives shared by both patterns (\s*[\r\n]+ | \s+(?!\S) | \s+), at a White_Space
// character i; e = end of its run. Returns the end of the match.
template <class IsNl>
size_t whitespace_match(size_t i, size_t e, size_t n, IsNl is_nl_at) {
  for (size_t k = e; k > i; --k)
    if (is_nl_at(k - 1)) return k;  // up to and including the last \r or \n of the run
  if (e == n) return e;
  if (e - i >= 2) return e - 1;
  return e;
}


}  // namespace

const char* unicode_version() { return CROCINFER_UNICODE_VERSION; }

bool is_white_space(uint32_t cp) {
  // Unicode White_Space property (PropList.txt), what the regex crate uses for \s.
  return (cp >= 0x09 && cp <= 0x0D) || cp == 0x20 || cp == 0x85 || cp == 0xA0 || cp == 0x1680 ||
         (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

FineClass fine_class(uint32_t cp) {
  if (cp < 128) {
    if (cp >= 'A' && cp <= 'Z') return FineClass::Upper;
    if (cp >= 'a' && cp <= 'z') return FineClass::Lower;
    return static_cast<FineClass>(kAscii.c[cp]);
  }
  if (cp == kInvalid) return FineClass::Other;
  if (is_white_space(cp)) return FineClass::Space;
  const CatRange* b = std::begin(kCatRanges);
  const CatRange* e = std::end(kCatRanges);
  const CatRange* it = std::upper_bound(b, e, cp, [](uint32_t v, const CatRange& r) { return v < r.lo; });
  if (it == b) return FineClass::Other;
  --it;
  return cp <= it->hi ? static_cast<FineClass>(it->cls) : FineClass::Other;
}

CharClass char_class(uint32_t cp) {
  if (cp < 128) return kAscii.c[cp];
  const FineClass f = fine_class(cp);
  return f == FineClass::Upper || f == FineClass::Lower || f == FineClass::Caseless ? CharClass::Letter
                                                                                    : static_cast<CharClass>(f);
}

size_t utf8_next(std::string_view s, size_t i, uint32_t* cp) {
  const auto* p = reinterpret_cast<const uint8_t*>(s.data()) + i;
  const size_t n = s.size() - i;
  const uint8_t b0 = p[0];
  if (b0 < 0x80) {
    *cp = b0;
    return 1;
  }
  auto cont = [&](size_t k) { return k < n && (p[k] & 0xC0) == 0x80; };
  if (b0 >= 0xC2 && b0 <= 0xDF) {
    if (cont(1)) {
      *cp = ((b0 & 0x1Fu) << 6) | (p[1] & 0x3Fu);
      return 2;
    }
  } else if (b0 >= 0xE0 && b0 <= 0xEF) {
    if (cont(1) && cont(2)) {
      uint32_t c = ((b0 & 0x0Fu) << 12) | ((p[1] & 0x3Fu) << 6) | (p[2] & 0x3Fu);
      if (c >= 0x800 && !(c >= 0xD800 && c <= 0xDFFF)) {
        *cp = c;
        return 3;
      }
    }
  } else if (b0 >= 0xF0 && b0 <= 0xF4) {
    if (cont(1) && cont(2) && cont(3)) {
      uint32_t c = ((b0 & 0x07u) << 18) | ((p[1] & 0x3Fu) << 12) | ((p[2] & 0x3Fu) << 6) | (p[3] & 0x3Fu);
      if (c >= 0x10000 && c <= 0x10FFFF) {
        *cp = c;
        return 4;
      }
    }
  }
  *cp = kInvalid;
  return 1;
}

void pretokenize(std::string_view text, std::vector<std::pair<size_t, size_t>>& out) {
  std::vector<Ch> c;
  c.reserve(text.size());
  for (size_t i = 0; i < text.size();) {
    uint32_t cp;
    size_t len = utf8_next(text, i, &cp);
    c.push_back({cp, static_cast<uint32_t>(i), char_class(cp)});
    i += len;
  }
  const size_t n = c.size();
  auto off = [&](size_t k) -> size_t { return k < n ? c[k].off : text.size(); };
  auto fold_is = [&](size_t k, char lower) -> bool {
    if (k >= n) return false;
    const uint32_t x = c[k].cp;
    if (x == static_cast<uint32_t>(lower) || x == static_cast<uint32_t>(lower - 32)) return true;
    return lower == 's' && x == 0x17F;  // LATIN SMALL LETTER LONG S folds to s
  };

  size_t i = 0;
  while (i < n) {
    size_t j = 0;  // end (exclusive) of the match, in characters
    const Ch& ch = c[i];
    // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if (ch.cp == '\'') {
      if (fold_is(i + 1, 's') || fold_is(i + 1, 't') || fold_is(i + 1, 'm') || fold_is(i + 1, 'd')) j = i + 2;
      else if ((fold_is(i + 1, 'r') && fold_is(i + 2, 'e')) || (fold_is(i + 1, 'v') && fold_is(i + 2, 'e')) ||
               (fold_is(i + 1, 'l') && fold_is(i + 2, 'l')))
        j = i + 3;
    }
    // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    if (!j) {
      size_t k = 0;
      if (is_lm(ch.cls)) k = i + 1;
      else if (!is_nl(ch.cp) && ch.cls != CharClass::Number && i + 1 < n && is_lm(c[i + 1].cls)) k = i + 2;
      if (k) {
        while (k < n && is_lm(c[k].cls)) ++k;
        j = k;
      }
    }
    // 3. \p{N}
    if (!j && ch.cls == CharClass::Number) j = i + 1;
    // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
    if (!j) {
      size_t k = 0;
      if (ch.cp == ' ' && i + 1 < n && is_p(c[i + 1].cls)) k = i + 2;
      else if (is_p(ch.cls)) k = i + 1;
      if (k) {
        while (k < n && is_p(c[k].cls)) ++k;
        while (k < n && is_nl(c[k].cp)) ++k;
        j = k;
      }
    }
    // 5-7. whitespace runs
    if (!j) {
      // ch is White_Space here (every other class matched above).
      size_t e = i;
      while (e < n && c[e].cls == CharClass::Space) ++e;
      // 5. \s*[\r\n]+ : up to and including the last \r or \n of the run; 6. \s+(?!\S) : the whole
      // run at the end of the text, else all but its last character; 7. \s+
      j = whitespace_match(i, e, n, [&](size_t k) { return is_nl(c[k].cp); });
    }
    out.emplace_back(off(i), off(j));
    i = j;
  }
}

void pretokenize_tekken(std::string_view text, std::vector<std::pair<size_t, size_t>>& out) {
  struct FCh {
    uint32_t cp, off;
    FineClass cls;
  };
  std::vector<FCh> c;
  c.reserve(text.size());
  for (size_t i = 0; i < text.size();) {
    uint32_t cp;
    const size_t len = utf8_next(text, i, &cp);
    c.push_back({cp, static_cast<uint32_t>(i), fine_class(cp)});
    i += len;
  }
  const size_t n = c.size();
  auto off = [&](size_t k) -> size_t { return k < n ? c[k].off : text.size(); };
  auto cls = [&](size_t k) { return c[k].cls; };
  auto is_letter = [](FineClass f) { return f == FineClass::Upper || f == FineClass::Lower || f == FineClass::Caseless; };
  // A = [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}], B = [\p{Ll}\p{Lm}\p{Lo}\p{M}]
  auto in_a = [&](size_t k) { return k < n && cls(k) != FineClass::Lower && (is_letter(cls(k)) || cls(k) == FineClass::Mark); };
  auto in_b = [&](size_t k) { return k < n && cls(k) != FineClass::Upper && (is_letter(cls(k)) || cls(k) == FineClass::Mark); };
  // [^\r\n\p{L}\p{N}]
  auto in_pre = [&](size_t k) {
    return k < n && c[k].cp != '\r' && c[k].cp != '\n' && !is_letter(cls(k)) && cls(k) != FineClass::Number;
  };
  // A*B+ from s with backtracking: the longest A run, then the first (longest) split whose next char is
  // in B, with B+ greedy from there. 0 when nothing matches.
  auto a_star_b_plus = [&](size_t s) -> size_t {
    size_t ea = s;
    while (in_a(ea)) ++ea;
    for (size_t a = ea + 1; a-- > s;) {
      if (!in_b(a)) continue;
      size_t eb = a;
      while (in_b(eb)) ++eb;
      return eb;
    }
    return 0;
  };
  auto a_plus_b_star = [&](size_t s) -> size_t {
    size_t ea = s;
    while (in_a(ea)) ++ea;
    if (ea == s) return 0;
    while (in_b(ea)) ++ea;
    return ea;
  };
  auto is_p = [&](size_t k) {  // [^\s\p{L}\p{N}]
    return k < n && cls(k) != FineClass::Space && !is_letter(cls(k)) && cls(k) != FineClass::Number;
  };

  size_t i = 0;
  while (i < n) {
    size_t j = 0;
    // 1, 2: the optional prefix is tried first, then without it
    for (int alt = 0; alt < 2 && !j; ++alt) {
      if (in_pre(i)) j = alt == 0 ? a_star_b_plus(i + 1) : a_plus_b_star(i + 1);
      if (!j) j = alt == 0 ? a_star_b_plus(i) : a_plus_b_star(i);
    }
    // 3: digits in groups that leave a multiple of three after them (4: \p{N}{1,2} is then unreachable)
    if (!j && cls(i) == FineClass::Number) {
      size_t e = i;
      while (e < n && cls(e) == FineClass::Number) ++e;
      j = i + (e - i - 1) % 3 + 1;
    }
    // 5:  ?[^\s\p{L}\p{N}]+[\r\n/]*
    if (!j) {
      size_t k = 0;
      if (c[i].cp == ' ' && is_p(i + 1)) k = i + 2;
      else if (is_p(i)) k = i + 1;
      if (k) {
        while (is_p(k)) ++k;
        while (k < n && (c[k].cp == '\r' || c[k].cp == '\n' || c[k].cp == '/')) ++k;
        j = k;
      }
    }
    // 6-8: whitespace runs
    if (!j) {
      size_t e = i;
      while (e < n && cls(e) == FineClass::Space) ++e;
      j = whitespace_match(i, e, n, [&](size_t k) { return c[k].cp == '\r' || c[k].cp == '\n'; });
    }
    out.emplace_back(off(i), off(j));
    i = j;
  }
}

}  // namespace crocinfer::tok

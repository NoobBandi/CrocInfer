// SPDX-License-Identifier: Apache-2.0
// Translated from vLLM's Python parser code (Apache-2.0, Copyright contributors to the vLLM project); see NOTICE.
// Port of vLLM's Mistral output parsing (see mistral_parser.h). The structure follows the Python:
//   Lexer   vllm/parser/engine/incremental_lexer.py (prefix-match buffering of terminal spellings)
//   Engine  vllm/parser/engine/streaming_parser_engine.py with mistral_config("special_token")
//   Impl    vllm/parser/engine/parser_engine.py (events -> deltas, tool slots, the final message) with
//           MistralParser's overrides, and the chat stream processor / message assembly
#include "server/mistral_parser.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <random>
#include <set>
#include <stdexcept>
#include <unordered_set>

#include "tokenizer/chat_template.h"

namespace crocinfer::serve {
namespace {

std::string py_strip(const std::string& s) { return tok::py_rstrip(tok::py_lstrip(s)); }

// ============================================================================================
// Python json (decoder and json.dumps(ensure_ascii=False)) on a Python-like value tree
// ============================================================================================

struct PyV {
  enum K { Null, Bool, Int, Float, Str, List, Dict } k = Null;
  bool b = false;
  std::string num;  // Int: canonical decimal (Python int repr)
  double f = 0;
  std::string s;
  std::vector<PyV> a;
  std::vector<std::pair<std::string, PyV>> o;

  // out of line: the member vector of pairs needs the complete type
  PyV();
  PyV(const PyV&);
  PyV(PyV&&) noexcept;
  PyV& operator=(const PyV&);
  PyV& operator=(PyV&&) noexcept;
  ~PyV();
};
PyV::PyV() = default;
PyV::PyV(const PyV&) = default;
PyV::PyV(PyV&&) noexcept = default;
PyV& PyV::operator=(const PyV&) = default;
PyV& PyV::operator=(PyV&&) noexcept = default;
PyV::~PyV() = default;

PyV py_str(std::string v) {
  PyV r;
  r.k = PyV::Str, r.s = std::move(v);
  return r;
}
PyV py_integer(std::string v) {
  PyV r;
  r.k = PyV::Int, r.num = std::move(v);
  return r;
}
PyV py_real(double v) {
  PyV r;
  r.k = PyV::Float, r.f = v;
  return r;
}
PyV py_boolean(bool v) {
  PyV r;
  r.k = PyV::Bool, r.b = v;
  return r;
}

void put_utf8(std::string& out, uint32_t cp) {
  if (cp < 0x80) {
    out += static_cast<char>(cp);
  } else if (cp < 0x800) {
    out += static_cast<char>(0xC0 | (cp >> 6));
    out += static_cast<char>(0x80 | (cp & 0x3F));
  } else if (cp < 0x10000) {
    out += static_cast<char>(0xE0 | (cp >> 12));
    out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
    out += static_cast<char>(0x80 | (cp & 0x3F));
  } else {
    out += static_cast<char>(0xF0 | (cp >> 18));
    out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
    out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
    out += static_cast<char>(0x80 | (cp & 0x3F));
  }
}

// Python's json scanner (json.decoder / json.scanner, strict=True). A lone surrogate escape is
// treated as an error (Python keeps it in the str; it could not be sent as UTF-8 anyway).
struct PyParse {
  const std::string& t;
  size_t p = 0;
  int depth = 0;

  void ws() {
    while (p < t.size() && (t[p] == ' ' || t[p] == '\t' || t[p] == '\n' || t[p] == '\r')) ++p;
  }
  bool lit(const char* s) {
    const size_t n = std::strlen(s);
    if (t.compare(p, n, s) == 0) {
      p += n;
      return true;
    }
    return false;
  }
  static bool digit(char c) { return c >= '0' && c <= '9'; }
  bool hex4(uint32_t* v) {
    if (p + 4 > t.size()) return false;
    *v = 0;
    for (int i = 0; i < 4; ++i) {
      const char c = t[p++];
      *v <<= 4;
      if (digit(c)) *v |= c - '0';
      else if (c >= 'a' && c <= 'f') *v |= c - 'a' + 10;
      else if (c >= 'A' && c <= 'F') *v |= c - 'A' + 10;
      else return false;
    }
    return true;
  }
  bool string(std::string* out) {  // at the opening quote
    ++p;
    for (;;) {
      if (p >= t.size()) return false;
      const char c = t[p++];
      if (c == '"') return true;
      if (static_cast<unsigned char>(c) < 0x20) return false;
      if (c != '\\') {
        *out += c;
        continue;
      }
      if (p >= t.size()) return false;
      switch (t[p++]) {
        case '"': *out += '"'; break;
        case '\\': *out += '\\'; break;
        case '/': *out += '/'; break;
        case 'b': *out += '\b'; break;
        case 'f': *out += '\f'; break;
        case 'n': *out += '\n'; break;
        case 'r': *out += '\r'; break;
        case 't': *out += '\t'; break;
        case 'u': {
          uint32_t cp;
          if (!hex4(&cp)) return false;
          if (cp >= 0xD800 && cp <= 0xDBFF && t.compare(p, 2, "\\u") == 0) {
            const size_t save = p;
            p += 2;
            uint32_t lo;
            if (hex4(&lo) && lo >= 0xDC00 && lo <= 0xDFFF) cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
            else p = save;
          }
          if (cp >= 0xD800 && cp <= 0xDFFF) return false;
          put_utf8(*out, cp);
          break;
        }
        default: return false;
      }
    }
  }
  // NUMBER_RE = r'(-?(?:0|[1-9]\d*))(\.\d+)?([eE][-+]?\d+)?'
  bool number(PyV& v) {
    const size_t s = p;
    size_t q = p;
    if (q < t.size() && t[q] == '-') ++q;
    if (q >= t.size() || !digit(t[q])) return false;
    if (t[q] == '0') ++q;
    else
      while (q < t.size() && digit(t[q])) ++q;
    const size_t int_end = q;
    bool is_float = false;
    if (q + 1 < t.size() && t[q] == '.' && digit(t[q + 1])) {
      q += 2;
      while (q < t.size() && digit(t[q])) ++q;
      is_float = true;
    }
    if (q < t.size() && (t[q] == 'e' || t[q] == 'E')) {
      size_t e = q + 1;
      if (e < t.size() && (t[e] == '+' || t[e] == '-')) ++e;
      if (e < t.size() && digit(t[e])) {
        while (e < t.size() && digit(t[e])) ++e;
        q = e;
        is_float = true;
      }
    }
    p = q;
    if (is_float) {
      v = py_real(std::strtod(t.substr(s, q - s).c_str(), nullptr));
    } else {
      std::string d = t.substr(s, int_end - s);
      if (d == "-0") d = "0";
      v = py_integer(d);
    }
    return true;
  }
  bool value(PyV& v) {
    if (p >= t.size()) return false;
    if (++depth > 1000) return false;
    struct Leave {
      int& d;
      ~Leave() { --d; }
    } leave{depth};
    const char c = t[p];
    if (c == '"') {
      v = py_str("");
      return string(&v.s);
    }
    if (c == '{') {
      ++p;
      v = PyV();
      v.k = PyV::Dict;
      ws();
      if (p < t.size() && t[p] == '}') {
        ++p;
        return true;
      }
      for (;;) {
        if (p >= t.size() || t[p] != '"') return false;
        std::string key;
        if (!string(&key)) return false;
        ws();
        if (p >= t.size() || t[p] != ':') return false;
        ++p;
        ws();
        PyV x;
        if (!value(x)) return false;
        auto it = std::find_if(v.o.begin(), v.o.end(), [&](const auto& kv) { return kv.first == key; });
        if (it != v.o.end()) it->second = std::move(x);  // a dict keeps the first place, the last value
        else v.o.emplace_back(std::move(key), std::move(x));
        ws();
        if (p < t.size() && t[p] == '}') {
          ++p;
          return true;
        }
        if (p >= t.size() || t[p] != ',') return false;
        ++p;
        ws();
      }
    }
    if (c == '[') {
      ++p;
      v = PyV();
      v.k = PyV::List;
      ws();
      if (p < t.size() && t[p] == ']') {
        ++p;
        return true;
      }
      for (;;) {
        PyV x;
        if (!value(x)) return false;
        v.a.push_back(std::move(x));
        ws();
        if (p < t.size() && t[p] == ']') {
          ++p;
          return true;
        }
        if (p >= t.size() || t[p] != ',') return false;
        ++p;
        ws();
      }
    }
    if (c == 'n' && lit("null")) {
      v = PyV();
      return true;
    }
    if (c == 't' && lit("true")) {
      v = py_boolean(true);
      return true;
    }
    if (c == 'f' && lit("false")) {
      v = py_boolean(false);
      return true;
    }
    if (number(v)) return true;
    if (c == 'N' && lit("NaN")) {
      v = py_real(std::nan(""));
      return true;
    }
    if (c == 'I' && lit("Infinity")) {
      v = py_real(INFINITY);
      return true;
    }
    if (c == '-' && lit("-Infinity")) {
      v = py_real(-INFINITY);
      return true;
    }
    return false;
  }
};

// json.loads(s)
bool py_loads(const std::string& s, PyV& v) {
  PyParse j{s};
  j.ws();
  if (!j.value(v)) return false;
  j.ws();
  return j.p == s.size();
}

// Python repr(float): the shortest round-trip digits, fixed for exponents -4 .. 15.
std::string py_float_repr(double d) {
  if (std::isnan(d)) return "NaN";
  if (std::isinf(d)) return d > 0 ? "Infinity" : "-Infinity";
  char buf[48];
  for (int prec = 0; prec <= 16; ++prec) {
    std::snprintf(buf, sizeof buf, "%.*e", prec, d);
    if (std::strtod(buf, nullptr) == d) break;
  }
  std::string t(buf);
  const bool neg = t[0] == '-';
  if (neg) t.erase(0, 1);
  const size_t e = t.find('e');
  std::string digits = t.substr(0, e);
  digits.erase(std::remove(digits.begin(), digits.end(), '.'), digits.end());
  const int exp = std::atoi(t.c_str() + e + 1);
  while (digits.size() > 1 && digits.back() == '0') digits.pop_back();
  std::string out = neg ? "-" : "";
  const int n = static_cast<int>(digits.size());
  if (exp >= -4 && exp < 16) {
    if (exp < 0) out += "0." + std::string(-exp - 1, '0') + digits;
    else if (exp + 1 >= n) out += digits + std::string(exp + 1 - n, '0') + ".0";
    else out += digits.substr(0, exp + 1) + "." + digits.substr(exp + 1);
  } else {
    out += digits.substr(0, 1);
    if (n > 1) out += "." + digits.substr(1);
    char eb[16];
    std::snprintf(eb, sizeof eb, "e%c%02d", exp < 0 ? '-' : '+', std::abs(exp));
    out += eb;
  }
  return out;
}

std::string py_quote(const std::string& s) {
  std::string o = "\"";
  for (unsigned char c : s) {
    switch (c) {
      case '"': o += "\\\""; break;
      case '\\': o += "\\\\"; break;
      case '\n': o += "\\n"; break;
      case '\r': o += "\\r"; break;
      case '\t': o += "\\t"; break;
      case '\b': o += "\\b"; break;
      case '\f': o += "\\f"; break;
      default:
        if (c < 0x20) {
          char b[8];
          std::snprintf(b, sizeof b, "\\u%04x", c);
          o += b;
        } else {
          o += static_cast<char>(c);
        }
    }
  }
  return o + "\"";
}

// json.dumps(v, ensure_ascii=False)
std::string py_dumps(const PyV& v) {
  switch (v.k) {
    case PyV::Null: return "null";
    case PyV::Bool: return v.b ? "true" : "false";
    case PyV::Int: return v.num;
    case PyV::Float: return py_float_repr(v.f);
    case PyV::Str: return py_quote(v.s);
    case PyV::List: {
      std::string o = "[";
      for (size_t i = 0; i < v.a.size(); ++i) o += (i ? ", " : "") + py_dumps(v.a[i]);
      return o + "]";
    }
    case PyV::Dict: {
      std::string o = "{";
      for (size_t i = 0; i < v.o.size(); ++i) o += (i ? ", " : "") + py_quote(v.o[i].first) + ": " + py_dumps(v.o[i].second);
      return o + "}";
    }
  }
  return "null";
}

bool py_finite(const PyV& v) {
  if (v.k == PyV::Float) return std::isfinite(v.f);
  for (const auto& x : v.a)
    if (!py_finite(x)) return false;
  for (const auto& kv : v.o)
    if (!py_finite(kv.second)) return false;
  return true;
}

std::string ascii_lower(std::string s) {
  for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

// Digits with single underscores between them (PEP 515), underscores removed; false otherwise.
bool py_digits(const std::string& s, size_t& i, std::string& out) {
  const size_t s0 = i;
  while (i < s.size()) {
    if (PyParse::digit(s[i])) {
      out += s[i++];
    } else if (s[i] == '_' && i > s0 && PyParse::digit(s[i - 1]) && i + 1 < s.size() && PyParse::digit(s[i + 1])) {
      ++i;
    } else {
      break;
    }
  }
  return i > s0;
}

// Python int(str) (base 10, ASCII digits): the canonical decimal, or nullopt.
std::optional<std::string> py_int(const std::string& raw) {
  const std::string s = py_strip(raw);
  size_t i = 0;
  bool neg = false;
  if (i < s.size() && (s[i] == '+' || s[i] == '-')) neg = s[i++] == '-';
  std::string d;
  if (!py_digits(s, i, d) || i != s.size()) return std::nullopt;
  const size_t nz = d.find_first_not_of('0');
  d = nz == std::string::npos ? "0" : d.substr(nz);
  return (neg && d != "0" ? "-" : "") + d;
}

// Python float(str) (ASCII): the value, or nullopt.
std::optional<double> py_float(const std::string& raw) {
  const std::string s = py_strip(raw);
  size_t i = 0;
  std::string c;
  if (i < s.size() && (s[i] == '+' || s[i] == '-')) c += s[i++];
  const std::string rest = ascii_lower(s.substr(i));
  if (rest == "inf" || rest == "infinity") return c == "-" ? -INFINITY : INFINITY;
  if (rest == "nan") return std::nan("");
  bool any = py_digits(s, i, c);
  if (i < s.size() && s[i] == '.') {
    c += s[i++];
    if (i < s.size() && PyParse::digit(s[i])) any = py_digits(s, i, c) || any;
  }
  if (!any) return std::nullopt;
  if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
    c += s[i++];
    if (i < s.size() && (s[i] == '+' || s[i] == '-')) c += s[i++];
    if (!py_digits(s, i, c)) return std::nullopt;
  }
  if (i != s.size()) return std::nullopt;
  return std::strtod(c.c_str(), nullptr);
}

// Python int(x) of an integral double, exactly.
std::string py_int_of_double(double v) {
  if (std::fabs(v) < 9.0e15) return std::to_string(static_cast<long long>(v));
  int e;
  const double m = std::frexp(std::fabs(v), &e);  // |v| = m * 2^e, m in [0.5, 1)
  uint64_t mant = static_cast<uint64_t>(std::ldexp(m, 53));
  int shift = e - 53;  // |v| = mant * 2^shift, shift >= 0 here
  std::string dec = std::to_string(mant);
  for (int k = 0; k < shift; ++k) {  // decimal doubling
    int carry = 0;
    for (size_t j = dec.size(); j-- > 0;) {
      const int x = (dec[j] - '0') * 2 + carry;
      dec[j] = static_cast<char>('0' + x % 10);
      carry = x / 10;
    }
    if (carry) dec.insert(dec.begin(), static_cast<char>('0' + carry));
  }
  return (v < 0 ? "-" : "") + dec;
}

// vllm.tool_parsers.utils.extract_types_from_schema
void schema_types(const json::Value* sc, std::set<std::string>& out) {
  if (!sc || !sc->is_object()) {
    out.insert("string");
    return;
  }
  std::set<std::string> t;
  if (const json::Value* ty = sc->find("type")) {
    if (ty->is_string()) t.insert(ty->as_string());
    else if (ty->is_array())
      for (const auto& x : ty->as_array())
        if (x.is_string()) t.insert(x.as_string());
  }
  if (const json::Value* e = sc->find("enum"); e && e->is_array())
    for (const auto& x : e->as_array()) {
      switch (x.type()) {
        case json::Value::Type::Null: t.insert("null"); break;
        case json::Value::Type::Bool: t.insert("boolean"); break;
        case json::Value::Type::Int: t.insert("integer"); break;
        case json::Value::Type::Double: t.insert("number"); break;
        case json::Value::Type::String: t.insert("string"); break;
        case json::Value::Type::Array: t.insert("array"); break;
        case json::Value::Type::Object: t.insert("object"); break;
      }
    }
  for (const char* k : {"anyOf", "oneOf", "allOf"})
    if (const json::Value* ch = sc->find(k); ch && ch->is_array())
      for (const auto& c : ch->as_array()) schema_types(&c, t);
  if (t.empty()) t.insert("string");
  out.insert(t.begin(), t.end());
}

std::set<std::string> normalized_types(const json::Value* sc) {
  static const std::vector<std::pair<const char*, const char*>> alias = {
      {"str", "string"},    {"text", "string"},   {"varchar", "string"}, {"char", "string"},   {"enum", "string"},
      {"int", "integer"},   {"int32", "integer"}, {"int64", "integer"},  {"uint", "integer"},  {"uint32", "integer"},
      {"uint64", "integer"}, {"long", "integer"}, {"short", "integer"},  {"unsigned", "integer"}, {"float", "number"},
      {"float32", "number"}, {"float64", "number"}, {"double", "number"}, {"bool", "boolean"}, {"dict", "object"},
      {"arr", "array"},     {"list", "array"},    {"sequence", "array"}};
  std::set<std::string> raw, out;
  schema_types(sc, raw);
  for (const auto& t : raw) {
    std::string k = ascii_lower(py_strip(t));
    for (const auto& [a, b] : alias)
      if (k == a) k = b;
    out.insert(k);
  }
  return out;
}

// vllm.tool_parsers.utils.coerce_to_schema_type: nullopt when Python returns `value` itself.
std::optional<PyV> coerce_str(const std::string& value, const std::set<std::string>& types) {
  for (const char* cand : {"null", "integer", "number", "boolean", "object", "array", "string"}) {
    if (!types.count(cand)) continue;
    const std::string c = cand;
    if (c == "null") {
      if (ascii_lower(value) == "null") return PyV();
    } else if (c == "string") {
      return std::nullopt;
    } else if (c == "integer") {
      if (auto i = py_int(value)) return py_integer(*i);
    } else if (c == "number") {
      if (auto i = py_int(value)) return py_integer(*i);
      if (auto f = py_float(value); f && std::isfinite(*f))
        return *f != std::trunc(*f) ? py_real(*f) : py_integer(py_int_of_double(*f));
    } else if (c == "boolean") {
      const std::string l = ascii_lower(py_strip(value));
      if (l == "true" || l == "1") return py_boolean(true);
      if (l == "false" || l == "0") return py_boolean(false);
    } else {  // object, array
      PyV v;
      if (py_loads(value, v) && py_finite(v)) return v;
    }
  }
  PyV v;
  if (!py_loads(value, v) || !py_finite(v)) return std::nullopt;
  return v;
}

bool py_equal_same_type(const PyV& a, const PyV& b) {
  switch (a.k) {
    case PyV::Null: return true;
    case PyV::Bool: return a.b == b.b;
    case PyV::Int: return a.num == b.num;
    case PyV::Float: return a.f == b.f;
    case PyV::Str: return a.s == b.s;
    default: return false;
  }
}

bool coerce_dict(PyV& args, const json::Value& props);

// ParserEngine._coerce_value (in place; returns whether anything changed)
bool coerce_value(PyV& v, const json::Value& sc) {
  if (v.k == PyV::Str) {
    if (auto c = coerce_str(v.s, normalized_types(&sc))) {
      v = std::move(*c);
      return true;
    }
    return false;
  }
  if (v.k == PyV::Dict) {
    const json::Value* np = sc.find("properties");
    return np && np->is_object() && coerce_dict(v, *np);
  }
  if (v.k == PyV::List) {
    const json::Value* it = sc.find("items");
    if (!it || !it->is_object()) return false;
    bool changed = false;
    for (auto& x : v.a) changed = coerce_value(x, *it) || changed;
    return changed;
  }
  const std::string as_str = py_dumps(v);  // numbers, booleans and null dump the same as ASCII
  auto c = coerce_str(as_str, normalized_types(&sc));
  PyV r = c ? std::move(*c) : py_str(as_str);
  if (r.k != v.k || !py_equal_same_type(r, v)) {
    v = std::move(r);
    return true;
  }
  return false;
}

bool coerce_dict(PyV& args, const json::Value& props) {
  bool changed = false;
  for (auto& [k, v] : args.o) {
    const json::Value* sc = props.find(k);
    if (!sc || !sc->is_object()) continue;
    changed = coerce_value(v, *sc) || changed;
  }
  return changed;
}

// find_tool_properties: the "properties" of the named function tool (null when none / empty).
const json::Value* tool_properties(const json::Value& tools, const std::string& name) {
  if (!tools.is_array()) return nullptr;
  for (const auto& t : tools.as_array()) {
    if (!t.is_object()) continue;
    const json::Value* fn = t.find("function");
    if (!fn || !fn->is_object()) continue;
    const json::Value* n = fn->find("name");
    if (!n || !n->is_string() || n->as_string() != name) continue;
    const json::Value* params = fn->find("parameters");
    if (!params || !params->is_object()) return nullptr;
    const json::Value* props = params->find("properties");
    return props && props->is_object() && props->size() > 0 ? props : nullptr;
  }
  return nullptr;
}

// ParserEngine._fix_arg_types
std::string fix_arg_types(const std::string& args_json, const std::string& name, const json::Value& tools) {
  if (!tools.is_array() || tools.size() == 0 || name.empty()) return args_json;
  PyV args;
  if (!py_loads(args_json, args) || args.k != PyV::Dict) return args_json;
  const json::Value* props = tool_properties(tools, name);
  if (!props) return args_json;
  return coerce_dict(args, *props) ? py_dumps(args) : args_json;
}

// MistralParser._extract_args_json
std::string extract_args_json(const std::string& raw) {
  const std::string s = py_strip(raw);
  if (s.empty()) return "{}";
  const size_t n = py_json_raw_decode_len(s);
  return n == std::string::npos ? s : s.substr(0, n);
}

std::string random_call_id() {
  static const char kAlnum[] = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
  static std::mt19937_64 rng(std::random_device{}());
  static std::mutex mu;
  std::lock_guard<std::mutex> lk(mu);
  std::string id(9, 'a');
  for (auto& c : id) c = kAlnum[rng() % 62];
  return id;
}

// ============================================================================================
// Lexer and engine
// ============================================================================================

enum class Term : uint8_t { Content, ThinkStart, ThinkEnd, ToolCalls, Args, OpenBrace, Drop };
enum class St : uint8_t { Content, Reasoning, ToolName, ToolArgs };
enum class Ev : uint8_t { Text, Reasoning, ReasoningEnd, ToolStart, ToolName, Arg, ToolEnd };

struct Event {
  Ev t;
  std::string v;
  int tool;
  Term term = Term::Content;  // Text: the spelling of this control token (matched by id), not text
};

struct LexTok {
  Term t;
  std::string v;
};

// IncrementalLexer over the terminal spellings (every control token's text and "{"), on UTF-8
// bytes: the spellings are ASCII, so byte positions split the text where Python's character
// positions do.
class Lexer {
 public:
  void add(const std::string& lit, Term t) {
    if (lit.empty()) return;
    lits_.emplace_back(lit, t);
    by_first_[static_cast<unsigned char>(lit[0])].push_back(lits_.size() - 1);
    first_[static_cast<unsigned char>(lit[0])] = true;
    max_len_ = std::max(max_len_, lit.size());
    for (size_t i = 1; i < lit.size(); ++i) prefixes_.insert(lit.substr(0, i));
  }
  void reset() { buf_.clear(); }
  const std::string& buffer() const { return buf_; }

  void feed(const std::string& text, std::vector<LexTok>& out) {
    if (buf_.empty() && std::none_of(text.begin(), text.end(), [&](char c) { return first_[static_cast<unsigned char>(c)]; })) {
      if (!text.empty()) out.push_back({Term::Content, text});
      return;
    }
    buf_ += text;
    drain(false, out);
  }
  void flush(std::vector<LexTok>& out) {
    if (!buf_.empty()) drain(true, out);
    if (!buf_.empty()) out.push_back({Term::Content, buf_});
    buf_.clear();
  }

 private:
  void drain(bool final, std::vector<LexTok>& out) {
    const std::string& b = buf_;
    const size_t n = b.size();
    size_t pos = 0;
    auto emit = [&](Term t, size_t end) {
      out.push_back({t, b.substr(pos, end - pos)});
      pos = end;
    };
    while (pos < n) {
      size_t i = pos;
      while (i < n && !first_[static_cast<unsigned char>(b[i])]) ++i;
      if (i == n) {
        emit(Term::Content, n);
        break;
      }
      const auto& cands = by_first_[static_cast<unsigned char>(b[pos])];
      long best = -1;
      for (size_t c : cands)
        if (b.compare(pos, lits_[c].first.size(), lits_[c].first) == 0 &&
            (best < 0 || lits_[c].first.size() > lits_[static_cast<size_t>(best)].first.size()))
          best = static_cast<long>(c);
      if (n - pos < max_len_ && !final && prefixes_.count(b.substr(pos))) {
        if (best >= 0) {
          const std::string rest = b.substr(pos);
          bool longer = false;
          for (size_t c : cands)
            if (lits_[c].first.size() > lits_[static_cast<size_t>(best)].first.size() && lits_[c].first.compare(0, rest.size(), rest) == 0)
              longer = true;
          if (!longer) {
            emit(lits_[static_cast<size_t>(best)].second, pos + lits_[static_cast<size_t>(best)].first.size());
            continue;
          }
        }
        break;
      }
      if (best >= 0) emit(lits_[static_cast<size_t>(best)].second, pos + lits_[static_cast<size_t>(best)].first.size());
      else emit(Term::Content, boundary(pos));
    }
    buf_.erase(0, pos);
  }
  // _find_content_boundary
  size_t boundary(size_t start) const {
    const size_t n = buf_.size();
    for (size_t i = start + 1; i < n; ++i) {
      if (!first_[static_cast<unsigned char>(buf_[i])]) continue;
      const size_t rem = n - i;
      for (const auto& [lit, t] : lits_) {
        const size_t k = std::min(rem, lit.size());
        if (buf_.compare(i, k, lit, 0, k) == 0) return i;
      }
    }
    return n;
  }

  std::vector<std::pair<std::string, Term>> lits_;
  std::array<std::vector<size_t>, 256> by_first_{};
  std::array<bool, 256> first_{};
  std::unordered_set<std::string> prefixes_;
  size_t max_len_ = 0;
  std::string buf_;
};

// StreamingParserEngine with the Mistral (special-token reasoning) configuration, in token-id mode:
// spelled-out terminals in text are content, except "{" (the name/arguments separator).
// skip_tools: the reasoning pass of vLLM's DelegatingParser (skip_tool_parsing), where [TOOL_CALLS]
// only ends reasoning and stays in the content, marked, for the tool pass.
class Engine {
 public:
  Lexer lex;
  St st = St::Content;
  int tool = -1;
  bool skip_tools = false;

  void text(const std::string& s, std::vector<Event>& ev) {
    std::vector<LexTok> toks;
    lex.feed(s, toks);
    process(toks, ev);
  }
  // A control token matched by id (not Drop).
  void special(Term t, const std::string& spelling, std::vector<Event>& ev) {
    std::vector<LexTok> toks;
    lex.flush(toks);
    process(toks, ev);
    on_terminal(t, spelling, ev);
  }
  void finish(std::vector<Event>& ev) {
    std::vector<LexTok> toks;
    lex.flush(toks);
    process(toks, ev);
    if (!args_.empty()) {
      ev.push_back({Ev::Arg, args_, tool});
      args_.clear();
    }
    if (st == St::ToolName || st == St::ToolArgs) {
      if (tool >= 0) ev.push_back({Ev::ToolEnd, "", tool});
      st = St::Content;
    } else if (st == St::Reasoning) {
      ev.push_back({Ev::ReasoningEnd, "", tool});
      st = St::Content;
    }
  }

 private:
  void process(const std::vector<LexTok>& toks, std::vector<Event>& ev) {
    for (const auto& t : toks) {
      if (t.t == Term::OpenBrace) on_terminal(t.t, t.v, ev);
      else if (!t.v.empty()) emit_for_state(t.v, ev);
    }
  }

  void on_terminal(Term t, const std::string& v, std::vector<Event>& ev) {
    struct Tr {
      St next;
      Ev e[2];
      int n;
    };
    std::optional<Tr> tr;
    switch (st) {
      case St::Content:
        if (t == Term::ThinkStart) tr = Tr{St::Reasoning, {}, 0};
        else if (t == Term::ThinkEnd) tr = Tr{St::Content, {}, 0};
        else if (t == Term::ToolCalls) tr = Tr{St::ToolName, {Ev::ReasoningEnd, Ev::ToolStart}, 2};
        break;
      case St::Reasoning:
        if (t == Term::ThinkStart) tr = Tr{St::Reasoning, {}, 0};
        else if (t == Term::ThinkEnd) tr = Tr{St::Content, {Ev::ReasoningEnd}, 1};
        else if (t == Term::ToolCalls) tr = Tr{St::ToolName, {Ev::ReasoningEnd, Ev::ToolStart}, 2};
        break;
      case St::ToolName:
        if (t == Term::Args) tr = Tr{St::ToolArgs, {}, 0};
        else if (t == Term::OpenBrace) tr = Tr{St::ToolArgs, {Ev::Arg}, 1};
        break;
      case St::ToolArgs:
        if (t == Term::ToolCalls) tr = Tr{St::ToolName, {Ev::ToolEnd, Ev::ToolStart}, 2};
        break;
    }
    if (!tr) {
      if (t != Term::Drop) emit_for_state(v, ev, t);
      return;
    }
    if (skip_tools && (t == Term::ToolCalls || t == Term::Args || t == Term::OpenBrace)) {
      // only (Content | Reasoning, [TOOL_CALLS]) is reachable here: it ends reasoning
      if (tr->n > 0 && tr->e[0] == Ev::ReasoningEnd) {
        st = St::Content;
        ev.push_back({Ev::ReasoningEnd, v, tool});
        ev.push_back({Ev::Text, v, tool, t});
      } else {
        emit_for_state(v, ev, t);
      }
      return;
    }
    if (st == St::ToolArgs && tr->next != St::ToolArgs && !args_.empty()) {
      ev.push_back({Ev::Arg, args_, tool});
      args_.clear();
    }
    st = tr->next;
    for (int i = 0; i < tr->n; ++i) {
      if (tr->e[i] == Ev::ToolStart) ++tool;
      ev.push_back({tr->e[i], v, tool});
    }
    if (st == St::ToolArgs) depth_ = 0, in_str_ = false, esc_ = false, safe_ = 0;
  }

  void emit_for_state(const std::string& s, std::vector<Event>& ev, Term term = Term::Content) {
    switch (st) {
      case St::Content: ev.push_back({Ev::Text, s, tool, term}); break;
      case St::Reasoning: ev.push_back({Ev::Reasoning, s, tool}); break;
      case St::ToolName: ev.push_back({Ev::ToolName, s, tool}); break;
      case St::ToolArgs:
        for (char c : s) arg_char(c, ev);
        break;
    }
  }

  // _feed_args_char: streams argument bytes, holding back a closing brace / bracket that returns to
  // depth 0 until something follows it.
  void arg_char(char c, std::vector<Event>& ev) {
    args_ += c;
    if (esc_) {
      esc_ = false;
    } else if (in_str_) {
      if (c == '\\') esc_ = true;
      else if (c == '"') in_str_ = false;
    } else if (c == '"') {
      in_str_ = true;
    } else if (c == '{' || c == '[') {
      ++depth_;
    } else if (c == '}' || c == ']') {
      if (depth_ > 0) --depth_;
      if (depth_ == 0) return;
    }
    safe_ = args_.size();
    // _flush_safe_args (UTF-8 continuation bytes ride along: they never stop a flush)
    ev.push_back({Ev::Arg, args_.substr(0, safe_), tool});
    args_.erase(0, safe_);
    safe_ = 0;
  }

  std::string args_;
  size_t safe_ = 0;
  int depth_ = 0;
  bool in_str_ = false, esc_ = false;
};

}  // namespace

size_t py_json_raw_decode_len(const std::string& s) {
  PyParse j{s};
  PyV v;
  return j.value(v) ? j.p : std::string::npos;
}

MistralToolOptions MistralToolOptions::from_request(const json::Value& b) {
  MistralToolOptions o;
  const json::Value* tools = b.find("tools");
  if (tools && !tools->is_null()) {
    if (!tools->is_array()) throw std::invalid_argument("tools must be an array");
    o.tools = *tools;
  }
  const json::Value* tc = b.find("tool_choice");
  if (tc && tc->is_null()) tc = nullptr;
  if (!tc) {
    o.choice = o.has_tools() ? Choice::Auto : Choice::None;
  } else if (tc->is_string()) {
    const std::string& s = tc->as_string();
    if (s == "none") o.choice = Choice::None;
    else if (s == "auto") o.choice = o.has_tools() ? Choice::Auto : Choice::None;
    else if (s == "required") o.choice = Choice::Required;
    else throw std::invalid_argument("invalid tool_choice: " + s);
  } else if (tc->is_object()) {
    const json::Value* fn = tc->find("function");
    const json::Value* n = fn && fn->is_object() ? fn->find("name") : nullptr;
    if (!n || !n->is_string()) throw std::invalid_argument("tool_choice must name a function: {\"type\": \"function\", \"function\": {\"name\": ...}}");
    o.choice = Choice::Named;
    o.named = n->as_string();
    bool found = false;
    if (o.tools.is_array())
      for (const auto& t : o.tools.as_array())
        if (const json::Value* f = t.find("function"); f && f->is_object())
          if (const json::Value* fname = f->find("name"); fname && fname->is_string() && fname->as_string() == o.named)
            found = true;
    if (o.has_tools() && !found)
      throw std::invalid_argument("the tool " + o.named + " specified in tool_choice does not match any of the specified tools");
  } else {
    throw std::invalid_argument("invalid tool_choice");
  }
  if ((o.choice == Choice::Required || o.choice == Choice::Named) && !o.has_tools())
    throw std::invalid_argument("when using tool_choice, tools must be set");
  if (const json::Value* p = b.find("parallel_tool_calls"); p && p->is_bool()) o.parallel = p->as_bool();
  return o;
}

bool MistralToolOptions::keep_calls() const {
  return choice == Choice::Required || choice == Choice::Named || (choice == Choice::Auto && has_tools());
}

// ============================================================================================
// Events -> deltas (ParserEngine with MistralParser's overrides) and the chat-level rules
// ============================================================================================


namespace {

// ParserEngine's delta state of one engine: tool slots, held-back content and reasoning whitespace.
struct Deltas {
  struct Slot {
    std::string id, name, args;
    bool name_sent = false;
  };
  std::vector<Slot> slots;
  std::string deferred_content, deferred_reasoning;
  bool content_has_nonws = false, reasoning_ended = false, suppress = false, emit_arg_deltas = true;
  const std::function<std::string()>* make_id = nullptr;

  void ensure_id(Slot& s) {
    if (s.id.empty()) s.id = (*make_id)();
  }

  // _emit_name_delta (MistralParser accepts every name, the empty one too)
  void emit_name(int idx, std::vector<MistralToolDelta>& out, const std::string& name) {
    Slot& s = slots[static_cast<size_t>(idx)];
    s.name = name;
    s.name_sent = true;
    ensure_id(s);
    MistralToolDelta d;
    d.index = idx, d.id = s.id, d.has_type = true, d.name = name;
    out.push_back(std::move(d));
  }

  // _handle_arg_chunk with MistralParser's override (re-emits the chunk that sent the name)
  void arg_chunk(const Event& e, std::vector<MistralToolDelta>& out) {
    Slot& s = slots[static_cast<size_t>(e.tool)];
    const bool sent_before = s.name_sent;
    if (!e.v.empty()) s.args += e.v;
    if (!s.name_sent) {
      // with an empty name, _try_extract_name gives the slot's (empty) name, which is accepted
      if (!s.name.empty() || !e.v.empty()) emit_name(e.tool, out, s.name);
    } else if (!e.v.empty() && emit_arg_deltas) {
      MistralToolDelta d;
      d.index = e.tool, d.arguments = e.v;  // no argument converter: the raw text
      out.push_back(std::move(d));
    }
    if (!e.v.empty() && !sent_before && slots[static_cast<size_t>(e.tool)].name_sent) {
      MistralToolDelta d;
      d.index = e.tool, d.arguments = e.v;
      out.push_back(std::move(d));
    }
  }

  // _handle_tool_end (no converter: nothing remains to flush)
  void tool_end(const Event& e, std::vector<MistralToolDelta>& out) {
    if (e.tool >= static_cast<int>(slots.size())) return;
    Slot& s = slots[static_cast<size_t>(e.tool)];
    if (!s.name_sent) {
      s.name_sent = true;
      ensure_id(s);
      MistralToolDelta d;
      d.index = e.tool, d.id = s.id, d.has_type = true, d.name = s.name, d.arguments = "";
      out.push_back(std::move(d));
    }
  }

  static std::vector<MistralToolDelta> coalesce(std::vector<MistralToolDelta> in) {
    std::vector<MistralToolDelta> merged;
    for (auto& d : in) {
      auto it = std::find_if(merged.begin(), merged.end(), [&](const MistralToolDelta& m) { return m.index == d.index; });
      if (it == merged.end()) {
        merged.push_back(std::move(d));
        continue;
      }
      if (!d.id.empty() && it->id.empty()) it->id = d.id;
      if (d.has_type) it->has_type = true;
      if (d.name && !it->name) it->name = d.name;
      if (d.arguments) it->arguments = it->arguments ? *it->arguments + *d.arguments : *d.arguments;
    }
    return merged;
  }

  // _events_to_delta
  std::optional<MistralDelta> to_delta(const std::vector<Event>& events, bool fin) {
    if (events.empty() && deferred_content.empty()) return std::nullopt;
    std::vector<MistralToolDelta> calls;
    std::string content, reasoning;
    const std::string carried = deferred_content;
    bool seen_tool = false;
    for (const auto& e : events) {
      switch (e.t) {
        case Ev::Text:
          if (seen_tool) deferred_content += e.v;
          else content += e.v;
          break;
        case Ev::Reasoning: reasoning += e.v; break;
        case Ev::ReasoningEnd: reasoning_ended = true; break;
        case Ev::ToolStart:
          if (!suppress) {
            seen_tool = true;
            while (static_cast<int>(slots.size()) <= e.tool) slots.emplace_back();
          }
          break;
        case Ev::ToolName:
          if (!suppress) {
            seen_tool = true;
            slots[static_cast<size_t>(e.tool)].name += e.v;
          }
          break;
        case Ev::Arg:
          if (!suppress) {
            seen_tool = true;
            arg_chunk(e, calls);
          }
          break;
        case Ev::ToolEnd:
          if (!suppress) {
            seen_tool = true;
            tool_end(e, calls);
          }
          break;
      }
    }
    if (calls.size() > 1) calls = coalesce(std::move(calls));
    if (!deferred_content.empty() && (!seen_tool || calls.empty())) {
      const std::string now = deferred_content.substr(carried.size());
      content = carried + content + now;
      deferred_content.clear();
    }
    if (!content_has_nonws && !content.empty()) {
      if (!py_strip(content).empty()) content_has_nonws = true;
      else if (!slots.empty()) content.clear();  // drop_whitespace_only_content_before_tools
      else if (!fin) deferred_content = content, content.clear();
    }
    if (content.empty() && calls.empty() && reasoning.empty()) return std::nullopt;
    MistralDelta d;
    if (!content.empty()) d.content = content;
    if (!reasoning.empty()) d.reasoning = reasoning;
    d.tool_calls = std::move(calls);
    return d;
  }

  // _strip_trailing_reasoning
  std::optional<MistralDelta> strip_reasoning(std::optional<MistralDelta> d) {
    if (d && d->reasoning) {
      const std::string combined = deferred_reasoning + *d->reasoning;
      const std::string trimmed = tok::py_rstrip(combined);
      deferred_reasoning = combined.substr(trimmed.size());
      if (trimmed.empty()) d->reasoning.reset();
      else d->reasoning = trimmed;
      if (!d->reasoning && !d->content && d->tool_calls.empty()) return std::nullopt;
    } else if (!deferred_reasoning.empty() && reasoning_ended) {
      deferred_reasoning.clear();
    }
    return d;
  }

  // _build_extracted_result: the calls of the complete reply
  std::vector<MistralCall> calls(const json::Value& tools) {
    std::vector<MistralCall> out;
    for (auto& s : slots) {
      if (s.name.empty() && s.args.empty()) continue;
      const std::string name = py_strip(s.name);
      std::string args = py_strip(s.args).empty() ? "{}" : extract_args_json(s.args);
      ensure_id(s);
      out.push_back({s.id, name, fix_arg_types(args, name, tools)});
    }
    return out;
  }
};

void merge_into(MistralDelta& d, MistralDelta&& f) {
  if (f.content) d.content = d.content.value_or("") + *f.content;
  if (f.reasoning) d.reasoning = d.reasoning.value_or("") + *f.reasoning;
  for (auto& t : f.tool_calls) d.tool_calls.push_back(std::move(t));
}

}  // namespace

struct MistralOutput::Impl {
  const tok::Tokenizer& tk;
  MistralToolOptions opt;
  bool streaming;
  std::function<std::string()> make_id;
  std::array<Term, 1024> term_of{};
  int32_t first_base;
  Engine eng;
  tok::StreamDecoder dec;
  Deltas ds;
  long tokens = 0;
  bool tools_streamed = false, finished = false;
  // vLLM's DelegatingParser runs a reasoning engine until reasoning ends, then a fresh tool engine on
  // the rest: the streamed whitespace state (deferred and leading content) starts over there.
  bool reasoning_phase = true;
  int32_t think_id = -1, think_end_id = -1, calls_id = -1;
  std::vector<Event> pass1;  // non-streaming: the reasoning pass's events
  std::optional<MistralMessage> msg;

  Impl(const tok::Tokenizer& t, MistralToolOptions o, bool s, std::function<std::string()> mk)
      : tk(t), opt(std::move(o)), streaming(s),
        make_id(mk ? std::move(mk) : std::function<std::string()>(random_call_id)), dec(t) {
    first_base = std::min<int32_t>(tk.first_base_id(), static_cast<int32_t>(term_of.size()));
    const std::pair<const char*, Term> named[] = {
        {"[THINK]", Term::ThinkStart}, {"[/THINK]", Term::ThinkEnd}, {"[TOOL_CALLS]", Term::ToolCalls}, {"[ARGS]", Term::Args}};
    for (int32_t id = 0; id < first_base; ++id) term_of[static_cast<size_t>(id)] = Term::Drop;
    for (const auto& [str, term] : named) {
      const int32_t id = tk.special_id(str);
      if (id < 0 || id >= first_base) throw std::runtime_error(std::string("tokenizer has no ") + str);
      term_of[static_cast<size_t>(id)] = term;
      if (term == Term::ThinkStart) think_id = id;
      else if (term == Term::ThinkEnd) think_end_id = id;
      else if (term == Term::ToolCalls) calls_id = id;
    }
    init(eng);
    eng.skip_tools = !streaming;  // the complete reply: vLLM's reasoning pass first, the tool pass on its content
    ds.make_id = &make_id;
    ds.suppress = suppress();
  }

  bool suppress() const { return opt.choice == MistralToolOptions::Choice::None && opt.has_tools(); }

  void init(Engine& e) const {
    for (int32_t id = 0; id < first_base; ++id) e.lex.add(std::string(tk.token_bytes(id)), term_of[static_cast<size_t>(id)]);
    e.lex.add("{", Term::OpenBrace);
  }

  void feed(int32_t id, std::vector<Event>& ev) {
    ++tokens;
    if (id >= 0 && id < first_base) {
      const Term t = term_of[static_cast<size_t>(id)];
      if (t == Term::Drop) return;  // other control tokens are not text
      const std::string pend = dec.finish();
      if (!pend.empty()) eng.text(pend, ev);
      eng.special(t, std::string(tk.token_bytes(id)), ev);
    } else {
      const std::string s = dec.push(id);
      if (!s.empty()) eng.text(s, ev);
    }
  }
  void end(std::vector<Event>& ev) {
    const std::string pend = dec.finish();
    if (!pend.empty()) eng.text(pend, ev);
    eng.finish(ev);
    finished = true;
  }

  // DelegatingParser.parse_delta (one engine) and the chat stream processor. `fin`: the events of the
  // end of generation, parsed as the engine flush vLLM merges into the last delta.
  // The parser's delta for this token's events, with the phase switch of DelegatingParser.parse_delta:
  // when reasoning ends, the reasoning engine is flushed and its content (the text up to the switch
  // and any deferred whitespace) goes on as text into a fresh tool engine, which parses the rest.
  std::optional<MistralDelta> parse(const std::vector<Event>& ev) {
    if (!reasoning_phase) return ds.strip_reasoning(ds.to_delta(ev, false));
    const auto it = std::find_if(ev.begin(), ev.end(), [](const Event& e) { return e.t == Ev::ReasoningEnd; });
    if (it == ev.end()) return ds.strip_reasoning(ds.to_delta(ev, false));
    reasoning_phase = false;
    const std::vector<Event> pre(ev.begin(), it + 1), post(it + 1, ev.end());
    std::optional<MistralDelta> d1 = ds.strip_reasoning(ds.to_delta(pre, false));
    std::string text = d1 && d1->content ? *d1->content : "";
    if (const auto fl = ds.to_delta({}, true); fl && fl->content) text += *fl->content;
    Deltas fresh;
    fresh.make_id = ds.make_id, fresh.suppress = ds.suppress;
    ds = std::move(fresh);
    std::vector<Event> ev2;
    if (!text.empty()) ev2.push_back({Ev::Text, text, -1});
    ev2.insert(ev2.end(), post.begin(), post.end());
    std::optional<MistralDelta> d = ds.strip_reasoning(ds.to_delta(ev2, false));
    if (d1 && d1->reasoning) {
      if (!d) d = MistralDelta{};
      if (!d->reasoning) d->reasoning = d1->reasoning;
    }
    return d;
  }

  std::optional<MistralDelta> deliver(const std::vector<Event>& ev, const std::vector<Event>* fin) {
    std::optional<MistralDelta> d = parse(ev);
    if (d && opt.choice == MistralToolOptions::Choice::None) d->tool_calls.clear();  // the delta stays
    if (fin) {
      // finalize_generation: the last call delta gets its arguments ("" plus nothing unstreamed)
      if (d && !d->tool_calls.empty() && !d->tool_calls.back().arguments) d->tool_calls.back().arguments = "";
      if (!fin->empty() || !ds.deferred_content.empty())
        if (auto f = ds.to_delta(*fin, true)) {
          if (!d) d = std::move(f);
          else merge_into(*d, std::move(*f));
        }
    }
    if (d && !d->tool_calls.empty()) {
      if (opt.keep_calls()) {
        tools_streamed = true;
      } else {
        d->tool_calls.clear();
        if (!d->content && !d->reasoning) d.reset();
      }
    }
    if (d && !opt.parallel)
      d->tool_calls.erase(std::remove_if(d->tool_calls.begin(), d->tool_calls.end(),
                                         [](const MistralToolDelta& t) { return t.index != 0; }),
                          d->tool_calls.end());
    return d;
  }

  // The complete reply: DelegatingParser.parse = the reasoning pass (extract_reasoning) and the tool
  // pass on its content (_extract_tool_calls -> extract_tool_calls_from_content), then
  // assemble_chat_message_fields.
  MistralMessage build() {
    if (!finished) end(pass1);
    std::string reasoning_all, content_all;
    for (const auto& e : pass1) {
      if (e.t == Ev::Reasoning) reasoning_all += e.v;
      else if (e.t == Ev::Text) content_all += e.v;
    }
    MistralMessage m;
    if (const std::string r = tok::py_rstrip(reasoning_all); !r.empty()) m.reasoning = r;

    Engine e2;
    init(e2);
    std::vector<Event> ev2;
    for (const auto& e : pass1) {
      if (e.t != Ev::Text) continue;
      if (e.term == Term::Content) e2.text(e.v, ev2);
      else e2.special(e.term, e.v, ev2);
    }
    e2.finish(ev2);
    Deltas d2;
    d2.make_id = &make_id;
    d2.suppress = suppress();
    d2.emit_arg_deltas = false;
    const std::optional<MistralDelta> d = d2.to_delta(ev2, true);
    std::vector<MistralCall> calls = d2.calls(opt.tools);
    std::optional<std::string> parsed;  // _strip_content_whitespace
    if (d && d->content) {
      const std::string c = calls.empty() ? *d->content : py_strip(*d->content);
      if (!c.empty()) parsed = c;
    }
    const bool forced = opt.choice == MistralToolOptions::Choice::Required || opt.choice == MistralToolOptions::Choice::Named;
    std::optional<std::string> content;
    if (opt.choice == MistralToolOptions::Choice::None) {
      calls.clear();
      content = parsed;
    } else if (!calls.empty()) {
      content = parsed;
    } else if (forced && py_strip(content_all).empty()) {
      content.reset();
    } else {
      content = parsed;
    }
    if (!opt.keep_calls()) calls.clear();
    if (forced && !content) content = "";
    if (!opt.parallel && calls.size() > 1) calls.resize(1);
    m.content = content;
    m.tool_calls = std::move(calls);
    return m;
  }
};

MistralOutput::MistralOutput(const tok::Tokenizer& tk, MistralToolOptions opt, bool streaming,
                             std::function<std::string()> make_id)
    : p_(std::make_unique<Impl>(tk, std::move(opt), streaming, std::move(make_id))) {}

MistralOutput::~MistralOutput() = default;

void MistralOutput::set_prompt(const std::vector<int32_t>& prompt) {
  for (auto it = prompt.rbegin(); it != prompt.rend(); ++it) {
    if (*it == p_->think_id) break;
    if (*it == p_->think_end_id || *it == p_->calls_id) {
      p_->reasoning_phase = false;
      break;
    }
  }
}

std::optional<MistralDelta> MistralOutput::push(int32_t id, bool last) {
  if (p_->finished) return std::nullopt;
  std::vector<Event> ev;
  p_->feed(id, ev);
  if (!p_->streaming) {
    p_->pass1.insert(p_->pass1.end(), ev.begin(), ev.end());
    if (last) p_->end(p_->pass1);
    return std::nullopt;
  }
  if (!last) return p_->deliver(ev, nullptr);
  std::vector<Event> fin;
  p_->end(fin);
  return p_->deliver(ev, &fin);
}

std::optional<MistralDelta> MistralOutput::finish() {
  if (p_->finished) return std::nullopt;
  if (!p_->streaming) {
    p_->end(p_->pass1);
    return std::nullopt;
  }
  const bool none = p_->tokens == 0;
  std::vector<Event> fin;
  p_->end(fin);
  if (none) return MistralDelta{};  // finished without output: the final chunk has an empty delta
  return p_->deliver({}, &fin);
}

MistralMessage MistralOutput::message() {
  if (!p_->msg) p_->msg = p_->build();
  return *p_->msg;
}

std::string MistralOutput::finish_reason(const std::string& engine_reason) const {
  const bool made = p_->streaming ? p_->tools_streamed : (p_->msg && !p_->msg->tool_calls.empty());
  if (made && engine_reason == "stop" && p_->opt.choice != MistralToolOptions::Choice::Named) return "tool_calls";
  return engine_reason;
}

}  // namespace crocinfer::serve

// SPDX-License-Identifier: Apache-2.0
#include "io/json.h"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace crocinfer::json {

Value Value::make_bool(bool b) {
  Value v;
  v.type_ = Type::Bool;
  v.b_ = b;
  return v;
}
Value Value::make_int(int64_t x) {
  Value v;
  v.type_ = Type::Int;
  v.i_ = x;
  return v;
}
Value Value::make_double(double x) {
  Value v;
  v.type_ = Type::Double;
  v.d_ = x;
  return v;
}
Value Value::make_string(std::string s) {
  Value v;
  v.type_ = Type::String;
  v.s_ = std::move(s);
  return v;
}
Value Value::make_array() {
  Value v;
  v.type_ = Type::Array;
  return v;
}
Value Value::make_object() {
  Value v;
  v.type_ = Type::Object;
  return v;
}

static const char* type_name(Value::Type t) {
  switch (t) {
    case Value::Type::Null: return "null";
    case Value::Type::Bool: return "bool";
    case Value::Type::Int: return "int";
    case Value::Type::Double: return "double";
    case Value::Type::String: return "string";
    case Value::Type::Array: return "array";
    case Value::Type::Object: return "object";
  }
  return "?";
}

static void want(const Value& v, Value::Type t) {
  if (v.type() != t) throw std::runtime_error(std::string("json: expected ") + type_name(t) + ", got " + type_name(v.type()));
}

bool Value::as_bool() const {
  want(*this, Type::Bool);
  return b_;
}
int64_t Value::as_int() const {
  if (type_ == Type::Double && std::floor(d_) == d_ && std::fabs(d_) < 9.0e18) return static_cast<int64_t>(d_);
  want(*this, Type::Int);
  return i_;
}
double Value::as_double() const {
  if (type_ == Type::Int) return static_cast<double>(i_);
  want(*this, Type::Double);
  return d_;
}
const std::string& Value::as_string() const {
  want(*this, Type::String);
  return s_;
}
const std::vector<Value>& Value::as_array() const {
  want(*this, Type::Array);
  return a_;
}
std::vector<Value>& Value::as_array() {
  want(*this, Type::Array);
  return a_;
}
const std::vector<std::pair<std::string, Value>>& Value::as_object() const {
  want(*this, Type::Object);
  return o_;
}

const Value* Value::find(std::string_view key) const {
  if (type_ != Type::Object) return nullptr;
  for (auto it = o_.rbegin(); it != o_.rend(); ++it)
    if (it->first == key) return &it->second;
  return nullptr;
}

const Value& Value::at(std::string_view key) const {
  const Value* v = find(key);
  if (!v) throw std::runtime_error("json: missing key '" + std::string(key) + "'");
  return *v;
}

size_t Value::size() const {
  if (type_ == Type::Array) return a_.size();
  if (type_ == Type::Object) return o_.size();
  if (type_ == Type::String) return s_.size();
  return 0;
}

void Value::push_back(Value v) {
  want(*this, Type::Array);
  a_.push_back(std::move(v));
}

void Value::set(std::string key, Value v) {
  want(*this, Type::Object);
  for (auto& kv : o_)
    if (kv.first == key) {
      kv.second = std::move(v);
      return;
    }
  o_.emplace_back(std::move(key), std::move(v));
}

namespace {

struct Parser {
  std::string_view t;
  size_t p = 0;
  int depth = 0;

  [[noreturn]] void fail(const char* what) const {
    throw std::runtime_error("json: " + std::string(what) + " at offset " + std::to_string(p));
  }

  void ws() {
    while (p < t.size() && (t[p] == ' ' || t[p] == '\t' || t[p] == '\n' || t[p] == '\r')) ++p;
  }

  bool lit(std::string_view s) {
    if (t.substr(p, s.size()) == s) {
      p += s.size();
      return true;
    }
    return false;
  }

  static void put_utf8(std::string& out, uint32_t cp) {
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

  uint32_t hex4() {
    if (p + 4 > t.size()) fail("short \\u escape");
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
      char c = t[p++];
      v <<= 4;
      if (c >= '0' && c <= '9') v |= c - '0';
      else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
      else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
      else fail("bad hex digit");
    }
    return v;
  }

  std::string str() {
    if (p >= t.size() || t[p] != '"') fail("expected string");
    ++p;
    std::string out;
    while (true) {
      if (p >= t.size()) fail("unterminated string");
      char c = t[p++];
      if (c == '"') break;
      if (static_cast<unsigned char>(c) < 0x20) fail("control character in string");
      if (c != '\\') {
        out += c;
        continue;
      }
      if (p >= t.size()) fail("bad escape");
      char e = t[p++];
      switch (e) {
        case '"': out += '"'; break;
        case '\\': out += '\\'; break;
        case '/': out += '/'; break;
        case 'b': out += '\b'; break;
        case 'f': out += '\f'; break;
        case 'n': out += '\n'; break;
        case 'r': out += '\r'; break;
        case 't': out += '\t'; break;
        case 'u': {
          uint32_t cp = hex4();
          if (cp >= 0xD800 && cp < 0xDC00 && p + 6 <= t.size() && t[p] == '\\' && t[p + 1] == 'u') {
            size_t save = p;
            p += 2;
            uint32_t lo = hex4();
            if (lo >= 0xDC00 && lo < 0xE000) cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
            else p = save;  // lone high surrogate: encoded as is below
          }
          put_utf8(out, cp);  // lone surrogates become (invalid) 3-byte sequences, like WTF-8
          break;
        }
        default: fail("bad escape");
      }
    }
    return out;
  }

  Value num() {
    size_t s = p;
    bool integral = true;
    if (p < t.size() && t[p] == '-') ++p;
    while (p < t.size() && t[p] >= '0' && t[p] <= '9') ++p;
    if (p < t.size() && t[p] == '.') {
      integral = false;
      ++p;
      while (p < t.size() && t[p] >= '0' && t[p] <= '9') ++p;
    }
    if (p < t.size() && (t[p] == 'e' || t[p] == 'E')) {
      integral = false;
      ++p;
      if (p < t.size() && (t[p] == '+' || t[p] == '-')) ++p;
      while (p < t.size() && t[p] >= '0' && t[p] <= '9') ++p;
    }
    std::string tok(t.substr(s, p - s));
    if (tok.empty() || tok == "-") fail("bad number");
    if (integral) {
      errno = 0;
      char* end = nullptr;
      long long v = std::strtoll(tok.c_str(), &end, 10);
      if (errno == 0 && end && *end == 0) return Value::make_int(v);
    }
    return Value::make_double(std::strtod(tok.c_str(), nullptr));
  }

  Value val() {
    if (++depth > 256) fail("nesting too deep");
    ws();
    if (p >= t.size()) fail("unexpected end");
    Value out;
    char c = t[p];
    if (c == '{') {
      ++p;
      out = Value::make_object();
      ws();
      if (p < t.size() && t[p] == '}') {
        ++p;
      } else {
        while (true) {
          ws();
          std::string k = str();
          ws();
          if (p >= t.size() || t[p] != ':') fail("expected ':'");
          ++p;
          Value v = val();
          // Keep duplicates out of the order list; last one wins (like Python's json).
          out.set(std::move(k), std::move(v));
          ws();
          if (p < t.size() && t[p] == ',') {
            ++p;
            continue;
          }
          if (p < t.size() && t[p] == '}') {
            ++p;
            break;
          }
          fail("expected ',' or '}'");
        }
      }
    } else if (c == '[') {
      ++p;
      out = Value::make_array();
      ws();
      if (p < t.size() && t[p] == ']') {
        ++p;
      } else {
        while (true) {
          out.push_back(val());
          ws();
          if (p < t.size() && t[p] == ',') {
            ++p;
            continue;
          }
          if (p < t.size() && t[p] == ']') {
            ++p;
            break;
          }
          fail("expected ',' or ']'");
        }
      }
    } else if (c == '"') {
      out = Value::make_string(str());
    } else if (lit("true")) {
      out = Value::make_bool(true);
    } else if (lit("false")) {
      out = Value::make_bool(false);
    } else if (lit("null")) {
      out = Value();
    } else if (lit("NaN")) {
      out = Value::make_double(NAN);
    } else if (lit("Infinity")) {
      out = Value::make_double(INFINITY);
    } else if (lit("-Infinity")) {
      out = Value::make_double(-INFINITY);
    } else {
      out = num();
    }
    --depth;
    return out;
  }
};

void dump_to(std::string& o, const Value& v) {
  switch (v.type()) {
    case Value::Type::Null: o += "null"; break;
    case Value::Type::Bool: o += v.as_bool() ? "true" : "false"; break;
    case Value::Type::Int: o += std::to_string(v.as_int()); break;
    case Value::Type::Double: {
      char buf[40];
      std::snprintf(buf, sizeof(buf), "%.17g", v.as_double());
      o += buf;
      break;
    }
    case Value::Type::String: o += quote(v.as_string()); break;
    case Value::Type::Array: {
      o += '[';
      bool first = true;
      for (const auto& e : v.as_array()) {
        if (!first) o += ',';
        first = false;
        dump_to(o, e);
      }
      o += ']';
      break;
    }
    case Value::Type::Object: {
      o += '{';
      bool first = true;
      for (const auto& kv : v.as_object()) {
        if (!first) o += ',';
        first = false;
        o += quote(kv.first);
        o += ':';
        dump_to(o, kv.second);
      }
      o += '}';
      break;
    }
  }
}

}  // namespace

Value parse(std::string_view text) {
  Parser ps{text};
  Value v = ps.val();
  ps.ws();
  if (ps.p != text.size()) ps.fail("trailing characters");
  return v;
}

std::string quote(std::string_view s) {
  std::string o;
  o.reserve(s.size() + 2);
  o += '"';
  for (char c : s) {
    unsigned char u = static_cast<unsigned char>(c);
    switch (c) {
      case '"': o += "\\\""; break;
      case '\\': o += "\\\\"; break;
      case '\n': o += "\\n"; break;
      case '\r': o += "\\r"; break;
      case '\t': o += "\\t"; break;
      case '\b': o += "\\b"; break;
      case '\f': o += "\\f"; break;
      default:
        if (u < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", u);
          o += buf;
        } else {
          o += c;
        }
    }
  }
  o += '"';
  return o;
}

std::string dump(const Value& v) {
  std::string o;
  dump_to(o, v);
  return o;
}

}  // namespace crocinfer::json

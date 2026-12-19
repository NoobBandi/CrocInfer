// SPDX-License-Identifier: Apache-2.0
// Translated from the Qwen4 checkpoint's qwen4_detector.py (Apache-2.0, Copyright 2026 Alibaba Cloud);
// see NOTICE.
#include "server/tool_parser.h"

#include <cmath>
#include <optional>

#include "tokenizer/chat_template.h"

namespace crocinfer::serve {
namespace {

constexpr std::string_view kOpen = "<tool_call>", kClose = "</tool_call>";

bool at(const std::string& s, size_t p, std::string_view w) { return p <= s.size() && s.compare(p, w.size(), w) == 0; }

// \r?\n at p: the position after it, or npos.
size_t newline(const std::string& s, size_t p) {
  if (p < s.size() && s[p] == '\r') ++p;
  return p < s.size() && s[p] == '\n' ? p + 1 : std::string::npos;
}

// First q >= from with s[q..] == tag followed by \r?\n: returns q, and *after the position past the newline.
size_t find_tag_nl(const std::string& s, size_t from, std::string_view tag, size_t* after) {
  for (size_t q = s.find(tag, from); q != std::string::npos; q = s.find(tag, q + 1)) {
    const size_t n = newline(s, q + tag.size());
    if (n != std::string::npos) {
      *after = n;
      return q;
    }
  }
  return std::string::npos;
}

struct RawCall {
  std::string name, body;
  size_t end;
};

// _CALL_RE at p (p is at "<tool_call>").
std::optional<RawCall> match_call(const std::string& s, size_t p) {
  if (!at(s, p, kOpen)) return std::nullopt;
  size_t q = newline(s, p + kOpen.size());
  if (q == std::string::npos || !at(s, q, "<function=")) return std::nullopt;
  q += 10;
  size_t body0;
  const size_t gt = find_tag_nl(s, q, ">", &body0);  // the shortest name: the first ">\n"
  if (gt == std::string::npos) return std::nullopt;
  for (size_t f = s.find("</function>", body0); f != std::string::npos; f = s.find("</function>", f + 1)) {
    const size_t n = newline(s, f + 11);
    if (n != std::string::npos && at(s, n, kClose)) return RawCall{s.substr(q, gt - q), s.substr(body0, f - body0), n + kClose.size()};
  }
  return std::nullopt;
}

std::vector<RawCall> all_calls(const std::string& s, size_t from) {
  std::vector<RawCall> out;
  for (size_t p = s.find(kOpen, from); p != std::string::npos;) {
    if (auto c = match_call(s, p)) {
      out.push_back(*c);
      p = s.find(kOpen, c->end);
    } else {
      p = s.find(kOpen, p + 1);
    }
  }
  return out;
}

std::string py_strip(const std::string& s) { return tok::py_rstrip(tok::py_lstrip(s)); }

// _schema_type
std::string schema_type(const json::Value* sc) {
  if (!sc || !sc->is_object()) return "";
  if (const json::Value* t = sc->find("type")) {
    if (t->is_string()) {
      std::string r = t->as_string();
      for (auto& c : r) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
      return r;
    }
    if (t->is_array()) {
      for (const auto& x : t->as_array()) {
        if (x.is_null()) continue;
        std::string r = x.is_string() ? x.as_string() : json::dump(x);
        if (r == "null") continue;
        for (auto& c : r) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return r;
      }
      return "null";
    }
  }
  for (const char* k : {"anyOf", "oneOf"}) {
    const json::Value* ch = sc->find(k);
    if (ch && ch->is_array()) {
      for (const auto& c : ch->as_array()) {
        const std::string r = schema_type(&c);
        if (!r.empty() && r != "null") return r;
      }
      return "";
    }
  }
  if (sc->find("properties")) return "object";
  if (sc->find("items")) return "array";
  if (const json::Value* e = sc->find("enum"); e && e->is_array()) {
    std::vector<const json::Value*> v;
    for (const auto& x : e->as_array())
      if (!x.is_null()) v.push_back(&x);
    if (v.empty()) return "null";
    auto all = [&](auto pred) {
      for (auto* x : v)
        if (!pred(*x)) return false;
      return true;
    };
    if (all([](const json::Value& x) { return x.is_string(); })) return "string";
    if (all([](const json::Value& x) { return x.is_bool(); })) return "boolean";
    if (all([](const json::Value& x) { return x.is_int(); })) return "integer";
    if (all([](const json::Value& x) { return x.is_number(); })) return "number";
  }
  return "";
}

// _decode_value
json::Value decode_value(const std::string& raw, const json::Value* sc) {
  const std::string kind = schema_type(sc);
  const json::Value as_raw = json::Value::make_string(raw);
  if (kind == "string") return as_raw;
  json::Value v;
  try {
    v = json::parse(raw);
  } catch (const std::exception&) {
    return as_raw;
  }
  if (kind == "integer") {
    if (v.is_int()) return v;
    if (v.type() == json::Value::Type::Double && std::isfinite(v.as_double()) && std::floor(v.as_double()) == v.as_double() &&
        std::fabs(v.as_double()) < 9.0e18)
      return json::Value::make_int(static_cast<int64_t>(v.as_double()));
    return as_raw;
  }
  if (kind == "number") return v.is_number() ? v : as_raw;
  if (kind == "boolean") return v.is_bool() ? v : as_raw;
  if (kind == "object") return v.is_object() ? v : as_raw;
  if (kind == "array") return v.is_array() ? v : as_raw;
  if (kind == "null") return v.is_null() ? v : as_raw;
  return v;
}

// _properties: the parameter schemas of `name` among tools of type "function".
const json::Value* properties(const std::string& name, const json::Value& tools) {
  if (!tools.is_array()) return nullptr;
  for (const auto& t : tools.as_array()) {
    if (!t.is_object()) continue;
    const json::Value* type = t.find("type");
    if (!type || !type->is_string() || type->as_string() != "function") continue;
    const json::Value* fn = t.find("function");
    if (!fn || !fn->is_object()) continue;
    const json::Value* n = fn->find("name");
    if (!n || !n->is_string() || n->as_string() != name) continue;
    const json::Value* params = fn->find("parameters");
    if (!params || !params->is_object()) return nullptr;
    const json::Value* props = params->find("properties");
    return props && props->is_object() ? props : nullptr;
  }
  return nullptr;
}

std::optional<ToolCallOut> decode_call(const std::string& name_raw, std::string body, const json::Value& tools) {
  for (size_t p = body.find("\r\n"); p != std::string::npos; p = body.find("\r\n", p)) body.replace(p, 2, "\n");
  const std::string name = py_strip(name_raw);
  if (name.empty()) return std::nullopt;
  const json::Value* props = properties(name, tools);
  json::Value args = json::Value::make_object();
  // _ARG_RE: (?:^|\n)<parameter=KEY>\nVALUE\n</parameter>, non-overlapping from the left
  for (size_t i = 0; i < body.size();) {
    size_t k0 = std::string::npos;
    if (i == 0 && at(body, 0, "<parameter=")) k0 = 11;
    else if (body[i] == '\n' && at(body, i + 1, "<parameter=")) k0 = i + 12;
    if (k0 == std::string::npos) {
      ++i;
      continue;
    }
    size_t v0;
    const size_t gt = find_tag_nl(body, k0, ">", &v0);
    const size_t v1 = gt == std::string::npos ? gt : body.find("\n</parameter>", v0);
    if (v1 == std::string::npos) {
      ++i;
      continue;
    }
    const std::string key = body.substr(k0, gt - k0);
    const json::Value* sc = props ? props->find(key) : nullptr;
    // a repeated key keeps its first place and takes the last value, as a Python dict does
    args.set(key, decode_value(body.substr(v0, v1 - v0), sc));
    i = v1 + 13;
  }
  return ToolCallOut{name, tok::py_json_dumps(args)};
}

// How many trailing bytes of s could start "<tool_call>".
size_t partial_open_suffix(const std::string& s) {
  for (size_t n = std::min(s.size(), kOpen.size() - 1); n > 0; --n)
    if (kOpen.compare(0, n, s, s.size() - n, n) == 0) return n;
  return 0;
}

}  // namespace

std::vector<ToolCallOut> parse_tool_calls(const std::string& text, const json::Value& tools) {
  std::vector<ToolCallOut> out;
  for (const auto& c : all_calls(text, 0))
    if (auto d = decode_call(c.name, c.body, tools)) out.push_back(std::move(*d));
  return out;
}

ToolParse ToolStream::push(const std::string& text) {
  ToolParse r;
  buf_ += text;
  if (open_ == std::string::npos) open_ = buf_.find(kOpen, normal_pos_ > kOpen.size() ? normal_pos_ - kOpen.size() : 0);
  const size_t limit = open_ != std::string::npos ? open_ : buf_.size() - partial_open_suffix(buf_);
  if (limit > normal_pos_) {
    r.content = buf_.substr(normal_pos_, limit - normal_pos_);
    normal_pos_ = limit;
  }
  if (open_ != std::string::npos) {
    std::vector<ToolCallOut> parsed;
    for (const auto& c : all_calls(buf_, open_))
      if (auto d = decode_call(c.name, c.body, tools_)) parsed.push_back(std::move(*d));
    for (size_t i = static_cast<size_t>(emitted_); i < parsed.size(); ++i) r.calls.push_back(parsed[i]);
    emitted_ = static_cast<int>(parsed.size());
  }
  return r;
}

ToolParse ToolStream::finish() {
  ToolParse r = push("");
  if (open_ == std::string::npos) {
    r.content += buf_.substr(normal_pos_);
    normal_pos_ = buf_.size();
  }
  return r;
}

}  // namespace crocinfer::serve

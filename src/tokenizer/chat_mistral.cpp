// SPDX-License-Identifier: Apache-2.0
// Re-implements request checks and rendering of vLLM (Apache-2.0, Copyright contributors to the vLLM project)
// and mistral-common (Apache-2.0, Copyright Mistral AI), including their error messages; see NOTICE.
#include "tokenizer/chat_mistral.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <map>
#include <stdexcept>

#include "io/safetensors.h"
#include "tokenizer/chat_template.h"
#include "tokenizer/pretokenize.h"

namespace crocinfer::tok {
namespace {

[[noreturn]] void bad(const std::string& what) { throw std::invalid_argument(what); }

// ---- Python-compatible helpers ---------------------------------------------------------------------

// json.dumps(str) of a Python list of strings: ['low', 'high', 'max'] as str(list) prints it.
std::string py_str_list(const std::vector<std::string>& v) {
  std::string o = "[";
  for (size_t i = 0; i < v.size(); ++i) o += (i ? ", '" : "'") + v[i] + "'";
  return o + "]";
}

size_t code_points(const std::string& s) {
  size_t n = 0;
  for (size_t i = 0; i < s.size(); ++n) {
    uint32_t cp;
    i += utf8_next(s, i, &cp);
  }
  return n;
}

// s[-n:] on code points.
std::string last_code_points(const std::string& s, size_t n) {
  const size_t total = code_points(s);
  if (total <= n) return s;
  size_t i = 0;
  for (size_t k = 0; k < total - n; ++k) {
    uint32_t cp;
    i += utf8_next(s, i, &cp);
  }
  return s.substr(i);
}

// re.match(r"^[a-zA-Z0-9_-]{1,64}$", s): "$" also matches before one trailing newline.
bool valid_name(const std::string& s) {
  std::string_view v(s);
  if (!v.empty() && v.back() == '\n') v.remove_suffix(1);
  if (v.empty() || v.size() > 64) return false;
  for (char c : v)
    if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-')) return false;
  return true;
}

std::string rstrip_spaces(const std::string& s) {
  size_t n = s.size();
  while (n > 0 && s[n - 1] == ' ') --n;
  return s.substr(0, n);
}

// Strict scanner of Python's json.loads that writes json.dumps(value, ensure_ascii=False) directly.
struct PyJson {
  std::string_view t;
  size_t p = 0;
  int depth = 0;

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

  bool str(std::string* out) {  // at the opening quote
    ++p;
    while (true) {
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
          if (cp >= 0xD800 && cp <= 0xDBFF && t.substr(p, 2) == "\\u") {
            const size_t save = p;
            p += 2;
            uint32_t lo;
            if (hex4(&lo) && lo >= 0xDC00 && lo <= 0xDFFF) cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
            else p = save;
          }
          // Python keeps a lone surrogate in the str, and encoding the prompt then fails.
          if (cp >= 0xD800 && cp <= 0xDFFF) bad("tool call arguments contain a lone surrogate");
          put_utf8(*out, cp);
          break;
        }
        default: return false;
      }
    }
  }

  bool number(std::string* out) {
    const size_t s = p;
    if (p < t.size() && t[p] == '-') ++p;
    if (p >= t.size() || !digit(t[p])) {
      p = s;  // "-Infinity" is tried next
      return false;
    }
    if (t[p] == '0') ++p;
    else
      while (p < t.size() && digit(t[p])) ++p;
    bool is_float = false;
    if (p + 1 < t.size() && t[p] == '.' && digit(t[p + 1])) {
      is_float = true;
      p += 1;
      while (p < t.size() && digit(t[p])) ++p;
    }
    if (p < t.size() && (t[p] == 'e' || t[p] == 'E')) {
      size_t q = p + 1;
      if (q < t.size() && (t[q] == '+' || t[q] == '-')) ++q;
      if (q < t.size() && digit(t[q])) {
        is_float = true;
        p = q;
        while (p < t.size() && digit(t[p])) ++p;
      }
    }
    const std::string tok(t.substr(s, p - s));
    if (is_float) {
      *out += py_json_dumps(json::Value::make_double(std::strtod(tok.c_str(), nullptr)));
    } else {
      *out += tok == "-0" ? "0" : tok;  // Python int: no leading zeros can occur here
    }
    return true;
  }

  bool value(std::string* out) {
    if (++depth > 900) return false;  // Python's recursion limit
    ws();
    if (p >= t.size()) return false;
    const char c = t[p];
    bool ok = true;
    if (c == '"') {
      std::string s;
      ok = str(&s);
      *out += json::quote(s);
    } else if (c == '{') {
      ++p;
      std::vector<std::pair<std::string, std::string>> kv;
      ws();
      if (p < t.size() && t[p] == '}') {
        ++p;
      } else {
        while (true) {
          ws();
          if (p >= t.size() || t[p] != '"') return false;
          std::string k, v;
          if (!str(&k)) return false;
          ws();
          if (p >= t.size() || t[p] != ':') return false;
          ++p;
          if (!value(&v)) return false;
          auto it = std::find_if(kv.begin(), kv.end(), [&](const auto& e) { return e.first == k; });
          if (it != kv.end()) it->second = std::move(v);
          else kv.emplace_back(std::move(k), std::move(v));
          ws();
          if (p < t.size() && t[p] == ',') {
            ++p;
            continue;
          }
          if (p < t.size() && t[p] == '}') {
            ++p;
            break;
          }
          return false;
        }
      }
      *out += '{';
      for (size_t i = 0; i < kv.size(); ++i) {
        if (i) *out += ", ";
        *out += json::quote(kv[i].first) + ": " + kv[i].second;
      }
      *out += '}';
    } else if (c == '[') {
      ++p;
      *out += '[';
      ws();
      if (p < t.size() && t[p] == ']') {
        ++p;
      } else {
        bool first = true;
        while (true) {
          if (!first) *out += ", ";
          first = false;
          if (!value(out)) return false;
          ws();
          if (p < t.size() && t[p] == ',') {
            ++p;
            continue;
          }
          if (p < t.size() && t[p] == ']') {
            ++p;
            break;
          }
          return false;
        }
      }
      *out += ']';
    } else if (lit("null")) {
      *out += "null";
    } else if (lit("true")) {
      *out += "true";
    } else if (lit("false")) {
      *out += "false";
    } else if (number(out)) {
    } else if (lit("NaN")) {
      *out += "NaN";
    } else if (lit("Infinity")) {
      *out += "Infinity";
    } else if (lit("-Infinity")) {
      *out += "-Infinity";
    } else {
      ok = false;
    }
    --depth;
    return ok;
  }
};

// ---- JSON Schema Draft 7 (the meta-schema's common keywords) ---------------------------------------

bool is_integer_value(const json::Value& v) {
  return v.is_int() || (v.type() == json::Value::Type::Double && std::isfinite(v.as_double()) &&
                        std::floor(v.as_double()) == v.as_double());
}

void check_schema(const json::Value& s, const std::string& where);

void check_schema_array(const json::Value& v, const std::string& where) {
  if (!v.is_array() || v.size() == 0) bad(where + " must be a non-empty array of schemas");
  for (const auto& e : v.as_array()) check_schema(e, where);
}

void check_schema(const json::Value& s, const std::string& where) {
  if (s.is_bool()) return;
  if (!s.is_object()) bad(where + ": a schema must be an object or a boolean");
  static const char* kTypes[] = {"array", "boolean", "integer", "null", "number", "object", "string"};
  auto simple_type = [](const json::Value& t) {
    if (!t.is_string()) return false;
    for (const char* k : kTypes)
      if (t.as_string() == k) return true;
    return false;
  };
  for (const auto& [k, v] : s.as_object()) {
    const std::string w = where + ": '" + k + "'";
    if (k == "type") {
      if (v.is_array()) {
        if (v.size() == 0) bad(w + " must not be empty");
        for (size_t i = 0; i < v.size(); ++i) {
          if (!simple_type(v[i])) bad(w + " has an unknown type");
          for (size_t j = 0; j < i; ++j)
            if (v[j].as_string() == v[i].as_string()) bad(w + " has duplicate types");
        }
      } else if (!simple_type(v)) {
        bad(w + " is not a valid type");
      }
    } else if (k == "properties" || k == "patternProperties" || k == "definitions") {
      if (!v.is_object()) bad(w + " must be an object");
      for (const auto& [pk, pv] : v.as_object()) check_schema(pv, w);
    } else if (k == "required") {
      if (!v.is_array()) bad(w + " must be an array");
      for (size_t i = 0; i < v.size(); ++i) {
        if (!v[i].is_string()) bad(w + " must hold strings");
        for (size_t j = 0; j < i; ++j)
          if (v[j].as_string() == v[i].as_string()) bad(w + " has duplicate entries");
      }
    } else if (k == "enum" || k == "examples") {
      if (!v.is_array()) bad(w + " must be an array");
    } else if (k == "items") {
      if (v.is_array()) check_schema_array(v, w);
      else check_schema(v, w);
    } else if (k == "additionalProperties" || k == "additionalItems" || k == "contains" || k == "propertyNames" ||
               k == "not" || k == "if" || k == "then" || k == "else") {
      check_schema(v, w);
    } else if (k == "allOf" || k == "anyOf" || k == "oneOf") {
      check_schema_array(v, w);
    } else if (k == "title" || k == "description" || k == "pattern" || k == "format" || k == "$id" ||
               k == "$schema" || k == "$ref" || k == "$comment" || k == "contentMediaType" || k == "contentEncoding") {
      if (!v.is_string()) bad(w + " must be a string");
    } else if (k == "multipleOf") {
      if (!v.is_number() || v.as_double() <= 0) bad(w + " must be a number above 0");
    } else if (k == "maximum" || k == "minimum" || k == "exclusiveMaximum" || k == "exclusiveMinimum") {
      if (!v.is_number()) bad(w + " must be a number");
    } else if (k == "maxLength" || k == "minLength" || k == "maxItems" || k == "minItems" || k == "maxProperties" ||
               k == "minProperties") {
      if (!is_integer_value(v) || v.as_double() < 0) bad(w + " must be a non-negative integer");
    } else if (k == "uniqueItems" || k == "readOnly" || k == "writeOnly") {
      if (!v.is_bool()) bad(w + " must be a boolean");
    } else if (k == "dependencies") {
      if (!v.is_object()) bad(w + " must be an object");
      for (const auto& [dk, dv] : v.as_object()) {
        if (dv.is_array()) {
          for (const auto& e : dv.as_array())
            if (!e.is_string()) bad(w + " lists must hold strings");
        } else {
          check_schema(dv, w);
        }
      }
    }
  }
}

// ---- the request as mistral_common sees it ---------------------------------------------------------

enum class Role { System, User, Assistant, Tool };

struct Chunk {
  enum Kind { Text, Think, Image } kind = Text;
  std::string text;  // Text: text, Think: thinking, Image: url
  bool closed = true;
};

struct Content {
  enum Kind { None, Str, List } kind = None;
  std::string str;
  std::vector<Chunk> chunks;
  bool truthy() const { return kind == Str ? !str.empty() : kind == List ? !chunks.empty() : false; }
};

struct Call {
  std::string id, name, arguments;
};

struct Msg {
  Role role = Role::User;
  Content content;
  std::vector<Call> calls;  // assistant (vLLM always passes a list, maybe empty)
  std::string tool_call_id;
  bool has_name = false;
  std::string name;
  bool prefix = false;
};

const char* role_name(Role r) {
  switch (r) {
    case Role::System: return "system";
    case Role::User: return "user";
    case Role::Assistant: return "assistant";
    case Role::Tool: return "tool";
  }
  return "?";
}

const json::Value* get(const json::Value& o, const char* k) { return o.is_object() ? o.find(k) : nullptr; }

std::string req_string(const json::Value& o, const char* k, const std::string& what) {
  const json::Value* v = get(o, k);
  if (!v || !v->is_string()) bad(what + " must have a string '" + k + "'");
  return v->as_string();
}

// Content parts as transformers' adapter and mistral_common's chunk classes read them.
Content parse_content(const json::Value* c, Role role, bool required) {
  Content out;
  const std::string who = std::string(role == Role::Assistant ? "an " : "a ") + role_name(role) + " message";
  if (!c) {
    if (required) bad(who + " needs a 'content' field");  // KeyError in mistral_common
    return out;
  }
  if (c->is_null()) {
    if (role != Role::Assistant) bad(who + " content must not be null");
    return out;
  }
  if (c->is_string()) {
    out.kind = Content::Str;
    out.str = c->as_string();
    return out;
  }
  if (!c->is_array()) bad(who + " content must be a string or a list of parts");
  out.kind = Content::List;
  for (const auto& part : c->as_array()) {
    if (!part.is_object()) bad(who + ": content parts must be objects");
    const json::Value* type = part.find("type");
    if (!type || type->is_null() || (type->is_string() && type->as_string().empty())) continue;  // dropped
    if (!type->is_string()) bad(who + ": content part type must be a string");
    const std::string& t = type->as_string();
    Chunk ch;
    if (t == "text") {
      ch.kind = Chunk::Text;
      ch.text = req_string(part, "text", "a text part");
    } else if (t == "image_url") {
      if (role != Role::User && role != Role::Tool) bad("image parts cannot be used in " + who);
      const json::Value* iu = part.find("image_url");
      if (iu && iu->is_object()) iu = iu->find("url");
      if (!iu || !iu->is_string()) bad("an image_url part needs a url");
      ch.kind = Chunk::Image;
      ch.text = iu->as_string();
    } else if (t == "thinking") {
      if (role == Role::User || role == Role::Tool) bad("thinking parts cannot be used in " + who);
      if (role == Role::System) bad("thinking parts are not supported in system messages for this model");
      ch.kind = Chunk::Think;
      ch.text = req_string(part, "thinking", "a thinking part");
      if (const json::Value* cl = part.find("closed"); cl && !cl->is_null()) {
        if (!cl->is_bool()) bad("a thinking part's 'closed' must be a boolean");
        ch.closed = cl->as_bool();
      }
    } else if (t == "input_audio" || t == "audio_url") {
      bad("audio parts are not supported by this model");
    } else {
      bad("unsupported content part type '" + t + "' in " + who);
    }
    out.chunks.push_back(std::move(ch));
  }
  return out;
}

Msg parse_message(const json::Value& m) {
  if (!m.is_object()) bad("messages must be objects");
  const json::Value* r = m.find("role");
  if (!r || !r->is_string()) bad("every message needs a string 'role'");
  const std::string& role = r->as_string();
  Msg out;
  if (role == "user") out.role = Role::User;
  else if (role == "assistant") out.role = Role::Assistant;
  else if (role == "tool") out.role = Role::Tool;
  else if (role == "system") out.role = Role::System;
  else bad("Unknown message role: " + role);

  out.content = parse_content(m.find("content"), out.role, out.role != Role::Assistant);
  if (out.role == Role::Assistant) {
    // reasoning wins over reasoning_content (what vLLM's request model hands on)
    const json::Value* rs = m.find("reasoning");
    const json::Value* rc = m.find("reasoning_content");
    if (rs && !rs->is_null() && !rs->is_string()) bad("reasoning must be a string");
    if (rc && !rc->is_null() && !rc->is_string()) bad("reasoning_content must be a string");
    const json::Value* th = rs && rs->is_string() ? rs : rc && rc->is_string() ? rc : nullptr;
    if (th) {
      for (const auto& ch : out.content.chunks)
        if (ch.kind == Chunk::Think)
          bad("Message cannot have both thinking chunks in `content` and a top-level `reasoning` or "
              "`reasoning_content` field.");
      Chunk tc{Chunk::Think, th->as_string(), true};
      if (out.content.kind == Content::Str) {
        out.content.chunks = {tc, Chunk{Chunk::Text, out.content.str, true}};
        out.content.str.clear();
      } else {
        out.content.chunks.insert(out.content.chunks.begin(), tc);
      }
      out.content.kind = Content::List;
    }
    if (const json::Value* tcs = m.find("tool_calls"); tcs && !tcs->is_null()) {
      if (!tcs->is_array()) bad("tool_calls must be a list");
      for (const auto& tc : tcs->as_array()) {
        if (!tc.is_object()) bad("tool_calls entries must be objects");
        Call c;
        c.id = req_string(tc, "id", "a tool call");
        const std::string type = req_string(tc, "type", "a tool call");
        if (type != "function") bad("tool call type must be 'function'");
        const json::Value* f = tc.find("function");
        if (!f || !f->is_object()) bad("a tool call needs a 'function' object");
        c.name = req_string(*f, "name", "a tool call function");
        c.arguments = req_string(*f, "arguments", "a tool call function");
        c.id = last_code_points(c.id, 9);  // vLLM truncate_tool_call_ids
        out.calls.push_back(std::move(c));
      }
    }
  } else if (out.role == Role::Tool) {
    const json::Value* id = m.find("tool_call_id");
    if (!id) bad("tool message needs a 'tool_call_id'");
    if (!id->is_string()) bad("tool_call_id must be a string");
    out.tool_call_id = last_code_points(id->as_string(), 9);
    if (const json::Value* n = m.find("name"); n && !n->is_null()) {
      if (!n->is_string()) bad("tool message name must be a string");
      out.has_name = true;
      out.name = n->as_string();
    }
  }
  return out;
}

// MistralRequestValidatorV15 in test mode.
void validate(const std::vector<Msg>& msgs) {
  if (msgs.empty()) bad("Conversation must have at least one message");
  if (msgs.size() == 1 && msgs[0].role != Role::User && msgs[0].role != Role::System)
    bad("Conversation must start with a user message or system message");
  if (msgs.size() > 1 && msgs.back().role == Role::Assistant && !msgs.back().prefix)
    bad("Expected last role User or Tool (or Assistant with prefix) for serving but got assistant");
  for (size_t i = 1; i < msgs.size(); ++i) {
    const Role a = msgs[i - 1].role, b = msgs[i].role;
    const bool ok = a == Role::System    ? b != Role::Tool
                    : a == Role::User    ? b != Role::Tool
                                         : b != Role::System;  // assistant / tool
    if (!ok)
      bad(std::string("Unexpected role '") + role_name(b) + "' after role '" + role_name(a) + "'");
  }
  // every call answered before the next assistant turn (the first message is not looked at)
  std::vector<std::string> expected, observed;
  auto has = [](const std::vector<std::string>& v, const std::string& s) {
    return std::find(v.begin(), v.end(), s) != v.end();
  };
  for (size_t i = 1; i < msgs.size(); ++i) {
    const Msg& m = msgs[i];
    if (m.role == Role::Tool) {
      if (has(observed, m.tool_call_id)) bad("Duplicate tool call id " + m.tool_call_id + " in tool results");
      if (!has(expected, m.tool_call_id)) bad("Unexpected tool call id " + m.tool_call_id + " in tool results");
      observed.push_back(m.tool_call_id);
    } else if (m.role == Role::Assistant) {
      if (expected.size() != observed.size()) bad("Not the same number of function calls and responses");
      expected.clear();
      observed.clear();
      for (const auto& c : m.calls) {
        if (has(expected, c.id)) bad("Duplicate tool call id " + c.id + " in assistant message");
        expected.push_back(c.id);
      }
    }
  }
  const std::string id_msg = "Tool call id must be a non-empty string other than 'null' for tokenizer version 13 or newer.";
  for (const auto& m : msgs) {
    if (m.role == Role::Assistant) {
      for (const auto& c : m.calls) {
        if (c.id.empty() || c.id == "null") bad(id_msg);
        if (!valid_name(c.name))
          bad("Function name was " + c.name + " but must be a-z, A-Z, 0-9, or contain underscores and dashes, "
              "with a maximum length of 64.");
      }
    } else if (m.role == Role::Tool) {
      if (m.has_name && !valid_name(m.name))
        bad("Function name was " + m.name + " but must be a-z, A-Z, 0-9, or contain underscores and dashes, "
            "with a maximum length of 64.");
      if (m.tool_call_id.empty() || m.tool_call_id == "null") bad(id_msg);
    }
  }
}

// _aggregate_content_chunks_impl with V15's joins ("\n\n" between messages, "" between parts).
Content aggregate(const std::vector<const Content*>& contents) {
  const std::string msg_join = "\n\n";
  Content out;
  std::vector<Chunk> all;
  std::string cur;
  bool has_cur = false;  // cur_text_parts non-empty
  auto flush = [&] {
    if (has_cur) {
      all.push_back(Chunk{Chunk::Text, cur, true});
      cur.clear();
      has_cur = false;
    }
  };
  for (const Content* c : contents) {
    bool new_msg_sep = has_cur;
    if (!c->truthy()) continue;
    if (c->kind == Content::Str) {
      cur += (new_msg_sep ? msg_join : "") + c->str;
      has_cur = true;
    } else {
      for (const auto& ch : c->chunks) {
        if (ch.kind == Chunk::Text) {
          if (ch.text.empty()) continue;
          const std::string join = !has_cur ? "" : new_msg_sep ? msg_join : "";
          cur += join + ch.text;
          has_cur = true;
          new_msg_sep = false;
        } else {
          flush();
          all.push_back(ch);
        }
      }
    }
  }
  if (all.empty()) {
    out.kind = Content::Str;
    out.str = cur;
    return out;
  }
  flush();
  out.kind = Content::List;
  out.chunks = std::move(all);
  return out;
}

// _normalize_json_content
std::string normalize_json(const std::string& s) {
  if (s.empty()) return "{}";
  std::string o;
  return py_json_roundtrip(s, &o) ? o : s;
}

// InstructRequestNormalizerV15._aggregate_messages
std::vector<Msg> aggregate_messages(const std::vector<Msg>& msgs) {
  std::vector<Msg> out;
  std::vector<const Msg*> group;
  bool have_role = false;
  Role cur = Role::User;
  std::vector<std::string> latest_ids;
  auto flush_group = [&] {
    if (!have_role) return;
    if (cur == Role::Tool) {
      std::vector<Msg> tools;
      for (const Msg* m : group) {
        Msg t = *m;
        t.content = aggregate({&m->content});
        tools.push_back(std::move(t));
      }
      std::map<std::string, size_t> call_idx, result_idx;
      for (size_t i = 0; i < latest_ids.size(); ++i) call_idx[latest_ids[i]] = i;
      for (size_t i = 0; i < tools.size(); ++i) result_idx[tools[i].tool_call_id] = i;
      std::stable_sort(tools.begin(), tools.end(), [&](const Msg& a, const Msg& b) {
        auto key = [&](const Msg& m) {
          auto it = call_idx.find(m.tool_call_id);
          return std::make_pair(it == call_idx.end() ? std::numeric_limits<double>::infinity()
                                                     : static_cast<double>(it->second),
                                result_idx[m.tool_call_id]);
        };
        return key(a) < key(b);
      });
      for (auto& t : tools) out.push_back(std::move(t));
      latest_ids.clear();
    } else if (cur == Role::Assistant) {
      Msg a;
      a.role = Role::Assistant;
      std::vector<const Content*> cs;
      for (const Msg* m : group) {
        cs.push_back(&m->content);
        for (const auto& c : m->calls) a.calls.push_back(Call{c.id, c.name, normalize_json(c.arguments)});
        a.prefix |= m->prefix;
      }
      a.content = aggregate(cs);
      for (const auto& c : a.calls) latest_ids.push_back(c.id);
      out.push_back(std::move(a));
    } else if (cur == Role::User) {
      Msg u;
      u.role = Role::User;
      std::vector<const Content*> cs;
      for (const Msg* m : group) cs.push_back(&m->content);
      u.content = aggregate(cs);
      out.push_back(std::move(u));
    } else {
      for (const Msg* m : group) {
        Msg s;
        s.role = Role::System;
        s.content = aggregate({&m->content});
        out.push_back(std::move(s));
      }
    }
    group.clear();
  };
  for (const auto& m : msgs) {
    if (!have_role || m.role != cur) {
      flush_group();
      cur = m.role;
      have_role = true;
    }
    group.push_back(&m);
  }
  flush_group();
  if (out.empty()) {
    Msg u;
    u.role = Role::User;
    u.content.kind = Content::Str;
    out.push_back(std::move(u));
  }
  return out;
}

// tool.model_dump(exclude={"function": {"strict": True}}) of every tool, after vLLM's request model.
json::Value tools_dump(const json::Value& tools) {
  json::Value list = json::Value::make_array();
  if (tools.is_null()) return list;
  if (!tools.is_array()) bad("tools must be a list");
  for (const auto& t : tools.as_array()) {
    if (!t.is_object()) bad("tools entries must be objects");
    if (const json::Value* ty = t.find("type"); ty && !(ty->is_string() && ty->as_string() == "function"))
      bad("tool type must be 'function'");
    const json::Value* f = t.find("function");
    if (!f || !f->is_object()) bad("a tool needs a 'function' object");
    const std::string name = req_string(*f, "name", "a tool function");
    std::string desc;
    if (const json::Value* d = f->find("description"); d && !d->is_null()) {
      if (!d->is_string()) bad("a tool description must be a string");
      desc = d->as_string();
    }
    json::Value params = json::Value::make_object();
    if (const json::Value* p = f->find("parameters"); p && !p->is_null()) {
      if (!p->is_object()) bad("tool parameters must be an object");
      params = *p;
    }
    if (const json::Value* s = f->find("strict"); s && !s->is_null() && !s->is_bool()) bad("tool strict must be a boolean");
    try {
      check_schema(params, "parameters");
    } catch (const std::invalid_argument& e) {
      bad(std::string("Invalid tool schema: ") + e.what());
    }
    if (!valid_name(name))
      bad("Function name was " + name + " but must be a-z, A-Z, 0-9, or contain underscores and dashes, with a "
          "maximum length of 64.");
    json::Value fn = json::Value::make_object();
    fn.set("name", json::Value::make_string(name));
    fn.set("description", json::Value::make_string(desc));
    fn.set("parameters", params);
    json::Value tool = json::Value::make_object();
    tool.set("type", json::Value::make_string("function"));
    tool.set("function", fn);
    list.push_back(tool);
  }
  return list;
}

}  // namespace

bool py_json_roundtrip(const std::string& text, std::string* out) {
  PyJson j;
  j.t = text;
  std::string o;
  if (!j.value(&o)) return false;
  j.ws();
  if (j.p != text.size()) return false;
  *out = std::move(o);
  return true;
}

MistralImageGrid mistral_image_grid(int width, int height, const MistralImageConfig& c) {
  if (width <= 0 || height <= 0) throw std::invalid_argument("image size must be positive");
  double w = width, h = height;
  const double ratio = std::max(h / c.max_image_size, w / c.max_image_size);
  if (ratio > 1) {
    w = std::max(std::nearbyint(w / ratio), 1.0);  // Python round(): half to even
    h = std::max(std::nearbyint(h / ratio), 1.0);
  }
  const int cell = c.patch_size * c.spatial_merge_size;
  MistralImageGrid g;
  g.cols = (static_cast<int>(w) - 1) / cell + 1;
  g.rows = (static_cast<int>(h) - 1) / cell + 1;
  g.width = g.cols * cell;
  g.height = g.rows * cell;
  return g;
}

MistralChatOptions mistral_options_from_request(const json::Value& body) {
  MistralChatOptions o;
  for (const char* k : {"chat_template", "chat_template_kwargs"})
    if (const json::Value* v = get(body, k); v && !v->is_null())
      bad("chat_template is not supported for Mistral tokenizers.");
  if (const json::Value* v = get(body, "add_generation_prompt"); v && !v->is_null()) o.add_generation_prompt = v->as_bool();
  if (const json::Value* v = get(body, "continue_final_message"); v && !v->is_null()) o.continue_final_message = v->as_bool();
  if (const json::Value* v = get(body, "tools")) o.tools = *v;
  if (const json::Value* v = get(body, "reasoning_effort")) o.reasoning_effort = *v;
  if (const json::Value* v = get(body, "response_format")) o.response_format = *v;
  return o;
}

MistralChat::MistralChat(const Tokenizer& tok, const std::string& tekken_json) : tok_(tok) {
  if (tok.format() != Tokenizer::Format::Tekken) throw std::runtime_error("MistralChat needs a tekken tokenizer");
  const json::Value t = json::parse(io::read_file(tekken_json));
  if (const json::Value* im = t.find("image"); im && im->is_object()) {
    image_.patch_size = static_cast<int>(im->at("image_patch_size").as_int());
    image_.max_image_size = static_cast<int>(im->at("max_image_size").as_int());
    if (const json::Value* s = im->find("spatial_merge_size")) image_.spatial_merge_size = static_cast<int>(s->as_int());
  }
  if (const json::Value* b = t.find("model_settings_builder"); b && b->is_object()) {
    if (const json::Value* re = b->find("reasoning_effort"); re && re->is_object()) {
      has_effort_ = true;
      for (const auto& v : re->at("values").as_array()) effort_values_.push_back(v.as_string());
      if (const json::Value* d = re->find("default"); d && d->is_string()) effort_default_ = d->as_string();
    }
    if (const json::Value* js = b->find("json_schema"); js && js->is_object()) has_json_schema_ = true;
  }
  auto sp = [&](const char* s) {
    const int32_t id = tok.special_id(s);
    if (id < 0) throw std::runtime_error(std::string("tekken.json lacks ") + s);
    return id;
  };
  bos = sp("<s>"), eos = sp("</s>"), inst = sp("[INST]"), inst_end = sp("[/INST]");
  tools = sp("[AVAILABLE_TOOLS]"), tools_end = sp("[/AVAILABLE_TOOLS]");
  results = sp("[TOOL_RESULTS]"), results_end = sp("[/TOOL_RESULTS]");
  tool_calls = sp("[TOOL_CALLS]"), args = sp("[ARGS]");
  img = sp("[IMG]"), img_break = sp("[IMG_BREAK]"), img_end = sp("[IMG_END]");
  system = sp("[SYSTEM_PROMPT]"), system_end = sp("[/SYSTEM_PROMPT]");
  think = sp("[THINK]"), think_end = sp("[/THINK]");
  settings = sp("[MODEL_SETTINGS]"), settings_end = sp("[/MODEL_SETTINGS]");
}

MistralChat MistralChat::from_dir(const Tokenizer& tok, const std::string& model_dir) {
  return MistralChat(tok, (std::filesystem::path(model_dir) / "tekken.json").string());
}

std::vector<int32_t> MistralChat::image_tokens(int width, int height) const {
  const MistralImageGrid g = mistral_image_grid(width, height, image_);
  std::vector<int32_t> out;
  out.reserve(static_cast<size_t>(g.cols + 1) * g.rows);
  for (int r = 0; r < g.rows; ++r) {
    out.insert(out.end(), g.cols, img);
    out.push_back(img_break);
  }
  out.back() = img_end;
  return out;
}

MistralPrompt MistralChat::render(const json::Value& messages, const MistralChatOptions& opt) const {
  // ---- vLLM's checks of the request
  if (!messages.is_array() || messages.size() == 0) bad("messages must be a non-empty list");
  if (opt.add_generation_prompt && opt.continue_final_message)
    bad("Cannot set both `add_generation_prompt` and `continue_final_message` to True.");
  const json::Value* last_role = get(messages.as_array().back(), "role");
  const bool last_is_assistant = last_role && last_role->is_string() && last_role->as_string() == "assistant";
  if (opt.add_generation_prompt && last_is_assistant)
    bad("Cannot set `add_generation_prompt` to True when the last message is from the assistant. Consider using "
        "`continue_final_message` instead.");
  if (opt.continue_final_message && !last_is_assistant)
    bad("Cannot set `continue_final_message` to True when the last message is not from the assistant.");
  std::string effort;  // empty: unset
  if (!opt.reasoning_effort.is_null()) {
    static const char* kVllm[] = {"none", "minimal", "low", "medium", "high", "xhigh", "max"};
    if (!opt.reasoning_effort.is_string()) bad("reasoning_effort must be a string");
    effort = opt.reasoning_effort.as_string();
    if (std::none_of(std::begin(kVllm), std::end(kVllm), [&](const char* e) { return effort == e; }))
      bad("reasoning_effort should be one of 'none', 'minimal', 'low', 'medium', 'high', 'xhigh' or 'max'");
  }
  json::Value schema;  // null: none
  if (const json::Value& rf = opt.response_format; !rf.is_null()) {
    if (!rf.is_object()) bad("response_format must be an object");
    const json::Value* ty = rf.find("type");
    if (!ty || !ty->is_string()) bad("response_format needs a type");
    const std::string& t = ty->as_string();
    if (t == "json_object") {
      schema = json::parse(R"({"anyOf": [{"type": "object"}, {"type": "array"}]})");
    } else if (t == "json_schema") {
      const json::Value* js = rf.find("json_schema");
      if (js && !js->is_null() && !js->is_object()) bad("response_format json_schema must be an object");
      if (js && js->is_object())
        if (const json::Value* s = js->find("schema"); s && !s->is_null()) {
          const json::Value* n = js->find("name");
          if (!n || !n->is_string()) bad("response_format json_schema needs a name");
          if (!s->is_object()) bad("response_format json_schema schema must be an object");
          try {
            check_schema(*s, "schema");
          } catch (const std::invalid_argument& e) {
            bad(std::string("json_schema is not a valid JSON schema: ") + e.what());
          }
          schema = *s;
        }
    } else if (t != "text" && t != "structural_tag") {
      bad("response_format type should be 'text', 'json_object' or 'json_schema'");
    }
  }

  // ---- from_openai, validation, normalisation
  std::vector<Msg> msgs;
  for (const auto& m : messages.as_array()) msgs.push_back(parse_message(m));
  if (opt.continue_final_message) msgs.back().prefix = true;
  const json::Value tool_list = tools_dump(opt.tools);
  validate(msgs);
  const std::vector<Msg> agg = aggregate_messages(msgs);

  // ---- model settings
  json::Value settings_obj = json::Value::make_object();
  if (!schema.is_null()) {
    if (!has_json_schema_) bad("json_schema not supported for this model");
    settings_obj.set("json_schema", schema);
  }
  if (has_effort_) {
    const std::string e = effort.empty() ? effort_default_ : effort;
    if (!e.empty()) {
      if (std::find(effort_values_.begin(), effort_values_.end(), e) == effort_values_.end())
        bad("reasoning_effort should be one of " + py_str_list(effort_values_) + ", got " + e + ".");
      settings_obj.set("reasoning_effort", json::Value::make_string(e));
    }
  } else if (!effort.empty()) {
    bad("reasoning_effort not supported for this model");
  }

  // ---- encode_instruct
  MistralPrompt out;
  auto special = [&](int32_t id) { out.pieces.push_back({MistralPrompt::Piece::Special, id, {}, 0}); };
  auto text = [&](const std::string& s) {
    if (!s.empty()) out.pieces.push_back({MistralPrompt::Piece::Text, -1, s, 0});
  };
  auto chunks = [&](const std::vector<Chunk>& cs) {
    for (const auto& c : cs) {
      if (c.kind == Chunk::Text) {
        text(c.text);
      } else if (c.kind == Chunk::Think) {
        special(think);
        text(c.text);
        if (c.closed) special(think_end);
      } else {
        out.pieces.push_back({MistralPrompt::Piece::Image, -1, {}, out.image_urls.size()});
        out.image_urls.push_back(c.text);
      }
    }
  };
  int first_user = -1;
  for (size_t i = 0; i < agg.size(); ++i)
    if (agg[i].role == Role::User && first_user < 0) first_user = static_cast<int>(i);
  for (size_t i = 0; i < agg.size(); ++i) {
    const Msg& m = agg[i];
    switch (m.role) {
      case Role::User: {
        if (static_cast<int>(i) == first_user) {
          if (tool_list.size() > 0) {
            special(tools);
            text(py_json_dumps(tool_list));
            special(tools_end);
          }
          if (settings_obj.size() > 0) {
            special(settings);
            text(py_json_dumps(settings_obj));
            special(settings_end);
          }
        }
        special(inst);
        if (m.content.kind == Content::List) {
          std::vector<Chunk> cs = m.content.chunks;
          // _maybe_put_image_first: texts followed by one image
          if (cs.size() >= 2 && cs.back().kind == Chunk::Image &&
              std::all_of(cs.begin(), cs.end() - 1, [](const Chunk& c) { return c.kind == Chunk::Text; }))
            std::rotate(cs.begin(), cs.end() - 1, cs.end());
          chunks(cs);
        } else {
          text(m.content.str);
        }
        special(inst_end);
        break;
      }
      case Role::Tool:
        special(results);
        if (m.content.kind == Content::List) chunks(m.content.chunks);
        else text(m.content.str);
        special(results_end);
        break;
      case Role::Assistant: {
        if (!m.content.truthy() && m.calls.empty()) bad("Invalid assistant message: no content and no tool calls");
        if (m.content.kind == Content::Str) text(rstrip_spaces(m.content.str));
        else if (m.content.kind == Content::List) chunks(m.content.chunks);
        for (const auto& c : m.calls) {
          special(tool_calls);
          text(c.name);
          special(args);
          std::string a;
          text(py_json_roundtrip(c.arguments, &a) ? a : json::quote(c.arguments));
        }
        if (!m.prefix) special(eos);
        else out.open_turn = true;
        break;
      }
      case Role::System:
        special(system);
        if (m.content.kind == Content::List) chunks(m.content.chunks);
        else text(m.content.str);
        special(system_end);
        break;
    }
  }
  return out;
}

std::vector<int32_t> MistralChat::tokens(const MistralPrompt& p, const std::vector<std::pair<int, int>>& image_sizes) const {
  if (image_sizes.size() != p.image_urls.size())
    throw std::invalid_argument("got " + std::to_string(image_sizes.size()) + " image sizes for " +
                                std::to_string(p.image_urls.size()) + " images");
  std::vector<int32_t> ids{bos};
  for (const auto& pc : p.pieces) {
    if (pc.kind == MistralPrompt::Piece::Special) {
      ids.push_back(pc.id);
    } else if (pc.kind == MistralPrompt::Piece::Text) {
      tok_.encode(pc.text, false, ids);
    } else {
      const auto& [w, h] = image_sizes[pc.image];
      const auto t = image_tokens(w, h);
      ids.insert(ids.end(), t.begin(), t.end());
    }
  }
  return ids;
}

}  // namespace crocinfer::tok

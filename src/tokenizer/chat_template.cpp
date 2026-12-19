// SPDX-License-Identifier: Apache-2.0
// Translated from the Qwen4 checkpoint's encoding_qwen4.py, including its tool prompt text
// (Apache-2.0, Copyright 2026 Alibaba Cloud); see NOTICE.
#include "tokenizer/chat_template.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <stdexcept>

#include "tokenizer/pretokenize.h"

namespace crocinfer::tok {
namespace {

constexpr const char* kImStart = "<|im_start|>";
constexpr const char* kImEnd = "<|im_end|>";
constexpr const char* kImage = "<|vision_start|><|image_pad|><|vision_end|>";
bool image_part(const ChatMessage& m, size_t i) { return i < m.is_image.size() && m.is_image[i]; }
constexpr const char* kThinkO = "<think>";
constexpr const char* kThinkC = "</think>";

// (enable_thinking, reasoning_effort) -> effective effort; "" marks a conflict.
std::string effective_effort(const std::optional<bool>& enable, const std::optional<std::string>& effort) {
  if (effort && *effort != "xhigh" && *effort != "high" && *effort != "low" && *effort != "off")
    throw std::invalid_argument("unsupported reasoning_effort value: " + *effort);
  if (!enable) return effort ? *effort : "high";
  if (*enable) {
    if (!effort) return "high";
    if (*effort == "off") throw std::invalid_argument("conflicting thinking settings: enable_thinking=true, reasoning_effort=off");
    return *effort;
  }
  if (!effort || *effort == "off") return "off";
  throw std::invalid_argument("conflicting thinking settings: enable_thinking=false, reasoning_effort=" + *effort);
}

struct Builder {
  std::vector<ChatSegment> segs;
  void sp(const std::string& t) {
    if (!t.empty()) segs.push_back({t, true});
  }
  void dt(const std::string& t) {
    if (!t.empty()) segs.push_back({t, false});
  }
};

std::string strip(const std::string& s) { return py_rstrip(py_lstrip(s)); }

// Python repr(float): the shortest digits that read back to the same double, in fixed notation for
// exponents -4 .. 15 and scientific otherwise ("1e-05", "1e+16", "1.5", "100.0").
std::string py_float_repr(double d) {
  if (std::isnan(d)) return "NaN";
  if (std::isinf(d)) return d > 0 ? "Infinity" : "-Infinity";
  char buf[48];
  for (int prec = 0; prec <= 16; ++prec) {
    std::snprintf(buf, sizeof buf, "%.*e", prec, d);
    if (std::strtod(buf, nullptr) == d) break;
  }
  // buf: [-]D[.DDD]e[+-]XX
  std::string t(buf);
  bool neg = false;
  if (t[0] == '-') neg = true, t.erase(0, 1);
  const size_t e = t.find('e');
  std::string digits = t.substr(0, e);
  digits.erase(std::remove(digits.begin(), digits.end(), '.'), digits.end());
  const int exp = std::atoi(t.c_str() + e + 1);
  while (digits.size() > 1 && digits.back() == '0') digits.pop_back();
  std::string out = neg ? "-" : "";
  const int n = static_cast<int>(digits.size());
  if (exp >= -4 && exp < 16) {
    if (exp < 0) {
      out += "0." + std::string(-exp - 1, '0') + digits;
    } else if (exp + 1 >= n) {
      out += digits + std::string(exp + 1 - n, '0') + ".0";
    } else {
      out += digits.substr(0, exp + 1) + "." + digits.substr(exp + 1);
    }
  } else {
    out += digits.substr(0, 1);
    if (n > 1) out += "." + digits.substr(1);
    char eb[16];
    std::snprintf(eb, sizeof eb, "e%c%02d", exp < 0 ? '-' : '+', std::abs(exp));
    out += eb;
  }
  return out;
}

void py_dump_to(std::string& o, const json::Value& v) {
  switch (v.type()) {
    case json::Value::Type::Null: o += "null"; break;
    case json::Value::Type::Bool: o += v.as_bool() ? "true" : "false"; break;
    case json::Value::Type::Int: o += std::to_string(v.as_int()); break;
    case json::Value::Type::Double: o += py_float_repr(v.as_double()); break;
    case json::Value::Type::String: o += json::quote(v.as_string()); break;
    case json::Value::Type::Array: {
      o += '[';
      bool first = true;
      for (const auto& e : v.as_array()) {
        if (!first) o += ", ";
        first = false;
        py_dump_to(o, e);
      }
      o += ']';
      break;
    }
    case json::Value::Type::Object: {
      o += '{';
      bool first = true;
      for (const auto& kv : v.as_object()) {
        if (!first) o += ", ";
        first = false;
        o += json::quote(kv.first);
        o += ": ";
        py_dump_to(o, kv.second);
      }
      o += '}';
      break;
    }
  }
}

// str() of a call id as Python would key it (strings as they are, numbers and the rest as JSON).
std::string id_key(const json::Value& v) { return v.is_string() ? v.as_string() : json::dump(v); }

const json::Value* get(const json::Value& obj, const char* key) {
  return obj.is_object() ? obj.find(key) : nullptr;
}

// _tc_fields: (name, arguments) of a tool_calls entry, from "function" when it is an object.
std::pair<std::string, json::Value> tc_fields(const json::Value& tc) {
  const json::Value* fn = get(tc, "function");
  const json::Value& src = (fn && fn->is_object()) ? *fn : tc;
  const json::Value* name = get(src, "name");
  const json::Value* args = get(src, "arguments");
  std::string n;
  if (name && name->is_string()) n = name->as_string();
  else if (name && !name->is_null()) n = py_json_dumps(*name);
  return {n, args ? *args : json::Value()};
}

// _normalize_arguments (strict): ordered (key, value) pairs.
std::vector<std::pair<std::string, json::Value>> normalize_arguments(const json::Value& a) {
  std::vector<std::pair<std::string, json::Value>> out;
  json::Value v = a;
  if (v.is_null()) return out;
  if (v.is_string()) {
    const std::string s = strip(v.as_string());
    if (s.empty()) return out;
    try {
      v = json::parse(s);
    } catch (const std::exception&) {
      throw std::invalid_argument("tool arguments not valid JSON: " + v.as_string());
    }
  }
  if (v.is_object()) {
    for (const auto& kv : v.as_object()) out.push_back(kv);
  } else if (v.is_array()) {
    for (const auto& item : v.as_array()) {
      if (!item.is_object()) throw std::invalid_argument("list argument element must be an object");
      for (const auto& kv : item.as_object()) out.push_back(kv);
    }
  } else {
    throw std::invalid_argument("unsupported tool arguments type");
  }
  return out;
}

std::string as_text(const json::Value& v) { return v.is_string() ? v.as_string() : py_json_dumps(v); }

// _normalize_tools
std::vector<json::Value> normalize_tools(const json::Value& tools) {
  std::vector<json::Value> out;
  if (tools.is_null()) return out;
  if (!tools.is_array()) throw std::invalid_argument("tools must be an array");
  for (const auto& t : tools.as_array()) {
    if (!t.is_object()) throw std::invalid_argument("unsupported tool spec");
    const json::Value* type = t.find("type");
    const json::Value* fn = t.find("function");
    if (type && type->is_string() && type->as_string() == "function" && fn) {
      out.push_back(t);
    } else {
      json::Value w = json::Value::make_object();
      w.set("type", json::Value::make_string("function"));
      w.set("function", fn ? *fn : t);
      out.push_back(std::move(w));
    }
  }
  return out;
}

// _reorder_tool_results: each run of tool messages follows the order of the preceding assistant's
// tool_calls (by id) when every message of the run matches a call; otherwise the run stays as is.
void reorder_tool_results(std::vector<ChatMessage>& msgs) {
  std::map<std::string, int> index;  // id -> 1-based position in tool_calls
  std::vector<ChatMessage> out;
  size_t i = 0;
  while (i < msgs.size()) {
    if (msgs[i].role == "assistant") {
      index.clear();
      int pos = 0;
      for (const auto& tc : msgs[i].tool_calls) {
        ++pos;
        if (!tc.is_object()) continue;
        const json::Value* id = tc.find("id");
        if (!id || id->is_null()) continue;
        index.emplace(id_key(*id), pos);  // duplicates keep the first
      }
      out.push_back(std::move(msgs[i++]));
      continue;
    }
    if (msgs[i].role != "tool") {
      out.push_back(std::move(msgs[i++]));
      continue;
    }
    std::vector<std::pair<int, ChatMessage>> run;
    bool unresolved = false;
    while (i < msgs.size() && msgs[i].role == "tool") {
      int pos = 0;
      if (!msgs[i].tool_call_id.is_null()) {
        auto it = index.find(id_key(msgs[i].tool_call_id));
        if (it != index.end()) pos = it->second;
      }
      if (pos == 0) unresolved = true;
      run.emplace_back(pos, std::move(msgs[i++]));
    }
    if (!unresolved)
      std::stable_sort(run.begin(), run.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    for (auto& r : run) out.push_back(std::move(r.second));
  }
  msgs = std::move(out);
}

void render_tools_block(Builder& b, const std::vector<json::Value>& tools) {
  b.sp("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
       "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
  for (const auto& t : tools) {
    b.dt(py_json_dumps(t));
    b.sp("\n");
  }
  b.sp("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
  b.sp("<tool_call>\n");
  b.dt("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
  b.sp("</tool_call>");
}

void render_tool_call(Builder& b, const json::Value& tc) {
  const auto [name, args] = tc_fields(tc);
  std::string body = "<function=" + name + ">\n";
  for (const auto& [k, v] : normalize_arguments(args)) body += "<parameter=" + k + ">\n" + as_text(v) + "\n</parameter>\n";
  body += "</function>\n";
  b.sp("<tool_call>\n");
  b.dt(body);
  b.sp("</tool_call>");
}

}  // namespace

std::string py_json_dumps(const json::Value& v) {
  std::string o;
  py_dump_to(o, v);
  return o;
}

bool py_isspace(uint32_t cp) {
  return (cp >= 0x09 && cp <= 0x0D) || (cp >= 0x1C && cp <= 0x20) || cp == 0x85 || cp == 0xA0 || cp == 0x1680 ||
         (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

std::string py_lstrip(const std::string& s) {
  size_t i = 0;
  while (i < s.size()) {
    uint32_t cp;
    const size_t len = utf8_next(s, i, &cp);
    if (!py_isspace(cp)) break;
    i += len;
  }
  return s.substr(i);
}

std::string py_rstrip(const std::string& s) {
  // Walk forward remembering the end of the last non-space character.
  size_t i = 0, keep = 0;
  while (i < s.size()) {
    uint32_t cp;
    const size_t len = utf8_next(s, i, &cp);
    i += len;
    if (!py_isspace(cp)) keep = i;
  }
  return s.substr(0, keep);
}

std::vector<ChatSegment> render_chat(const std::vector<ChatMessage>& messages, const ChatOptions& opt) {
  const std::string effort = effective_effort(opt.enable_thinking, opt.reasoning_effort);
  std::vector<ChatMessage> msgs = messages;
  for (auto& m : msgs) {
    if (m.role == "developer") m.role = "system";
    if (m.role != "system" && m.role != "user" && m.role != "assistant" && m.role != "tool")
      throw std::invalid_argument("unsupported message role: " + m.role);
  }
  if (!opt.preserve_thinking) {
    long last_user = -1;
    for (long i = static_cast<long>(msgs.size()) - 1; i >= 0; --i)
      if (msgs[i].role == "user") {
        last_user = i;
        break;
      }
    for (long i = 0; i < last_user; ++i)
      if (msgs[i].role == "assistant") msgs[i].reasoning = std::string();
  }
  reorder_tool_results(msgs);
  ChatMessage eff;
  eff.role = "system";
  eff.content = {"Reasoning effort is set to " + effort + "."};
  msgs.insert(msgs.begin(), std::move(eff));
  // The tools go into the first turn, which is always the effort instruction (a system turn with
  // text, so the "\n\n" separator is always there).
  const std::vector<json::Value> tools = normalize_tools(opt.tools);

  Builder b;
  for (size_t mi = 0; mi < msgs.size(); ++mi) {
    const ChatMessage& m = msgs[mi];
    if (m.role == "system" || m.role == "user") {
      b.sp(std::string(kImStart) + m.role + "\n");
      bool any = false;
      for (size_t i = 0; i < m.content.size(); ++i)
        if (image_part(m, i)) b.sp(kImage), any = true;
        else b.dt(m.content[i]), any = any || !m.content[i].empty();
      if (mi == 0 && !tools.empty()) {
        if (any) b.sp("\n\n");
        render_tools_block(b, tools);
      }
      b.sp(std::string(kImEnd) + "\n");
    } else if (m.role == "tool") {
      b.sp(std::string(kImStart) + "tool\n");
      for (size_t i = 0; i < m.content.size(); ++i)
        if (image_part(m, i)) b.sp(kImage);
        else b.dt(m.content[i]);
      b.sp("\n" + std::string(kImEnd) + "\n");
    } else {  // assistant
      b.sp(std::string(kImStart) + "assistant\n");
      // Content parts with the outer whitespace of the whole content removed (empty parts dropped first,
      // as _dt does; a part emptied by stripping stays empty and renders nothing). Stripping stops at
      // an image, a control segment.
      std::vector<std::string> parts;
      std::vector<uint8_t> img;
      for (size_t i = 0; i < m.content.size(); ++i)
        if (image_part(m, i) || !m.content[i].empty()) parts.push_back(m.content[i]), img.push_back(image_part(m, i));
      for (size_t i = 0; i < parts.size(); ++i) {
        if (img[i]) break;
        parts[i] = py_lstrip(parts[i]);
        if (!parts[i].empty()) break;
      }
      for (size_t i = parts.size(); i-- > 0;) {
        if (img[i]) break;
        if (parts[i].empty()) continue;
        parts[i] = py_rstrip(parts[i]);
        if (!parts[i].empty()) break;
      }
      b.sp(kThinkO);
      b.dt(strip(m.reasoning.value_or("")));
      b.sp(kThinkC);
      for (size_t i = 0; i < parts.size(); ++i)
        if (img[i]) b.sp(kImage);
        else b.dt(parts[i]);
      for (const auto& tc : m.tool_calls) render_tool_call(b, tc);
      b.sp(kImEnd);
      b.sp("\n");
    }
  }
  if (opt.add_generation_prompt) {
    b.sp(std::string(kImStart) + "assistant\n");
    b.sp(kThinkO);
    if (effort == "off") b.sp(kThinkC);
  }
  return b.segs;
}

std::string render_chat_string(const std::vector<ChatMessage>& messages, const ChatOptions& opt) {
  std::string s;
  for (const auto& seg : render_chat(messages, opt)) s += seg.text;
  return s;
}

std::vector<int32_t> render_chat_tokens(const Tokenizer& tok, const std::vector<ChatMessage>& messages,
                                        const ChatOptions& opt) {
  std::vector<int32_t> ids;
  for (const auto& seg : render_chat(messages, opt)) tok.encode(seg.text, seg.allow_special, ids);
  return ids;
}

std::vector<ChatMessage> messages_from_json(const json::Value& v, std::vector<std::string>* images) {
  std::vector<ChatMessage> out;
  for (const auto& m : v.as_array()) {
    ChatMessage cm;
    cm.role = m.at("role").as_string();
    if (const json::Value* c = m.find("content")) {
      if (c->is_string()) {
        cm.content.push_back(c->as_string());
      } else if (c->is_array()) {
        for (const auto& part : c->as_array()) {
          if (part.is_string()) {
            cm.content.push_back(part.as_string());
            continue;
          }
          const json::Value* type = part.find("type");
          const std::string t = type && type->is_string() ? type->as_string() : std::string();
          if (images && (t == "image_url" || t == "image")) {
            const json::Value* src = part.find(t == "image_url" ? "image_url" : "image");
            if (!src && t == "image") src = part.find("url");
            if (src && src->is_object()) src = src->find("url");
            if (!src || !src->is_string()) throw std::invalid_argument("image part without a url");
            images->push_back(src->as_string());
            cm.is_image.resize(cm.content.size(), 0);
            cm.content.emplace_back();
            cm.is_image.push_back(1);
            continue;
          }
          if (t != "text") throw std::invalid_argument(images ? "unsupported content part (text and images only)"
                                                               : "unsupported content part (only text)");
          const json::Value* text = part.find("text");
          cm.content.push_back(text ? text->as_string() : std::string());
        }
      } else if (!c->is_null()) {
        throw std::invalid_argument("unsupported content type");
      }
    }
    const json::Value* r = m.find("reasoning_content");
    if (!r) r = m.find("reasoning");
    if (r && r->is_string()) cm.reasoning = r->as_string();
    else if (r && !r->is_null()) throw std::invalid_argument("reasoning_content must be a string");
    if (const json::Value* tc = m.find("tool_calls"); tc && !tc->is_null()) {
      if (!tc->is_array()) throw std::invalid_argument("tool_calls must be an array");
      for (const auto& c : tc->as_array()) {
        if (!c.is_object()) throw std::invalid_argument("tool_calls entries must be objects");
        cm.tool_calls.push_back(c);
      }
    }
    const json::Value* cid = m.find("tool_call_id");
    if (!cid) cid = m.find("id");
    if (cid) cm.tool_call_id = *cid;
    out.push_back(std::move(cm));
  }
  return out;
}

}  // namespace crocinfer::tok

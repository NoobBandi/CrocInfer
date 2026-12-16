// SPDX-License-Identifier: Apache-2.0
#include "tokenizer/chat_template.h"

#include <stdexcept>

#include "tokenizer/pretokenize.h"

namespace b70::tok {
namespace {

constexpr const char* kImStart = "<|im_start|>";
constexpr const char* kImEnd = "<|im_end|>";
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

}  // namespace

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
  msgs.insert(msgs.begin(), ChatMessage{"system", {"Reasoning effort is set to " + effort + "."}, std::nullopt});

  Builder b;
  for (const auto& m : msgs) {
    if (m.role == "system" || m.role == "user") {
      b.sp(std::string(kImStart) + m.role + "\n");
      for (const auto& part : m.content) b.dt(part);
      b.sp(std::string(kImEnd) + "\n");
    } else if (m.role == "tool") {
      b.sp(std::string(kImStart) + "tool\n");
      for (const auto& part : m.content) b.dt(part);
      b.sp("\n" + std::string(kImEnd) + "\n");
    } else {  // assistant
      b.sp(std::string(kImStart) + "assistant\n");
      // Content parts with the outer whitespace of the whole content removed (empty parts dropped first,
      // as _dt does; a part emptied by stripping stays empty and renders nothing).
      std::vector<std::string> parts;
      for (const auto& p : m.content)
        if (!p.empty()) parts.push_back(p);
      for (auto& p : parts) {
        p = py_lstrip(p);
        if (!p.empty()) break;
      }
      for (auto it = parts.rbegin(); it != parts.rend(); ++it) {
        if (it->empty()) continue;
        *it = py_rstrip(*it);
        if (!it->empty()) break;
      }
      b.sp(kThinkO);
      b.dt(strip(m.reasoning.value_or("")));
      b.sp(kThinkC);
      for (const auto& p : parts) b.dt(p);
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

std::vector<ChatMessage> messages_from_json(const json::Value& v) {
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
          if (!type || type->as_string() != "text") throw std::invalid_argument("unsupported content part (only text)");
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
    if (m.find("tool_calls") && !m.at("tool_calls").is_null() && m.at("tool_calls").size() > 0)
      throw std::invalid_argument("tool_calls are not supported by the plain chat renderer yet");
    out.push_back(std::move(cm));
  }
  return out;
}

}  // namespace b70::tok

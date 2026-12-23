// SPDX-License-Identifier: Apache-2.0
#include "server/api_adapters.h"

#include <chrono>
#include <cstdio>
#include <random>
#include <stdexcept>

namespace crocinfer::serve {

namespace {

using json::Value;

[[noreturn]] void bad(const std::string& m) { throw std::invalid_argument(m); }

Value str(std::string s) { return Value::make_string(std::move(s)); }
Value obj() { return Value::make_object(); }
Value arr() { return Value::make_array(); }

const Value* get(const Value& o, const char* k) {
  const Value* v = o.is_object() ? o.find(k) : nullptr;
  return v && !v->is_null() ? v : nullptr;
}

std::string get_string(const Value& o, const char* k, const char* what) {
  const Value* v = get(o, k);
  if (!v || !v->is_string()) bad(std::string(what) + " needs a string '" + k + "'");
  return v->as_string();
}

std::string random_hex(size_t n) {
  static thread_local std::mt19937_64 rng(std::random_device{}());
  static const char* hex = "0123456789abcdef";
  std::string s;
  for (size_t i = 0; i < n; ++i) s += hex[rng() & 15];
  return s;
}

Value text_part(std::string t) {
  Value p = obj();
  p.set("type", str("text"));
  p.set("text", str(std::move(t)));
  return p;
}

Value image_part(std::string url) {
  Value u = obj();
  u.set("url", str(std::move(url)));
  Value p = obj();
  p.set("type", str("image_url"));
  p.set("image_url", std::move(u));
  return p;
}

Value message(const char* role, Value content) {
  Value m = obj();
  m.set("role", str(role));
  m.set("content", std::move(content));
  return m;
}

// A content array of text parts only becomes one string, which every chat renderer takes.
Value simplify(Value parts) {
  std::string all;
  for (const auto& p : parts.as_array()) {
    if (p.at("type").as_string() != "text") return parts;
    all += (all.empty() ? "" : "\n") + p.at("text").as_string();
  }
  return str(all);
}

Value function_tool(const std::string& name, const Value* description, const Value* parameters) {
  Value fn = obj();
  fn.set("name", str(name));
  if (description && description->is_string()) fn.set("description", *description);
  fn.set("parameters", parameters ? *parameters : json::parse(R"({"type":"object","properties":{}})"));
  Value t = obj();
  t.set("type", str("function"));
  t.set("function", std::move(fn));
  return t;
}

Value tool_call(const std::string& id, const std::string& name, std::string arguments) {
  Value fn = obj();
  fn.set("name", str(name));
  fn.set("arguments", str(std::move(arguments)));
  Value c = obj();
  c.set("id", str(id));
  c.set("type", str("function"));
  c.set("function", std::move(fn));
  return c;
}

Value named_choice(const std::string& name) {
  Value fn = obj();
  fn.set("name", str(name));
  Value c = obj();
  c.set("type", str("function"));
  c.set("function", std::move(fn));
  return c;
}

// The fields every translated request carries: a stream with usage in each chunk.
void stream_fields(Value& out) {
  out.set("stream", Value::make_bool(true));
  Value so = obj();
  so.set("include_usage", Value::make_bool(true));
  so.set("continuous_usage_stats", Value::make_bool(true));
  out.set("stream_options", std::move(so));
}

void copy_sampling(const Value& req, Value& out) {
  for (const char* k : {"temperature", "top_p", "top_k", "min_p", "seed"})
    if (const Value* v = get(req, k)) out.set(k, *v);
}

std::string sse(const char* type, const Value& data) {
  return std::string("event: ") + type + "\ndata: " + json::dump(data) + "\n\n";
}

// The chat chunk's parts this file reads.
struct ChunkView {
  const Value* delta = nullptr;
  std::string finish;
  const Value* usage = nullptr;
};

ChunkView view(const Value& chunk) {
  ChunkView v;
  v.usage = get(chunk, "usage");
  const Value* ch = get(chunk, "choices");
  if (ch && ch->is_array() && ch->size() > 0) {
    const Value& c0 = (*ch)[0];
    v.delta = get(c0, "delta");
    if (const Value* f = get(c0, "finish_reason"); f && f->is_string()) v.finish = f->as_string();
  }
  return v;
}

std::string reasoning_of(const Value& delta) {
  const Value* r = get(delta, "reasoning_content");
  if (!r) r = get(delta, "reasoning");
  return r && r->is_string() ? r->as_string() : std::string();
}

void read_usage(const ChunkView& v, ChatTurnUsage& u) {
  if (!v.usage) return;
  if (const Value* p = get(*v.usage, "prompt_tokens")) u.prompt = p->as_int();
  if (const Value* c = get(*v.usage, "completion_tokens")) u.completion = c->as_int();
}

}  // namespace

// ---- Anthropic Messages -> chat completions -----------------------------------------------------

namespace {

std::string anthropic_text(const Value& content, const char* what) {
  if (content.is_string()) return content.as_string();
  if (!content.is_array()) bad(std::string(what) + " must be a string or an array of blocks");
  std::string out;
  for (const auto& b : content.as_array()) {
    if (get_string(b, "type", "a content block") != "text") continue;
    out += (out.empty() ? "" : "\n") + get_string(b, "text", "a text block");
  }
  return out;
}

Value anthropic_image(const Value& b) {
  const Value* src = get(b, "source");
  if (!src || !src->is_object()) bad("an image block needs a source");
  const std::string type = get_string(*src, "type", "an image source");
  if (type == "base64")
    return image_part("data:" + get_string(*src, "media_type", "an image source") + ";base64," +
                      get_string(*src, "data", "an image source"));
  if (type == "url") return image_part(get_string(*src, "url", "an image source"));
  bad("unsupported image source type: " + type);
}

}  // namespace

Value anthropic_to_chat(const Value& req) {
  if (!req.is_object()) bad("the body must be a JSON object");
  Value msgs = arr();
  if (const Value* sys = get(req, "system")) {
    const std::string s = anthropic_text(*sys, "system");
    if (!s.empty()) msgs.push_back(message("system", str(s)));
  }
  const Value* in = get(req, "messages");
  if (!in || !in->is_array() || in->size() == 0) bad("messages must be a non-empty array");
  for (const auto& m : in->as_array()) {
    const std::string role = get_string(m, "role", "a message");
    const Value* content = get(m, "content");
    if (!content) bad("a message needs content");
    if (role == "user") {
      if (content->is_string()) {
        msgs.push_back(message("user", *content));
        continue;
      }
      if (!content->is_array()) bad("message content must be a string or an array of blocks");
      // Tool results answer the assistant turn before, so they go first; anything else the turn
      // carries (text, images, and images inside the results) follows as one user message.
      Value parts = arr();
      for (const auto& b : content->as_array()) {
        const std::string t = get_string(b, "type", "a content block");
        if (t == "text") {
          parts.push_back(text_part(get_string(b, "text", "a text block")));
        } else if (t == "image") {
          parts.push_back(anthropic_image(b));
        } else if (t == "tool_result") {
          std::string text;
          if (const Value* c = get(b, "content")) {
            if (c->is_string()) {
              text = c->as_string();
            } else if (c->is_array()) {
              for (const auto& rb : c->as_array()) {
                const std::string rt = get_string(rb, "type", "a tool result block");
                if (rt == "text") text += (text.empty() ? "" : "\n") + get_string(rb, "text", "a text block");
                else if (rt == "image") parts.push_back(anthropic_image(rb));
              }
            }
          }
          if (const Value* e = get(b, "is_error"); e && e->is_bool() && e->as_bool()) text = "Error: " + text;
          Value tm = message("tool", str(text));
          tm.set("tool_call_id", str(get_string(b, "tool_use_id", "a tool_result block")));
          msgs.push_back(std::move(tm));
        } else if (t == "document") {
          const Value* src = get(b, "source");
          if (src && get(*src, "type") && get(*src, "type")->as_string() == "text")
            parts.push_back(text_part(get_string(*src, "data", "a document source")));
          else bad("documents other than plain text are not supported");
        }
        // other block types (search results, server tool results) carry nothing the engine reads
      }
      if (parts.size() > 0) msgs.push_back(message("user", simplify(std::move(parts))));
    } else if (role == "assistant") {
      std::string text, reasoning;
      Value calls = arr();
      if (content->is_string()) {
        text = content->as_string();
      } else if (content->is_array()) {
        for (const auto& b : content->as_array()) {
          const std::string t = get_string(b, "type", "a content block");
          if (t == "text") {
            text += get_string(b, "text", "a text block");
          } else if (t == "thinking") {
            reasoning += get_string(b, "thinking", "a thinking block");
          } else if (t == "tool_use") {
            const Value* input = get(b, "input");
            calls.push_back(tool_call(get_string(b, "id", "a tool_use block"), get_string(b, "name", "a tool_use block"),
                                      input ? json::dump(*input) : "{}"));
          }
        }
      } else {
        bad("message content must be a string or an array of blocks");
      }
      Value am = message("assistant", calls.size() > 0 && text.empty() ? Value() : str(text));
      if (!reasoning.empty()) am.set("reasoning_content", str(reasoning));
      if (calls.size() > 0) am.set("tool_calls", std::move(calls));
      msgs.push_back(std::move(am));
    } else {
      bad("unsupported message role: " + role);
    }
  }

  Value out = obj();
  out.set("messages", std::move(msgs));
  if (const Value* tools = get(req, "tools")) {
    if (!tools->is_array()) bad("tools must be an array");
    Value list = arr();
    for (const auto& t : tools->as_array()) {
      // server tools (web_search_*, bash_*, text_editor_*) have a type and no input_schema
      if (!get(t, "input_schema")) continue;
      list.push_back(function_tool(get_string(t, "name", "a tool"), get(t, "description"), get(t, "input_schema")));
    }
    if (list.size() > 0) out.set("tools", std::move(list));
  }
  if (const Value* tc = get(req, "tool_choice")) {
    const std::string t = get_string(*tc, "type", "tool_choice");
    if (t == "auto") out.set("tool_choice", str("auto"));
    else if (t == "any") out.set("tool_choice", str("required"));
    else if (t == "none") out.set("tool_choice", str("none"));
    else if (t == "tool") out.set("tool_choice", named_choice(get_string(*tc, "name", "tool_choice")));
    else bad("unsupported tool_choice type: " + t);
  }
  const Value* mt = get(req, "max_tokens");
  if (!mt || !mt->is_number()) bad("max_tokens is required");
  out.set("max_tokens", *mt);
  if (const Value* s = get(req, "stop_sequences")) out.set("stop", *s);
  copy_sampling(req, out);
  if (const Value* th = get(req, "thinking")) {
    const std::string t = get_string(*th, "type", "thinking");
    if (t == "disabled") out.set("enable_thinking", Value::make_bool(false));
    else if (t == "enabled" || t == "adaptive") out.set("enable_thinking", Value::make_bool(true));
  }
  if (const Value* oc = get(req, "output_config"))
    if (const Value* e = get(*oc, "effort"); e && e->is_string()) out.set("reasoning_effort", *e);
  stream_fields(out);
  return out;
}

// ---- Responses -> chat completions --------------------------------------------------------------

namespace {

Value responses_content(const Value& content) {
  if (content.is_string()) return content;
  if (!content.is_array()) bad("message content must be a string or an array of parts");
  Value parts = arr();
  for (const auto& p : content.as_array()) {
    const std::string t = get_string(p, "type", "a content part");
    if (t == "input_text" || t == "output_text" || t == "text" || t == "summary_text") {
      parts.push_back(text_part(get_string(p, "text", "a text part")));
    } else if (t == "input_image") {
      const Value* u = get(p, "image_url");
      if (!u || !u->is_string()) bad("an input_image part needs an image_url (file_id is not supported)");
      parts.push_back(image_part(u->as_string()));
    } else if (t == "refusal") {
      parts.push_back(text_part(get_string(p, "refusal", "a refusal part")));
    } else {
      bad("unsupported content part type: " + t);
    }
  }
  return simplify(std::move(parts));
}

std::string output_text(const Value& o) {
  if (o.is_string()) return o.as_string();
  if (!o.is_array()) return json::dump(o);
  std::string s;
  for (const auto& p : o.as_array())
    if (const Value* t = get(p, "text"); t && t->is_string()) s += (s.empty() ? "" : "\n") + t->as_string();
  return s;
}

}  // namespace

Value responses_to_chat(const Value& req) {
  if (!req.is_object()) bad("the body must be a JSON object");
  if (get(req, "previous_response_id"))
    bad("previous_response_id is not supported: this server keeps no responses; send the whole conversation as input");
  if (const Value* c = get(req, "conversation"); c) bad("conversation is not supported; send the whole conversation as input");
  Value msgs = arr();
  std::string system;
  if (const Value* ins = get(req, "instructions"); ins && ins->is_string()) system = ins->as_string();

  const Value* input = get(req, "input");
  if (!input) bad("input is required");
  std::string pending_reasoning;
  bool seen_turn = false;  // a system or developer message after this goes in as a user message
  auto last_assistant = [&]() -> Value* {
    if (msgs.size() == 0) return nullptr;
    Value& m = msgs.as_array().back();
    return m.at("role").as_string() == "assistant" ? &m : nullptr;
  };
  if (input->is_string()) {
    msgs.push_back(message("user", *input));
  } else if (input->is_array()) {
    for (const auto& it : input->as_array()) {
      const Value* tv = get(it, "type");
      const std::string type = tv && tv->is_string() ? tv->as_string() : "message";
      if (type == "message") {
        const std::string role = get_string(it, "role", "a message");
        const Value* content = get(it, "content");
        if (!content) bad("a message needs content");
        if (role == "system" || role == "developer") {
          if (!seen_turn) {
            const Value c = responses_content(*content);
            system += (system.empty() ? "" : "\n\n") + (c.is_string() ? c.as_string() : output_text(*content));
          } else {
            msgs.push_back(message("user", responses_content(*content)));
          }
        } else if (role == "user") {
          seen_turn = true;
          msgs.push_back(message("user", responses_content(*content)));
        } else if (role == "assistant") {
          seen_turn = true;
          Value am = message("assistant", responses_content(*content));
          if (!pending_reasoning.empty()) am.set("reasoning_content", str(std::move(pending_reasoning)));
          pending_reasoning.clear();
          msgs.push_back(std::move(am));
        } else {
          bad("unsupported message role: " + role);
        }
      } else if (type == "function_call") {
        seen_turn = true;
        Value* am = last_assistant();
        if (!am || am->find("tool_calls") == nullptr) {
          if (!am) {
            msgs.push_back(message("assistant", Value()));
            am = &msgs.as_array().back();
          }
          am->set("tool_calls", arr());
          if (!pending_reasoning.empty()) am->set("reasoning_content", str(std::move(pending_reasoning)));
          pending_reasoning.clear();
        }
        Value calls = am->at("tool_calls");
        calls.push_back(tool_call(get_string(it, "call_id", "a function_call item"),
                                  get_string(it, "name", "a function_call item"),
                                  get_string(it, "arguments", "a function_call item")));
        am->set("tool_calls", std::move(calls));
      } else if (type == "function_call_output") {
        const Value* o = get(it, "output");
        Value tm = message("tool", str(o ? output_text(*o) : std::string()));
        tm.set("tool_call_id", str(get_string(it, "call_id", "a function_call_output item")));
        msgs.push_back(std::move(tm));
      } else if (type == "reasoning") {
        // the text of an earlier turn's reasoning, if the client kept it
        for (const char* k : {"content", "summary"})
          if (const Value* c = get(it, k); c && c->is_array() && pending_reasoning.empty())
            pending_reasoning = output_text(*c);
      } else {
        bad("unsupported input item type: " + type);
      }
    }
  } else {
    bad("input must be a string or an array of items");
  }
  if (!system.empty()) {
    Value with = arr();
    with.push_back(message("system", str(system)));
    for (auto& m : msgs.as_array()) with.push_back(std::move(m));
    msgs = std::move(with);
  }
  if (msgs.size() == 0) bad("input holds no messages");

  Value out = obj();
  out.set("messages", std::move(msgs));
  if (const Value* tools = get(req, "tools")) {
    if (!tools->is_array()) bad("tools must be an array");
    Value list = arr();
    for (const auto& t : tools->as_array()) {
      const Value* ty = get(t, "type");
      if (!ty || !ty->is_string() || ty->as_string() != "function") continue;  // hosted tools
      list.push_back(function_tool(get_string(t, "name", "a function tool"), get(t, "description"), get(t, "parameters")));
    }
    if (list.size() > 0) out.set("tools", std::move(list));
  }
  if (const Value* tc = get(req, "tool_choice")) {
    if (tc->is_string()) out.set("tool_choice", *tc);
    else if (get(*tc, "name")) out.set("tool_choice", named_choice(get_string(*tc, "name", "tool_choice")));
  }
  if (const Value* mt = get(req, "max_output_tokens")) out.set("max_tokens", *mt);
  copy_sampling(req, out);
  if (const Value* r = get(req, "reasoning"))
    if (const Value* e = get(*r, "effort"); e && e->is_string()) out.set("reasoning_effort", *e);
  if (const Value* text = get(req, "text"))
    if (const Value* f = get(*text, "format"))
      if (const Value* t = get(*f, "type"); t && t->is_string() && t->as_string() != "text")
        bad("text.format " + t->as_string() + " is not supported on /v1/responses (only text)");
  stream_fields(out);
  return out;
}

// ---- chat stream -> Anthropic -------------------------------------------------------------------

AnthropicWriter::AnthropicWriter(std::string model, bool stream)
    : model_(std::move(model)), id_("msg_" + random_hex(24)), stream_(stream) {}

std::string AnthropicWriter::event(const char* type, Value data) const {
  if (!stream_) return {};
  data.set("type", str(type));
  return sse(type, data);
}

std::string AnthropicWriter::open(Kind k, const std::string& id, const std::string& name) {
  std::string out = close();
  blocks_.push_back({k, {}, id, name});
  open_ = true;
  Value cb = obj();
  if (k == Kind::Thinking) {
    cb.set("type", str("thinking"));
    cb.set("thinking", str(""));
    cb.set("signature", str(""));
  } else if (k == Kind::Text) {
    cb.set("type", str("text"));
    cb.set("text", str(""));
  } else {
    cb.set("type", str("tool_use"));
    cb.set("id", str(id));
    cb.set("name", str(name));
    cb.set("input", obj());
  }
  Value d = obj();
  d.set("index", Value::make_int(static_cast<int64_t>(blocks_.size() - 1)));
  d.set("content_block", std::move(cb));
  return out + event("content_block_start", std::move(d));
}

std::string AnthropicWriter::close() {
  if (!open_) return {};
  open_ = false;
  Value d = obj();
  d.set("index", Value::make_int(static_cast<int64_t>(blocks_.size() - 1)));
  return event("content_block_stop", std::move(d));
}

std::string AnthropicWriter::feed(const Value& chunk) {
  const ChunkView v = view(chunk);
  read_usage(v, usage_);
  std::string out;
  if (!started_) {
    started_ = true;
    Value u = obj();
    u.set("input_tokens", Value::make_int(usage_.prompt));
    u.set("output_tokens", Value::make_int(0));
    Value m = obj();
    m.set("id", str(id_));
    m.set("type", str("message"));
    m.set("role", str("assistant"));
    m.set("model", str(model_));
    m.set("content", arr());
    m.set("stop_reason", Value());
    m.set("stop_sequence", Value());
    m.set("usage", std::move(u));
    Value d = obj();
    d.set("message", std::move(m));
    out += event("message_start", std::move(d));
  }
  auto delta = [&](Value d) {
    Value e = obj();
    e.set("index", Value::make_int(static_cast<int64_t>(blocks_.size() - 1)));
    e.set("delta", std::move(d));
    out += event("content_block_delta", std::move(e));
  };
  if (v.delta) {
    if (const std::string r = reasoning_of(*v.delta); !r.empty()) {
      if (!open_ || blocks_.back().kind != Kind::Thinking) out += open(Kind::Thinking);
      blocks_.back().text += r;
      Value d = obj();
      d.set("type", str("thinking_delta"));
      d.set("thinking", str(r));
      delta(std::move(d));
    }
    if (const Value* c = get(*v.delta, "content"); c && c->is_string() && !c->as_string().empty()) {
      if (!open_ || blocks_.back().kind != Kind::Text) out += open(Kind::Text);
      blocks_.back().text += c->as_string();
      Value d = obj();
      d.set("type", str("text_delta"));
      d.set("text", *c);
      delta(std::move(d));
    }
    if (const Value* calls = get(*v.delta, "tool_calls"); calls && calls->is_array()) {
      for (const auto& c : calls->as_array()) {
        const Value* fn = get(c, "function");
        const Value* id = get(c, "id");
        if (id && id->is_string()) {
          const Value* n = fn ? get(*fn, "name") : nullptr;
          out += open(Kind::Tool, id->as_string(), n && n->is_string() ? n->as_string() : std::string());
        }
        const Value* a = fn ? get(*fn, "arguments") : nullptr;
        if (a && a->is_string() && !a->as_string().empty() && open_ && blocks_.back().kind == Kind::Tool) {
          blocks_.back().text += a->as_string();
          Value d = obj();
          d.set("type", str("input_json_delta"));
          d.set("partial_json", *a);
          delta(std::move(d));
        }
      }
    }
  }
  if (!v.finish.empty()) finish_reason_ = v.finish;
  return out;
}

namespace {
const char* anthropic_stop(const std::string& f) {
  if (f == "length") return "max_tokens";
  if (f == "tool_calls") return "tool_use";
  return "end_turn";
}
}  // namespace

std::string AnthropicWriter::finish() {
  if (stream_) {
    std::string out = close();
    Value d = obj();
    d.set("stop_reason", str(anthropic_stop(finish_reason_)));
    d.set("stop_sequence", Value());
    Value u = obj();
    u.set("output_tokens", Value::make_int(usage_.completion));
    Value e = obj();
    e.set("delta", std::move(d));
    e.set("usage", std::move(u));
    out += event("message_delta", std::move(e));
    out += event("message_stop", obj());
    return out;
  }
  Value content = arr();
  for (const auto& b : blocks_) {
    Value cb = obj();
    if (b.kind == Kind::Thinking) {
      cb.set("type", str("thinking"));
      cb.set("thinking", str(b.text));
      cb.set("signature", str(""));
    } else if (b.kind == Kind::Text) {
      cb.set("type", str("text"));
      cb.set("text", str(b.text));
    } else {
      cb.set("type", str("tool_use"));
      cb.set("id", str(b.id));
      cb.set("name", str(b.name));
      Value input;
      try {
        input = json::parse(b.text.empty() ? "{}" : b.text);
      } catch (const std::exception&) {
        input = obj();
      }
      cb.set("input", input.is_object() ? std::move(input) : obj());
    }
    content.push_back(std::move(cb));
  }
  Value u = obj();
  u.set("input_tokens", Value::make_int(usage_.prompt));
  u.set("output_tokens", Value::make_int(usage_.completion));
  Value m = obj();
  m.set("id", str(id_));
  m.set("type", str("message"));
  m.set("role", str("assistant"));
  m.set("model", str(model_));
  m.set("content", std::move(content));
  m.set("stop_reason", str(anthropic_stop(finish_reason_)));
  m.set("stop_sequence", Value());
  m.set("usage", std::move(u));
  return json::dump(m);
}

std::string AnthropicWriter::error(int status, const std::string& message) const {
  const char* type = status == 400 ? "invalid_request_error"
                     : status == 404 ? "not_found_error"
                     : status == 401 ? "authentication_error"
                     : status == 413 ? "request_too_large"
                     : status == 503 ? "overloaded_error"
                                     : "api_error";
  Value e = obj();
  e.set("type", str(type));
  e.set("message", str(message));
  Value o = obj();
  o.set("type", str("error"));
  o.set("error", std::move(e));
  if (stream_ && started_) return sse("error", o);
  return json::dump(o);
}

// ---- chat stream -> Responses -------------------------------------------------------------------

ResponsesWriter::ResponsesWriter(std::string model, bool stream, Value echo)
    : model_(std::move(model)),
      id_("resp_" + random_hex(32)),
      stream_(stream),
      echo_(std::move(echo)),
      created_(std::chrono::duration_cast<std::chrono::seconds>(
                   std::chrono::system_clock::now().time_since_epoch()).count()) {}

std::string ResponsesWriter::event(const char* type, Value data) {
  if (!stream_) return {};
  data.set("type", str(type));
  data.set("sequence_number", Value::make_int(seq_++));
  return sse(type, data);
}

Value ResponsesWriter::item_json(const Item& it) const {
  Value o = obj();
  o.set("id", str(it.id));
  const char* status = it.done ? "completed" : "in_progress";
  if (it.kind == Kind::Reasoning) {
    o.set("type", str("reasoning"));
    o.set("summary", arr());
    Value c = arr();
    if (it.done) {
      Value p = obj();
      p.set("type", str("reasoning_text"));
      p.set("text", str(it.text));
      c.push_back(std::move(p));
    }
    o.set("content", std::move(c));
  } else if (it.kind == Kind::Message) {
    o.set("type", str("message"));
    o.set("status", str(status));
    o.set("role", str("assistant"));
    Value c = arr();
    if (it.done) {
      Value p = obj();
      p.set("type", str("output_text"));
      p.set("text", str(it.text));
      p.set("annotations", arr());
      c.push_back(std::move(p));
    }
    o.set("content", std::move(c));
  } else {
    o.set("type", str("function_call"));
    o.set("status", str(status));
    o.set("call_id", str(it.call_id));
    o.set("name", str(it.name));
    o.set("arguments", str(it.done ? it.text : std::string()));
  }
  return o;
}

Value ResponsesWriter::response_json(const char* status) const {
  Value r = obj();
  r.set("id", str(id_));
  r.set("object", str("response"));
  r.set("created_at", Value::make_int(created_));
  r.set("status", str(status));
  r.set("model", str(model_));
  Value out = arr();
  if (std::string(status) != "in_progress")
    for (const auto& it : items_) out.push_back(item_json(it));
  r.set("output", std::move(out));
  r.set("error", Value());
  if (std::string(status) == "incomplete") {
    Value d = obj();
    d.set("reason", str("max_output_tokens"));
    r.set("incomplete_details", std::move(d));
  } else {
    r.set("incomplete_details", Value());
  }
  if (echo_.is_object())
    for (const auto& [k, v] : echo_.as_object()) r.set(k, v);
  if (std::string(status) != "in_progress") {
    int64_t reasoning = 0;  // tokens are not counted per item; reasoning tokens are not split out
    Value u = obj();
    u.set("input_tokens", Value::make_int(usage_.prompt));
    Value id = obj();
    id.set("cached_tokens", Value::make_int(0));
    u.set("input_tokens_details", std::move(id));
    u.set("output_tokens", Value::make_int(usage_.completion));
    Value od = obj();
    od.set("reasoning_tokens", Value::make_int(reasoning));
    u.set("output_tokens_details", std::move(od));
    u.set("total_tokens", Value::make_int(usage_.prompt + usage_.completion));
    r.set("usage", std::move(u));
  } else {
    r.set("usage", Value());
  }
  return r;
}

std::string ResponsesWriter::open(Kind k, const std::string& call_id, const std::string& name) {
  std::string out = close();
  const char* prefix = k == Kind::Reasoning ? "rs_" : k == Kind::Message ? "msg_" : "fc_";
  items_.push_back({k, prefix + random_hex(24), {}, call_id, name, false});
  open_ = true;
  const int64_t idx = static_cast<int64_t>(items_.size() - 1);
  Value d = obj();
  d.set("output_index", Value::make_int(idx));
  d.set("item", item_json(items_.back()));
  out += event("response.output_item.added", std::move(d));
  if (k == Kind::Message) {
    Value p = obj();
    p.set("type", str("output_text"));
    p.set("text", str(""));
    p.set("annotations", arr());
    Value e = obj();
    e.set("item_id", str(items_.back().id));
    e.set("output_index", Value::make_int(idx));
    e.set("content_index", Value::make_int(0));
    e.set("part", std::move(p));
    out += event("response.content_part.added", std::move(e));
  }
  return out;
}

std::string ResponsesWriter::close() {
  if (!open_) return {};
  open_ = false;
  Item& it = items_.back();
  it.done = true;
  const int64_t idx = static_cast<int64_t>(items_.size() - 1);
  std::string out;
  auto base = [&]() {
    Value e = obj();
    e.set("item_id", str(it.id));
    e.set("output_index", Value::make_int(idx));
    return e;
  };
  if (it.kind == Kind::Reasoning) {
    Value e = base();
    e.set("content_index", Value::make_int(0));
    e.set("text", str(it.text));
    out += event("response.reasoning_text.done", std::move(e));
  } else if (it.kind == Kind::Message) {
    Value e = base();
    e.set("content_index", Value::make_int(0));
    e.set("text", str(it.text));
    e.set("logprobs", arr());
    out += event("response.output_text.done", std::move(e));
    Value p = obj();
    p.set("type", str("output_text"));
    p.set("text", str(it.text));
    p.set("annotations", arr());
    Value e2 = base();
    e2.set("content_index", Value::make_int(0));
    e2.set("part", std::move(p));
    out += event("response.content_part.done", std::move(e2));
  } else {
    Value e = base();
    e.set("name", str(it.name));
    e.set("arguments", str(it.text));
    out += event("response.function_call_arguments.done", std::move(e));
  }
  Value d = obj();
  d.set("output_index", Value::make_int(idx));
  d.set("item", item_json(it));
  out += event("response.output_item.done", std::move(d));
  return out;
}

std::string ResponsesWriter::feed(const Value& chunk) {
  const ChunkView v = view(chunk);
  read_usage(v, usage_);
  std::string out;
  if (!started_) {
    started_ = true;
    Value d = obj();
    d.set("response", response_json("in_progress"));
    out += event("response.created", d);
    out += event("response.in_progress", std::move(d));
  }
  auto delta = [&](const char* type, const std::string& text, bool content_index) {
    Value e = obj();
    e.set("item_id", str(items_.back().id));
    e.set("output_index", Value::make_int(static_cast<int64_t>(items_.size() - 1)));
    if (content_index) e.set("content_index", Value::make_int(0));
    e.set("delta", str(text));
    if (std::string(type) == "response.output_text.delta") e.set("logprobs", arr());
    out += event(type, std::move(e));
  };
  if (v.delta) {
    if (const std::string r = reasoning_of(*v.delta); !r.empty()) {
      if (!open_ || items_.back().kind != Kind::Reasoning) out += open(Kind::Reasoning);
      items_.back().text += r;
      delta("response.reasoning_text.delta", r, true);
    }
    if (const Value* c = get(*v.delta, "content"); c && c->is_string() && !c->as_string().empty()) {
      if (!open_ || items_.back().kind != Kind::Message) out += open(Kind::Message);
      items_.back().text += c->as_string();
      delta("response.output_text.delta", c->as_string(), true);
    }
    if (const Value* calls = get(*v.delta, "tool_calls"); calls && calls->is_array()) {
      for (const auto& c : calls->as_array()) {
        const Value* fn = get(c, "function");
        if (const Value* id = get(c, "id"); id && id->is_string()) {
          const Value* n = fn ? get(*fn, "name") : nullptr;
          out += open(Kind::Call, id->as_string(), n && n->is_string() ? n->as_string() : std::string());
        }
        const Value* a = fn ? get(*fn, "arguments") : nullptr;
        if (a && a->is_string() && !a->as_string().empty() && open_ && items_.back().kind == Kind::Call) {
          items_.back().text += a->as_string();
          delta("response.function_call_arguments.delta", a->as_string(), false);
        }
      }
    }
  }
  if (!v.finish.empty()) finish_reason_ = v.finish;
  return out;
}

std::string ResponsesWriter::finish() {
  std::string out = close();
  const char* status = finish_reason_ == "length" ? "incomplete" : "completed";
  if (!stream_) return json::dump(response_json(status));
  Value d = obj();
  d.set("response", response_json(status));
  out += event(finish_reason_ == "length" ? "response.incomplete" : "response.completed", std::move(d));
  return out;
}

std::string ResponsesWriter::error(int status, const std::string& message) const {
  Value e = obj();
  e.set("message", str(message));
  e.set("type", str(status == 400 ? "invalid_request_error" : "server_error"));
  e.set("param", Value());
  e.set("code", Value());
  if (stream_ && started_) {
    Value o = obj();
    o.set("type", str("error"));
    o.set("message", str(message));
    o.set("code", Value());
    o.set("param", Value());
    o.set("sequence_number", Value::make_int(seq_));
    return sse("error", o);
  }
  Value o = obj();
  o.set("error", std::move(e));
  return json::dump(o);
}

}  // namespace crocinfer::serve

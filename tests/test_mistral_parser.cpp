// SPDX-License-Identifier: Apache-2.0
// Mistral (NemoChonk Nano) output parser on token sequences, no GPU.
//
//   test_mistral_parser MODEL_DIR IN.jsonl    (tests/mistral_parser_check.py; one result line per case)
//   test_mistral_parser MODEL_DIR             (built-in self checks)
//
// A case is a chat request body (tools, tool_choice, parallel_tool_calls) plus "ids" (the generated
// tokens; the last one ends generation, with "finish" as the engine's finish reason). The result has
// the streamed delta of every token (null when there is none), the streamed finish_reason, and the
// complete reply's message and finish_reason, in vLLM's field layout.
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>

#include "io/json.h"
#include "server/mistral_parser.h"
#include "tokenizer/tokenizer.h"

using namespace crocinfer;

namespace {

std::string opt_str(const std::optional<std::string>& s) { return s ? json::quote(*s) : "null"; }

std::string delta_json(const serve::MistralDelta& d) {
  std::string o = "{";
  auto add = [&](const std::string& kv) { o += (o.size() > 1 ? "," : "") + kv; };
  if (d.content) add("\"content\":" + json::quote(*d.content));
  if (d.reasoning) add("\"reasoning\":" + json::quote(*d.reasoning));
  if (!d.tool_calls.empty()) {
    std::string a = "[";
    for (size_t i = 0; i < d.tool_calls.size(); ++i) {
      const auto& t = d.tool_calls[i];
      std::string e = "{\"index\":" + std::to_string(t.index);
      if (!t.id.empty()) e += ",\"id\":" + json::quote(t.id);
      if (t.has_type) e += ",\"type\":\"function\"";
      std::string f;
      if (t.name) f += "\"name\":" + json::quote(*t.name);
      if (t.arguments) f += std::string(f.empty() ? "" : ",") + "\"arguments\":" + json::quote(*t.arguments);
      e += ",\"function\":{" + f + "}}";
      a += (i ? "," : "") + e;
    }
    add("\"tool_calls\":" + a + "]");
  }
  return o + "}";
}

std::string message_json(const serve::MistralMessage& m) {
  std::string o = "{\"reasoning\":" + opt_str(m.reasoning) + ",\"content\":" + opt_str(m.content) + ",\"tool_calls\":[";
  for (size_t i = 0; i < m.tool_calls.size(); ++i)
    o += (i ? ",{" : "{") + std::string("\"id\":") + json::quote(m.tool_calls[i].id) + ",\"name\":" +
         json::quote(m.tool_calls[i].name) + ",\"arguments\":" + json::quote(m.tool_calls[i].arguments) + "}";
  return o + "]}";
}

std::string run_prompt(const tok::Tokenizer& tk, const json::Value& c, const std::vector<int32_t>& prompt);

// One result per prompt of the case ("prompts": {name: ids}; without it one result under "plain").
std::string run_case(const tok::Tokenizer& tk, const json::Value& c) {
  const json::Value* ps = c.find("prompts");
  if (!ps || !ps->is_object()) return "{\"plain\":" + run_prompt(tk, c, {}) + "}";
  std::string out = "{";
  for (const auto& [name, v] : ps->as_object()) {
    std::vector<int32_t> prompt;
    for (const auto& x : v.as_array()) prompt.push_back(static_cast<int32_t>(x.as_int()));
    out += (out.size() > 1 ? "," : "") + json::quote(name) + ":" + run_prompt(tk, c, prompt);
  }
  return out + "}";
}

std::string run_prompt(const tok::Tokenizer& tk, const json::Value& c, const std::vector<int32_t>& prompt) {
  serve::MistralToolOptions opt;
  try {
    opt = serve::MistralToolOptions::from_request(c);
  } catch (const std::invalid_argument& e) {
    return "{\"error\":" + json::quote(e.what()) + "}";
  }
  std::vector<int32_t> ids;
  for (const auto& x : c.at("ids").as_array()) ids.push_back(static_cast<int32_t>(x.as_int()));
  const json::Value* fr = c.find("finish");
  const std::string finish = fr && fr->is_string() ? fr->as_string() : "stop";

  serve::MistralOutput st(tk, opt, true);
  st.set_prompt(prompt);
  std::string stream = "[";
  if (ids.empty()) {
    auto d = st.finish();
    stream += d ? delta_json(*d) : "null";
  }
  for (size_t k = 0; k < ids.size(); ++k) {
    auto d = st.push(ids[k], k + 1 == ids.size());
    stream += (k ? "," : "") + (d ? delta_json(*d) : std::string("null"));
  }
  stream += "]";

  serve::MistralOutput full(tk, opt, false);
  full.set_prompt(prompt);
  for (size_t k = 0; k < ids.size(); ++k) full.push(ids[k], k + 1 == ids.size());
  if (ids.empty()) full.finish();
  const serve::MistralMessage m = full.message();
  return "{\"stream\":" + stream + ",\"stream_finish\":" + json::quote(st.finish_reason(finish)) +
         ",\"message\":" + message_json(m) + ",\"finish\":" + json::quote(full.finish_reason(finish)) + "}";
}

int failures = 0;
void expect(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
  }
}

// Checks that do not need vLLM: the JSON helper and a few fixed sequences.
int self_check(const tok::Tokenizer& tk) {
  using serve::py_json_raw_decode_len;
  expect(py_json_raw_decode_len("{\"a\": 1} tail") == 8, "raw_decode stops after the first value");
  expect(py_json_raw_decode_len("01") == 1, "raw_decode of 01 reads 0");
  expect(py_json_raw_decode_len("{\"a\": 1,}") == std::string::npos, "trailing comma is an error");
  expect(py_json_raw_decode_len("NaN") == 3 && py_json_raw_decode_len("-Infinity") == 9, "NaN / -Infinity");
  expect(py_json_raw_decode_len("\"a\nb\"") == std::string::npos, "control character in a string");
  const int32_t think = tk.special_id("[THINK]"), think_end = tk.special_id("[/THINK]"),
                calls = tk.special_id("[TOOL_CALLS]"), args = tk.special_id("[ARGS]"), eos = tk.eos_id();
  auto seq = [&](std::initializer_list<std::pair<int32_t, const char*>> parts) {
    std::vector<int32_t> v;
    for (const auto& [id, text] : parts) {
      if (id >= 0) v.push_back(id);
      else tk.encode(text, false, v);
    }
    return v;
  };
  json::Value tools = json::parse(
      R"([{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}}}}}])");
  json::Value body = json::Value::make_object();
  body.set("tools", tools);
  const auto opt = serve::MistralToolOptions::from_request(body);
  {
    const auto ids = seq({{think, ""}, {-1, "Let me think. "}, {think_end, ""}, {-1, "Hello!"}, {eos, ""}});
    serve::MistralOutput o(tk, opt, false);
    for (size_t k = 0; k < ids.size(); ++k) o.push(ids[k], k + 1 == ids.size());
    const auto m = o.message();
    expect(m.reasoning && *m.reasoning == "Let me think.", "reasoning stripped");
    expect(m.content && *m.content == "Hello!", "content");
    expect(m.tool_calls.empty() && o.finish_reason("stop") == "stop", "no calls");
  }
  {
    const auto ids = seq({{-1, "Sure. "}, {calls, ""}, {-1, "get_weather"}, {args, ""}, {-1, R"({"city": "Taipei", "days": "3"})"},
                          {calls, ""}, {-1, "get_weather"}, {args, ""}, {-1, R"({"city": "X"} junk)"}, {eos, ""}});
    serve::MistralOutput o(tk, opt, false);
    for (size_t k = 0; k < ids.size(); ++k) o.push(ids[k], k + 1 == ids.size());
    const auto m = o.message();
    expect(m.content && *m.content == "Sure.", "content before calls");
    expect(m.tool_calls.size() == 2, "two calls");
    expect(m.tool_calls.size() == 2 && m.tool_calls[0].arguments == R"({"city": "Taipei", "days": 3})", "coerced arguments");
    expect(m.tool_calls.size() == 2 && m.tool_calls[1].arguments == R"({"city": "X"})", "first JSON value only");
    expect(m.tool_calls.size() == 2 && m.tool_calls[0].id.size() == 9, "call id");
    expect(o.finish_reason("stop") == "tool_calls", "finish_reason tool_calls");

    serve::MistralOutput s(tk, opt, true);
    std::string args0, name0, content;
    for (size_t k = 0; k < ids.size(); ++k)
      if (auto d = s.push(ids[k], k + 1 == ids.size())) {
        if (d->content) content += *d->content;
        for (const auto& t : d->tool_calls)
          if (t.index == 0) {
            if (t.name) name0 += *t.name;
            if (t.arguments) args0 += *t.arguments;
          }
      }
    expect(content == "Sure. ", "streamed content");
    expect(name0 == "get_weather" && args0 == R"({"city": "Taipei", "days": "3"})", "streamed raw arguments");
  }
  std::printf("%s (%d failures)\n", failures ? "FAILED" : "self checks passed", failures);
  return failures ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: test_mistral_parser MODEL_DIR [IN.jsonl]\n");
    return 2;
  }
  try {
    const auto tk = tok::Tokenizer::from_dir(argv[1]);
    if (argc < 3) return self_check(tk);
    std::ifstream in(argv[2]);
    std::string line;
    while (std::getline(in, line)) {
      if (line.empty()) continue;
      std::cout << run_case(tk, json::parse(line)) << "\n";
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}

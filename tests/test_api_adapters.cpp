// SPDX-License-Identifier: Apache-2.0
// The Anthropic Messages and OpenAI Responses adapters (server/api_adapters.h): request translation
// into a chat completions body, and the replies and event streams the writers make of a chat
// completions stream. CPU only.
#include <cstdio>
#include <string>
#include <vector>

#include "io/json.h"
#include "server/api_adapters.h"

using namespace crocinfer;
using json::Value;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
  if (!ok) {
    std::printf("FAIL %s\n", what.c_str());
    ++failures;
  }
}

template <class F>
void throws(F f, const std::string& what) {
  try {
    f();
  } catch (const std::invalid_argument&) {
    return;
  }
  check(false, what + " (no error)");
}



// A chat completions stream the way the handlers write it: role, reasoning, text, a tool call, the
// finish, with usage on every chunk.
std::vector<Value> chat_stream(const char* finish, bool with_call) {
  std::vector<std::string> deltas = {
      R"({"role":"assistant","content":""})",
      R"({"reasoning_content":"Let me ","reasoning":"Let me "})",
      R"({"reasoning_content":"think.","reasoning":"think."})",
      R"({"content":"Hello"})",
      R"({"content":" world"})",
  };
  if (with_call) {
    deltas.push_back(
        R"({"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":"}}]})");
    deltas.push_back(R"({"tool_calls":[{"index":0,"function":{"arguments":"\"Taipei\"}"}}]})");
  }
  std::vector<Value> out;
  int n = 0;
  for (const auto& d : deltas) {
    out.push_back(json::parse(R"({"id":"c","object":"chat.completion.chunk","choices":[{"index":0,"delta":)" + d +
                              R"(,"finish_reason":null}],"usage":{"prompt_tokens":12,"completion_tokens":)" +
                              std::to_string(n++) + "}}"));
  }
  out.push_back(json::parse(std::string(R"({"id":"c","choices":[{"index":0,"delta":{},"finish_reason":")") + finish +
                            R"("}],"usage":{"prompt_tokens":12,"completion_tokens":7}})"));
  out.push_back(json::parse(R"({"id":"c","choices":[],"usage":{"prompt_tokens":12,"completion_tokens":7}})"));
  return out;
}

// The "event:" names of an SSE text, in order.
std::vector<std::string> events(const std::string& sse) {
  std::vector<std::string> out;
  for (size_t p = 0; (p = sse.find("event: ", p)) != std::string::npos;) {
    const size_t e = sse.find('\n', p);
    out.push_back(sse.substr(p + 7, e - p - 7));
    p = e;
  }
  return out;
}

void test_anthropic_request() {
  const Value req = json::parse(R"({
    "model": "claude-x", "max_tokens": 1024, "stream": true,
    "system": [{"type": "text", "text": "Be brief.", "cache_control": {"type": "ephemeral"}}],
    "stop_sequences": ["END"], "temperature": 0.5, "top_k": 20,
    "thinking": {"type": "disabled"},
    "tools": [{"name": "get_weather", "description": "Weather", "input_schema": {"type": "object",
               "properties": {"city": {"type": "string"}}}},
              {"type": "web_search_20250305", "name": "web_search"}],
    "tool_choice": {"type": "tool", "name": "get_weather"},
    "messages": [
      {"role": "user", "content": [{"type": "text", "text": "Weather?"},
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}]},
      {"role": "assistant", "content": [{"type": "thinking", "thinking": "Need a tool.", "signature": "x"},
        {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Taipei"}}]},
      {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "25 C"},
        {"type": "text", "text": "And tomorrow?"}]}
    ]})");
  const Value c = serve::anthropic_to_chat(req);
  const Value& m = c.at("messages");
  check(m.size() == 5, "anthropic: system + 4 messages, got " + std::to_string(m.size()));
  check(json::dump(m[0]) == R"({"role":"system","content":"Be brief."})", "anthropic: system " + json::dump(m[0]));
  check(m[1].at("content")[1].at("image_url").at("url").as_string() == "data:image/png;base64,AAAA",
        "anthropic: image as a data URL");
  check(m[2].at("content").is_null() && m[2].at("reasoning_content").as_string() == "Need a tool." &&
            m[2].at("tool_calls")[0].at("function").at("arguments").as_string() == R"({"city":"Taipei"})",
        "anthropic: assistant tool_use " + json::dump(m[2]));
  check(json::dump(m[3]) == R"({"role":"tool","content":"25 C","tool_call_id":"toolu_1"})", "anthropic: tool result " + json::dump(m[3]));
  check(json::dump(m[4]) == R"({"role":"user","content":"And tomorrow?"})", "anthropic: text after the result " + json::dump(m[4]));
  check(c.at("tools").size() == 1, "anthropic: the server tool is left out");
  check(json::dump(c.at("tool_choice")) == R"({"type":"function","function":{"name":"get_weather"}})", "anthropic: named tool");
  check(c.at("max_tokens").as_int() == 1024 && json::dump(c.at("stop")) == R"(["END"])" && c.at("top_k").as_int() == 20,
        "anthropic: sampling fields");
  check(!c.at("enable_thinking").as_bool(), "anthropic: thinking disabled");
  check(c.at("stream").as_bool() && c.at("stream_options").at("continuous_usage_stats").as_bool(),
        "anthropic: always a stream with usage");

  throws([] { serve::anthropic_to_chat(json::parse(R"({"messages":[{"role":"user","content":"hi"}]})")); },
         "anthropic: max_tokens is required");
  throws([] { serve::anthropic_to_chat(json::parse(R"({"max_tokens":5,"messages":[]})")); }, "anthropic: no messages");
  throws([] {
    serve::anthropic_to_chat(json::parse(
        R"({"max_tokens":5,"messages":[{"role":"user","content":[{"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"x"}}]}]})"));
  }, "anthropic: PDF documents");
}

void test_anthropic_writer() {
  {
    serve::AnthropicWriter w("m", false);
    for (const auto& c : chat_stream("tool_calls", true)) w.feed(c);
    const Value r = json::parse(w.finish());
    check(r.at("stop_reason").as_string() == "tool_use", "anthropic reply: stop_reason " + json::dump(r));
    const Value& content = r.at("content");
    check(content.size() == 3, "anthropic reply: thinking, text, tool_use " + json::dump(content));
    check(content[0].at("thinking").as_string() == "Let me think.", "anthropic reply: thinking");
    check(content[1].at("text").as_string() == "Hello world", "anthropic reply: text");
    check(json::dump(content[2].at("input")) == R"({"city":"Taipei"})" && content[2].at("id").as_string() == "call_1",
          "anthropic reply: tool input " + json::dump(content[2]));
    check(r.at("usage").at("input_tokens").as_int() == 12 && r.at("usage").at("output_tokens").as_int() == 7,
          "anthropic reply: usage");
  }
  {
    serve::AnthropicWriter w("m", true);
    std::string sse;
    for (const auto& c : chat_stream("length", false)) sse += w.feed(c);
    sse += w.finish();
    const std::vector<std::string> want = {"message_start",       "content_block_start", "content_block_delta",
                                           "content_block_delta", "content_block_stop",  "content_block_start",
                                           "content_block_delta", "content_block_delta", "content_block_stop",
                                           "message_delta",       "message_stop"};
    check(events(sse) == want, "anthropic stream: event order\n" + sse);
    check(sse.find(R"("stop_reason":"max_tokens")") != std::string::npos, "anthropic stream: max_tokens");
    check(sse.find(R"("input_tokens":12)") != std::string::npos, "anthropic stream: input tokens in message_start");
  }
  {
    serve::AnthropicWriter w("m", true);
    std::string sse;
    for (const auto& c : chat_stream("tool_calls", true)) sse += w.feed(c);
    sse += w.finish();
    check(sse.find(R"("partial_json":"{\"city\":")") != std::string::npos &&
              sse.find(R"("type":"tool_use","id":"call_1","name":"get_weather")") != std::string::npos,
          "anthropic stream: tool_use block\n" + sse);
  }
  serve::AnthropicWriter w("m", false);
  check(json::dump(json::parse(w.error(400, "bad"))) == R"({"type":"error","error":{"type":"invalid_request_error","message":"bad"}})",
        "anthropic: error shape");
}

void test_responses_request() {
  const Value req = json::parse(R"({
    "model": "x", "instructions": "You are a coder.", "max_output_tokens": 500, "reasoning": {"effort": "medium"},
    "tools": [{"type": "function", "name": "shell", "description": "Run", "parameters": {"type": "object"}},
              {"type": "web_search"}],
    "tool_choice": "auto",
    "input": [
      {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "Use tools."}]},
      {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "List files"},
        {"type": "input_image", "image_url": "data:image/png;base64,BBBB"}]},
      {"type": "reasoning", "id": "rs_1", "summary": [], "content": [{"type": "reasoning_text", "text": "Run ls."}]},
      {"type": "function_call", "call_id": "call_9", "name": "shell", "arguments": "{\"cmd\":\"ls\"}"},
      {"type": "function_call_output", "call_id": "call_9", "output": "a.txt"},
      {"role": "user", "content": "thanks"}
    ]})");
  const Value c = serve::responses_to_chat(req);
  const Value& m = c.at("messages");
  check(m.size() == 5, "responses: 5 messages, got " + json::dump(m));
  check(json::dump(m[0]) == R"({"role":"system","content":"You are a coder.\n\nUse tools."})", "responses: system " + json::dump(m[0]));
  check(m[1].at("content")[1].at("image_url").at("url").as_string() == "data:image/png;base64,BBBB", "responses: image");
  check(m[2].at("role").as_string() == "assistant" && m[2].at("reasoning_content").as_string() == "Run ls." &&
            m[2].at("tool_calls")[0].at("id").as_string() == "call_9",
        "responses: function_call " + json::dump(m[2]));
  check(json::dump(m[3]) == R"({"role":"tool","content":"a.txt","tool_call_id":"call_9"})", "responses: output " + json::dump(m[3]));
  check(c.at("tools").size() == 1 && c.at("max_tokens").as_int() == 500 &&
            c.at("reasoning_effort").as_string() == "medium",
        "responses: tools, max tokens, effort");
  check(json::dump(serve::responses_to_chat(json::parse(R"({"input":"hi"})")).at("messages")) ==
            R"([{"role":"user","content":"hi"}])",
        "responses: string input");
  throws([] { serve::responses_to_chat(json::parse(R"({"input":"hi","previous_response_id":"resp_1"})")); },
         "responses: previous_response_id");
  throws([] { serve::responses_to_chat(json::parse(R"({"input":[{"type":"item_reference","id":"x"}]})")); },
         "responses: item references");
  throws([] {
    serve::responses_to_chat(json::parse(R"({"input":"hi","text":{"format":{"type":"json_schema","name":"x"}}})"));
  }, "responses: structured output");
}

void test_responses_writer() {
  {
    serve::ResponsesWriter w("m", false, json::parse(R"({"instructions":"x"})"));
    for (const auto& c : chat_stream("tool_calls", true)) w.feed(c);
    const Value r = json::parse(w.finish());
    check(r.at("status").as_string() == "completed" && r.at("instructions").as_string() == "x", "responses reply: status");
    const Value& out = r.at("output");
    check(out.size() == 3, "responses reply: reasoning, message, call " + json::dump(out));
    check(out[0].at("content")[0].at("text").as_string() == "Let me think.", "responses reply: reasoning");
    check(out[1].at("content")[0].at("text").as_string() == "Hello world", "responses reply: text");
    check(out[2].at("call_id").as_string() == "call_1" && out[2].at("arguments").as_string() == R"({"city":"Taipei"})",
          "responses reply: call " + json::dump(out[2]));
    check(r.at("usage").at("total_tokens").as_int() == 19, "responses reply: usage");
  }
  {
    serve::ResponsesWriter w("m", true, Value::make_object());
    std::string sse;
    for (const auto& c : chat_stream("stop", true)) sse += w.feed(c);
    sse += w.finish();
    const std::vector<std::string> want = {
        "response.created",
        "response.in_progress",
        "response.output_item.added",
        "response.reasoning_text.delta",
        "response.reasoning_text.delta",
        "response.reasoning_text.done",
        "response.output_item.done",
        "response.output_item.added",
        "response.content_part.added",
        "response.output_text.delta",
        "response.output_text.delta",
        "response.output_text.done",
        "response.content_part.done",
        "response.output_item.done",
        "response.output_item.added",
        "response.function_call_arguments.delta",
        "response.function_call_arguments.delta",
        "response.function_call_arguments.done",
        "response.output_item.done",
        "response.completed",
    };
    check(events(sse) == want, "responses stream: event order\n" + sse);
    check(sse.find(R"("sequence_number":19)") != std::string::npos, "responses stream: sequence numbers");
  }
  {
    serve::ResponsesWriter w("m", false, Value::make_object());
    for (const auto& c : chat_stream("length", false)) w.feed(c);
    const Value r = json::parse(w.finish());
    check(r.at("status").as_string() == "incomplete" &&
              r.at("incomplete_details").at("reason").as_string() == "max_output_tokens",
          "responses reply: incomplete");
  }
}

}  // namespace

int main() {
  test_anthropic_request();
  test_anthropic_writer();
  test_responses_request();
  test_responses_writer();
  if (failures) {
    std::printf("%d failure(s)\n", failures);
    return 1;
  }
  std::printf("api adapters: all passed\n");
  return 0;
}

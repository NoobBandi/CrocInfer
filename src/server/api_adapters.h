// SPDX-License-Identifier: Apache-2.0
// The Anthropic Messages API (/v1/messages) and the OpenAI Responses API (/v1/responses) on top of
// the chat completions handlers. A request is translated into a chat completions body, the handler
// runs it as a stream, and a writer turns that stream's chunks into the other API's events or its
// complete reply. The handlers' prompt rendering, reasoning and tool-call parsing are therefore the
// same for all three APIs.
//
// Not translated: server-side tools (web search, code execution), stored responses
// (previous_response_id), structured output for these two APIs, and documents (PDF) as input.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "io/json.h"

namespace crocinfer::serve {

// Request translation. Throws std::invalid_argument (a 400) on a request the engine cannot serve.
// The result asks for a stream with usage in every chunk; reasoning_effort, when present, is one of
// none / minimal / low / medium / high / xhigh / max, and enable_thinking is set when the request
// turns thinking on or off.
json::Value anthropic_to_chat(const json::Value& req);
json::Value responses_to_chat(const json::Value& req);

// What a chat completions stream carried, as the writers need it.
struct ChatTurnUsage {
  int64_t prompt = 0, completion = 0;
};

// Base of the two writers: feed() takes every "data:" payload of the chat completions stream (the
// parsed JSON of one chunk) and returns the bytes to send for it, when streaming.
class ApiWriter {
 public:
  virtual ~ApiWriter() = default;
  virtual std::string feed(const json::Value& chunk) = 0;
  // After the last chunk: the closing events (streaming) or the complete reply.
  virtual std::string finish() = 0;
  // An error the handler reported (status, message) in this API's shape.
  virtual std::string error(int status, const std::string& message) const = 0;
  virtual const char* content_type() const = 0;
};

class AnthropicWriter final : public ApiWriter {
 public:
  AnthropicWriter(std::string model, bool stream);
  std::string feed(const json::Value& chunk) override;
  std::string finish() override;
  std::string error(int status, const std::string& message) const override;
  const char* content_type() const override { return stream_ ? "text/event-stream" : "application/json"; }

 private:
  enum class Kind { None, Thinking, Text, Tool };
  struct Block {
    Kind kind;
    std::string text;  // thinking or text; for a tool call its arguments
    std::string id, name;
  };
  std::string open(Kind k, const std::string& id = {}, const std::string& name = {});
  std::string close();
  std::string event(const char* type, json::Value data) const;

  std::string model_, id_;
  bool stream_, started_ = false;
  std::vector<Block> blocks_;
  bool open_ = false;  // blocks_.back() is open
  std::string finish_reason_;
  ChatTurnUsage usage_;
};

class ResponsesWriter final : public ApiWriter {
 public:
  ResponsesWriter(std::string model, bool stream, json::Value echo);
  std::string feed(const json::Value& chunk) override;
  std::string finish() override;
  std::string error(int status, const std::string& message) const override;
  const char* content_type() const override { return stream_ ? "text/event-stream" : "application/json"; }

 private:
  enum class Kind { None, Reasoning, Message, Call };
  struct Item {
    Kind kind;
    std::string id, text;  // text: reasoning, message text or call arguments
    std::string call_id, name;
    bool done = false;
  };
  std::string open(Kind k, const std::string& call_id = {}, const std::string& name = {});
  std::string close();
  std::string event(const char* type, json::Value data);
  json::Value item_json(const Item& it) const;
  json::Value response_json(const char* status) const;

  std::string model_, id_;
  bool stream_, started_ = false;
  json::Value echo_;  // request fields the response repeats (instructions, tools, ...)
  int64_t created_;
  int64_t seq_ = 0;
  std::vector<Item> items_;
  bool open_ = false;
  std::string finish_reason_;
  ChatTurnUsage usage_;
};

}  // namespace crocinfer::serve

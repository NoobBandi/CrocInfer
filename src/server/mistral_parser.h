// SPDX-License-Identifier: Apache-2.0
// Translated from vLLM's Python parser code (Apache-2.0, Copyright contributors to the vLLM project); see NOTICE.
// Output parsing for Mistral tekken v15 chat models (NemoChonk Nano): what vLLM's OpenAI server does
// with --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice
// (vllm/parser/mistral.py on the declarative parser engine, vllm/parser/engine/*, the chat stream
// processor and message assembly), driven by token ids:
//
//   [THINK] reasoning [/THINK] content [TOOL_CALLS]name[ARGS]{json}[TOOL_CALLS]name[ARGS]{json}</s>
//
// - [THINK] (id 34) opens reasoning, [/THINK] (35) closes it; reasoning is optional, a repeated
//   [THINK] inside it and a stray [/THINK] outside it are ignored, [TOOL_CALLS] inside it ends it.
//   Trailing whitespace of the reasoning is held back while streaming and dropped at its end.
// - [TOOL_CALLS] (9) starts a call: its name runs up to [ARGS] (32) or a "{" (which then belongs to
//   the arguments); the next [TOOL_CALLS] ends the call, the end of the output the last one.
//   Streamed arguments are the raw text after [ARGS] (a closing top-level brace is held back until
//   something follows it); the complete reply carries the first JSON value of that text (empty: "{}",
//   not JSON: the stripped text), with values coerced to the tool's parameter schema as vLLM does.
// - Content that is only whitespace is held back while streaming, and dropped when tool calls follow;
//   with tool calls the complete reply's content is stripped (null when empty).
// - Other control tokens are not text (</s> ends the turn; the server stops on it).
// - Plain text never makes a terminal: "[THINK]" spelled out in ordinary tokens stays text, but text
//   that could still grow into a control token's spelling ("[", "<", "[TOO") is held back until the
//   next token decides, as vLLM's lexer does.
//
// Known differences from vLLM, on outputs a well-formed generation does not produce: a stray control
// token other than the four above is skipped (vLLM's streaming path then withholds all later text
// until the end); vLLM's complete reply re-lexes the text without token ids, so spelled-out control
// token strings in plain text would be dropped (or become terminals) there and stay text here; no
// tool-choice grammar is enforced (vLLM constrains decoding with mistral_common's grammar).
// tests/mistral_parser_check.py compares this with vLLM's own code on the same token sequences.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "io/json.h"
#include "tokenizer/tokenizer.h"

namespace crocinfer::serve {

// One entry of a streamed delta's tool_calls (fields as vLLM's DeltaToolCall sets them).
struct MistralToolDelta {
  int index = 0;
  std::string id;                       // empty: not set
  bool has_type = false;                // "type": "function"
  std::optional<std::string> name, arguments;
};

struct MistralDelta {
  std::optional<std::string> content, reasoning;
  std::vector<MistralToolDelta> tool_calls;
  bool empty() const { return !content && !reasoning && tool_calls.empty(); }
};

struct MistralCall {
  std::string id, name, arguments;
};

// The assistant message of a complete (non-streamed) reply.
struct MistralMessage {
  std::optional<std::string> reasoning, content;
  std::vector<MistralCall> tool_calls;
};

// The request fields that steer tool parsing (vLLM's ChatCompletionRequest after its validation).
struct MistralToolOptions {
  json::Value tools;           // the request's "tools" (array) or null
  enum class Choice { Auto, None, Required, Named } choice = Choice::Auto;
  std::string named;           // Choice::Named: the function name
  bool parallel = true;        // parallel_tool_calls != false
  // From a request body: tools, tool_choice ("auto" / "none" / "required" / {"type": "function",
  // "function": {"name": ...}}; absent: auto with tools, none without), parallel_tool_calls.
  // Throws std::invalid_argument where vLLM rejects the combination.
  static MistralToolOptions from_request(const json::Value& body);
  bool has_tools() const { return tools.is_array() && tools.size() > 0; }
  // the reply carries the parsed calls (auto with tools, required, named)
  bool keep_calls() const;
};

// Turns generated token ids into OpenAI chat deltas (streaming) or the final message. One instance
// per reply; push every generated token in order (the end-of-turn token too), `last` on the final
// one, or call finish() when generation stops without a last token (a stop string, an abort).
class MistralOutput {
 public:
  // make_id: tool call ids (default: 9 random characters [a-zA-Z0-9], as vLLM's MistralToolCall).
  MistralOutput(const tok::Tokenizer& tk, MistralToolOptions opt, bool streaming,
                std::function<std::string()> make_id = {});
  ~MistralOutput();
  MistralOutput(const MistralOutput&) = delete;
  MistralOutput& operator=(const MistralOutput&) = delete;

  // The prompt, before the first push(): as vLLM, the reply starts in the reasoning phase unless the
  // newest [THINK] / [/THINK] / [TOOL_CALLS] of the prompt closes reasoning (default: it starts in the
  // reasoning phase). Only the streamed whitespace handling depends on it.
  void set_prompt(const std::vector<int32_t>& prompt);
  // Streaming: the delta to send for this token, if any (an empty delta is possible: vLLM sends a
  // chunk with an empty delta then). Non-streaming: always nullopt.
  std::optional<MistralDelta> push(int32_t id, bool last = false);
  std::optional<MistralDelta> finish();
  // Non-streaming, after the last token: the assistant message.
  MistralMessage message();
  // The finish reason for an engine finish reason ("stop" / "length"): "tool_calls" when calls were
  // returned and the model stopped by itself (not for a named tool choice).
  std::string finish_reason(const std::string& engine_reason) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

// Python-compatible JSON helpers used by the argument handling (exposed for the tests).
// json.JSONDecoder().raw_decode(s): the byte length of the first JSON value at the start of s, or
// npos when Python would raise.
size_t py_json_raw_decode_len(const std::string& s);

}  // namespace crocinfer::serve

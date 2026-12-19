// SPDX-License-Identifier: Apache-2.0
// Translated from the Qwen4 checkpoint's encoding_qwen4.py, including its tool prompt text
// (Apache-2.0, Copyright 2026 Alibaba Cloud); see NOTICE.
// Qwen4 chat rendering (encoding_qwen4.py, Qwen4ChatEncoder.encode; images as one
// <|vision_start|><|image_pad|><|vision_end|> placeholder each, other media rejected): system / developer / user / assistant / tool turns, assistant reasoning and tool calls, the
// tools block, tool results reordered to the calls' order, and the thinking controls
// (enable_thinking, reasoning_effort, preserve_thinking).
//
// The output is a list of segments like the Python IR: protocol text with allow_special = true
// (control tokens recognised) and message data with allow_special = false (a "<|im_end|>" typed by a
// user stays plain text). Each segment is tokenized on its own, so token boundaries never cross a
// segment boundary, exactly as Qwen4ChatEncoder.to_tokens does.
//
// Notable protocol details carried over:
//   - a system turn "Reasoning effort is set to <effort>." is always inserted first (effort defaults
//     to "high"; enable_thinking=false means "off");
//   - every historical assistant turn has one think block <think>reasoning</think> (stripped), and its
//     content is stripped of outer whitespace (Python str.strip semantics);
//   - the generation prompt is "<|im_start|>assistant\n<think>", plus "</think>" when effort is off;
//   - the tools block goes into the first system turn, which is always the effort instruction; tool
//     schemas and non-string argument values are written like Python's json.dumps(ensure_ascii=False).
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "io/json.h"
#include "tokenizer/tokenizer.h"

namespace crocinfer::tok {

struct ToolCall {
  json::Value id;         // the call's "id" (null when absent), matched against tool results
  std::string name;
  json::Value arguments;  // a JSON string (OpenAI), an object, a list of objects, or null
};

struct ChatMessage {
  std::string role;                        // system, developer, user, assistant, tool
  std::vector<std::string> content;        // text parts (a plain string content is one part)
  std::vector<uint8_t> is_image;           // per content part, 1: an image (its text is empty); empty: none
  std::optional<std::string> reasoning;    // reasoning_content (assistant)
  std::vector<json::Value> tool_calls;     // assistant: the raw tool_calls entries (objects)
  json::Value tool_call_id;                // tool: tool_call_id (or id), null when absent
};

struct ChatOptions {
  bool add_generation_prompt = true;
  std::optional<bool> enable_thinking;          // None / true / false
  std::optional<std::string> reasoning_effort;  // "xhigh", "high", "low", "off"
  bool preserve_thinking = true;                // false: drop reasoning of assistant turns before the last user turn
  json::Value tools;                            // the request's "tools" (array or null)
};

struct ChatSegment {
  std::string text;
  bool allow_special;
};

// Throws std::invalid_argument for unsupported roles or conflicting thinking settings (same rules as
// Qwen4ChatEncoder.normalize_thinking_controls).
std::vector<ChatSegment> render_chat(const std::vector<ChatMessage>& messages, const ChatOptions& opt);
std::string render_chat_string(const std::vector<ChatMessage>& messages, const ChatOptions& opt);
std::vector<int32_t> render_chat_tokens(const Tokenizer& tok, const std::vector<ChatMessage>& messages,
                                        const ChatOptions& opt);

// OpenAI-style messages: [{"role": ..., "content": str | null | [{"type": "text", "text": ...}],
// "reasoning_content" | "reasoning": str | null, "tool_calls": [...], "tool_call_id": ...}]. With
// `images`, image parts ({"type": "image_url", "image_url": {"url": ...} | url} or {"type": "image",
// "image" | "url": ...}) become image content parts and their URLs are appended to *images in prompt
// order; without it, and for other part types, they are rejected.
std::vector<ChatMessage> messages_from_json(const json::Value& v, std::vector<std::string>* images = nullptr);

// Python json.dumps(v, ensure_ascii=False): ", " and ": " separators, floats as Python's repr.
std::string py_json_dumps(const json::Value& v);

// Python str.isspace() for one code point, and str.strip()-style trimming on UTF-8.
bool py_isspace(uint32_t cp);
std::string py_lstrip(const std::string& s);
std::string py_rstrip(const std::string& s);

}  // namespace crocinfer::tok

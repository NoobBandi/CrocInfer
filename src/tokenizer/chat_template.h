// SPDX-License-Identifier: Apache-2.0
// Qwen4 chat rendering for plain chat (encoding_qwen4.py, Qwen4ChatEncoder.encode without tools or
// media): system / developer / user / assistant / tool turns, assistant reasoning, and the thinking
// controls (enable_thinking, reasoning_effort, preserve_thinking).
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
//   - the generation prompt is "<|im_start|>assistant\n<think>", plus "</think>" when effort is off.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "io/json.h"
#include "tokenizer/tokenizer.h"

namespace b70::tok {

struct ChatMessage {
  std::string role;                        // system, developer, user, assistant, tool
  std::vector<std::string> content;        // text parts (a plain string content is one part)
  std::optional<std::string> reasoning;    // reasoning_content (assistant)
};

struct ChatOptions {
  bool add_generation_prompt = true;
  std::optional<bool> enable_thinking;          // None / true / false
  std::optional<std::string> reasoning_effort;  // "xhigh", "high", "low", "off"
  bool preserve_thinking = true;                // false: drop reasoning of assistant turns before the last user turn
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
// "reasoning_content" | "reasoning": str | null}]. Other content part types are rejected.
std::vector<ChatMessage> messages_from_json(const json::Value& v);

// Python str.isspace() for one code point, and str.strip()-style trimming on UTF-8.
bool py_isspace(uint32_t cp);
std::string py_lstrip(const std::string& s);
std::string py_rstrip(const std::string& s);

}  // namespace b70::tok

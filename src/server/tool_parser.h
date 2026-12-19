// SPDX-License-Identifier: Apache-2.0
// Translated from the Qwen4 checkpoint's qwen4_detector.py (Apache-2.0, Copyright 2026 Alibaba Cloud);
// see NOTICE.
// Qwen4 XML tool calls in generated content (port of the checkpoint's qwen4_detector.py):
//
//   <tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n...</function>\n</tool_call>
//
// Parameter values are decoded against the request's JSON schema of that function (a "string"
// parameter stays text; others go through JSON, and a value of the wrong type stays the raw text);
// the arguments are written as Python's json.dumps(ensure_ascii=False). Text before the first
// <tool_call> is ordinary content; nothing after it is. Calls are emitted whole, as each one closes.
#pragma once

#include <string>
#include <vector>

#include "io/json.h"

namespace crocinfer::serve {

struct ToolCallOut {
  std::string name;
  std::string arguments;  // JSON object text
};

struct ToolParse {
  std::string content;            // ordinary text to emit now
  std::vector<ToolCallOut> calls; // calls completed by this push
};

class ToolStream {
 public:
  explicit ToolStream(const json::Value& tools) : tools_(tools) {}
  ToolParse push(const std::string& text);
  ToolParse finish();
  bool saw_call() const { return open_ != std::string::npos; }
  int calls() const { return emitted_; }

 private:
  const json::Value& tools_;
  std::string buf_;
  size_t normal_pos_ = 0;
  size_t open_ = std::string::npos;
  int emitted_ = 0;
};

// Every complete call in text (from its first <tool_call> on), for checks and non-streamed replies.
std::vector<ToolCallOut> parse_tool_calls(const std::string& text, const json::Value& tools);

}  // namespace crocinfer::serve

// SPDX-License-Identifier: Apache-2.0
// Turning generated token ids into streamed text for the OpenAI endpoint:
//   StopFilter    holds back the tail that could still grow into a stop string
//   OutputParser  splits reasoning (up to </think>) from content and drops control tokens other than
//                 the tool-call tags
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "tokenizer/tokenizer.h"

namespace crocinfer::serve {

class StopFilter {
 public:
  explicit StopFilter(std::vector<std::string> stops);
  // Appends text; returns what can be sent now. Sets stopped() once a stop string appears (the
  // stop string and anything after it are dropped).
  std::string push(const std::string& text);
  std::string flush();  // the held-back tail at the end of generation
  bool stopped() const { return stopped_; }

 private:
  std::vector<std::string> stops_;
  size_t hold_ = 0;
  std::string buf_;
  bool stopped_ = false;
};

struct Delta {
  std::string reasoning, content;
  bool empty() const { return reasoning.empty() && content.empty(); }
};

class OutputParser {
 public:
  // in_reasoning: the prompt ends inside an open think block (thinking on).
  OutputParser(const tok::Tokenizer& tk, bool in_reasoning);
  Delta push(int32_t id);
  Delta finish();
  bool in_reasoning() const { return in_reasoning_; }

 private:
  const tok::Tokenizer& tk_;
  int32_t think_open_, think_close_, tool_open_, tool_close_;
  bool in_reasoning_;
  tok::StreamDecoder reasoning_, content_;  // whole characters; bad bytes as Python's errors="replace" 
};

}  // namespace crocinfer::serve

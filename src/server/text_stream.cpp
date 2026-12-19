// SPDX-License-Identifier: Apache-2.0
#include "server/text_stream.h"

#include <algorithm>

namespace crocinfer::serve {

StopFilter::StopFilter(std::vector<std::string> stops) : stops_(std::move(stops)) {
  stops_.erase(std::remove(stops_.begin(), stops_.end(), std::string()), stops_.end());
  for (const auto& s : stops_) hold_ = std::max(hold_, s.size() - 1);
}

std::string StopFilter::push(const std::string& text) {
  if (stopped_) return {};
  if (stops_.empty()) return text;
  buf_ += text;
  size_t first = std::string::npos;
  for (const auto& s : stops_) first = std::min(first, buf_.find(s));
  if (first != std::string::npos) {
    stopped_ = true;
    std::string out = buf_.substr(0, first);
    buf_.clear();
    return out;
  }
  if (buf_.size() <= hold_) return {};
  size_t cut = buf_.size() - hold_;
  while (cut > 0 && (static_cast<uint8_t>(buf_[cut]) & 0xC0) == 0x80) --cut;  // whole characters
  std::string out = buf_.substr(0, cut);
  buf_.erase(0, cut);
  return out;
}

std::string StopFilter::flush() {
  std::string out;
  if (!stopped_) out.swap(buf_);
  buf_.clear();
  return out;
}

OutputParser::OutputParser(const tok::Tokenizer& tk, bool in_reasoning)
    : tk_(tk), think_open_(tk.special_id("<think>")), think_close_(tk.special_id("</think>")),
      tool_open_(tk.special_id("<tool_call>")), tool_close_(tk.special_id("</tool_call>")),
      in_reasoning_(in_reasoning), reasoning_(tk), content_(tk) {}

Delta OutputParser::push(int32_t id) {
  Delta d;
  if (id == think_close_ && think_close_ >= 0) {
    if (in_reasoning_) d.reasoning = reasoning_.finish();
    in_reasoning_ = false;
    return d;
  }
  if (id == think_open_ && think_open_ >= 0) {
    if (!in_reasoning_) d.content = content_.finish();
    in_reasoning_ = true;
    return d;
  }
  // control tokens are not text, except the tool-call tags (the tool parser reads them)
  if (tk_.is_special(id) && id != tool_open_ && id != tool_close_) return d;
  if (in_reasoning_) d.reasoning = reasoning_.push(id);
  else d.content = content_.push(id);
  return d;
}

Delta OutputParser::finish() {
  Delta d;
  d.reasoning = reasoning_.finish();
  d.content = content_.finish();
  return d;
}

}  // namespace crocinfer::serve

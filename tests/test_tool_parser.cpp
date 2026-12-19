// SPDX-License-Identifier: Apache-2.0
// Reads JSONL {"text": str, "tools": [...], "chunks": [int...]} and writes, per line, the tool parser's
// result on the whole text and on the text streamed in the given chunk sizes (bytes):
// {"normal": str, "calls": [[name, arguments]], "stream_normal": str, "stream_calls": [...]}.
// tests/tool_parser_check.py compares it with the checkpoint's qwen4_detector.py.
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>

#include "io/json.h"
#include "server/tool_parser.h"

using namespace crocinfer;

namespace {
std::string calls_json(const std::vector<serve::ToolCallOut>& c) {
  std::string o = "[";
  for (size_t i = 0; i < c.size(); ++i) o += (i ? ",[" : "[") + json::quote(c[i].name) + "," + json::quote(c[i].arguments) + "]";
  return o + "]";
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: test_tool_parser IN.jsonl\n");
    return 2;
  }
  std::ifstream in(argv[1]);
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    const json::Value v = json::parse(line);
    const std::string& text = v.at("text").as_string();
    const json::Value& tools = v.at("tools");
    std::string out;
    {
      // detect_and_parse: normal text is everything before the first <tool_call>
      const size_t open = text.find("<tool_call>");
      out = "{\"normal\":" + json::quote(open == std::string::npos ? text : text.substr(0, open)) +
            ",\"calls\":" + calls_json(serve::parse_tool_calls(text, tools));
    }
    serve::ToolStream ts(tools);
    std::string normal;
    std::vector<serve::ToolCallOut> calls;
    size_t p = 0;
    for (const auto& c : v.at("chunks").as_array()) {
      const size_t n = std::min<size_t>(static_cast<size_t>(c.as_int()), text.size() - p);
      auto r = ts.push(text.substr(p, n));
      p += n;
      normal += r.content;
      for (auto& x : r.calls) calls.push_back(x);
    }
    auto r = ts.push(text.substr(p));
    normal += r.content;
    for (auto& x : r.calls) calls.push_back(x);
    r = ts.finish();
    normal += r.content;
    for (auto& x : r.calls) calls.push_back(x);
    out += ",\"stream_normal\":" + json::quote(normal) + ",\"stream_calls\":" + calls_json(calls) + "}";
    std::printf("%s\n", out.c_str());
  }
  return 0;
}

// SPDX-License-Identifier: Apache-2.0
// crocinfer-tokenize: command-line front end of the C++ tokenizer, used by tests/tokenizer_check.py.
//
//   crocinfer-tokenize MODEL_DIR encode IN.jsonl   lines {"text": str, "allow_special": bool} -> [ids...]
//   crocinfer-tokenize MODEL_DIR decode IN.jsonl   lines {"ids": [...]} -> {"text": decode, "stream": streamed decode}
//   crocinfer-tokenize MODEL_DIR chat IN.jsonl     lines {"messages": [...], "options": {...}} -> {"text": str, "ids": [...]}
//                                            (tekken.json dirs: the Mistral renderer; "options" holds the
//                                            request fields, "image_sizes" maps an image URL to [w, h])
//   crocinfer-tokenize MODEL_DIR text "some text"  prints the ids (allow_special = true)
//
// Output goes to stdout, one JSON line per input line; a line that fails yields {"error": "..."}.
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>

#include "io/json.h"
#include "tokenizer/chat_mistral.h"
#include "tokenizer/chat_template.h"
#include "tokenizer/pretokenize.h"
#include "tokenizer/tokenizer.h"

using namespace crocinfer;

namespace {

std::string ids_json(const std::vector<int32_t>& ids) {
  std::string s = "[";
  for (size_t i = 0; i < ids.size(); ++i) {
    if (i) s += ',';
    s += std::to_string(ids[i]);
  }
  return s + "]";
}

tok::ChatOptions options_from_json(const json::Value* o) {
  tok::ChatOptions opt;
  if (!o) return opt;
  if (const json::Value* v = o->find("add_generation_prompt")) opt.add_generation_prompt = v->as_bool();
  if (const json::Value* v = o->find("enable_thinking"); v && !v->is_null()) opt.enable_thinking = v->as_bool();
  if (const json::Value* v = o->find("reasoning_effort"); v && !v->is_null()) opt.reasoning_effort = v->as_string();
  if (const json::Value* v = o->find("preserve_thinking"); v && !v->is_null()) opt.preserve_thinking = v->as_bool();
  if (const json::Value* v = o->find("tools")) opt.tools = *v;
  return opt;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: crocinfer-tokenize MODEL_DIR (encode|decode|chat) IN.jsonl | MODEL_DIR text STRING\n");
    return 2;
  }
  try {
    const auto t0 = std::chrono::steady_clock::now();
    tok::Tokenizer t = tok::Tokenizer::from_dir(argv[1]);
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const std::string mode = argv[2];
    if (mode == "text") {
      std::printf("%s\n", ids_json(t.encode(argv[3], true)).c_str());
      return 0;
    }
    std::unique_ptr<tok::MistralChat> mistral;
    if (mode == "chat" && t.format() == tok::Tokenizer::Format::Tekken)
      mistral = std::make_unique<tok::MistralChat>(tok::MistralChat::from_dir(t, argv[1]));
    std::ifstream in(argv[3]);
    if (!in) throw std::runtime_error(std::string("cannot open ") + argv[3]);
    std::string line, out;
    size_t lines = 0, bytes = 0, tokens = 0;
    double work_s = 0;
    while (std::getline(in, line)) {
      if (line.empty()) continue;
      ++lines;
      try {
        const json::Value v = json::parse(line);
        const auto w0 = std::chrono::steady_clock::now();
        if (mode == "encode") {
          const std::string& text = v.at("text").as_string();
          const json::Value* as = v.find("allow_special");
          auto ids = t.encode(text, as ? as->as_bool() : true);
          work_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count();
          bytes += text.size();
          tokens += ids.size();
          out = ids_json(ids);
        } else if (mode == "decode") {
          std::vector<int32_t> ids;
          for (const auto& x : v.at("ids").as_array()) ids.push_back(static_cast<int32_t>(x.as_int()));
          tok::StreamDecoder sd(t);
          std::string streamed;
          for (int32_t id : ids) streamed += sd.push(id);
          streamed += sd.finish();
          out = "{\"text\":" + json::quote(t.decode(ids)) + ",\"stream\":" + json::quote(streamed) + "}";
        } else if (mode == "chat" && mistral) {
          const json::Value* o = v.find("options");
          const tok::MistralChatOptions opt = o ? tok::mistral_options_from_request(*o) : tok::MistralChatOptions{};
          const tok::MistralPrompt p = mistral->render(v.at("messages"), opt);
          std::vector<std::pair<int, int>> sizes;
          const json::Value* is = v.find("image_sizes");
          for (const auto& url : p.image_urls) {
            const json::Value* s = is ? is->find(url) : nullptr;
            if (!s) throw std::runtime_error("no size for image " + url.substr(0, 64));
            sizes.emplace_back(static_cast<int>((*s)[0].as_int()), static_cast<int>((*s)[1].as_int()));
          }
          const auto ids = mistral->tokens(p, sizes);
          out = "{\"text\":" + json::quote(t.decode(ids)) + ",\"ids\":" + ids_json(ids) + "}";
        } else if (mode == "chat") {
          std::vector<std::string> images;
          auto msgs = tok::messages_from_json(v.at("messages"), &images);
          auto opt = options_from_json(v.find("options"));
          out = "{\"text\":" + json::quote(tok::render_chat_string(msgs, opt)) +
                ",\"ids\":" + ids_json(tok::render_chat_tokens(t, msgs, opt)) + "}";
        } else {
          throw std::runtime_error("unknown mode " + mode);
        }
      } catch (const std::exception& e) {
        out = "{\"error\":" + json::quote(e.what()) + "}";
      }
      std::fwrite(out.data(), 1, out.size(), stdout);
      std::fputc('\n', stdout);
    }
    std::fprintf(stderr, "crocinfer-tokenize: unicode %s, vocab %d, load %.2f s, %zu lines", tok::unicode_version(), t.vocab_size(),
                 load_s, lines);
    if (mode == "encode" && work_s > 0)
      std::fprintf(stderr, ", %zu bytes -> %zu tokens, %.1f MB/s", bytes, tokens, bytes / work_s / 1e6);
    std::fprintf(stderr, "\n");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "crocinfer-tokenize: %s\n", e.what());
    return 1;
  }
}

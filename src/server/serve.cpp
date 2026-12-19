// SPDX-License-Identifier: Apache-2.0
// b70-serve: an OpenAI-compatible HTTP server for Qwen4-35B-A3B on the engine (one sequence at a time;
// requests queue for the engine).
//
//   b70-serve --packs DIR --model DIR [--host 127.0.0.1] [--port 8000] [--capacity 8192]
//             [--served-model-name NAME] [--max-draft 7] [--spec 1] [--reuse 1] [--prefill-chunk 1024]
//
// Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions, POST /v1/completions.
// Chat follows the vLLM server with --reasoning-parser qwen4 --tool-call-parser qwen4: the reasoning
// comes back as reasoning_content (and reasoning), tool calls as OpenAI tool_calls. Sampling defaults
// are the checkpoint's generation_config.json (temperature 1, top_k 20, top_p 0.95). Every request
// decodes speculatively with the MTP layer (sampled ones by exact speculative sampling: --spec 0 turns
// speculation off). Prompts run through Qwen4::prefill() (16 tokens or more after a reused prefix).
#include <poll.h>
#include <sys/socket.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "io/json.h"
#include "model/qwen4.h"
#include "model/qwen4_vision.h"
#include "runtime/cluster.h"
#include "server/http.h"
#include "server/text_stream.h"
#include "server/tool_parser.h"
#include "tokenizer/chat_template.h"
#include "tokenizer/tokenizer.h"
#include "vision/image_preprocess.h"

using namespace b70;

namespace {

std::string arg(int argc, char** argv, const std::string& key, const std::string& def = "") {
  for (int i = 1; i + 1 < argc; ++i)
    if (key == argv[i]) return argv[i + 1];
  return def;
}

struct BadRequest : std::runtime_error {
  using std::runtime_error::runtime_error;
};

std::string error_json(const std::string& msg, const char* type, int code) {
  return "{\"error\":{\"message\":" + json::quote(msg) + ",\"type\":\"" + type + "\",\"code\":" + std::to_string(code) + "}}";
}

std::string random_id(const char* prefix) {
  static std::mt19937_64 rng(std::random_device{}());
  static std::mutex mu;
  std::lock_guard<std::mutex> lk(mu);
  char buf[40];
  std::snprintf(buf, sizeof buf, "%016llx%08llx", static_cast<unsigned long long>(rng()),
                static_cast<unsigned long long>(rng() & 0xffffffffull));
  return std::string(prefix) + buf;
}

// True once the peer has closed its side (checked between tokens of a non-streamed reply).
bool peer_gone(int fd) {
  pollfd p{fd, POLLRDHUP, 0};
  return ::poll(&p, 1, 0) > 0 && (p.revents & (POLLRDHUP | POLLHUP | POLLERR));
}

const json::Value* field(const json::Value& o, const char* k) {
  const json::Value* v = o.find(k);
  return v && !v->is_null() ? v : nullptr;
}

double num(const json::Value& o, const char* k, double def) {
  const json::Value* v = field(o, k);
  if (!v) return def;
  if (!v->is_number()) throw BadRequest(std::string(k) + " must be a number");
  return v->as_double();
}

bool flag(const json::Value& o, const char* k, bool def) {
  const json::Value* v = field(o, k);
  if (!v) return def;
  if (!v->is_bool()) throw BadRequest(std::string(k) + " must be a boolean");
  return v->as_bool();
}

struct Server {
  model::Qwen4& eng;
  const tok::Tokenizer& tk;
  std::string name;
  int capacity;
  bool spec = true;
  model::Qwen4::SpecConfig spec_cfg;
  std::mutex mu;  // one sequence at a time
  std::atomic<long> served{0};
  // Prefix reuse: the engine keeps a snapshot of the last prompt minus its last token. A prompt that
  // starts with those tokens (the next turn of the same conversation) restores it and runs only the
  // rest. The KV caches hold one sequence, so any other prompt starts over.
  std::vector<int32_t> snap_tokens;
  bool snap_ok = false;
  bool reuse = true;

  // Images: each one fills gh x gw slots of the prompt with the image pad token. The snapshot also
  // records the images inside it (slot and content hash): pads alone do not tell two images apart.
  struct Image {
    int slot = 0, gh = 0, gw = 0;
    uint64_t hash = 0;
    std::vector<uint16_t> patches;  // vision tower input [4 gh gw][1536] bf16
  };
  std::vector<std::pair<int, uint64_t>> snap_images;
  // Encodes an image's patches into feature rows [row, row + gh gw) of the engine's image buffer on
  // both cards; null when the server runs without the vision tower.
  std::function<void(const Image&, int row)> encode_image;
  int image_tokens = 0;  // feature buffer rows (Qwen4Options::image_tokens)
  vision::PreprocessConfig pre;  // preprocessor_config.json (max_pixels capped by --image-max-pixels)

  // Decodes and preprocesses the prompt's images (data: URLs) and widens each image pad of the rendered
  // prompt to the image's gh x gw tokens.
  std::vector<int32_t> expand_images(const std::vector<int32_t>& prompt, const std::vector<std::string>& urls,
                                     std::vector<Image>& images) {
    const int32_t pad = tk.special_id("<|image_pad|>");
    std::vector<int32_t> out;
    size_t k = 0;
    for (int32_t t : prompt) {
      if (t != pad) {
        out.push_back(t);
        continue;
      }
      if (k >= urls.size()) throw BadRequest("more image pads than images");
      std::string mime, err;
      std::vector<uint8_t> bytes;
      if (urls[k].rfind("data:", 0) != 0) throw BadRequest("image " + std::to_string(k) + ": only data: URLs are supported");
      if (!vision::parse_data_url(urls[k], mime, bytes, err)) throw BadRequest("image " + std::to_string(k) + ": " + err);
      vision::VisionInput vin;
      if (!vision::preprocess_image_bytes(bytes.data(), bytes.size(), pre, vin, err))
        throw BadRequest("image " + std::to_string(k) + ": " + err);
      Image im;
      im.gh = vin.grid_h / vin.merge_size, im.gw = vin.grid_w / vin.merge_size;
      im.slot = static_cast<int>(out.size());
      uint64_t h = 1469598103934665603ull;  // FNV-1a over the patches and the grid
      for (uint16_t v : vin.patches) h = (h ^ v) * 1099511628211ull;
      im.hash = (h ^ static_cast<uint64_t>(im.gh) << 32 ^ static_cast<uint64_t>(im.gw)) * 1099511628211ull;
      im.patches = std::move(vin.patches);
      out.insert(out.end(), static_cast<size_t>(im.gh) * im.gw, pad);
      images.push_back(std::move(im));
      ++k;
    }
    if (k != urls.size()) throw BadRequest("fewer image pads than images");
    return out;
  }
  double encode_s = 0;   // time of the last generate()'s image encoding

  // ---- one generation ------------------------------------------------------------------------
  struct Params {
    LmSampleParams sp;
    int max_tokens = -1;  // -1: up to the capacity
    std::vector<std::string> stop;
    bool ignore_eos = false;
  };

  Params sampling(const json::Value& b) {
    Params p;
    p.sp.temperature = static_cast<float>(num(b, "temperature", 1.0));
    p.sp.top_p = static_cast<float>(num(b, "top_p", 0.95));
    p.sp.top_k = static_cast<int>(num(b, "top_k", 20));
    if (p.sp.temperature < 0 || !(p.sp.top_p > 0) || p.sp.top_p > 1) throw BadRequest("temperature >= 0 and 0 < top_p <= 1");
    if (p.sp.temperature < 1e-5f) p.sp.temperature = 0;
    if (p.sp.top_k < 0) p.sp.top_k = 0;  // -1 (vLLM) = disabled
    const json::Value* seed = field(b, "seed");
    p.sp.seed = seed ? static_cast<uint64_t>(seed->as_int()) : std::random_device{}() * 0x9E3779B97F4A7C15ull;
    const json::Value* mt = field(b, "max_completion_tokens");
    if (!mt) mt = field(b, "max_tokens");
    if (mt) {
      if (!mt->is_int() || mt->as_int() < 1) throw BadRequest("max_tokens must be a positive integer");
      p.max_tokens = static_cast<int>(std::min<int64_t>(mt->as_int(), capacity));
    }
    if (const json::Value* s = field(b, "stop")) {
      if (s->is_string()) p.stop.push_back(s->as_string());
      else if (s->is_array())
        for (const auto& x : s->as_array()) p.stop.push_back(x.as_string());
      else throw BadRequest("stop must be a string or a list of strings");
    }
    p.ignore_eos = flag(b, "ignore_eos", false);
    if (const json::Value* n = field(b, "n"); n && n->as_int() != 1) throw BadRequest("only n = 1 is supported");
    if (flag(b, "logprobs", false)) throw BadRequest("logprobs are not supported");
    return p;
  }

  // Runs the prompt and generates; on_token(id) gets every generated token (the stop token too) and
  // returns false to end. Returns "stop" (end of turn), "length" or "abort". The caller holds mu.
  template <class F>
  std::string generate(const std::vector<int32_t>& prompt, const Params& p, F&& on_token,
                       const std::vector<Image>& images = {}) {
    if (prompt.empty()) throw BadRequest("empty prompt");
    if (static_cast<int>(prompt.size()) >= capacity)
      throw BadRequest("the prompt has " + std::to_string(prompt.size()) + " tokens; this server's context is " +
                       std::to_string(capacity));
    const int room = capacity - static_cast<int>(prompt.size());
    const int max_new = p.max_tokens > 0 ? std::min(p.max_tokens, room) : room;
    const bool use_spec = spec;
    eng.set_mtp(use_spec);
    // Run everything but the last prompt token, snapshot, then the last token (its step samples the
    // first output). With a usable snapshot only the tokens after it run.
    const size_t body = prompt.size() - 1;
    std::vector<std::pair<int, uint64_t>> img_keys;
    std::vector<model::Qwen4::ImageSpan> spans;
    for (const auto& im : images) {
      if (im.slot + im.gh * im.gw > static_cast<int>(body)) throw BadRequest("an image must not end the prompt");
      img_keys.emplace_back(im.slot, im.hash);
      spans.push_back({im.slot, im.gh, im.gw});
    }
    size_t from = 0;
    auto snap_images_match = [&] {  // the new prompt has exactly the snapshot's images inside the snapshot
      size_t k = 0;
      while (k < img_keys.size() && img_keys[k].first < static_cast<int>(snap_tokens.size())) ++k;
      return std::equal(img_keys.begin(), img_keys.begin() + static_cast<long>(k), snap_images.begin(), snap_images.end());
    };
    if (reuse && snap_ok && snap_tokens.size() <= body &&
        std::equal(snap_tokens.begin(), snap_tokens.end(), prompt.begin()) && snap_images_match() && eng.restore_prefix()) {
      from = snap_tokens.size();
    } else {
      eng.reset();
    }
    // rotary positions of every slot, then the features of the images that still have to run
    eng.set_image_layout(spans);
    std::vector<model::Qwen4::ImageFeatures> feats;
    const auto te = std::chrono::steady_clock::now();
    for (const auto& im : images) {
      if (im.slot < static_cast<int>(from)) continue;
      const int row = feats.empty() ? 0 : feats.back().row + feats.back().count;
      if (row + im.gh * im.gw > image_tokens) throw BadRequest("too many image tokens in one request");
      encode_image(im, row);
      feats.push_back({im.slot, im.gh * im.gw, row});
    }
    encode_s = feats.empty() ? 0 : std::chrono::duration<double>(std::chrono::steady_clock::now() - te).count();
    eng.set_image_features(feats);
    if (!feats.empty() && body - from < kPrefillMin) throw BadRequest("internal: image rows below the prefill size");
    reused = static_cast<long>(from);
    snap_ok = false;  // until the new snapshot is taken
    int32_t out[8];
    const auto tp = std::chrono::steady_clock::now();
    if (body - from >= kPrefillMin) {
      eng.prefill(prompt.data() + from, static_cast<int>(body - from), prompt[body]);
    } else {
      // a few tokens (a reused prefix): recorded 8-row steps beat the eager prefill's launches
      for (size_t r0 = from; r0 < body; r0 += 8)
        eng.step(prompt.data() + r0, static_cast<int>(std::min<size_t>(8, body - r0)), p.sp, out);
    }
    prefill_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp).count();
    eng.set_image_features({});
    if (reuse) {
      eng.save_prefix();
      snap_tokens.assign(prompt.begin(), prompt.begin() + static_cast<long>(body));
      snap_images = img_keys;
      snap_ok = true;
    }
    eng.step(prompt.data() + body, 1, p.sp, out);
    int32_t tok = out[0];
    int n = 0;
    auto is_end = [&](int32_t t) { return !p.ignore_eos && (t == tk.eos_id() || t == tk.pad_id()); };
    if (use_spec) {
      eng.spec_start(tok, spec_cfg, &p.sp);
      std::vector<int32_t> got{tok};
      for (;;) {
        for (int32_t t : got) {
          ++n;
          if (!on_token(t)) return "abort";
          if (is_end(t)) return "stop";
          if (n >= max_new) return "length";
        }
        // n < max_new <= room keeps position() <= capacity - 2 here, and the engine drafts only as
        // far as the context allows
        got.clear();
        eng.spec_cycle(got);
      }
    }
    for (;;) {
      ++n;
      if (!on_token(tok)) return "abort";
      if (is_end(tok)) return "stop";
      if (n >= max_new) return "length";
      eng.step(&tok, 1, p.sp, out);
      tok = out[0];
    }
  }

  // ---- handlers ------------------------------------------------------------------------------
  void handle(const http::Request& rq, http::Response& rs) {
    try {
      if (rq.method == "GET" && (rq.path == "/health" || rq.path == "/healthz")) {
        rs.send(200, "application/json", "{\"status\":\"ok\"}");
      } else if (rq.method == "GET" && rq.path == "/v1/models") {
        rs.send(200, "application/json",
                "{\"object\":\"list\",\"data\":[{\"id\":" + json::quote(name) +
                    ",\"object\":\"model\",\"created\":0,\"owned_by\":\"b70-engine\",\"max_model_len\":" +
                    std::to_string(capacity) + "}]}");
      } else if (rq.method == "POST" && rq.path == "/v1/chat/completions") {
        chat(rq, rs);
      } else if (rq.method == "POST" && rq.path == "/v1/completions") {
        completion(rq, rs);
      } else {
        rs.send(404, "application/json", error_json("no route " + rq.method + " " + rq.path, "not_found", 404));
      }
    } catch (const BadRequest& e) {
      if (!rs.started()) rs.send(400, "application/json", error_json(e.what(), "invalid_request_error", 400));
    } catch (const std::invalid_argument& e) {  // chat rendering
      if (!rs.started()) rs.send(400, "application/json", error_json(e.what(), "invalid_request_error", 400));
    } catch (const std::exception& e) {
      std::fprintf(stderr, "request failed: %s\n", e.what());
      if (!rs.started()) rs.send(500, "application/json", error_json(e.what(), "internal_error", 500));
    }
  }

  static json::Value parse_body(const http::Request& rq) {
    try {
      json::Value b = json::parse(rq.body);
      if (!b.is_object()) throw BadRequest("the body must be a JSON object");
      return b;
    } catch (const BadRequest&) {
      throw;
    } catch (const std::exception& e) {
      throw BadRequest(std::string("invalid JSON: ") + e.what());
    }
  }

  // reasoning_effort spellings of other APIs mapped onto Qwen4's four levels
  static std::string effort_of(const std::string& e) {
    if (e == "none" || e == "off" || e == "disabled") return "off";
    if (e == "minimal" || e == "low") return "low";
    if (e == "medium" || e == "high") return "high";
    if (e == "xhigh" || e == "max" || e == "maximum") return "xhigh";
    throw BadRequest("unsupported reasoning_effort: " + e);
  }

  long reused = 0;  // prompt tokens taken from the snapshot by the last generate()
  double prefill_s = 0;  // time of the last generate()'s prompt pass (before its last token)
  static constexpr size_t kPrefillMin = 16;

  struct Usage {
    long prompt = 0, completion = 0;
    std::string json() const {
      return "{\"prompt_tokens\":" + std::to_string(prompt) + ",\"completion_tokens\":" + std::to_string(completion) +
             ",\"total_tokens\":" + std::to_string(prompt + completion) + "}";
    }
  };

  void chat(const http::Request& rq, http::Response& rs) {
    const json::Value b = parse_body(rq);
    const json::Value* msgs = field(b, "messages");
    if (!msgs || !msgs->is_array() || msgs->size() == 0) throw BadRequest("messages must be a non-empty array");
    tok::ChatOptions opt;
    std::vector<std::string> image_urls;
    std::vector<tok::ChatMessage> messages = tok::messages_from_json(*msgs, &image_urls);
    if (!image_urls.empty() && !encode_image) throw BadRequest("this server runs without image input");
    const json::Value* kw = field(b, "chat_template_kwargs");
    auto opt_field = [&](const char* k) -> const json::Value* {
      if (kw)
        if (const json::Value* v = field(*kw, k)) return v;
      return field(b, k);
    };
    if (const json::Value* v = opt_field("enable_thinking")) opt.enable_thinking = v->as_bool();
    if (const json::Value* v = opt_field("reasoning_effort")) opt.reasoning_effort = effort_of(v->as_string());
    if (const json::Value* v = opt_field("preserve_thinking")) opt.preserve_thinking = v->as_bool();
    // enable_thinking false with an effort from another field: thinking off wins
    if (opt.enable_thinking && !*opt.enable_thinking && opt.reasoning_effort && *opt.reasoning_effort != "off")
      opt.reasoning_effort.reset();
    if (opt.enable_thinking && *opt.enable_thinking && opt.reasoning_effort && *opt.reasoning_effort == "off")
      opt.enable_thinking.reset();
    const json::Value* tools = field(b, "tools");
    if (tools && !tools->is_array()) throw BadRequest("tools must be an array");
    bool parse_tools = tools && tools->size() > 0;
    if (const json::Value* tc = field(b, "tool_choice"); tc && tc->is_string() && tc->as_string() == "none")
      parse_tools = false;
    if (tools) opt.tools = *tools;
    if (const json::Value* rf = field(b, "response_format")) {
      const json::Value* t = field(*rf, "type");
      if (!t || t->as_string() != "text") throw BadRequest("response_format is not supported (only text)");
    }
    std::vector<Image> images;
    std::vector<int32_t> prompt = tok::render_chat_tokens(tk, messages, opt);
    if (!image_urls.empty()) prompt = expand_images(prompt, image_urls, images);
    const bool thinking = std::string(tk.decode_bytes({prompt.back()})) == "<think>";
    const Params p = sampling(b);
    const bool stream = flag(b, "stream", false);
    bool include_usage = false, usage_every = false;
    if (const json::Value* so = field(b, "stream_options")) {
      include_usage = flag(*so, "include_usage", false);
      usage_every = flag(*so, "continuous_usage_stats", false);
    }

    const std::string id = random_id("chatcmpl-");
    const long created = static_cast<long>(std::time(nullptr));
    const std::string head = "{\"id\":\"" + id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                             std::to_string(created) + ",\"model\":" + json::quote(name) + ",\"choices\":[";
    Usage usage;
    usage.prompt = static_cast<long>(prompt.size());
    serve::OutputParser op(tk, thinking);
    serve::StopFilter stop(p.stop);
    json::Value none;
    serve::ToolStream ts(parse_tools ? *tools : none);
    std::string reasoning_all, content_all;
    std::vector<serve::ToolCallOut> calls_all;
    std::vector<std::string> call_ids;
    bool stopped_by_string = false;

    auto event = [&](const std::string& delta, const char* finish) {
      std::string e = "data: " + head + "{\"index\":0,\"delta\":" + delta + ",\"logprobs\":null,\"finish_reason\":" +
                      (finish ? std::string("\"") + finish + "\"" : std::string("null")) + "}]";
      if (usage_every) e += ",\"usage\":" + usage.json();
      e += "}\n\n";
      return rs.chunk(e);
    };
    // Routes a parsed delta: reasoning as is, content through the stop filter and the tool parser.
    auto emit = [&](const serve::Delta& d, bool final) -> bool {
      std::string reason = d.reasoning;
      std::string text = stop.push(d.content);
      if (final) text += stop.flush();
      serve::ToolParse tp;
      if (parse_tools) {
        tp = ts.push(text);
        if (final) {
          serve::ToolParse f = ts.finish();
          tp.content += f.content;
          for (auto& c : f.calls) tp.calls.push_back(std::move(c));
        }
      } else {
        tp.content = text;
      }
      reasoning_all += reason;
      content_all += tp.content;
      for (auto& c : tp.calls) {
        call_ids.push_back(random_id("call_"));
        calls_all.push_back(c);
      }
      if (!stream) return true;
      bool ok = true;
      if (!reason.empty()) {
        const std::string q = json::quote(reason);
        ok = ok && event("{\"reasoning_content\":" + q + ",\"reasoning\":" + q + "}", nullptr);
      }
      if (!tp.content.empty()) ok = ok && event("{\"content\":" + json::quote(tp.content) + "}", nullptr);
      for (size_t i = calls_all.size() - tp.calls.size(); i < calls_all.size(); ++i)
        ok = ok && event("{\"tool_calls\":[{\"index\":" + std::to_string(i) + ",\"id\":\"" + call_ids[i] +
                             "\",\"type\":\"function\",\"function\":{\"name\":" + json::quote(calls_all[i].name) +
                             ",\"arguments\":" + json::quote(calls_all[i].arguments) + "}}]}",
                         nullptr);
      return ok;
    };

    std::unique_lock<std::mutex> lk(mu);
    if (stream) {
      rs.begin_stream(200, "text/event-stream");
      event("{\"role\":\"assistant\",\"content\":\"\"}", nullptr);
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::string finish = generate(prompt, p, [&](int32_t t) {
      ++usage.completion;
      if (!emit(op.push(t), false)) return false;
      if (stop.stopped()) {
        stopped_by_string = true;
        return false;
      }
      if (!stream && (usage.completion & 31) == 0 && peer_gone(rs.fd())) return false;
      return true;
    }, images);
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    lk.unlock();
    if (stopped_by_string) finish = "stop";
    if (finish == "abort") {
      log(rq, usage, secs, "client gone");
      return;
    }
    emit(op.finish(), true);
    if (finish == "stop" && !calls_all.empty()) finish = "tool_calls";
    log(rq, usage, secs, finish.c_str());

    if (stream) {
      event("{}", finish.c_str());
      if (include_usage)
        rs.chunk("data: {\"id\":\"" + id + "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
                 ",\"model\":" + json::quote(name) + ",\"choices\":[],\"usage\":" + usage.json() + "}\n\n");
      rs.chunk("data: [DONE]\n\n");
      rs.finish();
      return;
    }
    std::string msg = "{\"role\":\"assistant\",\"content\":";
    msg += content_all.empty() && !calls_all.empty() ? "null" : json::quote(content_all);
    if (thinking || !reasoning_all.empty()) {
      const std::string q = reasoning_all.empty() ? "null" : json::quote(reasoning_all);
      msg += ",\"reasoning_content\":" + q + ",\"reasoning\":" + q;
    }
    if (!calls_all.empty()) {
      msg += ",\"tool_calls\":[";
      for (size_t i = 0; i < calls_all.size(); ++i) {
        if (i) msg += ",";
        msg += "{\"id\":\"" + call_ids[i] + "\",\"type\":\"function\",\"function\":{\"name\":" +
               json::quote(calls_all[i].name) + ",\"arguments\":" + json::quote(calls_all[i].arguments) + "}}";
      }
      msg += "]";
    }
    msg += "}";
    rs.send(200, "application/json",
            "{\"id\":\"" + id + "\",\"object\":\"chat.completion\",\"created\":" + std::to_string(created) +
                ",\"model\":" + json::quote(name) + ",\"choices\":[{\"index\":0,\"message\":" + msg +
                ",\"logprobs\":null,\"finish_reason\":\"" + finish + "\"}],\"usage\":" + usage.json() + "}");
  }

  void completion(const http::Request& rq, http::Response& rs) {
    const json::Value b = parse_body(rq);
    const json::Value* pv = field(b, "prompt");
    if (!pv) throw BadRequest("prompt is required");
    std::vector<int32_t> prompt;
    if (pv->is_string()) {
      prompt = tk.encode(pv->as_string(), true);
    } else if (pv->is_array() && pv->size() > 0 && (*pv)[0].is_int()) {
      for (const auto& x : pv->as_array()) {
        const int64_t t = x.as_int();
        if (t < 0 || t >= tk.vocab_size()) throw BadRequest("token id out of range");
        prompt.push_back(static_cast<int32_t>(t));
      }
    } else if (pv->is_array() && pv->size() == 1 && (*pv)[0].is_string()) {
      prompt = tk.encode((*pv)[0].as_string(), true);
    } else {
      throw BadRequest("prompt must be a string, a list of one string, or a list of token ids");
    }
    const Params p = sampling(b);
    const bool stream = flag(b, "stream", false);
    bool include_usage = false;
    if (const json::Value* so = field(b, "stream_options")) include_usage = flag(*so, "include_usage", false);
    const std::string id = random_id("cmpl-");
    const long created = static_cast<long>(std::time(nullptr));
    const std::string head = "{\"id\":\"" + id + "\",\"object\":\"text_completion\",\"created\":" + std::to_string(created) +
                             ",\"model\":" + json::quote(name) + ",\"choices\":[";
    Usage usage;
    usage.prompt = static_cast<long>(prompt.size());
    tok::StreamDecoder dec(tk);
    serve::StopFilter stop(p.stop);
    std::string text_all;
    bool stopped_by_string = false;
    auto send_text = [&](const std::string& t) {
      text_all += t;
      if (!stream || t.empty()) return true;
      return rs.chunk("data: " + head + "{\"index\":0,\"text\":" + json::quote(t) +
                      ",\"logprobs\":null,\"finish_reason\":null}]}\n\n");
    };
    std::unique_lock<std::mutex> lk(mu);
    if (stream) rs.begin_stream(200, "text/event-stream");
    const auto t0 = std::chrono::steady_clock::now();
    std::string finish = generate(prompt, p, [&](int32_t t) {
      ++usage.completion;
      const bool end = !p.ignore_eos && (t == tk.eos_id() || t == tk.pad_id());
      if (!end && !send_text(stop.push(dec.push(t)))) return false;
      if (stop.stopped()) {
        stopped_by_string = true;
        return false;
      }
      if (!stream && (usage.completion & 31) == 0 && peer_gone(rs.fd())) return false;
      return true;
    });
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    lk.unlock();
    if (stopped_by_string) finish = "stop";
    if (finish == "abort") {
      log(rq, usage, secs, "client gone");
      return;
    }
    send_text(stop.push(dec.finish()) + stop.flush());
    log(rq, usage, secs, finish.c_str());
    if (stream) {
      rs.chunk("data: " + head + "{\"index\":0,\"text\":\"\",\"logprobs\":null,\"finish_reason\":\"" + finish + "\"}]}\n\n");
      if (include_usage)
        rs.chunk("data: {\"id\":\"" + id + "\",\"object\":\"text_completion\",\"created\":" + std::to_string(created) +
                 ",\"model\":" + json::quote(name) + ",\"choices\":[],\"usage\":" + usage.json() + "}\n\n");
      rs.chunk("data: [DONE]\n\n");
      rs.finish();
      return;
    }
    rs.send(200, "application/json",
            head + "{\"index\":0,\"text\":" + json::quote(text_all) + ",\"logprobs\":null,\"finish_reason\":\"" + finish +
                "\"}],\"usage\":" + usage.json() + "}");
  }

  void log(const http::Request& rq, const Usage& u, double secs, const char* how) {
    ++served;
    const long ran = std::max(0L, u.prompt - reused - 1);
    std::fprintf(stderr, "%s: prompt %ld (%ld reused, %ld run in %.2f s, %.0f tok/s%s), generated %ld in %.2f s (%.1f tok/s), %s\n",
                 rq.path.c_str(), u.prompt, reused, ran, prefill_s, ran / std::max(prefill_s, 1e-9),
                 encode_s > 0 ? (", images encoded in " + std::to_string(static_cast<int>(encode_s * 1000)) + " ms").c_str() : "",
                 u.completion, secs, u.completion / std::max(secs, 1e-9), how);
  }
};

http::Server* g_server = nullptr;
void on_signal(int) {
  if (g_server) g_server->stop();
}

}  // namespace

int main(int argc, char** argv) {
  const std::string packs = arg(argc, argv, "--packs"), model_dir = arg(argc, argv, "--model");
  if (packs.empty() || model_dir.empty()) {
    std::fprintf(stderr,
                 "usage: b70-serve --packs DIR --model DIR [--host 127.0.0.1] [--port 8000] [--capacity 8192]\n"
                 "                 [--served-model-name NAME] [--max-draft 7] [--spec 1] [--reuse 1] [--prefill-chunk 1024]\n"
                 "                 [--images 1] [--image-max-pixels 4194304]\n");
    return 2;
  }
  try {
    const std::string host = arg(argc, argv, "--host", "127.0.0.1");
    const int port = std::stoi(arg(argc, argv, "--port", "8000"));
    const auto tk = tok::Tokenizer::from_dir(model_dir);
    rt::Cluster cl(2, false);
    model::Qwen4Options opt;
    opt.capacity = std::stoi(arg(argc, argv, "--capacity", "8192"));
    opt.prefill_chunk = std::stoi(arg(argc, argv, "--prefill-chunk", std::to_string(opt.prefill_chunk)));
    model::Qwen4 eng(cl, packs, opt);
    std::fprintf(stderr, "loaded in %.1f s\n", eng.load_seconds());
    // Vision tower on both cards: each encodes into its own feature buffer (a few ms per image beats
    // a peer copy of the features). One image at a time, up to --image-max-pixels.
    const bool images = arg(argc, argv, "--images", "1") != "0";
    const int64_t max_pixels = std::stoll(arg(argc, argv, "--image-max-pixels", "4194304"));
    const int max_patches = static_cast<int>(std::min<int64_t>(max_pixels / 256, 4 * opt.image_tokens));
    std::vector<std::unique_ptr<model::Qwen4Vision>> vis;
    std::vector<uint16_t*> patch_dev;
    if (images) {
      const auto tv = std::chrono::steady_clock::now();
      for (int r = 0; r < cl.world(); ++r) {
        vis.push_back(std::make_unique<model::Qwen4Vision>(cl.q[r], model_dir, max_patches));
        patch_dev.push_back(sycl::aligned_alloc_device<uint16_t>(64, static_cast<size_t>(max_patches) * 1536, cl.q[r]));
      }
      std::fprintf(stderr, "vision tower loaded in %.1f s (up to %d patches per image)\n",
                   std::chrono::duration<double>(std::chrono::steady_clock::now() - tv).count(), max_patches);
    }
    Server s{eng, tk, arg(argc, argv, "--served-model-name", "qwen4-35b-a3b"), opt.capacity};
    s.spec = arg(argc, argv, "--spec", "1") != "0";
    s.reuse = arg(argc, argv, "--reuse", "1") != "0";
    s.spec_cfg.max_draft = std::stoi(arg(argc, argv, "--max-draft", std::to_string(s.spec_cfg.max_draft)));
    s.image_tokens = opt.image_tokens;
    if (images)
      s.encode_image = [&](const Server::Image& im, int row) {
        const std::vector<std::array<int, 3>> grid{{1, 2 * im.gh, 2 * im.gw}};
        const std::string why = vis[0]->check(grid);
        if (!why.empty()) throw BadRequest("image: " + why);
        std::vector<sycl::event> ev;
        for (int r = 0; r < cl.world(); ++r) {
          cl.q[r].memcpy(patch_dev[r], im.patches.data(), im.patches.size() * 2);
          ev.push_back(vis[r]->encode(cl.q[r], patch_dev[r], grid, eng.image_buffer(r) + static_cast<size_t>(row) * 2048));
        }
        for (auto& e : ev) e.wait();
      };
    {
      std::ifstream f(model_dir + "/preprocessor_config.json");
      std::stringstream ss;
      ss << f.rdbuf();
      if (f) s.pre = vision::config_from_json(json::parse(ss.str()));
      s.pre.max_pixels = std::min<int64_t>(s.pre.max_pixels, static_cast<int64_t>(max_patches) * 256);
    }
    http::Server http(host, port, [&](const http::Request& rq, http::Response& rs) { s.handle(rq, rs); });
    g_server = &http;
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    std::fprintf(stderr, "listening on %s:%d (model %s, context %d)\n", host.c_str(), port, s.name.c_str(), s.capacity);
    http.run();
    std::fprintf(stderr, "stopping\n");
    std::lock_guard<std::mutex> lk(s.mu);  // let a running generation end
    for (int r = 0; r < static_cast<int>(patch_dev.size()); ++r) sycl::free(patch_dev[r], cl.q[r]);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}

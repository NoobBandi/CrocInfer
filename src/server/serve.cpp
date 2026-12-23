// SPDX-License-Identifier: Apache-2.0
// crocinfer-serve: an OpenAI-compatible HTTP server for the engine's models. Nano decodes up to
// --parallel requests at once (Qwen4 one); further requests queue for an engine slot. The model type comes from the model directory: config.json is
// Qwen4-35B-A3B, params.json + tekken.json (no config.json) is NemoChonk-Nano-95B-A7B (Mistral 5 Nano).
//
//   crocinfer-serve --packs DIR --model DIR [--host 127.0.0.1] [--port 8000] [--capacity 8192]
//             [--served-model-name NAME] [--max-draft 7] [--spec 1] [--reuse 1] [--prefill-chunk 1024]
//             [--drafts 2]  (NemoChonk Nano: MTP drafts per cycle, 0..3) [--api-key KEY]
//             [--parallel 1] [--prefill-slice 1024]  (NemoChonk Nano: requests at once, prompt slice)
//
// Endpoints: GET /health, GET /metrics (Prometheus), GET /v1/models, POST /v1/chat/completions,
// POST /v1/completions, POST /v1/messages (+ /count_tokens, Anthropic), POST /v1/responses (OpenAI).
// With an API key (--api-key or CROCINFER_API_KEY) every /v1 request needs it, as
// "Authorization: Bearer KEY" or "x-api-key: KEY"; /health and /metrics stay open.
// One engine thread drives an Engine (below) for every request (Server::work): reset / prefill /
// step / step_batch per slot, plus optional prefix snapshots, speculative decoding and image input
// that a runner may or may not have. A request alone decodes speculatively; with others it joins
// their batched steps, and a new prompt runs in slices between those steps.
//
// Qwen4: chat follows the vLLM server with --reasoning-parser qwen4 --tool-call-parser qwen4: the
// reasoning comes back as reasoning_content (and reasoning), tool calls as OpenAI tool_calls. Sampling
// defaults are the checkpoint's generation_config.json (temperature 1, top_k 20, top_p 0.95). Every
// request decodes speculatively with the MTP layer (sampled ones by exact speculative sampling: --spec 0
// turns speculation off). Prompts run through Qwen4::prefill() (16 tokens or more after a reused prefix).
//
// Nano (packs DIR/nano-95b-a7b.{rank0,rank1,host}.b70pack): chat renders through mistral_common's
// tekken v15 format (tokenizer/chat_mistral.h; reasoning_effort low / high / max, default high) and the
// output is parsed as vLLM's --reasoning-parser mistral --tool-call-parser mistral does
// (server/mistral_parser.h): [THINK]..[/THINK] -> reasoning_content (and reasoning), [TOOL_CALLS]name
// [ARGS]{json} -> tool_calls with streamed argument deltas, </s> ends the turn. Sampling defaults are
// the model card's (temperature 1, top_p 1, top_k off, min_p 0.005). Requests decode speculatively
// with the MTP layer (--drafts per cycle, default 2) while alone, and reuse their slot's previous
// prompt prefix; images
// go through the Pixtral-style encoder (model/nano_vision.h).
#include <poll.h>
#include <sys/socket.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <exception>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "crocinfer/nano_mqa.h"
#include "crocinfer/qsa.h"
#include "io/json.h"
#include "io/pack_reader.h"
#include "model/nano.h"
#include "model/qwen4.h"
#include "model/nano_vision.h"
#include "model/qwen4_vision.h"
#include "runtime/cluster.h"
#include "server/api_adapters.h"
#include "server/http.h"
#include "server/mistral_parser.h"
#include "server/text_stream.h"
#include "server/tool_parser.h"
#include "tokenizer/chat_mistral.h"
#include "tokenizer/chat_template.h"
#include "tokenizer/tokenizer.h"
#include "vision/image_preprocess.h"
#include "vision/mistral_preprocess.h"

using namespace crocinfer;

namespace {

std::string arg(int argc, char** argv, const std::string& key, const std::string& def = "") {
  for (int i = 1; i + 1 < argc; ++i)
    if (key == argv[i]) return argv[i + 1];
  return def;
}

int int_arg(int argc, char** argv, const std::string& key, int def) {
  const std::string v = arg(argc, argv, key, std::to_string(def));
  size_t used = 0;
  int x = 0;
  try {
    x = std::stoi(v, &used);
  } catch (const std::exception&) {
    used = 0;
  }
  if (used == 0 || used != v.size()) throw std::runtime_error(key + ": expected an integer, got '" + v + "'");
  return x;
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

// What a chat completions handler writes, relayed in another API's shape (server/api_adapters.h):
// the handler streams, and every chunk goes through the writer, to the client as it comes or into
// one reply at the end.
class Relay final : public http::Response {
 public:
  Relay(http::Response& out, serve::ApiWriter& w, bool stream) : Response(out.fd()), out_(out), w_(w), stream_(stream) {}
  // The handler's own complete reply: an error before anything was streamed.
  bool send(int status, const std::string&, const std::string& body) override {
    std::string msg = body;
    try {
      const json::Value e = json::parse(body);
      if (const json::Value* er = e.find("error"))
        if (const json::Value* m = er->find("message"); m && m->is_string()) msg = m->as_string();
    } catch (const std::exception&) {
    }
    return fail(status, msg);
  }
  bool begin_stream(int status, const std::string&) override {
    begun_ = true;
    return !stream_ || out_.begin_stream(status, w_.content_type());
  }
  bool chunk(const std::string& data) override {
    pending_ += data;
    bool ok = true;
    for (size_t end; (end = pending_.find("\n\n")) != std::string::npos;) {
      const std::string ev = pending_.substr(0, end);
      pending_.erase(0, end + 2);
      if (ev.rfind("data: ", 0) != 0 || ev == "data: [DONE]") continue;
      const std::string out = w_.feed(json::parse(std::string_view(ev).substr(6)));
      if (stream_ && !out.empty()) ok = out_.chunk(out) && ok;
    }
    // a reply that is not streamed: stop when the client has gone
    if (!stream_ && (++chunks_ & 31) == 0 && peer_gone(out_.fd())) return false;
    return ok;
  }
  bool finish() override {
    const std::string tail = w_.finish();
    if (!stream_) return out_.send(200, "application/json", tail);
    out_.chunk(tail);
    return out_.finish();
  }
  bool started() const override { return begun_ || out_.started(); }
  // An error in this API's shape: a reply of its own, or an event once the stream has begun.
  bool fail(int status, const std::string& msg) {
    if (!out_.started()) return out_.send(status, "application/json", w_.error(status, msg));
    out_.chunk(w_.error(status, msg));
    return out_.finish();
  }

 private:
  http::Response& out_;
  serve::ApiWriter& w_;
  bool stream_, begun_ = false;
  std::string pending_;
  long chunks_ = 0;
};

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

// ---- engines ----------------------------------------------------------------------------------
// What the generate loop needs from a model runner. Prefix snapshots, speculative decoding and image
// input are capabilities a runner reports; without them the loop runs every prompt from the start and
// decodes one token per step.
struct ImageSpan {
  int slot = 0, gh = 0, gw = 0;  // prompt slot of the first pad, merged grid
};
struct ImageFeatures {
  int slot = 0, count = 0, row = 0;  // slots [slot, slot + count) take feature rows [row, row + count)
};

class Engine {
 public:
  virtual ~Engine() = default;
  virtual void reset() = 0;
  virtual int position() const = 0;
  // Runs n prompt tokens (n >= Server::kPrefillMin) at position() without sampling; `next` is the
  // token that follows them.
  virtual void prefill(const int32_t* tokens, int n, int32_t next) = 0;
  // Runs M = 1..8 tokens; out[0..M) gets the next token after every row, sampled with sp.
  virtual void step(const int32_t* tokens, int M, const LmSampleParams& sp, int32_t* out) = 0;

  // Sequences held at once: the calls above act on the selected one; step_batch runs one decode row
  // of each of B different slots (sampled with sp[m]).
  virtual int slots() const { return 1; }
  virtual void select(int /*slot*/) {}
  virtual void step_batch(const int* /*slots*/, const int32_t* /*tokens*/, int /*B*/, const LmSampleParams* /*sp*/,
                          int32_t* /*out*/) {
    throw std::logic_error("step_batch: one slot");
  }

  // Prefix snapshot: save the state at the current position, restore it later (false: none usable).
  virtual bool has_snapshot() const { return false; }
  virtual void save_prefix() {}
  virtual bool restore_prefix() { return false; }

  // Speculative decoding: spec_begin(on) before the prompt runs (on: keep what drafting needs); after
  // the first sampled token spec_start(first, sp), then every spec_cycle() appends the next accepted
  // tokens (1 .. drafts + 1; sp outlives the cycles).
  virtual bool has_spec() const { return false; }
  virtual void spec_begin(bool /*on*/) {}
  virtual void spec_start(int32_t /*first*/, const LmSampleParams& /*sp*/) {}
  virtual void spec_cycle(std::vector<int32_t>& /*out*/) {}

  // Image input: the image slots of the prompt (rotary layout), then the feature rows that replace
  // the pad embeddings during the prompt pass.
  virtual bool has_images() const { return false; }
  virtual void set_image_layout(const std::vector<ImageSpan>& /*spans*/) {}
  virtual void set_image_features(const std::vector<ImageFeatures>& /*f*/) {}
};

class Qwen4Engine final : public Engine {
 public:
  explicit Qwen4Engine(model::Qwen4& m) : m_(m) {}
  model::Qwen4::SpecConfig spec_cfg;
  model::Qwen4& model() { return m_; }

  void reset() override { m_.reset(); }
  int position() const override { return m_.position(); }
  void prefill(const int32_t* tokens, int n, int32_t next) override { m_.prefill(tokens, n, next); }
  void step(const int32_t* tokens, int M, const LmSampleParams& sp, int32_t* out) override { m_.step(tokens, M, sp, out); }
  bool has_snapshot() const override { return true; }
  void save_prefix() override { m_.save_prefix(); }
  bool restore_prefix() override { return m_.restore_prefix(); }
  bool has_spec() const override { return true; }
  void spec_begin(bool on) override { m_.set_mtp(on); }
  void spec_start(int32_t first, const LmSampleParams& sp) override { m_.spec_start(first, spec_cfg, &sp); }
  void spec_cycle(std::vector<int32_t>& out) override { m_.spec_cycle(out); }
  bool has_images() const override { return true; }
  void set_image_layout(const std::vector<ImageSpan>& spans) override {
    std::vector<model::Qwen4::ImageSpan> v;
    for (const auto& s : spans) v.push_back({s.slot, s.gh, s.gw});
    m_.set_image_layout(v);
  }
  void set_image_features(const std::vector<ImageFeatures>& f) override {
    std::vector<model::Qwen4::ImageFeatures> v;
    for (const auto& x : f) v.push_back({x.slot, x.count, x.row});
    m_.set_image_features(std::move(v));
  }

 private:
  model::Qwen4& m_;
};

// NemoChonk Nano: prefix snapshot, MTP speculative decoding and image input (the encoder's feature
// rows replace the [IMG] token embeddings; Nano's rotary positions do not depend on the layout).
class NanoEngine final : public Engine {
 public:
  explicit NanoEngine(model::Nano& m) : m_(m) {}
  model::Nano::SpecConfig spec_cfg;
  const uint16_t* features = nullptr;  // host image feature rows [Server::image_tokens][3072]; null: no images
  void reset() override { m_.reset(); }
  int position() const override { return m_.position(); }
  void prefill(const int32_t* tokens, int n, int32_t next) override { m_.prefill(tokens, n, next); }
  void step(const int32_t* tokens, int M, const LmSampleParams& sp, int32_t* out) override {
    m_.step(tokens, M, out, nullptr, &sp);
  }
  int slots() const override { return m_.slots(); }
  void select(int slot) override { m_.select(slot); }
  void step_batch(const int* slots, const int32_t* tokens, int B, const LmSampleParams* sp, int32_t* out) override {
    m_.step_batch(slots, tokens, B, out, sp);
  }
  bool has_snapshot() const override { return true; }
  void save_prefix() override { m_.save_prefix(); }
  bool restore_prefix() override { return m_.restore_prefix(); }
  bool has_spec() const override { return true; }
  void spec_begin(bool on) override { m_.set_mtp(on); }
  void spec_start(int32_t first, const LmSampleParams& sp) override { m_.spec_start(first, spec_cfg, &sp); }
  void spec_cycle(std::vector<int32_t>& out) override { m_.spec_cycle(out); }
  bool has_images() const override { return features != nullptr; }
  void set_image_features(const std::vector<ImageFeatures>& f) override {
    std::vector<model::Nano::EmbedSpan> v;
    for (const auto& x : f) v.push_back({x.slot, x.count, features + static_cast<size_t>(x.row) * 3072});
    m_.set_embed_spans(std::move(v));
  }

 private:
  model::Nano& m_;
};

enum class Arch { Qwen4, Nano };

// Request sampling defaults of a model (fields the request leaves out).
struct SamplingDefaults {
  float temperature = 1.0f, top_p = 0.95f, min_p = 0.0f;
  int top_k = 20;
};

struct Server {
  Server(Engine& e, Arch a, const tok::Tokenizer& t, std::string n, int cap)
      : eng(e), arch(a), tk(t), name(std::move(n)), capacity(cap) {}
  Engine& eng;
  Arch arch;
  const tok::Tokenizer& tk;
  std::string name;
  int capacity;
  bool spec = true;
  SamplingDefaults defaults;
  std::vector<int32_t> end_ids;               // tokens that end a turn
  std::unique_ptr<tok::MistralChat> mchat;    // Nano: the tekken chat renderer
  std::atomic<long> served{0};
  std::string api_key;  // empty: no authentication

  // ---- metrics (GET /metrics) ----------------------------------------------------------------
  std::atomic<int> waiting{0};  // requests queued for an engine slot
  std::atomic<int> running{0};  // requests in an engine slot
  struct Metrics {
    std::mutex mu;
    std::map<std::pair<std::string, std::string>, long> requests;  // (endpoint, finish) -> count
    std::map<int, long> errors;                                     // HTTP status -> count
    long prompt = 0, reused = 0, generated = 0;
    double prefill_s = 0, decode_s = 0, encode_s = 0;
  } metrics;
  void count_error(int status) {
    std::lock_guard<std::mutex> g(metrics.mu);
    ++metrics.errors[status];
  }
  std::string metrics_text() {
    std::string o;
    auto metric = [&](const char* name, const char* type, const char* help) {
      o += std::string("# HELP ") + name + " " + help + "\n# TYPE " + name + " " + type + "\n";
    };
    auto num = [](double v) {
      char b[48];
      std::snprintf(b, sizeof b, "%.17g", v);
      return std::string(b);
    };
    metric("crocinfer_info", "gauge", "Version, model and served name.");
    o += "crocinfer_info{version=\"" CROCINFER_VERSION "\",arch=\"" + std::string(arch == Arch::Nano ? "nano" : "qwen4") +
         "\",model=" + json::quote(name) + "} 1\n";
    metric("crocinfer_context_tokens", "gauge", "Context capacity in tokens (prompt plus output).");
    o += "crocinfer_context_tokens " + std::to_string(capacity) + "\n";
    metric("crocinfer_requests_running", "gauge", "Requests in an engine slot (prompt or decoding).");
    o += "crocinfer_requests_running " + std::to_string(running.load()) + "\n";
    metric("crocinfer_requests_waiting", "gauge", "Requests queued for an engine slot.");
    o += "crocinfer_requests_waiting " + std::to_string(waiting.load()) + "\n";
    std::lock_guard<std::mutex> g(metrics.mu);
    metric("crocinfer_requests_total", "counter", "Finished generations by endpoint and finish reason.");
    for (const auto& [k, n] : metrics.requests)
      o += "crocinfer_requests_total{endpoint=" + json::quote(k.first) + ",finish=" + json::quote(k.second) + "} " +
           std::to_string(n) + "\n";
    metric("crocinfer_request_errors_total", "counter", "Requests answered with an error, by HTTP status.");
    for (const auto& [code, n] : metrics.errors)
      o += "crocinfer_request_errors_total{code=\"" + std::to_string(code) + "\"} " + std::to_string(n) + "\n";
    metric("crocinfer_prompt_tokens_total", "counter", "Prompt tokens of finished generations.");
    o += "crocinfer_prompt_tokens_total " + std::to_string(metrics.prompt) + "\n";
    metric("crocinfer_prompt_tokens_reused_total", "counter", "Prompt tokens taken from the prefix snapshot.");
    o += "crocinfer_prompt_tokens_reused_total " + std::to_string(metrics.reused) + "\n";
    metric("crocinfer_generation_tokens_total", "counter", "Generated tokens.");
    o += "crocinfer_generation_tokens_total " + std::to_string(metrics.generated) + "\n";
    metric("crocinfer_prefill_seconds_total", "counter", "Time spent running prompts.");
    o += "crocinfer_prefill_seconds_total " + num(metrics.prefill_s) + "\n";
    metric("crocinfer_decode_seconds_total", "counter", "Time spent generating.");
    o += "crocinfer_decode_seconds_total " + num(metrics.decode_s) + "\n";
    metric("crocinfer_image_encode_seconds_total", "counter", "Time spent encoding images.");
    o += "crocinfer_image_encode_seconds_total " + num(metrics.encode_s) + "\n";
    return o;
  }
  // True when the request carries the key (or no key is set); otherwise sends the 401.
  bool authorized(const http::Request& rq, http::Response& rs) {
    if (api_key.empty() || rq.path.rfind("/v1/", 0) != 0) return true;
    auto same = [&](const std::string& got) {  // constant time in the key's length
      unsigned char d = got.size() != api_key.size();
      for (size_t i = 0; i < api_key.size(); ++i) d |= static_cast<unsigned char>(api_key[i] ^ (i < got.size() ? got[i] : 0));
      return d == 0;
    };
    bool ok = false;
    if (auto it = rq.headers.find("authorization"); it != rq.headers.end() && it->second.rfind("Bearer ", 0) == 0)
      ok = same(it->second.substr(7));
    if (auto it = rq.headers.find("x-api-key"); !ok && it != rq.headers.end()) ok = same(it->second);
    if (ok) return true;
    count_error(401);
    const std::string msg = "missing or wrong API key";
    if (rq.path.rfind("/v1/messages", 0) == 0) rs.send(401, "application/json", serve::AnthropicWriter(name, false).error(401, msg));
    else rs.send(401, "application/json", error_json(msg, "authentication_error", 401));
    return false;
  }
  // Prefix reuse: every engine slot keeps a snapshot of its last prompt minus its last token. A
  // prompt that starts with those tokens (the next turn of the same conversation) restores it and
  // runs only the rest (SlotInfo, admit_pending); any other prompt starts over in its slot.
  bool reuse = true;

  // Images: each one fills gh x gw slots of the prompt with the image pad token. The snapshot also
  // records the images inside it (slot and content hash): pads alone do not tell two images apart.
  // Nano lays an image out row by row: gw [IMG] tokens and an [IMG_BREAK] / [IMG_END] per merged row
  // (stride gw + 1); its gh gw feature rows go to the [IMG] tokens only.
  struct Image {
    int slot = 0, gh = 0, gw = 0;
    int stride = 0;  // prompt slots per merged row (0: gw, the rows are contiguous)
    uint64_t hash = 0;
    std::vector<uint16_t> patches;  // vision tower input [4 gh gw][1536] (Qwen4) or [592] (Nano) bf16
    int extent() const { return gh * (stride ? stride : gw); }
  };
  static uint64_t image_hash(const std::vector<uint16_t>& patches, int gh, int gw) {
    uint64_t h = 1469598103934665603ull;  // FNV-1a over the patches and the grid
    for (uint16_t v : patches) h = (h ^ v) * 1099511628211ull;
    return (h ^ static_cast<uint64_t>(gh) << 32 ^ static_cast<uint64_t>(gw)) * 1099511628211ull;
  }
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
      im.hash = image_hash(vin.patches, im.gh, im.gw);
      im.patches = std::move(vin.patches);
      out.insert(out.end(), static_cast<size_t>(im.gh) * im.gw, pad);
      images.push_back(std::move(im));
      ++k;
    }
    if (k != urls.size()) throw BadRequest("fewer image pads than images");
    return out;
  }
  static inline thread_local double encode_s = 0;  // the calling thread's last image encoding

  // ---- one generation ------------------------------------------------------------------------
  struct Params {
    LmSampleParams sp;
    int max_tokens = -1;  // -1: up to the capacity
    std::vector<std::string> stop;
    bool ignore_eos = false;
  };

  Params sampling(const json::Value& b) {
    Params p;
    p.sp.temperature = static_cast<float>(num(b, "temperature", defaults.temperature));
    p.sp.top_p = static_cast<float>(num(b, "top_p", defaults.top_p));
    p.sp.top_k = static_cast<int>(num(b, "top_k", defaults.top_k));
    p.sp.min_p = static_cast<float>(num(b, "min_p", defaults.min_p));
    if (p.sp.temperature < 0 || !(p.sp.top_p > 0) || p.sp.top_p > 1) throw BadRequest("temperature >= 0 and 0 < top_p <= 1");
    if (!(p.sp.min_p >= 0) || p.sp.min_p > 1) throw BadRequest("0 <= min_p <= 1");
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

  bool is_end_id(int32_t t) const { return std::find(end_ids.begin(), end_ids.end(), t) != end_ids.end(); }

  // ---- scheduling ----------------------------------------------------------------------------
  // One engine thread runs every request (engine_loop). A request is a Job: it waits in `pending`
  // for a free engine slot (the one whose prefix snapshot it extends the furthest, else the least
  // recently used), then its prompt runs in slices of prefill_slice tokens while other requests
  // decode (all of it at once when none does), and from its first token on it decodes in one
  // step_batch() with the other decoding requests. A request alone decodes with speculative drafts.
  // The request's thread waits for the tokens and passes them to on_token.
  struct Job {
    Job(const std::vector<int32_t>& pr, const Params& pa, const std::vector<Image>& im) : prompt(pr), p(pa), images(im) {}
    const std::vector<int32_t>& prompt;
    const Params& p;
    const std::vector<Image>& images;
    // engine thread
    int slot = -1;
    size_t body = 0, ran = 0;  // prompt tokens before the last one; those run (or reused) so far
    int n = 0, max_new = 0;
    int32_t tok = 0;           // the last token handed out, not yet run
    bool decoding = false, spec_on = false, use_spec = false, features = false;
    std::vector<std::pair<int, uint64_t>> img_keys;
    std::chrono::steady_clock::time_point t_prefill;
    // to the request's thread
    std::mutex mu;
    std::condition_variable cv;
    std::vector<std::pair<int32_t, bool>> out;
    bool finished = false;
    std::string finish;
    std::exception_ptr err;
    std::atomic<bool> cancel{false};
    long reused = 0;
    double prefill_s = 0, encode_s = 0;
  };
  struct SlotInfo {
    std::vector<int32_t> snap_tokens;  // the slot's prefix snapshot: these tokens (the last prompt but one)
    std::vector<std::pair<int, uint64_t>> snap_images;
    bool snap_ok = false;
    Job* job = nullptr;
    uint64_t used = 0;
  };
  std::vector<SlotInfo> slot_info;
  std::mutex sched_mu;
  std::condition_variable sched_cv;
  std::deque<Job*> pending;
  std::vector<Job*> active;          // engine thread only
  bool stopping = false;
  bool features_busy = false;        // a prompt with image features is running (one buffer)
  uint64_t use_clock = 0;
  int prefill_slice = 1024;          // prompt tokens per slice while other requests decode
  std::thread engine_thread;

  // Prompt tokens of slot k's snapshot that `prompt` can reuse (0: none).
  size_t reusable(int k, const std::vector<int32_t>& prompt, const std::vector<std::pair<int, uint64_t>>& img_keys) const {
    const SlotInfo& si = slot_info[k];
    const size_t body = prompt.size() - 1;
    if (!reuse || !eng.has_snapshot() || !si.snap_ok || si.snap_tokens.size() > body) return 0;
    if (!std::equal(si.snap_tokens.begin(), si.snap_tokens.end(), prompt.begin())) return 0;
    size_t k2 = 0;  // the new prompt has exactly the snapshot's images inside the snapshot
    while (k2 < img_keys.size() && img_keys[k2].first < static_cast<int>(si.snap_tokens.size())) ++k2;
    if (!std::equal(img_keys.begin(), img_keys.begin() + static_cast<long>(k2), si.snap_images.begin(), si.snap_images.end()))
      return 0;
    return si.snap_tokens.size();
  }

  void start_engine() {
    slot_info.assign(eng.slots(), SlotInfo{});
    engine_thread = std::thread([this] { engine_loop(); });
  }
  // Lets the running requests finish, fails the queued ones, and stops the engine thread.
  void stop_engine() {
    {
      std::lock_guard<std::mutex> lk(sched_mu);
      stopping = true;
    }
    sched_cv.notify_all();
    if (engine_thread.joinable()) engine_thread.join();
  }

  void post(Job* j, int32_t t, bool last) {
    {
      std::lock_guard<std::mutex> lk(j->mu);
      j->out.emplace_back(t, last);
    }
    j->cv.notify_one();
  }
  // Ends a job: frees its slot and wakes its thread (which may then destroy it).
  void end_job(Job* j, const std::string& finish, std::exception_ptr err = nullptr) {
    if (j->slot >= 0) {
      if (j->features) {
        eng.select(j->slot);
        eng.set_image_features({});
        features_busy = false;
      }
      slot_info[j->slot].job = nullptr;
      if (!j->decoding) slot_info[j->slot].snap_ok = false;  // the prompt pass stopped part-way
    }
    active.erase(std::remove(active.begin(), active.end(), j), active.end());
    running = static_cast<int>(active.size());
    {
      std::lock_guard<std::mutex> lk(j->mu);
      j->finished = true;
      j->finish = finish;
      j->err = err;
    }
    j->cv.notify_one();
  }
  // Hands out a generated token; false when it ended the job.
  bool emit(Job* j, int32_t t) {
    ++j->n;
    const bool end = !j->p.ignore_eos && is_end_id(t);
    const bool last = end || j->n >= j->max_new;
    j->tok = t;
    post(j, t, last);
    if (last) end_job(j, end ? "stop" : "length");
    return !last;
  }

  // Takes a queued job into a free slot: restores the slot's snapshot or resets it, encodes the
  // images that still have to run. Throws BadRequest for the request's own problems.
  void admit(Job* j, int slot, size_t from) {
    j->slot = slot;
    slot_info[slot].job = j;
    slot_info[slot].used = ++use_clock;
    active.push_back(j);
    running = static_cast<int>(active.size());
    eng.select(slot);
    const auto& prompt = j->prompt;
    j->body = prompt.size() - 1;
    const int room = capacity - static_cast<int>(prompt.size());
    j->max_new = j->p.max_tokens > 0 ? std::min(j->p.max_tokens, room) : room;
    j->use_spec = spec && eng.has_spec();
    eng.spec_begin(j->use_spec);
    std::vector<ImageSpan> spans;
    for (const auto& im : j->images) spans.push_back({im.slot, im.gh, im.gw});
    if (from > 0 && !eng.restore_prefix()) from = 0;
    if (from == 0) eng.reset();
    if (!j->images.empty() && !eng.has_images()) throw BadRequest("this model runs without image input");
    // rotary positions of every slot, then the features of the images that still have to run
    if (eng.has_images()) eng.set_image_layout(spans);
    std::vector<ImageFeatures> feats;
    const auto te = std::chrono::steady_clock::now();
    for (const auto& im : j->images) {
      if (im.slot < static_cast<int>(from)) continue;
      const int row = feats.empty() ? 0 : feats.back().row + feats.back().count;
      if (row + im.gh * im.gw > image_tokens) throw BadRequest("too many image tokens in one request");
      encode_image(im, row);
      if (im.stride)
        for (int i = 0; i < im.gh; ++i) feats.push_back({im.slot + i * im.stride, im.gw, row + i * im.gw});
      else
        feats.push_back({im.slot, im.gh * im.gw, row});
    }
    j->encode_s = feats.empty() ? 0 : std::chrono::duration<double>(std::chrono::steady_clock::now() - te).count();
    if (eng.has_images()) eng.set_image_features(feats);
    j->features = !feats.empty();
    features_busy |= j->features;
    if (!feats.empty() && j->body - from < kPrefillMin) throw BadRequest("internal: image rows below the prefill size");
    j->reused = static_cast<long>(from);
    j->ran = from;
    slot_info[slot].snap_ok = false;  // until the new snapshot is taken
    j->t_prefill = std::chrono::steady_clock::now();
  }

  // Moves queued jobs into free slots while there are any.
  void admit_pending() {
    for (;;) {
      Job* j = nullptr;
      int slot = -1;
      size_t from = 0;
      {
        std::lock_guard<std::mutex> lk(sched_mu);
        if (pending.empty()) return;
        j = pending.front();
        for (int k = 0; k < static_cast<int>(slot_info.size()); ++k) {
          if (slot_info[k].job) continue;
          const size_t f = reusable(k, j->prompt, j->img_keys);
          if (slot < 0 || f > from || (f == from && slot_info[k].used < slot_info[slot].used)) slot = k, from = f;
        }
        if (slot < 0) return;  // every slot busy
        bool needs_features = false;
        for (const auto& im : j->images) needs_features |= im.slot >= static_cast<int>(from);
        if (needs_features && features_busy) return;  // one prompt with images at a time
        pending.pop_front();
        waiting = static_cast<int>(pending.size());
      }
      try {
        admit(j, slot, from);
      } catch (...) {
        end_job(j, "error", std::current_exception());
      }
    }
  }

  // The prompt's last token: snapshot, then the step that samples the first output token.
  void first_token(Job* j, bool alone) {
    eng.select(j->slot);
    j->prefill_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - j->t_prefill).count();
    if (j->features) {
      eng.set_image_features({});
      j->features = false;
      features_busy = false;
    }
    if (reuse && eng.has_snapshot()) {
      eng.save_prefix();
      SlotInfo& si = slot_info[j->slot];
      si.snap_tokens.assign(j->prompt.begin(), j->prompt.begin() + static_cast<long>(j->body));
      si.snap_images = j->img_keys;
      si.snap_ok = true;
    }
    int32_t out[8];
    eng.step(j->prompt.data() + j->body, 1, j->p.sp, out);
    j->decoding = true;
    if (emit(j, out[0]) && alone && j->use_spec) {
      eng.spec_start(out[0], j->p.sp);
      j->spec_on = true;
    }
  }

  // One round: a slice of the oldest prompt pass, then a decode step of every decoding job.
  void work() {
    for (Job* j : std::vector<Job*>(active))
      if (j->cancel) end_job(j, "abort");
    std::vector<Job*> pre, dec;
    for (Job* j : active) (j->decoding ? dec : pre).push_back(j);
    bool admissible = false;
    {
      std::lock_guard<std::mutex> lk(sched_mu);
      admissible = !pending.empty() && static_cast<int>(active.size()) < static_cast<int>(slot_info.size());
    }
    // alone: speculative cycles
    if (dec.size() == 1 && pre.empty() && !admissible && dec[0]->use_spec) {
      Job* j = dec[0];
      eng.select(j->slot);
      if (!j->spec_on) {  // drafting needs a step of this slot's own first
        int32_t out[8];
        eng.step(&j->tok, 1, j->p.sp, out);
        if (emit(j, out[0])) {
          eng.spec_start(out[0], j->p.sp);
          j->spec_on = true;
        }
        return;
      }
      std::vector<int32_t> got;
      eng.spec_cycle(got);
      for (int32_t t : got)
        if (!emit(j, t)) break;
      return;
    }
    if (!pre.empty()) {
      Job* j = pre.front();
      eng.select(j->slot);
      const size_t left = j->body - j->ran;
      size_t n = dec.empty() ? left : std::min(left, static_cast<size_t>(prefill_slice));
      if (left - n < kPrefillMin) n = left;  // no short rest
      if (n >= kPrefillMin) {
        eng.prefill(j->prompt.data() + j->ran, static_cast<int>(n), j->prompt[j->ran + n]);
      } else if (n > 0) {
        // a few tokens (a reused prefix): recorded 8-row steps beat the eager prefill's launches
        int32_t out[8];
        for (size_t r0 = 0; r0 < n; r0 += 8)
          eng.step(j->prompt.data() + j->ran + r0, static_cast<int>(std::min<size_t>(8, n - r0)), j->p.sp, out);
      }
      j->ran += n;
      if (j->ran == j->body) first_token(j, dec.empty() && pre.size() == 1 && !admissible);
    }
    if (dec.size() == 1) {
      Job* j = dec[0];
      eng.select(j->slot);
      j->spec_on = false;
      int32_t out[8];
      eng.step(&j->tok, 1, j->p.sp, out);
      emit(j, out[0]);
    } else if (dec.size() > 1) {
      std::vector<int> slots;
      std::vector<int32_t> toks, out(dec.size());
      std::vector<LmSampleParams> sps;
      for (Job* j : dec) slots.push_back(j->slot), toks.push_back(j->tok), sps.push_back(j->p.sp), j->spec_on = false;
      eng.step_batch(slots.data(), toks.data(), static_cast<int>(dec.size()), sps.data(), out.data());
      for (size_t i = 0; i < dec.size(); ++i) emit(dec[i], out[i]);
    }
  }

  void engine_loop() {
    for (;;) {
      {
        std::unique_lock<std::mutex> lk(sched_mu);
        sched_cv.wait(lk, [&] { return stopping || !pending.empty() || !active.empty(); });
        if (stopping) {  // fail what is still queued; the running requests finish
          for (Job* j : pending) end_job(j, "error", std::make_exception_ptr(std::runtime_error("the server is stopping")));
          pending.clear();
          waiting = 0;
          if (active.empty()) return;
        }
      }
      admit_pending();
      if (active.empty()) continue;
      try {
        work();
      } catch (...) {  // the engine failed under every running request
        const std::exception_ptr e = std::current_exception();
        for (Job* j : std::vector<Job*>(active)) end_job(j, "error", e);
      }
    }
  }

  // Runs the prompt and generates; on_token(id, last) gets every generated token (the stop token too;
  // last: generation ends after it, by end of turn or length) and returns false to end. Returns
  // "stop" (end of turn), "length" or "abort". Queues the request for the engine thread and waits.
  template <class F>
  std::string generate(const std::vector<int32_t>& prompt, const Params& p, F&& on_token,
                       const std::vector<Image>& images = {}) {
    if (prompt.empty()) throw BadRequest("empty prompt");
    if (static_cast<int>(prompt.size()) >= capacity)
      throw BadRequest("the prompt has " + std::to_string(prompt.size()) + " tokens; this server's context is " +
                       std::to_string(capacity));
    Job j(prompt, p, images);
    for (const auto& im : images) {
      if (im.slot + im.extent() > static_cast<int>(prompt.size() - 1)) throw BadRequest("an image must not end the prompt");
      j.img_keys.emplace_back(im.slot, im.hash);
    }
    {
      std::lock_guard<std::mutex> lk(sched_mu);
      if (stopping) throw std::runtime_error("the server is stopping");
      pending.push_back(&j);
      waiting = static_cast<int>(pending.size());
    }
    sched_cv.notify_one();
    bool aborted = false;
    std::vector<std::pair<int32_t, bool>> got;
    for (;;) {
      bool done;
      {
        std::unique_lock<std::mutex> lk(j.mu);
        j.cv.wait(lk, [&] { return !j.out.empty() || j.finished; });
        got.swap(j.out);
        done = j.finished;
      }
      for (const auto& [t, last] : got)
        if (!aborted && !on_token(t, last)) {
          aborted = true;
          j.cancel = true;
          sched_cv.notify_one();
        }
      got.clear();
      if (done) break;
    }
    reused = j.reused, prefill_s = j.prefill_s, encode_s = j.encode_s;
    if (j.err) std::rethrow_exception(j.err);
    return aborted ? "abort" : j.finish;
  }

  // ---- handlers ------------------------------------------------------------------------------
  void handle(const http::Request& rq, http::Response& rs) {
    try {
      if (!authorized(rq, rs)) return;
      if (rq.method == "GET" && (rq.path == "/health" || rq.path == "/healthz")) {
        rs.send(200, "application/json", "{\"status\":\"ok\"}");
      } else if (rq.method == "GET" && rq.path == "/metrics") {
        rs.send(200, "text/plain; version=0.0.4", metrics_text());
      } else if (rq.method == "GET" && rq.path == "/v1/models") {
        rs.send(200, "application/json",
                "{\"object\":\"list\",\"data\":[{\"id\":" + json::quote(name) +
                    ",\"object\":\"model\",\"created\":0,\"owned_by\":\"crocinfer\",\"max_model_len\":" +
                    std::to_string(capacity) + "}]}");
      } else if (rq.method == "POST" && rq.path == "/v1/chat/completions") {
        if (arch == Arch::Nano) chat_nano(rq, rs);
        else chat(rq, rs);
      } else if (rq.method == "POST" && rq.path == "/v1/completions") {
        completion(rq, rs);
      } else if (rq.method == "POST" && rq.path == "/v1/messages") {
        relayed(rq, rs, true);
      } else if (rq.method == "POST" && rq.path == "/v1/messages/count_tokens") {
        count_tokens(rq, rs);
      } else if (rq.method == "POST" && rq.path == "/v1/responses") {
        relayed(rq, rs, false);
      } else {
        count_error(404);
        rs.send(404, "application/json", error_json("no route " + rq.method + " " + rq.path, "not_found", 404));
      }
    } catch (const BadRequest& e) {
      count_error(400);
      if (!rs.started()) rs.send(400, "application/json", error_json(e.what(), "invalid_request_error", 400));
    } catch (const std::invalid_argument& e) {  // chat rendering
      count_error(400);
      if (!rs.started()) rs.send(400, "application/json", error_json(e.what(), "invalid_request_error", 400));
    } catch (const std::exception& e) {
      std::fprintf(stderr, "request failed: %s\n", e.what());
      count_error(500);
      if (!rs.started()) rs.send(500, "application/json", error_json(e.what(), "internal_error", 500));
    }
  }

  // ---- Anthropic Messages and OpenAI Responses, relayed through the chat handlers ---------------
  // The translated body's thinking settings in the form this model's handler takes: Nano has the
  // three levels of its tekken.json and cannot think less than "low"; Qwen4 maps every spelling.
  void fit_thinking(json::Value& chat) const {
    if (arch != Arch::Nano) return;
    std::string e;
    if (const json::Value* v = field(chat, "reasoning_effort"); v && v->is_string()) e = v->as_string();
    if (const json::Value* v = field(chat, "enable_thinking"); v && v->is_bool() && !v->as_bool() && e.empty()) e = "low";
    chat.set("enable_thinking", json::Value());
    if (e.empty()) return;
    if (e == "none" || e == "off" || e == "disabled" || e == "minimal" || e == "low") e = "low";
    else if (e == "medium" || e == "high") e = "high";
    else if (e == "xhigh" || e == "max" || e == "maximum") e = "max";
    else throw BadRequest("unsupported reasoning effort: " + e);
    chat.set("reasoning_effort", json::Value::make_string(e));
  }

  void relayed(const http::Request& rq, http::Response& rs, bool anthropic) {
    json::Value req;
    std::string bad;
    try {
      req = parse_body(rq);
    } catch (const BadRequest& e) {
      bad = e.what();
    }
    bool stream = false;
    if (bad.empty())
      if (const json::Value* s = field(req, "stream"); s && s->is_bool()) stream = s->as_bool();
    std::unique_ptr<serve::ApiWriter> w;
    if (anthropic) {
      w = std::make_unique<serve::AnthropicWriter>(name, stream);
    } else {
      json::Value echo = json::Value::make_object();
      if (bad.empty())
        for (const char* k : {"instructions", "tools", "tool_choice", "temperature", "top_p", "max_output_tokens",
                              "reasoning", "parallel_tool_calls", "text", "metadata"})
          if (const json::Value* v = req.find(k)) echo.set(k, *v);
      w = std::make_unique<serve::ResponsesWriter>(name, stream, std::move(echo));
    }
    Relay out(rs, *w, stream);
    try {
      if (!bad.empty()) throw BadRequest(bad);
      json::Value chat_body = anthropic ? serve::anthropic_to_chat(req) : serve::responses_to_chat(req);
      fit_thinking(chat_body);
      http::Request inner = rq;  // its path stays the client's, for the request log
      inner.body = json::dump(chat_body);
      if (arch == Arch::Nano) chat_nano(inner, out);
      else chat(inner, out);
    } catch (const BadRequest& e) {
      count_error(400);
      out.fail(400, e.what());
    } catch (const std::invalid_argument& e) {
      count_error(400);
      out.fail(400, e.what());
    } catch (const std::exception& e) {
      std::fprintf(stderr, "request failed: %s\n", e.what());
      count_error(500);
      out.fail(500, e.what());
    }
  }

  // Anthropic's token count: the prompt the request would render, without running it.
  void count_tokens(const http::Request& rq, http::Response& rs) {
    serve::AnthropicWriter w(name, false);
    try {
      json::Value req = parse_body(rq);
      if (!field(req, "max_tokens")) req.set("max_tokens", json::Value::make_int(1));
      json::Value b = serve::anthropic_to_chat(req);
      fit_thinking(b);
      std::vector<Image> images;
      size_t n;
      if (arch == Arch::Nano) {
        const tok::MistralPrompt mp = mchat->render(b.at("messages"), tok::mistral_options_from_request(b));
        n = nano_images(mp, images).size();
      } else {
        bool parse_tools = false;
        n = qwen4_prompt(b, images, parse_tools).size();
      }
      rs.send(200, "application/json", "{\"input_tokens\":" + std::to_string(n) + "}");
    } catch (const BadRequest& e) {
      rs.send(400, "application/json", w.error(400, e.what()));
    } catch (const std::invalid_argument& e) {
      rs.send(400, "application/json", w.error(400, e.what()));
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

  // of the calling thread's last generate(): prompt tokens taken from a snapshot, the time of its
  // prompt pass (before its last token, waits for other requests' steps included)
  static inline thread_local long reused = 0;
  static inline thread_local double prefill_s = 0;
  static constexpr size_t kPrefillMin = 16;

  struct Usage {
    long prompt = 0, completion = 0;
    std::string json() const {
      return "{\"prompt_tokens\":" + std::to_string(prompt) + ",\"completion_tokens\":" + std::to_string(completion) +
             ",\"total_tokens\":" + std::to_string(prompt + completion) + "}";
    }
  };

  // The rendered Qwen4 prompt of a chat completions body, its images widened; parse_tools tells
  // whether the reply is parsed for tool calls.
  std::vector<int32_t> qwen4_prompt(const json::Value& b, std::vector<Image>& images, bool& parse_tools) {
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
    parse_tools = tools && tools->size() > 0;
    if (const json::Value* tc = field(b, "tool_choice"); tc && tc->is_string() && tc->as_string() == "none")
      parse_tools = false;
    if (tools) opt.tools = *tools;
    if (const json::Value* rf = field(b, "response_format")) {
      const json::Value* t = field(*rf, "type");
      if (!t || t->as_string() != "text") throw BadRequest("response_format is not supported (only text)");
    }
    std::vector<int32_t> prompt = tok::render_chat_tokens(tk, messages, opt);
    if (!image_urls.empty()) prompt = expand_images(prompt, image_urls, images);
    return prompt;
  }

  void chat(const http::Request& rq, http::Response& rs) {
    const json::Value b = parse_body(rq);
    std::vector<Image> images;
    bool parse_tools = false;
    const std::vector<int32_t> prompt = qwen4_prompt(b, images, parse_tools);
    const json::Value* tools = field(b, "tools");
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

    if (stream) {
      rs.begin_stream(200, "text/event-stream");
      event("{\"role\":\"assistant\",\"content\":\"\"}", nullptr);
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::string finish = generate(prompt, p, [&](int32_t t, bool) {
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

  // ---- Nano chat: tekken rendering, vLLM's Mistral reasoning / tool-call parsing ----------------
  static std::string nano_delta_json(const serve::MistralDelta& d, const std::string& content) {
    std::string o = "{";
    auto add = [&](const std::string& kv) { o += (o.size() > 1 ? "," : "") + kv; };
    if (!content.empty()) add("\"content\":" + json::quote(content));
    if (d.reasoning) {
      const std::string q = json::quote(*d.reasoning);
      add("\"reasoning_content\":" + q + ",\"reasoning\":" + q);
    }
    if (!d.tool_calls.empty()) {
      std::string a;
      for (const auto& t : d.tool_calls) {
        std::string e = "{\"index\":" + std::to_string(t.index);
        if (!t.id.empty()) e += ",\"id\":" + json::quote(t.id);
        if (t.has_type) e += ",\"type\":\"function\"";
        std::string f;
        if (t.name) f = "\"name\":" + json::quote(*t.name);
        if (t.arguments) f += (f.empty() ? "" : ",") + std::string("\"arguments\":") + json::quote(*t.arguments);
        a += (a.empty() ? "" : ",") + e + ",\"function\":{" + f + "}}";
      }
      add("\"tool_calls\":[" + a + "]");
    }
    return o + "}";
  }

  // Decodes and preprocesses a Nano prompt's images (data: URLs) as mistral_common does and renders
  // the prompt with their [IMG] grids; images[i].slot is where image i's first [IMG] lands.
  std::vector<int32_t> nano_images(const tok::MistralPrompt& mp, std::vector<Image>& images) {
    if (mp.image_urls.empty()) return mchat->tokens(mp, {});
    if (!encode_image) throw BadRequest("this server runs without image input");
    std::vector<std::pair<int, int>> sizes;
    for (size_t k = 0; k < mp.image_urls.size(); ++k) {
      const std::string& url = mp.image_urls[k];
      const std::string what = "image " + std::to_string(k) + ": ";
      std::string mime, err;
      std::vector<uint8_t> bytes;
      if (url.rfind("data:", 0) != 0) throw BadRequest(what + "only data: URLs are supported");
      if (!vision::parse_data_url(url, mime, bytes, err)) throw BadRequest(what + err);
      vision::Image img;
      vision::DecodeOptions dopt;
      dopt.apply_exif_orientation = false;  // mistral_common opens the image as stored
      if (!vision::decode_image(bytes.data(), bytes.size(), img, err, dopt)) throw BadRequest(what + err);
      const tok::MistralImageGrid g = tok::mistral_image_grid(img.width, img.height, mchat->image_config());
      if (g.cols < 1 || g.rows < 1) throw BadRequest(what + "empty image");
      Image im;
      im.gh = g.rows, im.gw = g.cols, im.stride = g.cols + 1;
      vision::mistral_patches(img, g.width, g.height, im.patches);
      im.hash = image_hash(im.patches, im.gh, im.gw);
      sizes.emplace_back(img.width, img.height);
      images.push_back(std::move(im));
    }
    std::vector<int32_t> prompt = mchat->tokens(mp, sizes);
    // image k starts at the k-th [IMG] that follows neither [IMG] nor [IMG_BREAK] (text never encodes
    // to these special tokens)
    const int32_t img_id = tk.special_id("[IMG]"), brk = tk.special_id("[IMG_BREAK]"), end = tk.special_id("[IMG_END]");
    size_t k = 0;
    for (size_t i = 0; i < prompt.size(); ++i) {
      if (prompt[i] != img_id || (i > 0 && (prompt[i - 1] == img_id || prompt[i - 1] == brk))) continue;
      if (k >= images.size()) throw BadRequest("internal: more image grids than images");
      Image& im = images[k++];
      im.slot = static_cast<int>(i);
      for (int r = 0; r < im.gh; ++r)  // the layout the features are mapped onto
        for (int c = 0; c <= im.gw; ++c) {
          const size_t j = i + static_cast<size_t>(r) * im.stride + c;
          const int32_t want = c < im.gw ? img_id : (r + 1 < im.gh ? brk : end);
          if (j >= prompt.size() || prompt[j] != want) throw BadRequest("internal: unexpected image token layout");
        }
    }
    if (k != images.size()) throw BadRequest("internal: fewer image grids than images");
    return prompt;
  }

  void chat_nano(const http::Request& rq, http::Response& rs) {
    const json::Value b = parse_body(rq);
    const json::Value* msgs = field(b, "messages");
    if (!msgs || !msgs->is_array() || msgs->size() == 0) throw BadRequest("messages must be a non-empty array");
    // the request checks and rendering throw std::invalid_argument (400) where vLLM rejects
    const tok::MistralChatOptions mo = tok::mistral_options_from_request(b);
    const tok::MistralPrompt mp = mchat->render(*msgs, mo);
    std::vector<Image> images;
    const std::vector<int32_t> prompt = nano_images(mp, images);
    const serve::MistralToolOptions topt = serve::MistralToolOptions::from_request(b);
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
    // Deltas (the stream, and stop strings for both modes); the complete message when not streaming.
    serve::MistralOutput deltas(tk, topt, true);
    deltas.set_prompt(prompt);
    std::unique_ptr<serve::MistralOutput> full;
    if (!stream) {
      full = std::make_unique<serve::MistralOutput>(tk, topt, false);
      full->set_prompt(prompt);
    }
    serve::StopFilter stop(p.stop);
    bool stopped_by_string = false;
    std::string final_delta;  // the last token's delta, sent with the finish reason

    auto event = [&](const std::string& delta, const char* finish) {
      std::string e = "data: " + head + "{\"index\":0,\"delta\":" + delta + ",\"logprobs\":null,\"finish_reason\":" +
                      (finish ? std::string("\"") + finish + "\"" : std::string("null")) + "}]";
      if (usage_every) e += ",\"usage\":" + usage.json();
      e += "}\n\n";
      return rs.chunk(e);
    };
    // A parsed delta: content through the stop filter; streamed now, or held when it is the last.
    auto emit = [&](const std::optional<serve::MistralDelta>& d, bool last) -> bool {
      std::string content;
      if (d && d->content) content = stop.push(*d->content);
      if (last) content += stop.flush();
      if (!stream) return true;
      if (!d && content.empty()) return true;
      const std::string j = nano_delta_json(d ? *d : serve::MistralDelta{}, content);
      if (last) {
        final_delta = j;
        return true;
      }
      return j == "{}" || event(j, nullptr);
    };

    if (stream) {
      rs.begin_stream(200, "text/event-stream");
      event("{\"role\":\"assistant\",\"content\":\"\"}", nullptr);
    }
    const auto t0 = std::chrono::steady_clock::now();
    bool ended = false;
    std::string finish = generate(prompt, p, [&](int32_t t, bool last) {
      ++usage.completion;
      if (full) full->push(t, last);
      if (!emit(deltas.push(t, last), last)) return false;
      ended = last;
      if (stop.stopped()) {
        stopped_by_string = true;
        return false;
      }
      if (!stream && (usage.completion & 31) == 0 && peer_gone(rs.fd())) return false;
      return true;
    }, images);
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (stopped_by_string) finish = "stop";
    if (finish == "abort") {
      log(rq, usage, secs, "client gone");
      return;
    }
    if (!ended) {  // a stop string (or nothing generated): flush the parsers
      if (full) full->finish();
      emit(deltas.finish(), true);
    }

    if (stream) {
      const std::string fr = deltas.finish_reason(finish);
      log(rq, usage, secs, fr.c_str());
      event(final_delta.empty() ? "{}" : final_delta, fr.c_str());
      if (include_usage)
        rs.chunk("data: {\"id\":\"" + id + "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
                 ",\"model\":" + json::quote(name) + ",\"choices\":[],\"usage\":" + usage.json() + "}\n\n");
      rs.chunk("data: [DONE]\n\n");
      rs.finish();
      return;
    }
    const serve::MistralMessage m = full->message();
    const std::string fr = full->finish_reason(finish);
    log(rq, usage, secs, fr.c_str());
    std::optional<std::string> content = m.content;
    if (content && !p.stop.empty()) {  // cut at the first stop string, as the stream was
      serve::StopFilter f(p.stop);
      content = f.push(*content) + f.flush();
    }
    const std::string rq_json = m.reasoning ? json::quote(*m.reasoning) : "null";
    std::string msg = "{\"role\":\"assistant\",\"content\":" + (content ? json::quote(*content) : std::string("null")) +
                      ",\"reasoning_content\":" + rq_json + ",\"reasoning\":" + rq_json + ",\"tool_calls\":[";
    for (size_t i = 0; i < m.tool_calls.size(); ++i)
      msg += (i ? ",{" : "{") + std::string("\"id\":") + json::quote(m.tool_calls[i].id) +
             ",\"type\":\"function\",\"function\":{\"name\":" + json::quote(m.tool_calls[i].name) +
             ",\"arguments\":" + json::quote(m.tool_calls[i].arguments) + "}}";
    msg += "]}";
    rs.send(200, "application/json",
            "{\"id\":\"" + id + "\",\"object\":\"chat.completion\",\"created\":" + std::to_string(created) +
                ",\"model\":" + json::quote(name) + ",\"choices\":[{\"index\":0,\"message\":" + msg +
                ",\"logprobs\":null,\"finish_reason\":\"" + fr + "\"}],\"usage\":" + usage.json() + "}");
  }

  void completion(const http::Request& rq, http::Response& rs) {
    const json::Value b = parse_body(rq);
    const json::Value* pv = field(b, "prompt");
    if (!pv) throw BadRequest("prompt is required");
    std::vector<int32_t> prompt;
    // Nano: mistral_common's encode(text, bos=True) (text never yields control tokens); Qwen4 as before
    auto encode = [&](const std::string& text) {
      if (arch != Arch::Nano) return tk.encode(text, true);
      std::vector<int32_t> ids{mchat->bos};
      tk.encode(text, false, ids);
      return ids;
    };
    if (pv->is_string()) {
      prompt = encode(pv->as_string());
    } else if (pv->is_array() && pv->size() > 0 && (*pv)[0].is_int()) {
      for (const auto& x : pv->as_array()) {
        const int64_t t = x.as_int();
        if (t < 0 || t >= tk.vocab_size()) throw BadRequest("token id out of range");
        prompt.push_back(static_cast<int32_t>(t));
      }
    } else if (pv->is_array() && pv->size() == 1 && (*pv)[0].is_string()) {
      prompt = encode((*pv)[0].as_string());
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
    if (stream) rs.begin_stream(200, "text/event-stream");
    const auto t0 = std::chrono::steady_clock::now();
    std::string finish = generate(prompt, p, [&](int32_t t, bool) {
      ++usage.completion;
      const bool end = !p.ignore_eos && is_end_id(t);
      // Nano: control tokens are not text (vLLM's skip_special_tokens default)
      const bool skip = end || (arch == Arch::Nano && tk.is_special(t));
      if (!skip && !send_text(stop.push(dec.push(t)))) return false;
      if (stop.stopped()) {
        stopped_by_string = true;
        return false;
      }
      if (!stream && (usage.completion & 31) == 0 && peer_gone(rs.fd())) return false;
      return true;
    });
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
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
    const double dec = std::max(secs - prefill_s - encode_s, 1e-9);  // secs is the whole request
    {
      std::lock_guard<std::mutex> g(metrics.mu);
      ++metrics.requests[{rq.path, how}];
      metrics.prompt += u.prompt, metrics.reused += reused, metrics.generated += u.completion;
      metrics.prefill_s += prefill_s, metrics.decode_s += dec, metrics.encode_s += encode_s;
    }
    std::fprintf(stderr, "%s: prompt %ld (%ld reused, %ld run in %.2f s, %.0f tok/s%s), generated %ld in %.2f s (%.1f tok/s), %s\n",
                 rq.path.c_str(), u.prompt, reused, ran, prefill_s, ran / std::max(prefill_s, 1e-9),
                 encode_s > 0 ? (", images encoded in " + std::to_string(static_cast<int>(encode_s * 1000)) + " ms").c_str() : "",
                 u.completion, dec, u.completion / dec, how);
  }
};

// --api-key, else CROCINFER_API_KEY (which keeps the key out of the process list).
std::string api_key_arg(int argc, char** argv) {
  std::string k = arg(argc, argv, "--api-key");
  if (k.empty())
    if (const char* e = std::getenv("CROCINFER_API_KEY")) k = e;
  return k;
}

http::Server* g_server = nullptr;
void on_signal(int) {
  if (g_server) g_server->stop();
}

// config.json: Qwen4; params.json + tekken.json without config.json: NemoChonk Nano.
Arch detect_arch(const std::string& dir) {
  if (!std::filesystem::is_directory(dir))
    throw std::runtime_error("model directory " + dir + " not found (--model: the checkpoint directory)");
  auto exists = [&](const char* f) { return std::ifstream(dir + "/" + f).good(); };
  if (exists("config.json")) return Arch::Qwen4;
  if (exists("params.json") && exists("tekken.json")) return Arch::Nano;
  throw std::runtime_error("cannot tell the model type of " + dir +
                           " (config.json: Qwen4-35B-A3B; params.json + tekken.json: NemoChonk Nano)");
}

int run_server(Server& s, const std::string& host, int port, const std::function<void()>& cleanup = {}) {
  http::Server http(host, port, [&](const http::Request& rq, http::Response& rs) { s.handle(rq, rs); });
  g_server = &http;
  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);
  const int par = s.eng.slots();
  std::fprintf(stderr, "listening on %s:%d (crocinfer %s, model %s, context %d%s%s)\n", host.c_str(), port, CROCINFER_VERSION,
               s.name.c_str(), s.capacity, par > 1 ? (", " + std::to_string(par) + " requests at once").c_str() : "",
               s.api_key.empty() ? "" : ", API key required");
  s.start_engine();
  http.run();
  std::fprintf(stderr, "stopping\n");
  s.stop_engine();  // lets the running requests end
  if (cleanup) cleanup();
  return 0;
}

int run_nano(int argc, char** argv, const std::string& packs, const std::string& model_dir, const std::string& host,
             int port, int capacity) {
  const auto tk = tok::Tokenizer::from_dir(model_dir);
  model::NanoOptions opt;
  opt.capacity = capacity;
  opt.prefill_chunk = int_arg(argc, argv, "--prefill-chunk", opt.prefill_chunk);
  opt.slots = int_arg(argc, argv, "--parallel", 1);
  if (opt.slots < 1 || opt.slots > model::NanoDims::kMaxM) throw std::runtime_error("--parallel must be 1..8");
  // The vision weights are read from the checkpoint while the language model loads: that needs no
  // card, and out of the page cache it is seconds of reading on its own.
  const bool images = arg(argc, argv, "--images", "1") != "0";
  std::future<model::NanoVisionWeights> vision_read;
  if (images) vision_read = std::async(std::launch::async, [&] { return model::NanoVisionWeights::read(model_dir); });
  rt::Cluster cl(2, false);
  model::Nano nano(cl, packs, opt);
  std::fprintf(stderr, "loaded in %.1f s (%s)\n", nano.load_seconds(), cl.free_summary().c_str());
  NanoEngine eng(nano);
  Server s(eng, Arch::Nano, tk, arg(argc, argv, "--served-model-name", "nemochonk-nano"), opt.capacity);
  s.api_key = api_key_arg(argc, argv);
  s.mchat = std::make_unique<tok::MistralChat>(tok::MistralChat::from_dir(tk, model_dir));
  s.end_ids = {tk.eos_id()};  // </s>
  s.defaults.temperature = 1.0f, s.defaults.top_p = 1.0f, s.defaults.top_k = 0, s.defaults.min_p = 0.005f;
  s.spec = arg(argc, argv, "--spec", "1") != "0";
  s.reuse = arg(argc, argv, "--reuse", "1") != "0";
  s.prefill_slice = std::max(64, int_arg(argc, argv, "--prefill-slice", s.prefill_slice));
  eng.spec_cfg.drafts = int_arg(argc, argv, "--drafts", eng.spec_cfg.drafts);
  std::fprintf(stderr, "speculative decoding: %s\n",
               s.spec ? ("MTP, " + std::to_string(eng.spec_cfg.drafts) + " drafts per cycle").c_str() : "off");
  // Vision encoder on card 0 with its weights in host memory, streamed to the card per image (the
  // cards have no room for 3.3 GB at long contexts); its activations use the prefill workspaces,
  // idle between requests. Feature rows in host memory, up to --image-tokens per request.
  std::unique_ptr<model::NanoVision> vis;
  std::vector<uint16_t> features;
  if (images) {
    const auto tv = std::chrono::steady_clock::now();
    std::vector<model::NanoVision::Region> lend;
    for (const auto& sc : nano.rank0_scratch()) lend.push_back({sc.p, sc.bytes, sc.zero_after});
    vis = std::make_unique<model::NanoVision>(nano.rank0_queue(), model_dir, lend, 12100, vision_read.get());
    s.image_tokens = int_arg(argc, argv, "--image-tokens", 16384);
    if (s.image_tokens < 64) throw std::runtime_error("--image-tokens must be >= 64");
    features.resize(static_cast<size_t>(s.image_tokens) * 3072);
    eng.features = features.data();
    s.encode_image = [&](const Server::Image& im, int row) {
      const std::string why = vis->check(2 * im.gh, 2 * im.gw);
      if (!why.empty()) throw BadRequest("image: " + why);
      vis->encode(im.patches.data(), 2 * im.gh, 2 * im.gw, features.data() + static_cast<size_t>(row) * 3072);
    };
    std::fprintf(stderr, "vision encoder loaded in %.1f s (%.1f GB host, %.0f MB on card 0 of which %.0f MB its own; %s)\n",
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - tv).count(), vis->host_bytes() / 1e9,
                 vis->device_bytes() / 1e6, vis->own_device_bytes() / 1e6, cl.free_summary().c_str());
  }
  return run_server(s, host, port);
}

}  // namespace

int main(int argc, char** argv) {
  const std::string packs = arg(argc, argv, "--packs"), model_dir = arg(argc, argv, "--model");
  bool help = false;
  for (int i = 1; i < argc; ++i) {
    help |= std::string(argv[i]) == "--help" || std::string(argv[i]) == "-h";
    if (std::string(argv[i]) == "--version") {
      std::printf("crocinfer-serve %s\n", CROCINFER_VERSION);
      return 0;
    }
    // The Level Zero GPUs and their indices for ONEAPI_DEVICE_SELECTOR, in sycl-ls's line format
    // (sycl-ls is not in the release image); run it with ONEAPI_DEVICE_SELECTOR=level_zero:*.
    if (std::string(argv[i]) == "--list-devices") {
      for (const auto& p : sycl::platform::get_platforms()) {
        if (p.get_backend() != sycl::backend::ext_oneapi_level_zero) continue;
        int n = 0;
        for (const auto& d : p.get_devices(sycl::info::device_type::gpu))
          std::printf("[level_zero:gpu][level_zero:%d] %s\n", n++, d.get_info<sycl::info::device::name>().c_str());
      }
      return 0;
    }
  }
  if (help || packs.empty() || model_dir.empty()) {
    std::fprintf(help ? stdout : stderr,
                 "usage: crocinfer-serve --packs DIR --model DIR [--host 127.0.0.1] [--port 8000] [--capacity 8192]\n"
                 "                 [--served-model-name NAME] [--spec 1] [--reuse 1] [--prefill-chunk N]\n"
                 "                 [--api-key KEY (or CROCINFER_API_KEY)] [--version] [--list-devices]\n"
                 "                 Qwen4: [--max-draft 7] [--images 1] [--image-max-pixels 4194304]\n"
                 "                 NemoChonk Nano: [--drafts 2] [--images 1] [--image-tokens 16384] [--parallel 1]\n"
                 "                 [--prefill-slice 1024]\n"
                 "  --model     checkpoint directory: config.json -> Qwen4-35B-A3B, params.json + tekken.json -> Nano\n"
                 "  --packs     directory with qwen4-35b-a3b.{rank0,rank1,host}.b70pack or\n"
                 "              nano-95b-a7b.{rank0,rank1,host}.b70pack (made by crocinfer-pack)\n"
                 "  --capacity  context length in tokens: a multiple of 64, at most %d (Qwen4) or %d (Nano)\n"
                 "  --parallel  Nano: requests decoded at once (1..8), each with --capacity tokens of its own\n"
                 "              (memory for the caches grows with it); later ones wait\n"
                 "Needs two Arc Pro B70 cards (ONEAPI_DEVICE_SELECTOR=level_zero:0,1); Qwen4 also runs on one\n"
                 "card from packs made with crocinfer-pack --world 1 --experts-mxfp4.\n",
                 kQsaMaxCapacity, kNanoMaxCapacity);
    return help ? 0 : 2;
  }
  try {
    const std::string host = arg(argc, argv, "--host", "127.0.0.1");
    const int port = int_arg(argc, argv, "--port", 8000);
    if (port < 1 || port > 65535) throw std::runtime_error("--port " + std::to_string(port) + ": must be 1..65535");
    const Arch arch = detect_arch(model_dir);
    // Argument and file checks before any GPU work, so that mistakes fail in a second.
    const int capacity = int_arg(argc, argv, "--capacity", 8192);
    const int max_capacity = arch == Arch::Nano ? kNanoMaxCapacity : kQsaMaxCapacity;
    if (capacity < 64 || capacity % 64 || capacity > max_capacity)
      throw std::runtime_error("--capacity " + std::to_string(capacity) + ": must be a multiple of 64 in 64.." +
                               std::to_string(max_capacity) + " for " +
                               (arch == Arch::Nano ? "NemoChonk Nano" : "Qwen4-35B-A3B"));
    const int cards = io::require_pack_set(packs, arch == Arch::Nano ? "nano-95b-a7b" : "qwen4-35b-a3b");
    if (arch == Arch::Nano) return run_nano(argc, argv, packs, model_dir, host, port, capacity);
    const auto tk = tok::Tokenizer::from_dir(model_dir);
    model::Qwen4Options opt;
    opt.capacity = capacity;
    opt.prefill_chunk = int_arg(argc, argv, "--prefill-chunk", opt.prefill_chunk);
    rt::Cluster cl(cards, false);  // Qwen4: one card or two, as the packs were made
    model::Qwen4 qwen(cl, packs, opt);
    std::fprintf(stderr, "loaded in %.1f s (%s)\n", qwen.load_seconds(), cl.free_summary().c_str());
    Qwen4Engine eng(qwen);
    // Vision tower on both cards: each encodes into its own feature buffer (a few ms per image beats
    // a peer copy of the features). One image at a time, up to --image-max-pixels.
    const bool images = arg(argc, argv, "--images", "1") != "0";
    const int64_t max_pixels = int_arg(argc, argv, "--image-max-pixels", 4194304);
    const int max_patches = static_cast<int>(std::min<int64_t>(max_pixels / 256, 4 * opt.image_tokens));
    std::vector<std::unique_ptr<model::Qwen4Vision>> vis;
    std::vector<uint16_t*> patch_dev;
    if (images) {
      const auto tv = std::chrono::steady_clock::now();
      for (int r = 0; r < cl.world(); ++r) {
        vis.push_back(std::make_unique<model::Qwen4Vision>(cl.q[r], model_dir, max_patches));
        patch_dev.push_back(sycl::aligned_alloc_device<uint16_t>(64, static_cast<size_t>(max_patches) * 1536, cl.q[r]));
        if (!patch_dev.back())
          throw std::runtime_error(rt::device_alloc_error("vision", r, static_cast<size_t>(max_patches) * 1536 * 2, false) +
                                   "; --images 0 turns image input off");
      }
      std::fprintf(stderr, "vision tower loaded in %.1f s (up to %d patches per image)\n",
                   std::chrono::duration<double>(std::chrono::steady_clock::now() - tv).count(), max_patches);
    }
    Server s(eng, Arch::Qwen4, tk, arg(argc, argv, "--served-model-name", "qwen4-35b-a3b"), opt.capacity);
    s.api_key = api_key_arg(argc, argv);
    s.end_ids = {tk.eos_id(), tk.pad_id()};  // <|im_end|>, <|endoftext|>
    s.spec = arg(argc, argv, "--spec", "1") != "0";
    s.reuse = arg(argc, argv, "--reuse", "1") != "0";
    eng.spec_cfg.max_draft = int_arg(argc, argv, "--max-draft", eng.spec_cfg.max_draft);
    s.image_tokens = opt.image_tokens;
    if (images)
      s.encode_image = [&](const Server::Image& im, int row) {
        const std::vector<std::array<int, 3>> grid{{1, 2 * im.gh, 2 * im.gw}};
        const std::string why = vis[0]->check(grid);
        if (!why.empty()) throw BadRequest("image: " + why);
        std::vector<sycl::event> ev;
        for (int r = 0; r < cl.world(); ++r) {
          cl.q[r].memcpy(patch_dev[r], im.patches.data(), im.patches.size() * 2);
          ev.push_back(vis[r]->encode(cl.q[r], patch_dev[r], grid, qwen.image_buffer(r) + static_cast<size_t>(row) * 2048));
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
    return run_server(s, host, port, [&] {
      for (int r = 0; r < static_cast<int>(patch_dev.size()); ++r) sycl::free(patch_dev[r], cl.q[r]);
    });
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}

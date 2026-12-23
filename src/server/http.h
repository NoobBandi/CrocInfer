// SPDX-License-Identifier: Apache-2.0
// Minimal HTTP/1.1 server for the OpenAI-compatible endpoint (behind a local proxy such as
// llama-swap, not exposed directly): one thread per connection, one request per connection
// (responses carry "Connection: close"), request bodies by Content-Length only. Responses are
// either complete (Content-Length) or streamed with chunked transfer encoding (server-sent events).
#pragma once

#include <atomic>
#include <cstddef>
#include <functional>
#include <map>
#include <string>

namespace crocinfer::http {

struct Request {
  std::string method, path, query;     // path without the query string
  std::map<std::string, std::string> headers;  // names lower-cased
  std::string body;
};

// The handlers write through this; a subclass can rewrite what they write (the Anthropic and
// Responses APIs relay the chat completions handlers' stream, server/api_adapters.h).
class Response {
 public:
  explicit Response(int fd) : fd_(fd) {}
  virtual ~Response() = default;
  // Complete response. Returns false once the peer is gone.
  virtual bool send(int status, const std::string& content_type, const std::string& body);
  // Streaming: headers once, then chunks; finish() writes the terminating chunk.
  virtual bool begin_stream(int status, const std::string& content_type);
  virtual bool chunk(const std::string& data);
  virtual bool finish();
  virtual bool started() const { return started_; }
  bool broken() const { return broken_; }
  int fd() const { return fd_; }

 private:
  bool write_all(const char* p, size_t n);
  int fd_;
  bool started_ = false, broken_ = false;
};

using Handler = std::function<void(const Request&, Response&)>;

class Server {
 public:
  // Binds and listens (throws on failure); run() then accepts until stop().
  Server(const std::string& host, int port, Handler h, size_t max_body = size_t(64) << 20);
  ~Server();
  void run();
  void stop();

 private:
  void serve(int fd);
  int listen_fd_ = -1;
  Handler handler_;
  size_t max_body_;
  std::atomic<bool> stop_{false};
};

const char* status_text(int status);

}  // namespace crocinfer::http

// SPDX-License-Identifier: Apache-2.0
#include "server/http.h"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace crocinfer::http {

const char* status_text(int status) {
  switch (status) {
    case 200: return "OK";
    case 400: return "Bad Request";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 411: return "Length Required";
    case 413: return "Payload Too Large";
    case 431: return "Request Header Fields Too Large";
    case 500: return "Internal Server Error";
    case 503: return "Service Unavailable";
    default: return "Unknown";
  }
}

bool Response::write_all(const char* p, size_t n) {
  if (broken_) return false;
  while (n > 0) {
    const ssize_t w = ::send(fd_, p, n, MSG_NOSIGNAL);
    if (w < 0) {
      if (errno == EINTR) continue;
      broken_ = true;
      return false;
    }
    p += w;
    n -= static_cast<size_t>(w);
  }
  return true;
}

bool Response::send(int status, const std::string& content_type, const std::string& body) {
  char head[256];
  const int n = std::snprintf(head, sizeof head,
                              "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
                              status, status_text(status), content_type.c_str(), body.size());
  started_ = true;
  return write_all(head, static_cast<size_t>(n)) && write_all(body.data(), body.size());
}

bool Response::begin_stream(int status, const std::string& content_type) {
  char head[256];
  const int n = std::snprintf(head, sizeof head,
                              "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nCache-Control: no-cache\r\n"
                              "Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
                              status, status_text(status), content_type.c_str());
  started_ = true;
  return write_all(head, static_cast<size_t>(n));
}

bool Response::chunk(const std::string& data) {
  if (data.empty()) return !broken_;
  char len[32];
  const int n = std::snprintf(len, sizeof len, "%zx\r\n", data.size());
  return write_all(len, static_cast<size_t>(n)) && write_all(data.data(), data.size()) && write_all("\r\n", 2);
}

bool Response::finish() { return write_all("0\r\n\r\n", 5); }

Server::Server(const std::string& host, int port, Handler h, size_t max_body)
    : handler_(std::move(h)), max_body_(max_body) {
  addrinfo hints{}, *res = nullptr;
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_flags = AI_PASSIVE;
  const std::string ps = std::to_string(port);
  if (getaddrinfo(host.empty() ? nullptr : host.c_str(), ps.c_str(), &hints, &res) != 0 || !res)
    throw std::runtime_error("http: cannot resolve " + host);
  listen_fd_ = ::socket(res->ai_family, res->ai_socktype, res->ai_protocol);
  if (listen_fd_ < 0) {
    freeaddrinfo(res);
    throw std::runtime_error("http: socket failed");
  }
  const int one = 1;
  setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
  if (::bind(listen_fd_, res->ai_addr, res->ai_addrlen) != 0 || ::listen(listen_fd_, 64) != 0) {
    const std::string err = std::strerror(errno);
    freeaddrinfo(res);
    ::close(listen_fd_);
    throw std::runtime_error("http: cannot listen on " + host + ":" + ps + ": " + err);
  }
  freeaddrinfo(res);
}

Server::~Server() {
  if (listen_fd_ >= 0) ::close(listen_fd_);
}

void Server::stop() { stop_ = true; }

void Server::run() {
  while (!stop_) {
    pollfd pf{listen_fd_, POLLIN, 0};
    if (::poll(&pf, 1, 200) <= 0) continue;
    const int fd = ::accept(listen_fd_, nullptr, nullptr);
    if (fd < 0) continue;
    const int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    std::thread([this, fd] {
      try {
        serve(fd);
      } catch (...) {
      }
      ::close(fd);
    }).detach();
  }
}

namespace {

std::string lower(std::string s) {
  for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

std::string trim(const std::string& s) {
  size_t a = 0, b = s.size();
  while (a < b && (s[a] == ' ' || s[a] == '\t')) ++a;
  while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r')) --b;
  return s.substr(a, b - a);
}

}  // namespace

void Server::serve(int fd) {
  timeval tv{30, 0};  // a client that stalls mid-request is dropped
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
  Response res(fd);
  std::string buf;
  size_t head_end = std::string::npos;
  char tmp[16384];
  while (head_end == std::string::npos) {
    const ssize_t r = ::recv(fd, tmp, sizeof tmp, 0);
    if (r <= 0) return;
    buf.append(tmp, static_cast<size_t>(r));
    head_end = buf.find("\r\n\r\n");
    if (head_end == std::string::npos && buf.size() > 65536) {
      res.send(431, "text/plain", "headers too large\n");
      return;
    }
  }
  Request req;
  {
    size_t p = 0, e = buf.find("\r\n");
    const std::string line = buf.substr(0, e);
    const size_t s1 = line.find(' '), s2 = line.rfind(' ');
    if (s1 == std::string::npos || s2 == s1) {
      res.send(400, "text/plain", "bad request line\n");
      return;
    }
    req.method = line.substr(0, s1);
    std::string target = line.substr(s1 + 1, s2 - s1 - 1);
    const size_t qm = target.find('?');
    if (qm != std::string::npos) req.query = target.substr(qm + 1), target.resize(qm);
    req.path = target;
    p = e + 2;
    while (p < head_end) {
      e = buf.find("\r\n", p);
      const std::string h = buf.substr(p, e - p);
      const size_t c = h.find(':');
      if (c != std::string::npos) req.headers[lower(trim(h.substr(0, c)))] = trim(h.substr(c + 1));
      p = e + 2;
    }
  }
  size_t len = 0;
  if (auto it = req.headers.find("content-length"); it != req.headers.end()) {
    try {
      len = std::stoull(it->second);
    } catch (...) {
      res.send(400, "text/plain", "bad content-length\n");
      return;
    }
  } else if (req.headers.count("transfer-encoding")) {
    res.send(411, "text/plain", "chunked request bodies are not supported\n");
    return;
  }
  if (len > max_body_) {
    res.send(413, "text/plain", "body too large\n");
    return;
  }
  req.body = buf.substr(head_end + 4);
  while (req.body.size() < len) {
    const ssize_t r = ::recv(fd, tmp, sizeof tmp, 0);
    if (r <= 0) return;
    req.body.append(tmp, static_cast<size_t>(r));
  }
  req.body.resize(len);
  handler_(req, res);
}

}  // namespace crocinfer::http

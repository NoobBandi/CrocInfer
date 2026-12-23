// SPDX-License-Identifier: Apache-2.0
// crocinfer-pack: converts the Qwen4-35B-A3B safetensors checkpoint into tensor-parallel pack files, one per
// card plus one host file for the PLE n-gram table (format: docs/PACK.md, src/io/pack_format.h).
//
//   crocinfer-pack --model DIR --inventory            every source tensor (TSV) and a pattern summary
//   crocinfer-pack --model DIR --plan                 the pack plan of every output file and a byte summary
//   crocinfer-pack --model DIR --out DIR [--ranks 0,1,host] [--threads N]
//                                               write <out>/<prefix>.rank{0,1}.b70pack, <prefix>.host.b70pack
//   --dense-fp8 [--dense-fp8-min-numel N] [--dense-fp8-skip REGEX]
//                                               store the BF16 dense projections as FP8 e4m3 KN with
//                                               per-column scales (tools/pack_plan.h PlanOptions)
//   --experts-mxfp4                             requantize the routed experts to MXFP4 (about half the
//                                               bytes; read by moe_mxfp4)
//   crocinfer-pack --verify FILE...                   re-check header, directory and every tensor CRC
//
// Every source tensor except the vision tower must be consumed by some output file; the run fails
// otherwise, so a checkpoint with unexpected tensors cannot be packed silently incomplete.
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <regex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "io/crc32c.h"
#include "io/json.h"
#include "io/pack_format.h"
#include "io/pack_reader.h"
#include "io/safetensors.h"
#include "tools/nano_pack_plan.h"
#include "tools/pack_plan.h"

using namespace crocinfer;
namespace fs = std::filesystem;

namespace {

bool g_nano = false;  // the model directory holds params.json (NemoChonk Nano, tools/nano_pack_plan.h)

struct Args {
  std::string model, out, prefix = "qwen4-35b-a3b";
  std::vector<int> ranks;  // kHostRank for the host file
  int world = 2;
  int threads = 0;
  bool inventory = false, plan = false, verify = false;
  std::vector<std::string> verify_files;
  pack::PlanOptions opt;
};

[[noreturn]] void usage() {
  std::fprintf(stderr,
               "usage: crocinfer-pack --model DIR (--inventory | --plan | --out DIR [--ranks 0,1,host] [--prefix NAME])\n"
               "                [--world 2|1] [--threads N] [--dense-fp8 [--dense-fp8-min-numel N] [--dense-fp8-skip REGEX]]\n"
               "                [--experts-mxfp4]   (--world 1: Qwen4 on one card, needs --experts-mxfp4 to fit)\n"
               "       crocinfer-pack --verify FILE...\n");
  std::exit(2);
}

Args parse_args(int argc, char** argv) {
  Args a;
  bool ranks_given = false;
  for (int i = 1; i < argc; ++i) {
    std::string s = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) usage();
      return argv[++i];
    };
    if (s == "--model") a.model = next();
    else if (s == "--out") a.out = next();
    else if (s == "--prefix") a.prefix = next();
    else if (s == "--world") a.world = std::stoi(next());
    else if (s == "--threads") a.threads = std::stoi(next());
    else if (s == "--inventory") a.inventory = true;
    else if (s == "--plan") a.plan = true;
    else if (s == "--verify") a.verify = true;
    else if (s == "--dense-fp8") a.opt.dense_fp8 = true;
    else if (s == "--experts-mxfp4") a.opt.experts_mxfp4 = true;
    else if (s == "--dense-fp8-min-numel") a.opt.dense_fp8_min_numel = std::stoll(next());
    else if (s == "--dense-fp8-skip") a.opt.dense_fp8_skip = next();
    else if (s == "--ranks") {
      ranks_given = true;
      std::string v = next();
      size_t p = 0;
      while (p <= v.size()) {
        size_t q = v.find(',', p);
        if (q == std::string::npos) q = v.size();
        std::string t = v.substr(p, q - p);
        if (t == "host") a.ranks.push_back(pack::kHostRank);
        else if (!t.empty()) a.ranks.push_back(std::stoi(t));
        p = q + 1;
      }
    } else if (a.verify && s[0] != '-') a.verify_files.push_back(s);
    else usage();
  }
  if (a.threads <= 0) a.threads = std::max(1u, std::thread::hardware_concurrency());
  if (!ranks_given) {
    for (int r = 0; r < a.world; ++r) a.ranks.push_back(r);
    a.ranks.push_back(pack::kHostRank);
  }
  if (a.verify ? a.verify_files.empty() : a.model.empty()) usage();
  if (!a.verify && !a.inventory && !a.plan && a.out.empty()) usage();
  return a;
}

std::string shape_str(const std::vector<int64_t>& s) {
  std::string o = "[";
  for (size_t i = 0; i < s.size(); ++i) o += (i ? ", " : "") + std::to_string(s[i]);
  return o + "]";
}

std::string gb(uint64_t b) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%.3f", b / 1e9);
  return buf;
}

std::string file_label(int rank) { return rank == pack::kHostRank ? "host" : "rank" + std::to_string(rank); }

void inventory(const io::SafetensorsModel& m) {
  std::printf("# name\tdtype\tshape\tbytes\n");
  for (const auto* t : m.tensors()) std::printf("%s\t%s\t%s\t%zu\n", t->name.c_str(), t->dtype_str.c_str(), t->shape_str().c_str(), t->nbytes);
  // Pattern summary: digits of layer / expert / shard indices replaced by N.
  struct Agg {
    size_t count = 0, bytes = 0;
    std::string dtype, shape;
  };
  std::map<std::string, Agg> agg;
  const std::regex num(R"(\.\d+\.)");
  for (const auto* t : m.tensors()) {
    std::string p = std::regex_replace(t->name, num, ".N.");
    p = std::regex_replace(p, num, ".N.");
    p = std::regex_replace(p, std::regex(R"(shard_\d+)"), "shard_N");
    auto& a = agg[p];
    a.count++;
    a.bytes += t->nbytes;
    a.dtype = t->dtype_str;
    a.shape = t->shape_str();
  }
  std::fprintf(stderr, "%zu tensors, %s GB in %zu files\n", m.tensors().size(), gb(m.total_bytes()).c_str(), m.files().size());
  std::fprintf(stderr, "%-90s %7s %-8s %-18s %10s\n", "pattern", "count", "dtype", "shape", "GB");
  for (const auto& [p, a] : agg)
    std::fprintf(stderr, "%-90s %7zu %-8s %-18s %10s\n", p.c_str(), a.count, a.dtype.c_str(), a.shape.c_str(), gb(a.bytes).c_str());
}

// Fails unless every non-ignored source tensor is read by some output file.
void check_coverage(const io::SafetensorsModel& m, const std::vector<std::vector<pack::PlanEntry>>& plans) {
  std::set<std::string> used;
  for (const auto& pl : plans)
    for (const auto& e : pl)
      for (const auto& s : e.sources) used.insert(s);
  std::vector<std::string> missing;
  size_t ignored = 0, ignored_bytes = 0;
  for (const auto* t : m.tensors()) {
    if (pack::ignored_source(t->name) || (g_nano && pack::nano_ignored_source(t->name))) {
      ignored++;
      ignored_bytes += t->nbytes;
      continue;
    }
    if (!used.count(t->name)) missing.push_back(t->name);
  }
  std::fprintf(stderr, "coverage: %zu source tensors used, %zu vision tensors (%s GB) skipped\n", used.size(), ignored,
               gb(ignored_bytes).c_str());
  if (!missing.empty()) {
    for (size_t i = 0; i < std::min<size_t>(missing.size(), 20); ++i) std::fprintf(stderr, "  not packed: %s\n", missing[i].c_str());
    throw std::runtime_error(std::to_string(missing.size()) + " source tensors are not covered by the pack plan");
  }
}

void print_plan(const std::vector<int>& ranks, const std::vector<std::vector<pack::PlanEntry>>& plans) {
  std::map<std::string, std::vector<uint64_t>> by_cat;
  std::vector<uint64_t> total(ranks.size()), padded(ranks.size()), count(ranks.size());
  for (size_t i = 0; i < ranks.size(); ++i) {
    std::printf("## %s\n", file_label(ranks[i]).c_str());
    for (const auto& e : plans[i]) {
      std::printf("%s\t%s\t%s\t%s\t%s\t%llu\n", e.name.c_str(), io::dtype_name(e.dtype), pack::layout_name(e.layout),
                  pack::split_name(e.split), shape_str(e.shape).c_str(), static_cast<unsigned long long>(e.nbytes));
      auto& v = by_cat[e.category];
      v.resize(ranks.size());
      v[i] += e.nbytes;
      total[i] += e.nbytes;
      padded[i] += pack::align_up(e.nbytes);
      count[i]++;
    }
  }
  std::printf("\n| category |");
  for (int r : ranks) std::printf(" %s GB |", file_label(r).c_str());
  std::printf("\n|---|");
  for (size_t i = 0; i < ranks.size(); ++i) std::printf("---:|");
  std::printf("\n");
  for (const auto& [c, v] : by_cat) {
    std::printf("| %s |", c.c_str());
    for (size_t i = 0; i < ranks.size(); ++i) std::printf(" %s |", gb(i < v.size() ? v[i] : 0).c_str());
    std::printf("\n");
  }
  std::printf("| **total (tensor bytes)** |");
  for (size_t i = 0; i < ranks.size(); ++i) std::printf(" %s |", gb(total[i]).c_str());
  std::printf("\n| file size (4 KiB padding, directory) |");
  for (size_t i = 0; i < ranks.size(); ++i)
    std::printf(" %s |", gb(pack::kHeaderBytes + padded[i] + count[i] * sizeof(pack::PackEntry)).c_str());
  std::printf("\n| tensors |");
  for (size_t i = 0; i < ranks.size(); ++i) std::printf(" %llu |", static_cast<unsigned long long>(count[i]));
  std::printf("\n");
}

void pwrite_all(int fd, const void* buf, size_t n, uint64_t off) {
  const uint8_t* p = static_cast<const uint8_t*>(buf);
  while (n) {
    const size_t chunk = std::min<size_t>(n, size_t(1) << 30);
    ssize_t w = ::pwrite(fd, p, chunk, static_cast<off_t>(off));
    if (w < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error(std::string("pwrite: ") + std::strerror(errno));
    }
    p += w;
    off += static_cast<uint64_t>(w);
    n -= static_cast<size_t>(w);
  }
}

std::string make_meta(const Args& a, int rank, const pack::ModelDims& d, const json::Value& config, size_t n) {
  json::Value m = json::Value::make_object();
  m.set("format", json::Value::make_string("b70pack"));
  m.set("version", json::Value::make_int(pack::kVersion));
  m.set("packer", json::Value::make_string("crocinfer-pack 1"));
  // Dense projection precision; the runtime picks gemv_kn (BF16) or gemv_small (FP8, per-column
  // scales) per tensor from its dtype, the scale tensor being `<name>_scale` (kn_col_scale).
  json::Value fp8 = json::Value::make_object();
  fp8.set("enabled", json::Value::make_bool(a.opt.dense_fp8));
  if (a.opt.dense_fp8) {
    fp8.set("min_numel", json::Value::make_int(a.opt.dense_fp8_min_numel));
    fp8.set("skip", json::Value::make_string(a.opt.dense_fp8_skip));
    fp8.set("shape_rule", json::Value::make_string("N >= 64, N % 16 == 0, K % 32 == 0 (gemv_small per-column scales)"));
    fp8.set("scale", json::Value::make_string("fp32 [N] = max(amax_k |w|, 1e-12) / 448; fp8 = rne(clamp(w / scale, +-448))"));
  }
  m.set("dense_fp8", fp8);
  // Routed experts: "fp8" (experts.w13 / s13 / w2 / s2) or "mxfp4" (experts.w1 / w1_scale / w2 / w2_scale).
  m.set("experts", json::Value::make_string(a.opt.experts_mxfp4 ? "mxfp4" : "fp8"));
  m.set("model", json::Value::make_string(fs::path(a.model).lexically_normal().filename().string()));
  m.set("rank", json::Value::make_int(rank));
  m.set("world", json::Value::make_int(a.world));
  m.set("tensors", json::Value::make_int(static_cast<int64_t>(n)));
  json::Value ple = json::Value::make_array();
  for (int l : d.ple_layers) ple.push_back(json::Value::make_int(l));
  m.set("ple_layers", ple);
  m.set("split",
        json::Value::make_string("attention: q heads and kv heads split evenly (q_proj per head [q | gate]), o_proj by input; "
                                 "gated deltanet: key/value heads split evenly, qkv/z/a/b/conv/A_log/dt_bias by head, "
                                 "out_proj by input; experts and shared expert: intermediate split (w13 = [gate | up]); "
                                 "lm_head: vocab split; everything else replicated; n-gram table in the host file"));
  m.set("config", config);
  return json::dump(m);
}

void write_pack(const Args& a, int rank, std::vector<pack::PlanEntry>& plan, const std::string& meta, const std::string& path) {
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<uint64_t> offsets(plan.size());
  uint64_t off = pack::kHeaderBytes, max_fill = 0, total = 0;
  for (size_t i = 0; i < plan.size(); ++i) {
    offsets[i] = off;
    off = pack::align_up(off + plan[i].nbytes);
    if (plan[i].fill) max_fill = std::max<uint64_t>(max_fill, plan[i].nbytes);
    total += plan[i].nbytes;
  }
  pack::PackHeader h{};
  std::memcpy(h.magic, pack::kMagic, sizeof(h.magic));
  h.version = pack::kVersion;
  h.header_bytes = pack::kHeaderBytes;
  h.rank = rank;
  h.world = static_cast<uint32_t>(a.world);
  h.alignment = pack::kAlign;
  h.entry_bytes = sizeof(pack::PackEntry);
  h.n_tensors = plan.size();
  h.data_offset = pack::kHeaderBytes;
  h.data_bytes = off - pack::kHeaderBytes;
  h.dir_offset = off;
  h.dir_bytes = plan.size() * sizeof(pack::PackEntry);
  h.meta_offset = h.dir_offset + h.dir_bytes;
  h.meta_bytes = meta.size();
  h.file_bytes = h.meta_offset + h.meta_bytes;
  h.data_crc_kind = 1;

  const std::string tmp = path + ".partial";
  int fd = ::open(tmp.c_str(), O_CREAT | O_TRUNC | O_WRONLY | O_CLOEXEC, 0644);
  if (fd < 0) throw std::runtime_error("open " + tmp + ": " + std::strerror(errno));
  if (::ftruncate(fd, static_cast<off_t>(h.file_bytes)) != 0) throw std::runtime_error(std::string("ftruncate: ") + std::strerror(errno));

  std::vector<uint8_t> buf(max_fill);
  std::vector<pack::PackEntry> dir(plan.size());
  uint64_t done = 0;
  double last_report = 0;
  for (size_t i = 0; i < plan.size(); ++i) {
    auto& e = plan[i];
    pack::PackEntry& d = dir[i];
    std::memset(&d, 0, sizeof(d));
    std::memcpy(d.name, e.name.data(), e.name.size());
    d.dtype = static_cast<uint8_t>(e.dtype);
    d.layout = static_cast<uint8_t>(e.layout);
    d.split = static_cast<uint8_t>(e.split);
    d.ndim = static_cast<uint8_t>(e.shape.size());
    if (d.ndim < 1 || d.ndim > 4) throw std::runtime_error("bad rank for " + e.name);
    for (size_t k = 0; k < e.shape.size(); ++k) d.shape[k] = e.shape[k];
    d.offset = offsets[i];
    d.nbytes = e.nbytes;
    if (e.fill) {
      e.fill(buf.data());
      d.crc32c = crc32c_parallel(buf.data(), e.nbytes, a.threads);
      pwrite_all(fd, buf.data(), e.nbytes, d.offset);
    } else {
      uint64_t o = d.offset, sum = 0;
      uint32_t crc = 0;
      for (const auto& [p, n] : e.spans) {
        crc = crc32c_combine(crc, crc32c_parallel(p, n, a.threads), n);
        pwrite_all(fd, p, n, o);
        o += n;
        sum += n;
      }
      if (sum != e.nbytes) throw std::runtime_error("span bytes != tensor bytes for " + e.name);
      d.crc32c = crc;
    }
    done += e.nbytes;
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (s - last_report > 5.0 || i + 1 == plan.size()) {
      last_report = s;
      std::fprintf(stderr, "  %s: %zu/%zu tensors, %s / %s GB, %.0f s\n", file_label(rank).c_str(), i + 1, plan.size(),
                   gb(done).c_str(), gb(total).c_str(), s);
    }
  }
  h.dir_crc32c = crc32c(dir.data(), h.dir_bytes);
  h.meta_crc32c = crc32c(meta.data(), meta.size());
  h.header_crc32c = 0;
  h.header_crc32c = crc32c(&h, sizeof(h));
  pwrite_all(fd, dir.data(), h.dir_bytes, h.dir_offset);
  pwrite_all(fd, meta.data(), meta.size(), h.meta_offset);
  std::vector<uint8_t> hb(pack::kHeaderBytes, 0);
  std::memcpy(hb.data(), &h, sizeof(h));
  pwrite_all(fd, hb.data(), hb.size(), 0);
  if (::fsync(fd) != 0) throw std::runtime_error(std::string("fsync: ") + std::strerror(errno));
  ::close(fd);
  fs::rename(tmp, path);
  const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::fprintf(stderr, "wrote %s: %zu tensors, %s GB file, %.0f s\n", path.c_str(), plan.size(), gb(h.file_bytes).c_str(), s);
}

int verify_files(const Args& a) {
  int bad = 0;
  for (const auto& f : a.verify_files) {
    const auto t0 = std::chrono::steady_clock::now();
    io::PackFile p(f);
    uint64_t bytes = 0;
    for (const auto& t : p.tensors()) bytes += t.nbytes;
    auto fails = p.verify_all(a.threads);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("%s: rank %d/%d, %zu tensors, %s GB, %s (%.0f s)\n", f.c_str(), p.rank(), p.world(), p.tensors().size(),
                gb(bytes).c_str(), fails.empty() ? "all CRCs ok" : "CRC MISMATCH", s);
    for (const auto& n : fails) std::printf("  bad: %s\n", n.c_str());
    bad += static_cast<int>(fails.size());
  }
  return bad ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    Args a = parse_args(argc, argv);
    if (a.verify) return verify_files(a);
    io::SafetensorsModel model(a.model);
    if (a.inventory) {
      inventory(model);
      return 0;
    }
    if (fs::exists(fs::path(a.model) / "params.json") && !fs::exists(fs::path(a.model) / "config.json")) {
      g_nano = true;
      if (a.prefix == "qwen4-35b-a3b") a.prefix = "nano-95b-a7b";
      const json::Value params = json::parse(io::read_file((fs::path(a.model) / "params.json").string()));
      std::fprintf(stderr, "model: %zu tensors, %s GB; NemoChonk Nano, %zu blocks\n", model.tensors().size(),
                   gb(model.total_bytes()).c_str(), pack::nano_blocks(params).size());
      std::vector<std::vector<pack::PlanEntry>> all;
      for (int r = 0; r < a.world; ++r) all.push_back(pack::build_nano_plan(model, params, r, a.world, a.threads));
      all.push_back(pack::build_nano_plan(model, params, pack::kHostRank, a.world, a.threads));
      check_coverage(model, all);
      if (a.plan) {
        std::vector<int> ranks;
        for (int r = 0; r < a.world; ++r) ranks.push_back(r);
        ranks.push_back(pack::kHostRank);
        print_plan(ranks, all);
        return 0;
      }
      all.clear();
      fs::create_directories(a.out);
      for (int r : a.ranks) {
        auto plan = pack::build_nano_plan(model, params, r, a.world, a.threads);
        json::Value m = json::Value::make_object();
        m.set("format", json::Value::make_string("b70pack"));
        m.set("version", json::Value::make_int(pack::kVersion));
        m.set("packer", json::Value::make_string("crocinfer-pack 1 (nano)"));
        m.set("arch", json::Value::make_string("nano"));
        m.set("model", json::Value::make_string(fs::path(a.model).lexically_normal().filename().string()));
        m.set("rank", json::Value::make_int(r));
        m.set("world", json::Value::make_int(a.world));
        m.set("tensors", json::Value::make_int(static_cast<int64_t>(plan.size())));
        m.set("split", json::Value::make_string("see src/tools/nano_pack_plan.h"));
        m.set("params", params);
        const std::string path = (fs::path(a.out) /
                                  (a.prefix + "." + file_label(r) + ".b70pack")).string();
        write_pack(a, r, plan, json::dump(m), path);
      }
      return 0;
    }
    const json::Value config = json::parse(io::read_file((fs::path(a.model) / "config.json").string()));
    const pack::ModelDims dims = pack::read_dims(config, model);
    std::fprintf(stderr, "model: %zu tensors, %s GB; %d layers, PLE layers:", model.tensors().size(),
                 gb(model.total_bytes()).c_str(), dims.layers);
    for (int l : dims.ple_layers) std::fprintf(stderr, " %d", l);
    std::fprintf(stderr, ", %zu MTP layer(s)\n", dims.mtp_layer_types.size());

    // Coverage is checked on the full set of outputs (rank 0 and the host file cover every tensor).
    {
      std::vector<std::vector<pack::PlanEntry>> all;
      for (int r = 0; r < a.world; ++r) all.push_back(pack::build_plan(model, dims, r, a.world, a.threads, a.opt));
      all.push_back(pack::build_plan(model, dims, pack::kHostRank, a.world, a.threads, a.opt));
      check_coverage(model, all);
      if (a.plan) {
        std::vector<int> ranks;
        for (int r = 0; r < a.world; ++r) ranks.push_back(r);
        ranks.push_back(pack::kHostRank);
        print_plan(ranks, all);
        return 0;
      }
    }
    fs::create_directories(a.out);
    for (int r : a.ranks) {
      auto plan = pack::build_plan(model, dims, r, a.world, a.threads, a.opt);
      const std::string path = (fs::path(a.out) / (a.prefix + "." + file_label(r) + ".b70pack")).string();
      write_pack(a, r, plan, make_meta(a, r, dims, config, plan.size()), path);
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "crocinfer-pack: %s\n", e.what());
    return 1;
  }
}

// SPDX-License-Identifier: Apache-2.0
// crocinfer-run's NemoChonk-Nano-95B-A7B (Mistral 5 Nano) mode (run_nano.cpp).
#pragma once

#include <string>
#include <utility>
#include <vector>

namespace crocinfer::tools {

// True when the model is NemoChonk Nano: model_dir holds params.json and tekken.json but no
// config.json (as crocinfer-serve decides), or, without a model directory, pack_dir holds the Nano packs.
bool is_nano(const std::string& pack_dir, const std::string& model_dir);

// crocinfer-run for Nano (prompt, prompt benchmark, decode and prefill benchmarks); returns the exit code.
int run_nano(int argc, char** argv);

// Helpers shared with run.cpp.
std::vector<int> parse_int_list(const std::string& s);  // "0,1,2" or "0 1 2"
std::string read_prompt_file(const std::string& path);  // the file without its trailing newlines
bool has_flag(int argc, char** argv, const char* flag);

// One timed generation of a prompt benchmark, printed as one key=value line that scripts/bench.sh
// reads:
//   result prompt=en drafts=2 prompt_tokens=33 prefill_tok_s=612 decode_tokens=255 decode_s=1.702
//          tok_s=149.8 tokens_per_cycle=2.31 acceptance=0.655 plain_match=256/256
// drafts 0 is plain decoding (tokens_per_cycle 1, acceptance -). plain_match: for a greedy run with
// drafts, how many leading tokens equal the plain run of the same prompt (- when there is none).
struct BenchResult {
  std::string prompt;
  int drafts = 0;
  int prompt_tokens = 0;
  double prefill_s = 0;  // the prompt up to the first generated token
  int decode_tokens = 0;  // generated tokens after the first
  double decode_s = 0;
  int cycles = 0, drafted = 0, accepted = 0;
  int plain_match = -1, compared = 0;
};
void print_result(const BenchResult& r);

// Prompt files of a benchmark directory: DIR/en.txt, DIR/zh.txt, DIR/code.txt, those that exist,
// as (name, user text).
std::vector<std::pair<std::string, std::string>> bench_prompts(const std::string& dir);

}  // namespace crocinfer::tools

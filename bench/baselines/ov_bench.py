# SPDX-License-Identifier: Apache-2.0
# Single-stream decode speed of an OpenVINO GenAI model on one GPU: en / zh / code, greedy.
#   python ov_bench.py <model dir> [max_new_tokens=400] [repeats=3] [device=GPU]
# The OpenVINO Qwen3.6 export is a VLM, so VLMPipeline is used with text-only prompts.
import sys, time
import openvino_genai as g

MODEL = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 400
REP = int(sys.argv[3]) if len(sys.argv) > 3 else 3
DEV = sys.argv[4] if len(sys.argv) > 4 else "GPU"
PROMPTS = {
    "en": "Write a long, detailed story about a lighthouse keeper who finds a message in a bottle.",
    "zh": "請用繁體中文寫一篇很長的故事，主角是一位在燈塔工作的守塔人，某天撿到一個漂流瓶。",
    "code": "Write a complete Python implementation of a red-black tree with insert, delete and search, with comments.",
}

t0 = time.time()
try:
    pipe = g.VLMPipeline(MODEL, DEV)
except Exception as e:  # text-only exports
    print("VLMPipeline failed, using LLMPipeline:", e, flush=True)
    pipe = g.LLMPipeline(MODEL, DEV)
print(f"load {time.time() - t0:.1f}s", flush=True)

cfg = g.GenerationConfig()
cfg.max_new_tokens = N
cfg.min_new_tokens = N
cfg.do_sample = False


def run(prompt):
    r = pipe.generate(prompt, generation_config=cfg)
    m = r.perf_metrics
    return 1000.0 / m.get_tpot().mean, m.get_ttft().mean / 1000.0, m.get_num_generated_tokens()


run("Say hi.")
for k, p in PROMPTS.items():
    rs = sorted(run(p) for _ in range(REP))
    med = rs[len(rs) // 2]
    print(f"ov {k:4s} decode {med[0]:6.1f} tok/s  (runs {', '.join(f'{r[0]:.1f}' for r in rs)})  TTFT {med[1]:.2f}s  tokens {med[2]}", flush=True)

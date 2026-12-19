# SPDX-License-Identifier: Apache-2.0
# Single-stream decode speed through an OpenAI-compatible server: en / zh / code, thinking off.
#   python3 decode_bench.py <base url> <model> [max_tokens] [repeats]
import json, sys, time, urllib.request

URL, MODEL = sys.argv[1].rstrip("/") + "/v1/chat/completions", sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 400
REP = int(sys.argv[4]) if len(sys.argv) > 4 else 3
PROMPTS = {
    "en": "Write a long, detailed story about a lighthouse keeper who finds a message in a bottle.",
    "zh": "請用繁體中文寫一篇很長的故事，主角是一位在燈塔工作的守塔人，某天撿到一個漂流瓶。",
    "code": "Write a complete Python implementation of a red-black tree with insert, delete and search, with comments.",
}


def run(prompt):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": N, "temperature": 0,
            "stream": True, "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0, first, n = time.time(), None, 0
    for line in urllib.request.urlopen(req, timeout=900):
        line = line.decode().strip()
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        d = json.loads(line[6:])
        if d.get("usage"):
            n = d["usage"]["completion_tokens"]
        for c in d.get("choices", []):
            if (c.get("delta", {}).get("content") or c.get("delta", {}).get("reasoning_content")) and first is None:
                first = time.time()
    end = time.time()
    return (n - 1) / (end - first), first - t0, n


run("Say hi.")
for k, p in PROMPTS.items():
    rs = sorted(run(p) for _ in range(REP))
    med = rs[len(rs) // 2]
    print(f"{MODEL} {k:4s} decode {med[0]:6.1f} tok/s  (runs {', '.join(f'{r[0]:.1f}' for r in rs)})  TTFT {med[1]:.2f}s  tokens {med[2]}", flush=True)

# SPDX-License-Identifier: Apache-2.0
# Throughput curve of one OpenAI-compatible server: prefill and decode speed across prompt lengths.
# usage: curve_bench.py URL MODEL OUT.json [--lengths 1,2,4,8,16,32,64,128,224] [--gen 512] [--runs 2]
# Lengths are target prompt sizes in thousands of tokens; the prompt is a slice of the Python standard
# library source tree (unique text), and a random session nonce at its start keeps prefix caches cold.
import argparse, glob, json, os, random, sys, time, urllib.error, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("url"); ap.add_argument("model"); ap.add_argument("out")
ap.add_argument("--lengths", default="1,2,4,8,16,32,64,128,224")
ap.add_argument("--gen", type=int, default=512)
ap.add_argument("--runs", type=int, default=2)
ap.add_argument("--cpt", type=float, default=3.82, help="corpus characters per token")
ap.add_argument("--merge", action="store_true", help="replace only the given targets in an existing OUT.json")
args = ap.parse_args()
url, model = args.url.rstrip("/"), args.model
targets = [int(x) * 1000 for x in args.lengths.split(",")]

files = sorted(glob.glob("/usr/lib/python3.12/**/*.py", recursive=True))
parts, n = [], 0
for f in files:
    try:
        t = open(f, encoding="utf-8").read()
    except Exception:
        continue
    parts.append(f"# file: {os.path.relpath(f, '/usr/lib/python3.12')}\n{t}")
    n += len(t)
    if n > 4_000_000:
        break
corpus = "\n\n".join(parts)
ask = ("\n\nThe text above is background material. Now, ignoring it, write a very long and detailed essay about "
       "the history and engineering of lighthouses, with many sections.")


def run(target, max_tokens):
    nonce = f"Session {random.getrandbits(64):016x}.\n"
    body = {"model": model, "stream": True, "stream_options": {"include_usage": True}, "temperature": 0,
            "max_tokens": max_tokens, "ignore_eos": True,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": nonce + corpus[: int(target * args.cpt)] + ask}]}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time(); t_first = None; usage = None
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0))
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data:") or line == b"data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                usage = d["usage"]
            for c in d.get("choices", []):
                delta = c.get("delta", {})
                if t_first is None and (delta.get("content") or delta.get("reasoning_content")):
                    t_first = time.time()
    t_end = time.time()
    if usage is None or t_first is None:
        raise RuntimeError("no usage or no content in the stream")
    p, g = usage["prompt_tokens"], usage["completion_tokens"]
    return {"target": target, "prompt": p, "gen": g, "start": stamp,
            "end": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t_end)), "ttft": t_first - t0,
            "total": t_end - t0, "prefill_tps": p / (t_first - t0), "decode_tps": (g - 1) / (t_end - t_first)}


res = json.load(open(args.out)) if args.merge else []
if not args.merge or not any(r["target"] == 1000 for r in res):
    run(1000, 64)  # warm-up
for t in targets:
    rs = None
    for attempt in range(2):
        try:
            rs = [run(t, args.gen) for _ in range(args.runs)]
            break
        except (urllib.error.URLError, RuntimeError, OSError) as e:
            print(f"target {t}: attempt {attempt + 1} failed: {e}", flush=True)
            time.sleep(10)
    if rs is None:
        raise SystemExit(f"target {t} failed twice")
    r = {k: (sum(x[k] for x in rs) / len(rs) if isinstance(rs[0][k], float) else rs[-1][k]) for k in rs[0]}
    r["runs"] = rs
    res = [x for x in res if x["target"] != t] + [r]
    res.sort(key=lambda x: x["target"])
    print(f"{r['prompt']:>7} tok  ttft {r['ttft']:8.2f} s  prefill {r['prefill_tps']:7.0f} tok/s  decode "
          f"{r['decode_tps']:6.1f} tok/s  ({', '.join(f'{x['decode_tps']:.1f}' for x in rs)})", flush=True)
    json.dump(res, open(args.out, "w"), indent=1)
print("done", flush=True)

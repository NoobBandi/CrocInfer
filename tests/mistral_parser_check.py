#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Checks the C++ Mistral output parser (build/test_mistral_parser, src/server/mistral_parser.cpp) against
vLLM's own serving code for a tekken v15 checkpoint (NemoChonk Nano).

    tests/mistral_parser_check.py --model-dir /path/to/NemoChonk-Nano-95B-A7B-Preview [--random 400]

Every case is a generated token sequence (control tokens by id, text through mistral_common's tekken
encoder) plus the request's tools / tool_choice / parallel_tool_calls. The oracle runs, in the vLLM image
(MISTRALCHECK_IMAGE, default qwen4-vllm-xpu:dflash2-20261204), exactly what `vllm serve --reasoning-parser
mistral --tool-call-parser mistral --enable-auto-tool-choice` does with it:
  - streaming: vLLM's incremental detokenizer (skip_special_tokens=False, the end-of-turn token not
    detokenized) and one ChatStreamProcessor.step per token (one token per chunk, no speculation), with
    the parser ParserManager composes; recorded: every step's delta and the final finish_reason;
  - complete reply: Parser.parse on the output text and ids, assemble_chat_message_fields and
    resolve_finish_reason.
Both under two prompts: one without reasoning in the history (the parser starts in its reasoning phase) and
one whose history holds a closed [THINK] block (it starts in the tool phase); the C++ parser gets the same
prompt and has to match each, delta for delta (tool call ids only have to be 9 alphanumeric characters).
Cases tagged known-* are outputs where the C++ parser deliberately differs (see src/server/mistral_parser.h);
they are reported, not counted. So are complete-message differences of random cases whose text pieces join
into a spelled-out control token (vLLM re-lexes the complete text without token ids; C++ keeps them text).
Build first: scripts/run.sh "cmake --build build --target test_mistral_parser"
"""
import argparse
import json
import os
import random
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
WORK_REL = "build/mistralcheck"
ORACLE_IMAGE = os.environ.get("MISTRALCHECK_IMAGE", "qwen4-vllm-xpu:dflash2-20261204")

T, TE, TC, AR = "@[THINK]", "@[/THINK]", "@[TOOL_CALLS]", "@[ARGS]"

WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "Weather by city", "parameters": {
    "type": "object", "properties": {
        "city": {"type": "string"}, "days": {"type": "integer"}, "scale": {"type": "number"},
        "detail": {"type": ["boolean", "null"]}, "opts": {"type": "object", "properties": {"n": {"type": "integer"}}},
        "ids": {"type": "array", "items": {"type": "integer"}}, "mode": {"enum": ["a", "b"]}, "k": {"enum": [1, 2]},
        "u": {"anyOf": [{"type": "null"}, {"type": "integer"}]}, "free": {}, "label": {"type": "str"}},
    "required": ["city"]}}}
BASH = {"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {
    "cmd": {"type": "string"}}}}}
NOPARAMS = {"type": "function", "function": {"name": "now"}}
TOOLS = [WEATHER, BASH, NOPARAMS]


def call(name, args, sep=AR):
    return [TC, name] + ([sep] if sep else []) + [args]


def fixed_cases():
    C = []

    def add(tag, segs, finish="stop", tools=TOOLS, **kw):
        c = {"tag": tag, "segs": segs, "finish": finish, "tools": tools}
        c.update(kw)
        C.append(c)

    add("plain content", ["Hello there! How can I help?"], tools=None)
    add("reasoning then content", [T, "The user greets me. I should answer.", TE, "Hello! 你好！"])
    add("reasoning with trailing whitespace", [T, "think  \n\n", TE, "\n\nAnswer.  "])
    add("reasoning only, then end", [T, "only thinking here"])
    add("reasoning cut by length", [T, "thinking that never ends"], finish="length")
    add("content cut by length", [T, "r", TE, "partial answ"], finish="length")
    add("no think block, whitespace first", ["\n\n  Hi"], tools=None)
    add("whitespace only content", ["  \n "], tools=None)
    add("empty output", [])
    add("repeated [THINK] and stray [/THINK]", [T, "a", T, "b", TE, "c", TE, "d"])
    add("one tool call", [T, "Need weather.", TE] + call("get_weather", '{"city": "Taipei", "days": 3}'))
    add("content then call", ["Let me check. "] + call("get_weather", '{"city": "Taipei"}'))
    add("whitespace content then call", ["\n\n"] + call("get_weather", '{"city": "Taipei"}'))
    add("three calls", [T, "plan", TE] + call("get_weather", '{"city": "A"}') + call("bash", '{"cmd": "ls -la"}')
        + call("now", "{}"))
    add("call from reasoning", [T, "hmm"] + call("get_weather", '{"city": "Taipei"}'))
    add("name{args} form", call("get_weather", '{"city": "Taipei", "days": 2}', sep=None))
    add("name{args} nested", call("get_weather", '{"opts": {"n": "5"}, "city": "X"}', sep=None))
    add("args with trailing text", call("get_weather", '{"city": "X"} and then some text'))
    add("args with leading whitespace", call("get_weather", '  \n{"city": "X"}  \n'))
    add("malformed JSON", call("get_weather", '{"city": "Taipei", "days": }'))
    add("unterminated JSON at length", call("get_weather", '{"city": "Tai'), finish="length")
    add("unterminated JSON at stop", call("get_weather", '{"city": "Tai'))
    add("empty args", call("now", ""))
    add("args not an object", call("get_weather", '[1, 2, 3]'))
    add("call at end without args", [TC, "now"])
    add("bare [TOOL_CALLS]", ["Done.", TC])
    add("empty name", [TC, AR, '{"city": "X"}'])
    add("unknown tool", call("launch_rockets", '{"count": "3"}'))
    add("strings with braces and escapes", call("bash", '{"cmd": "echo \\"}{\\" \\\\ done}"}'))
    add("unicode args", call("get_weather", '{"city": "臺北市", "label": "☀️ sunny"}'))
    add("coercion", call("get_weather", '{"city": 123, "days": "3", "scale": "2.50", "detail": "true", '
                                        '"opts": {"n": "7"}, "ids": ["1", 2, "x"], "mode": "a", "k": "2", '
                                        '"u": "null", "free": 5, "label": 7}'))
    add("coercion 2", call("get_weather", '{"city": null, "days": 2.0, "scale": 3, "detail": 1, "k": 2.0, '
                                          '"u": "12", "free": "[1, 2]", "days2": "x"}'))
    add("coercion 3", call("get_weather", '{"days": "1_000", "scale": "1e3", "detail": "FALSE", "opts": "{\\"n\\": 1}", '
                                          '"ids": "[1,2]", "u": "1.5"}'))
    add("duplicate keys", call("get_weather", '{"city": "A", "days": "1", "city": "B"}'))
    add("big numbers", call("get_weather", '{"days": 123456789012345678901234567890, "scale": 1e400, '
                                           '"city": "x", "k": -0}'))
    add("NaN argument", call("get_weather", '{"scale": NaN, "city": "x"}'))
    add("tool_choice none with tools", ["I won't. "] + call("get_weather", '{"city": "X"}'), tool_choice="none")
    add("no tools but a call", ["Sure"] + call("get_weather", '{"city": "Tai'), tools=None)
    add("tool_choice required", call("get_weather", '{"city": "X"}'), tool_choice="required")
    add("tool_choice required, no call", ["   "], tool_choice="required")
    add("tool_choice named", call("get_weather", '{"city": "X"}'),
        tool_choice={"type": "function", "function": {"name": "get_weather"}})
    add("parallel_tool_calls false", call("get_weather", '{"city": "A"}') + call("bash", '{"cmd": "pwd"}'),
        parallel_tool_calls=False)
    add("known-text lexer hold-back", ["a [b <c {d} [TOO", "L x <", "/s> [", "THINK] y"], tools=None)
    add("brackets in content", [T, "r [x]", TE, "see [1] and <tag> and {json}"])
    add("content braces before a call", ["{a} "] + call("get_weather", '{"city": "X"}'))
    add("think after content", ["first ", T, "late thought", TE, "after"])
    add("call then think", call("get_weather", '{"city": "X"}') + [T, "x", TE])
    add("[ARGS] in content", ["a ", AR, " b"])
    add("emoji and CJK", [T, "思考中…🤔", TE, "答案：😀 Ünïcödé"])
    add("long reasoning", [T] + ["step %d. " % i for i in range(40)] + [TE, "ok"])
    add("call with newline arguments", call("bash", '{\n  "cmd": "make -j8"\n}\n'))
    add("nested arrays", call("get_weather", '{"ids": [[1], [2, [3]]], "city": "x"}'))
    add("trailing brace held back", call("bash", '{"cmd": "x"}}'))
    # deliberate differences
    add("known-text spelled-out control token", ["say [TOOL_CALLS] or [INST] or </s> please"], tools=None)
    add("known-stray stray control token", [T, "r", TE, "a", "@[INST]", "b"], tools=None)
    return C


def random_cases(n, seed):
    rnd = random.Random(seed)
    text = ["Hello", " world", "\n", "  ", " ", "中文", "🤔", "[", "]", "<", ">", "{", "}", '"', "\\", ":", ",",
            "get_weather", "bash", '{"city": "Taipei"}', '{"days": "3"}', '"x"', "1", "null", "[TOO", "L_CALLS]",
            "{\"a\": {\"b\": [1, 2]}}", "\t", "é"]
    special = [T, TE, TC, AR]
    out = []
    for i in range(n):
        segs = []
        for _ in range(rnd.randint(1, 18)):
            r = rnd.random()
            segs.append(rnd.choice(special) if r < 0.22 else rnd.choice(text))
        tc = rnd.choice([None, None, None, "none", "required"])
        c = {"tag": f"random {i}", "segs": segs, "finish": rnd.choice(["stop", "stop", "length"]),
             "tools": rnd.choice([TOOLS, TOOLS, None])}
        if tc and c["tools"]:
            c["tool_choice"] = tc
        if rnd.random() < 0.1 and c["tools"]:
            c["parallel_tool_calls"] = False
        out.append(c)
    return out


# ---------------------------------------------------------------------------------------------------
# oracle (inside the vLLM image)

def oracle(model_dir, work):
    from vllm.entrypoints.openai.chat_completion.message_assembly import assemble_chat_message_fields
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.openai.chat_completion.stream_processor import ChatStreamProcessor
    from vllm.entrypoints.serve.utils.tool_calls_utils import resolve_finish_reason
    from vllm.parser import ParserManager
    from vllm.tokenizers.detokenizer_utils import convert_prompt_ids_to_tokens, detokenize_incrementally
    from vllm.tokenizers.mistral import MistralTokenizer

    tok = MistralTokenizer.from_pretrained(model_dir)
    tk = tok.tokenizer
    specials = {tk.id_to_piece(i): i for i in range(tk.num_special_tokens)}
    eos = tok.eos_token_id
    parser_cls = ParserManager.get_parser(tool_parser_name="mistral", reasoning_parser_name="mistral",
                                          enable_auto_tools=True, tokenizer=tok)

    def enc(s):
        return tk.encode(s, bos=False, eos=False)

    prompts = {
        "plain": [1, specials["[INST]"]] + enc("hi") + [specials["[/INST]"]],
        "history": [1, specials["[INST]"]] + enc("q") + [specials["[/INST]"], specials["[THINK]"]] + enc("r")
        + [specials["[/THINK]"]] + enc("a") + [eos, specials["[INST]"]] + enc("hi") + [specials["[/INST]"]],
    }

    def ids_of(case):
        out = []
        for s in case["segs"]:
            out += [specials[s[1:]]] if s.startswith("@") else enc(s)
        if case["finish"] == "stop":
            out.append(eos)
        return out

    def request(case):
        kw = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
        for k in ("tools", "tool_choice", "parallel_tool_calls"):
            if case.get(k) is not None:
                kw[k] = case[k]
        req = ChatCompletionRequest(**kw)
        req.skip_special_tokens = False
        return req

    def msg_json(f):
        return {"reasoning": f.reasoning, "content": f.content,
                "tool_calls": [{"id": t.id, "name": t.function.name, "arguments": t.function.arguments}
                               for t in f.tool_calls]}

    def run(case, ids, prompt):
        req = request(case)
        finish = case["finish"]
        # streaming
        p = parser_cls(tok, req.tools, chat_template_kwargs={}, model_config=None)
        proc = ChatStreamProcessor(req, p, enable_auto_tools=True, parser_cls=parser_cls)
        toks, po, ro = convert_prompt_ids_to_tokens(tok, prompt, skip_special_tokens=False)
        all_ids = list(prompt)
        text = ""
        stream = []
        stream_finish = None
        if not ids:
            st = proc.step("", [], finish, prompt)
            stream.append(st.delta.model_dump(exclude_none=True) if st.delta else None)
            stream_finish = st.finish_reason
        for k, t in enumerate(ids):
            last = k == len(ids) - 1
            all_ids.append(t)
            if last and finish == "stop":
                dt = ""  # stop-terminated: the end-of-turn token is not detokenized
            else:
                nt, dt, po, ro = detokenize_incrementally(tok, all_ids, toks, po, ro, skip_special_tokens=False,
                                                          spaces_between_special_tokens=True)
                toks.extend(nt)
            text += dt
            st = proc.step(dt, [t], finish if last else None, prompt)
            stream.append(st.delta.model_dump(exclude_none=True) if st.delta else None)
            if last:
                stream_finish = st.finish_reason
        # complete reply
        p2 = parser_cls(tok, req.tools, chat_template_kwargs={}, model_config=None)
        p2.set_prompt_token_ids(prompt)
        r, c, tc = p2.parse(text, req, enable_auto_tools=True, model_output_token_ids=ids)
        f = assemble_chat_message_fields(req, r, c, tc, enable_auto_tools=True, parser_cls=parser_cls)
        return {"stream": stream, "stream_finish": stream_finish, "message": msg_json(f),
                "finish": resolve_finish_reason(finish, req, bool(f.tool_calls))}

    cases = [json.loads(x) for x in open(work / "cases.jsonl", encoding="utf-8") if x.strip()]
    with open(work / "cases.ids.jsonl", "w", encoding="utf-8") as fi, \
            open(work / "expected.jsonl", "w", encoding="utf-8") as fe:
        for case in cases:
            ids = ids_of(case)
            body = {k: case[k] for k in ("tools", "tool_choice", "parallel_tool_calls") if case.get(k) is not None}
            body.update(ids=ids, finish=case["finish"], prompts=prompts)
            fi.write(json.dumps(body, ensure_ascii=False) + "\n")
            res = {}
            for name, prompt in prompts.items():
                try:
                    res[name] = run(case, ids, prompt)
                except Exception as e:  # request validation
                    res[name] = {"error": f"{type(e).__name__}: {e}"}
            fe.write(json.dumps(res, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------------------------------
# compare (host)

# spellings of control tokens (vLLM's lexer turns them into terminals when it sees no token ids)
SPELLED = re.compile(r"\[/?[A-Z_]+\]|</?s>|<unk>")


def norm(x):
    """Tool call ids -> "<id>" (after checking their shape)."""
    if isinstance(x, list):
        return [norm(v) for v in x]
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            if k == "id" and isinstance(v, str):
                out[k] = "<id>" if len(v) == 9 and v.isalnum() else f"<bad id {v!r}>"
            else:
                out[k] = norm(v)
        return out
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=os.environ.get("NANO_MODEL_DIR", ""))
    ap.add_argument("--random", type=int, default=400, help="random token sequences on top of the fixed cases")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--oracle", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--work", default=WORK_REL, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.oracle:
        oracle(a.model_dir, Path(a.work))
        return 0
    if not a.model_dir:
        ap.error("--model-dir (or NANO_MODEL_DIR) is required")
    model_dir = Path(a.model_dir).resolve()
    work = REPO / WORK_REL
    work.mkdir(parents=True, exist_ok=True)
    cases = fixed_cases() + random_cases(a.random, a.seed)
    with open(work / "cases.jsonl", "w", encoding="utf-8") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    print(f"running vLLM's parsers on {len(cases)} cases ...", flush=True)
    subprocess.run(["docker", "run", "--rm", "-u", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp",
                    "-e", "HF_HUB_OFFLINE=1", "-v", f"{model_dir}:/model:ro", "-v", f"{REPO}:/src", "-w", "/src",
                    "--entrypoint", "python3", ORACLE_IMAGE, "tests/mistral_parser_check.py", "--oracle",
                    "--model-dir", "/model", "--work", WORK_REL], check=True, stderr=subprocess.DEVNULL)
    print("running the C++ parser ...", flush=True)
    env = dict(os.environ, CROCINFER_DOCKER_ARGS=f"-v {model_dir}:/model:ro")
    with open(work / "got.jsonl", "w", encoding="utf-8") as o:
        subprocess.run([str(REPO / "scripts/run.sh"), f"build/test_mistral_parser /model {WORK_REL}/cases.ids.jsonl"],
                       check=True, stdout=o, env=env)
    exp = [json.loads(x) for x in open(work / "expected.jsonl", encoding="utf-8")]
    got = [json.loads(x) for x in open(work / "got.jsonl", encoding="utf-8")]
    assert len(exp) == len(got) == len(cases), (len(exp), len(got), len(cases))

    counted = ok = 0
    vllm_split = 0
    known = []
    shown = 0
    for c, e, g in zip(cases, exp, got):
        known_case = c["tag"].startswith("known-")
        ep, eh = e["plain"], e["history"]
        diffs = []
        for variant, ev in (("plain", ep), ("history", eh)):
            gv = g[variant]
            if "error" in ev or "error" in gv:
                if ("error" in ev) != ("error" in gv):
                    diffs.append((f"{variant}.error", ev.get("error"), gv.get("error")))
                continue
            evn, gn = norm(ev), norm(gv)
            for k in ("stream", "stream_finish", "message", "finish"):
                if evn.get(k) != gn.get(k):
                    diffs.append((f"{variant}.{k}", evn.get(k), gn.get(k)))
        if "error" not in ep and norm(ep) != norm(eh):
            vllm_split += 1
        text = "".join(x for x in c["segs"] if not x.startswith("@"))
        if diffs and SPELLED.search(text) and all(w.endswith(".message") for w, _, _ in diffs):
            known_case = True
        if known_case:
            known.append((c, diffs))
            continue
        counted += 1
        if not diffs:
            ok += 1
        elif shown < 6:
            shown += 1
            print(f"MISMATCH [{c['tag']}] segs={c['segs']} tools={'yes' if c.get('tools') else 'no'} "
                  f"tool_choice={c.get('tool_choice')} finish={c['finish']}")
            for what, ev, gv in diffs[:3]:
                if isinstance(ev, list) and isinstance(gv, list):
                    for i, (x, y) in enumerate(zip(ev, gv)):
                        if x != y:
                            print(f"  {what}[{i}]: vllm {x} cpp {y}")
                            break
                    else:
                        print(f"  {what}: lengths vllm {len(ev)} cpp {len(gv)}")
                else:
                    print(f"  {what}: vllm {ev} cpp {gv}")
    print(f"mistral parser: {ok}/{counted} cases identical to vLLM (streamed deltas token by token, finish reasons "
          f"and the complete message, under both prompts); vLLM itself differs between the prompts in {vllm_split}")
    spelled = [k for k in known if not k[0]["tag"].startswith("known-")]
    if spelled:
        print(f"  {len(spelled)} random cases differ only in the complete message, where text pieces join into a "
              f"spelled-out control token (e.g. [{spelled[0][0]['tag']}] {spelled[0][0]['segs']})")
    for c, diffs in known:
        if not c["tag"].startswith("known-"):
            continue
        print(f"  known difference [{c['tag']}]: " + ("none" if not diffs else
              "; ".join(f"{w}: vllm {ev!r} cpp {gv!r}" for w, ev, gv in diffs[:2] if not w.startswith("history"))))
    return 0 if ok == counted else 1


if __name__ == "__main__":
    sys.exit(main())

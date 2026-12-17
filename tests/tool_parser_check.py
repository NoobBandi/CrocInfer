#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Checks the C++ Qwen4 tool-call parser (build/test_tool_parser) against the checkpoint's
qwen4_detector.py (SGLang's base classes stubbed), whole and streamed in random chunks.

    tests/tool_parser_check.py --model-dir /path/to/Qwen4-35B-A3B-FP8
Build first: scripts/run.sh "cmake --build build --target test_tool_parser"
"""
import argparse
import dataclasses
import importlib.util
import json
import random
import subprocess
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def load_detector(model_dir: Path):
    @dataclasses.dataclass
    class ToolCallItem:
        tool_index: int
        name: str
        parameters: str

    @dataclasses.dataclass
    class StreamingParseResult:
        normal_text: str = ""
        calls: list = dataclasses.field(default_factory=list)

    class BaseFormatDetector:
        def __init__(self):
            self._buffer = ""
            self.current_tool_id = -1
            self.prev_tool_call_arr = []
            self.streamed_args_for_tool = []

    for name in ("sglang", "sglang.srt", "sglang.srt.function_call"):
        sys.modules[name] = types.ModuleType(name)
    base = types.ModuleType("sglang.srt.function_call.base_format_detector")
    base.BaseFormatDetector = BaseFormatDetector
    core = types.ModuleType("sglang.srt.function_call.core_types")
    core.StreamingParseResult, core.ToolCallItem = StreamingParseResult, ToolCallItem
    sys.modules[base.__name__], sys.modules[core.__name__] = base, core
    spec = importlib.util.spec_from_file_location("qwen4_detector", model_dir / "qwen4_detector.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Qwen4Detector


TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {
        "city": {"type": "string"}, "days": {"type": "integer"}, "scale": {"type": "number"},
        "detail": {"type": ["boolean", "null"]}, "opts": {"type": "object"}, "ids": {"type": "array"},
        "mode": {"enum": ["a", "b"]}, "n": {"enum": [1, 2]}, "u": {"anyOf": [{"type": "null"}, {"type": "integer"}]},
        "nothing": {"type": "null"}}}}},
    {"type": "function", "function": {"name": "bash", "parameters": {"properties": {"cmd": {"type": "string"}}}}},
    {"name": "bare", "parameters": {"properties": {"x": {"type": "integer"}}}},
]


def call(name, params, nl="\n"):
    body = "".join(f"<parameter={k}>{nl}{v}{nl}</parameter>{nl}" for k, v in params)
    return f"<tool_call>{nl}<function={name}>{nl}{body}</function>{nl}</tool_call>"


CASES = [
    "Just text, no calls. 中文也可以。",
    "Let me check." + call("get_weather", [("city", "Taipei"), ("days", "3")]),
    call("get_weather", [("city", "123"), ("days", "3.0"), ("scale", "1e-05"), ("detail", "true"),
                         ("opts", '{"a": [1, 2.5, null], "b": "中"}'), ("ids", "[1,2]"), ("mode", "a"),
                         ("n", "2"), ("u", "7"), ("nothing", "null"), ("extra", "plain text"), ("extra2", "{bad")]),
    call("get_weather", [("days", "three"), ("scale", "true"), ("detail", "1"), ("opts", "[1]"), ("ids", "{}"),
                         ("u", "1.5"), ("nothing", "0")]),
    call("bash", [("cmd", "ls -la\nfoo </parameter> bar\n# done")]) + "\n" + call("bash", [("cmd", "pwd")]),
    call("bash", [("cmd", "echo hi")], nl="\r\n"),
    call("bare", [("x", "5")]) + " trailing text after the call",
    "partial <tool_c" + "all> not a call? <tool_call>\n<function=bash>\n<parameter=cmd>\nunfinished",
    "text <tool_call>broken</tool_call> then " + call("bash", [("cmd", "x")]),
    call("  spaced name  ", [("k", "1"), ("k", "2")]),
    call("", [("k", "v")]) + call("bash", []),
    "<tool_call>\n<function=a>b>\n<parameter=p>q>\nvalue\n</parameter>\n</function>\n</tool_call>",
    "ends with a partial tag <tool_ca",
    "<<tool_call>\n<function=bash>\n<parameter=cmd>\n\n</parameter>\n</function>\n</tool_call>",
    call("bash", [("cmd", "a")]) + call("bash", [("cmd", "b")]) + call("bash", [("cmd", "c")]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    a = ap.parse_args()
    Detector = load_detector(Path(a.model_dir))
    rng = random.Random(7)
    rows, expected = [], []
    for text in CASES:
        data = text.encode()
        for _ in range(4):
            # random chunk sizes in bytes, moved to character boundaries so both sides see the same pieces
            chunks, pos = [], 0
            while pos < len(data):
                end = min(pos + rng.choice([1, 1, 2, 3, 5, 11, 40]), len(data))
                while end < len(data) and (data[end] & 0xC0) == 0x80:
                    end += 1
                chunks.append(end - pos)
                pos = end
            rows.append({"text": text, "tools": TOOLS, "chunks": chunks})
            r = Detector().detect_and_parse(text, TOOLS)
            e = {"normal": r.normal_text, "calls": [[c.name, c.parameters] for c in r.calls]}
            d, normal, calls, pos = Detector(), "", [], 0
            for n in chunks:
                r = d.parse_streaming_increment(data[pos:pos + n].decode(), TOOLS)
                pos += n
                normal += r.normal_text
                calls += [[c.name, c.parameters] for c in r.calls]
            r = d.finish(TOOLS)
            normal += r.normal_text
            calls += [[c.name, c.parameters] for c in r.calls]
            e["stream_normal"], e["stream_calls"] = normal, calls
            expected.append(e)
    work = REPO / "build" / "toolcheck"
    work.mkdir(parents=True, exist_ok=True)
    with open(work / "in.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    out = subprocess.run([str(REPO / "scripts" / "run.sh"), "build/test_tool_parser build/toolcheck/in.jsonl"],
                         capture_output=True, text=True, check=True).stdout
    got = [json.loads(line) for line in out.splitlines() if line.startswith("{")]
    ok = 0
    for row, e, g in zip(rows, expected, got):
        if e == g:
            ok += 1
        else:
            print(f"MISMATCH {row['text']!r}\n  py  {e}\n  cpp {g}")
    print(f"tool parser: {ok}/{len(rows)} identical")
    sys.exit(0 if ok == len(rows) == len(got) else 1)


if __name__ == "__main__":
    main()

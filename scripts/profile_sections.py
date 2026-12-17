# SPDX-License-Identifier: Apache-2.0
"""Per-section device time of Qwen4 decode steps from a unitrace timeline.

usage: profile_sections.py TIMELINE.json [STEPS]

TIMELINE.json comes from `unitrace --chrome-kernel-logging` (scripts/profile.sh). For each card the
last STEPS complete decode steps (default 20, steps end at the end_step kernel) are split into
sections by kernel name and position in the layer, and the mean device time per step is printed:
kernel time only, so the difference to the measured step time is what the gaps between kernels
cost. All-reduce time includes the wait for the other card (the card that arrives first waits).
"""
import collections
import json
import re
import sys

KINDS = [
    ("EventReset", "v1"), ("AppendBarrier", "v1"),
    ("rmsnorm", "anchor"), ("hc_combine", "anchor"),
    ("hc_kn_mix", "hc_mix"), ("SkinnyKernel", "skinny"),
    # gemv kernels by tile shape (the first template argument is the row count M)
    (r"XmxKernel<\d+, 64, 32", "gemv_gdn_in"), ("XmxSumKernel", "gemv_gdn_in"),
    (r"XmxKernel<\d+, 32, 32", "gemv_ab"), (r"XmxKernel<\d+, 16, 128", "gemv_router"),
    (r"XmxKernel<\d+, 32, 128", "gemv_a"), (r"XmxKernel<\d+, 32, 64", "gemv_b"),
    ("gdn_decode", "gdn"), ("AllReduce::run_impl<unsigned short>", "ar_moe"), ("AllReduce::run_impl", "ar_mixer"),
    ("RouteKernel", "route"), ("moe_decode", "experts"), ("submit_sum", "experts"),
    ("RowGemvKernel", "ple"), ("ple_apply", "ple"),
    ("qsa_select", "attn"), ("ScoreKernel", "attn"), ("HistKernel", "attn"), ("SelectKernel", "attn"),
    ("attn_prep", "attn"), ("AttnKernel", "attn"),
    ("BlockKernel", "sample"), ("RankKernel", "sample"), ("SampleKernel", "sample"), ("AllReduce::barrier", "sample"),
    ("end_step", "sample"),
]


def kind(name):
    for pat, k in KINDS:
        if re.search(pat, name):
            return k
    return "other"


def label_step(seg, layers):
    """Yields (section, duration) for the kernels of one step, in order."""
    hc = -1          # hyper-connection state after an anchor: 0 down, 1 inject/act, 2 up, 3 mix
    moe_done = 0     # MoE all-reduces seen (one per layer)
    prev = None
    for e in seg:
        k, d = kind(e["name"]), e["dur"]
        lab = None
        if k == "v1":
            lab = "(legacy adapter event resets)"
        elif k == "anchor":
            lab, hc = "combine / norm", 0
        elif hc == 0 and k == "gemv_a":
            lab, hc = "hc", 1
        elif hc == 1 and k in ("skinny", "hc_mix"):
            lab, hc = "hc", 2 if k == "hc_mix" else 1
        elif hc == 2 and k == "gemv_b":
            lab, hc = "hc", 3
        elif hc == 3 and k == "hc_mix":
            lab, hc = "hc", -1
        else:
            hc = -1
            if k == "gemv_a" and moe_done >= layers:
                lab = "lm_head"
            elif k == "gemv_a" and prev in ("gdn", "attention"):
                lab = "proj_out"
            elif k == "gemv_a" and prev == "hc":
                lab = "proj_in.attn"
            elif k == "gemv_a" and prev == "moe.router":
                lab = "moe.shared"
            elif k == "gemv_b" and prev == "moe.route":
                lab = "moe.shared"
            else:
                lab = {"gemv_gdn_in": "proj_in.gdn", "gemv_ab": "proj_in.ab", "gdn": "gdn", "attn": "attention",
                       "ar_mixer": "allreduce", "ar_moe": "allreduce", "gemv_router": "moe.router",
                       "route": "moe.route", "experts": "moe.experts", "ple": "ple", "sample": "sampling"}.get(k)
            if lab is None:
                lab = "other: " + re.sub(r"\(.*", "", e["name"])[:48]
            if k == "ar_moe":
                moe_done += 1
        prev = lab
        yield lab, d


def main():
    path = sys.argv[1]
    nsteps = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    d = json.load(open(path))
    ev = d["traceEvents"] if isinstance(d, dict) else d
    gpu = [e for e in ev if e.get("ph") == "X" and e.get("cat") == "gpu_op"]
    for pid in sorted({e["pid"] for e in gpu}):
        k = sorted((e for e in gpu if e["pid"] == pid), key=lambda e: e["ts"])
        ends = [i for i, e in enumerate(k) if "end_step" in e["name"]]
        steps = list(zip(ends[-nsteps - 1:-1], ends[-nsteps:]))
        if not steps:
            print(f"device {pid}: no complete decode steps")
            continue
        tot, cnt = collections.defaultdict(float), collections.Counter()
        span = 0.0
        for a, b in steps:
            seg = k[a + 1:b + 1]
            span += seg[-1]["ts"] + seg[-1]["dur"] - (k[a]["ts"] + k[a]["dur"])
            for lab, dur in label_step(seg, 40):
                tot[lab] += dur
                cnt[lab] += 1
        n = len(steps)
        print(f"device {pid}: {n} steps, span {span / n:.1f} us per step (under the profiler)")
        busy = 0.0
        for lab, t in sorted(tot.items(), key=lambda x: -x[1]):
            print(f"  {lab:32s} {t / n:8.1f} us  {cnt[lab] / n:6.0f} kernels  {t / cnt[lab]:7.2f} us each")
            if not lab.startswith("("):
                busy += t / n
        print(f"  {'kernel time (no adapter resets)':32s} {busy:8.1f} us")


if __name__ == "__main__":
    main()

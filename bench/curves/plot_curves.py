# SPDX-License-Identifier: Apache-2.0
"""Draw the README chart from qwen4-curves.csv: decode and prefill speed against prompt length.

    uv run --with matplotlib python bench/curves/plot_curves.py

Writes qwen4-curves.png (light) and qwen4-curves-dark.png (dark, GitHub's dark surface) next to
this script. The README picks one with <picture> and prefers-color-scheme.
"""
import csv
import json
import os
from decimal import ROUND_HALF_UP, Decimal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

THEMES = {
    "light": dict(surface="#ffffff", text="#1f2328", muted="#59636e", grid="#e6e8eb",
                  croc="#257de0", vllm="#8b949e", out="qwen4-curves.png"),
    "dark": dict(surface="#0d1117", text="#e6edf3", muted="#9198a1", grid="#262c36",
                 croc="#338ced", vllm="#6e7681", out="qwen4-curves-dark.png"),
}


def load():
    with open(os.path.join(HERE, "qwen4-curves.csv")) as f:
        rows = list(csv.DictReader(f))
    col = lambda k: [float(r[k]) for r in rows]  # noqa: E731
    return dict(x=col("prompt_tokens"), vd=col("vllm_decode_tps"), cd=col("crocinfer_decode_tps"),
                vp=col("vllm_prefill_tps"), cp=col("crocinfer_prefill_tps"))


def ratios(key):
    """CrocInfer / vLLM per prompt length, from the unrounded run means in the JSON files."""
    def runs(name):
        with open(os.path.join(HERE, f"qwen4-{name}.json")) as f:
            return {r["target"]: r[key] for r in json.load(f)}
    v, c = runs("vllm"), runs("crocinfer")
    return [c[t] / v[t] for t in sorted(c) if t in v]


def span(rs):
    r2 = lambda x: Decimal(x).quantize(Decimal("0.01"), ROUND_HALF_UP)  # noqa: E731  (as bench/curves/README.md)
    return f"{r2(min(rs))}–{r2(max(rs))}×"


def tokens(v, _=None):
    return f"{v / 1000:.0f}K"


def panel(ax, t, x, croc, vllm, title, ratio, ymax, ystep):
    ax.set_facecolor(t["surface"])
    ax.fill_between(x, vllm, croc, color=t["croc"], alpha=0.10, linewidth=0, zorder=1)
    for ys, color, z in ((vllm, t["vllm"], 2), (croc, t["croc"], 3)):
        ax.plot(x, ys, color=color, linewidth=2.2, solid_capstyle="round", solid_joinstyle="round", zorder=z)
        ax.scatter(x, ys, s=26, color=color, edgecolors=t["surface"], linewidths=1.6, zorder=z + 1)

    ax.set_xscale("log")
    ax.set_xlim(x[0] / 1.25, x[-1] * 1.25)
    ax.xaxis.set_major_locator(FixedLocator([1000, 4000, 16000, 64000, 226000]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(tokens))
    ax.set_ylim(0, ymax)
    ax.set_yticks(range(0, ymax + 1, ystep))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.grid(axis="y", color=t["grid"], linewidth=0.8, zorder=0)
    ax.tick_params(colors=t["muted"], labelsize=9.5, length=0, pad=6)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(t["grid"])
    ax.set_xlabel("prompt length (tokens)", color=t["muted"], fontsize=9.5, labelpad=6)

    # title row: the name left, the speed-up as the headline number right
    ax.text(0, 1.16, title, transform=ax.transAxes, color=t["text"], fontsize=13, fontweight="bold", va="bottom")
    ax.text(0, 1.08, "tok/s, higher is better", transform=ax.transAxes, color=t["muted"], fontsize=9.5, va="bottom")
    ax.text(1, 1.16, ratio, transform=ax.transAxes, color=t["text"], fontsize=20, fontweight="bold",
            ha="right", va="bottom")
    ax.text(1, 1.08, "faster than vLLM", transform=ax.transAxes, color=t["muted"], fontsize=9.5,
            ha="right", va="bottom")

    # end labels: the series name and its last value, in text colours; the dot beside carries identity
    for ys, name in ((croc, "CrocInfer"), (vllm, "vLLM")):
        ax.annotate(f"{name}  {ys[-1]:,.0f}", (x[-1], ys[-1]), xytext=(10, 0), textcoords="offset points",
                    va="center", ha="left", color=t["text"], fontsize=10, fontweight="bold" if name == "CrocInfer" else "normal",
                    annotation_clip=False)


def draw(theme, d):
    t = THEMES[theme]
    plt.rcParams["font.family"] = ["Noto Sans", "DejaVu Sans"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), dpi=200)
    fig.patch.set_facecolor(t["surface"])
    fig.subplots_adjust(left=0.06, right=0.88, top=0.68, bottom=0.17, wspace=0.42)

    panel(axes[0], t, d["x"], d["cd"], d["vd"], "Decode", span(ratios("decode_tps")), 200, 50)
    panel(axes[1], t, d["x"], d["cp"], d["vp"], "Prefill", span(ratios("prefill_tps")), 6000, 2000)

    fig.text(0.06, 0.965, "Qwen4-35B-A3B-FP8 on two Arc Pro B70", color=t["text"], fontsize=15, fontweight="bold",
             va="top")
    fig.text(0.06, 0.895, "CrocInfer vs vLLM, same checkpoint and cards, single stream, MTP speculation on both",
             color=t["muted"], fontsize=10.5, va="top")
    fig.text(0.06, 0.018, "Mean of 2 runs per length, greedy, cold prefix cache. Method and numbers: bench/curves.",
             color=t["muted"], fontsize=8.5)
    out = os.path.join(HERE, t["out"])
    fig.savefig(out, facecolor=t["surface"])
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    data = load()
    for name in THEMES:
        draw(name, data)

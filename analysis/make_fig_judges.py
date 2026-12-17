"""
Figure 1: overall accuracy of the SAME Qwen3.5-2B responses under each judge, at 256 vs. 1,024 new tokens.

Data (no hand-typed numbers):
  256 tokens    rescore_outputs/summary.json          (<model>__<judge>.truth)
  1,024 tokens  rescore_outputs/length_summary.json   (summary.<model>__<judge>.truth)
  GPT5-rub      rescore_outputs/judgments/<model>_len1024__gpt5_rubric.jsonl (1,024 only; plotted once complete)
  GemPro-rub    rescore_outputs/judgments/<model>_len1024__geminipro_rubric.jsonl (1,024 only; Addendum C, K6)

Encoding: hue = judge provider (Gemini blue, OpenAI orange; palette validated with the dataviz
validator, all-pairs CVD dE 26.6); line style + marker = configuration within the provider; every line
is labelled directly, so identity never depends on colour alone.

    python analysis/make_fig_judges.py   -> SRW/fig_judges.pdf (+ .png preview)
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "rescore_outputs")
FIG = os.path.join(REPO, "SRW", "fig_judges")

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "serif",
                     "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
                     "font.size": 8, "axes.linewidth": 0.6})

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#1a1a1a", "#5f5f5f", "#e6e6e6"
JUDGES = [  # key, label, colour, linestyle, marker
    ("gemini_binary", "Gem-bin", BLUE, "-", "o"),
    ("gemini_rubric", "Gem-rub", BLUE, "--", "s"),
    ("gpt5nano_rubric", "Nano-rub", ORANGE, "-", "^"),
    ("gpt5_rubric", "GPT5-rub", ORANGE, "--", "D"),
    ("geminipro_rubric", "GemPro-rub", BLUE, ":", "v"),
]
ONLY_1024 = {"gpt5_rubric", "geminipro_rubric"}
MODELS = [("pretrained_2b", "Pretrained"), ("sft_2b", "SFT")]


def acc_1024(model, judge):
    p = os.path.join(OUT, "judgments", f"{model}_len1024__{judge}.jsonl")
    if not os.path.exists(p):
        return None
    rows = [json.loads(line) for line in open(p)]
    if len(rows) < 700:  # incomplete run: do not plot a partial estimate
        return None
    assert len({r["i"] for r in rows}) == 700
    return 100 * sum(r["correct"] for r in rows) / 700


def main():
    s256 = json.load(open(os.path.join(OUT, "summary.json")))
    s1024 = json.load(open(os.path.join(OUT, "length_summary.json")))["summary"]
    data = {}
    for m, _ in MODELS:
        for j, *_ in JUDGES:
            if j in ONLY_1024:
                data[(m, j)] = (None, acc_1024(m, j))
            else:
                data[(m, j)] = (100 * s256[f"{m}__{j}"]["truth"], 100 * s1024[f"{m}__{j}"]["truth"])

    fig, axes = plt.subplots(1, 2, figsize=(3.15, 2.35), sharey=True, gridspec_kw={"width_ratios": [1.0, 1.35]})
    for ax, (m, title) in zip(axes, MODELS):
        for j, label, col, ls, mk in JUDGES:
            a, b = data[(m, j)]
            if b is None:
                continue
            if a is None:
                ax.plot([1], [b], ls="none", marker=mk, ms=4.5, color=col, mfc="white", mew=1.2, zorder=3)
            else:
                ax.plot([0, 1], [a, b], ls=ls, lw=1.4, color=col, marker=mk, ms=4.5,
                        mfc=col, mec="white", mew=0.6, zorder=3)
        x_arrow = 1.2 if m == "pretrained_2b" else 1.95
        hi = max(v[1] for k, v in data.items() if k[0] == m and v[1] is not None)
        lo = min(v[1] for k, v in data.items() if k[0] == m and v[1] is not None)
        ax.annotate("", xy=(x_arrow, lo), xytext=(x_arrow, hi),
                    arrowprops=dict(arrowstyle="<->", lw=0.6, color=MUTED, shrinkA=0, shrinkB=0))
        ax.text(x_arrow + 0.05, (hi + lo) / 2, f"{hi - lo:.0f} pts", rotation=90, va="center", ha="left",
                fontsize=6.5, color=MUTED)
        ax.set_title(title, fontsize=8, color=INK, pad=3)
        ax.set_xticks([0, 1], ["256", "1,024"])
        ax.set_xlim(-0.25, 1.4 if m == "pretrained_2b" else 2.15)
        ax.set_ylim(0, 100)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color(MUTED)
        ax.spines["bottom"].set_color(MUTED)
        ax.tick_params(colors=MUTED, length=2, width=0.5)
    axes[0].set_ylabel("Judged accuracy (%)", color=INK)
    fig.supxlabel("Max new tokens", fontsize=8, color=INK, y=0.02)

    # Direct labels to the right of the 1,024-token points of the SFT panel (same encoding in both panels).
    ax = axes[1]
    pts = sorted(((data[("sft_2b", j)][1], lab) for j, lab, *_ in JUDGES if data[("sft_2b", j)][1] is not None))
    placed, last = [], -1e9
    for y, lab in pts:  # nudge apart so labels never overlap
        y_lab = max(y, last + 5.0)
        placed.append((y, y_lab, lab))
        last = y_lab
    for y, y_lab, lab in placed:
        ax.text(1.17, y_lab, lab, ha="left", va="center", fontsize=6.5, color=INK)
        if abs(y_lab - y) > 1.5:  # leader line when a label had to move away from its point
            ax.plot([1.04, 1.15], [y, y_lab], lw=0.4, color=MUTED, zorder=2)

    fig.tight_layout(pad=0.3, w_pad=0.6)
    fig.savefig(FIG + ".pdf")
    fig.savefig(FIG + ".png", dpi=300)
    print({f"{m}/{j}": tuple(None if x is None else round(x, 1) for x in v) for (m, j), v in data.items()})


if __name__ == "__main__":
    main()

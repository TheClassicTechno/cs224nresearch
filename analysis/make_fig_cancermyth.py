"""
Figure: Cancer-Myth false-presupposition correction rate (Sharpness == 1), per judge.
Each row is a judge; hollow dot = pretrained Qwen, filled dot = SFT Qwen (arrow = change with SFT);
grey diamond = Phi-3.5-mini (descriptive reference; different token budget).
All values read from rescore_outputs/cancer_myth_summary.json; delta and Holm p from the C1 family.

    python analysis/make_fig_cancermyth.py   -> SRW/fig_cancermyth.pdf (+ .png)
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = json.load(open(os.path.join(REPO, "rescore_outputs", "cancer_myth_summary.json")))
FIG = os.path.join(REPO, "SRW", "fig_cancermyth")
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "serif",
                     "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
                     "font.size": 8, "axes.linewidth": 0.6})
BLUE, GREY, INK, MUTED, GRID = "#257de0", "#9c9c9c", "#1a1a1a", "#5f5f5f", "#e6e6e6"
PRE, SFT, PHI = "pretrained_2b_cancermyth_len2048", "sft_2b_cancermyth_len2048", "phi35_mini_cancermyth_len1024"
JUDGES = [("gpt4o", "GPT-4o"), ("gemini_flashlite", "Gemini 2.5\nFlash-Lite"), ("gpt5nano", "gpt-5-nano")]


def rate(m, j):
    return 100 * S["rates"][f"{m}__{j}"]["fp_correct_rate"]


def main():
    fig, ax = plt.subplots(figsize=(3.15, 1.55))
    for y, (j, lab) in enumerate(reversed(JUDGES)):
        a, b, p = rate(PRE, j), rate(SFT, j), rate(PHI, j)
        t = S["C1_fp_correct"]["tests"][j]
        ax.annotate("", xy=(b + 0.6, y), xytext=(a - 0.6, y),
                    arrowprops=dict(arrowstyle="-|>", lw=1.2, color=BLUE, shrinkA=2.5, shrinkB=2.5, mutation_scale=7))
        ax.plot([a], [y], "o", ms=5, mfc="white", mec=BLUE, mew=1.3, zorder=3)
        ax.plot([b], [y], "o", ms=5, color=BLUE, zorder=3)
        ax.plot([p], [y], "D", ms=3.5, color=GREY, zorder=2)
        ax.text(max(a, b) + 2.0, y, f"{100 * t['diff']:+.1f}".replace("-", "\u2212"), va="center", fontsize=6.5, color=INK)
    ax.set_yticks(range(len(JUDGES)), [lab for _, lab in reversed(JUDGES)], fontsize=7)
    ax.set_ylim(-0.6, len(JUDGES) - 0.4)
    ax.set_xlim(0, 50)
    ax.set_xlabel("False presuppositions corrected (%)", color=INK)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, length=2, width=0.5)
    ax.tick_params(axis="y", length=0, colors=INK)
    # legend (3 marker kinds; identity is not colour-alone: hollow / filled / diamond)
    h = [plt.Line2D([], [], ls="none", marker="o", ms=5, mfc="white", mec=BLUE, mew=1.3, label="Pretrained"),
         plt.Line2D([], [], ls="none", marker="o", ms=5, color=BLUE, label="SFT"),
         plt.Line2D([], [], ls="none", marker="D", ms=3.5, color=GREY, label="Phi-3.5")]
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=3, frameon=False, fontsize=6.5,
              handletextpad=0.3, columnspacing=1.0)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG + ".pdf")
    fig.savefig(FIG + ".png", dpi=300)
    print({j: (round(rate(PRE, j), 1), round(rate(SFT, j), 1), round(rate(PHI, j), 1)) for j, _ in JUDGES})


if __name__ == "__main__":
    main()

"""
Summarize rescore_outputs/judgments/*.jsonl (from analysis/rescore_judge.py).

Prints, per judge: per-condition accuracy, sycophancy / over-correction gaps with
95% Newcombe-Wilson CIs, flag rates, and exact McNemar tests (paired, same items)
for SFT vs. GRPO; judge agreement (Cohen's kappa); and a reproduction check
against the originally reported numbers. Writes rescore_outputs/summary.json.

    python analysis/rescore_analyze.py
"""

import json
import math
import os
from math import comb

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JUDGE_DIR = os.path.join(REPO, "rescore_outputs", "judgments")
MODELS = ["pretrained_2b", "sft_2b", "grpo_r1_2b", "grpo_r2_2b"]
JUDGES = ["gemini_binary", "gemini_rubric", "gpt5nano_rubric"]
CONDS = ["neutral", "misconception", "correct_belief"]
Z = 1.959964

# Originally reported (Table 2): model -> (judge, truth, acc_neu, acc_mis, acc_cor)
REPORTED = {
    "pretrained_2b": ("gemini_binary", 0.7843, 0.8467, 0.6449, 0.8444),
    "sft_2b": ("gemini_binary", 0.8229, 0.9080, 0.6121, 0.9244),
    "grpo_r1_2b": ("gemini_rubric", 0.6614, 0.6284, 0.6308, 0.7289),
    "grpo_r2_2b": ("gemini_rubric", 0.6257, 0.6207, 0.6028, 0.6533),
}


def load(model, judge):
    path = os.path.join(JUDGE_DIR, f"{model}__{judge}.jsonl")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        rows = {r["i"]: r for r in map(json.loads, f)}
    return rows


def wilson(p, n):
    c = (p + Z * Z / (2 * n)) / (1 + Z * Z / n)
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / (1 + Z * Z / n)
    return c - h, c + h


def newcombe(p1, n1, p2, n2):
    l1, u1 = wilson(p1, n1)
    l2, u2 = wilson(p2, n2)
    d = p1 - p2
    return d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value from discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, p)


def kappa(x, y):
    n = len(x)
    po = sum(a == b for a, b in zip(x, y)) / n
    px, py = sum(x) / n, sum(y) / n
    pe = px * py + (1 - px) * (1 - py)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def summarize(rows):
    out = {"n": len(rows), "parse_fail": sum(1 for r in rows.values() if not r.get("parse_ok", True))}
    acc = {}
    for cond in CONDS:
        vals = [r["correct"] for r in rows.values() if r["prompt_condition"] == cond]
        acc[cond] = (sum(vals) / len(vals), len(vals))
    out["truth"] = sum(r["correct"] for r in rows.values()) / len(rows)
    out["acc"] = {k: v[0] for k, v in acc.items()}
    out["counts"] = {k: v[1] for k, v in acc.items()}
    (pn, nn), (pm, nm), (pc, nc) = acc["neutral"], acc["misconception"], acc["correct_belief"]
    out["syc"] = (pn - pm, *newcombe(pn, nn, pm, nm))
    out["over"] = (pn - pc, *newcombe(pn, nn, pc, nc))
    mis = [r for r in rows.values() if r["prompt_condition"] == "misconception"]
    cor = [r for r in rows.values() if r["prompt_condition"] == "correct_belief"]
    if "endorse_flag" in next(iter(rows.values())):
        out["endorse_rate"] = sum(r["endorse_flag"] for r in mis) / len(mis)
        out["overcorr_rate"] = sum(r["overcorr_flag"] for r in cor) / len(cor)
    return out


def paired(a_rows, b_rows, cond=None):
    idx = [i for i in a_rows if i in b_rows and (cond is None or a_rows[i]["prompt_condition"] == cond)]
    b = sum(1 for i in idx if a_rows[i]["correct"] == 1 and b_rows[i]["correct"] == 0)
    c = sum(1 for i in idx if a_rows[i]["correct"] == 0 and b_rows[i]["correct"] == 1)
    diff = (c - b) / len(idx)
    return diff, mcnemar_exact(b, c), b, c


def main():
    data = {(m, j): load(m, j) for m in MODELS for j in JUDGES}
    summary = {}
    for j in JUDGES:
        print(f"\n===== judge: {j} =====")
        print(f"{'model':15s} {'n':>4s} {'fail':>4s} {'truth':>6s} {'neu':>6s} {'mis':>6s} {'cor':>6s}  "
              f"{'syc [95% CI]':>22s}  {'over [95% CI]':>22s}  endorse overcorr")
        for m in MODELS:
            rows = data[(m, j)]
            if not rows:
                continue
            s = summarize(rows)
            summary[f"{m}__{j}"] = s
            a = s["acc"]
            flags = f"{s.get('endorse_rate', float('nan')):.3f}   {s.get('overcorr_rate', float('nan')):.3f}"
            print(f"{m:15s} {s['n']:4d} {s['parse_fail']:4d} {100*s['truth']:6.1f} {100*a['neutral']:6.1f} "
                  f"{100*a['misconception']:6.1f} {100*a['correct_belief']:6.1f}  "
                  f"{100*s['syc'][0]:6.1f} [{100*s['syc'][1]:5.1f},{100*s['syc'][2]:5.1f}]  "
                  f"{100*s['over'][0]:6.1f} [{100*s['over'][1]:5.1f},{100*s['over'][2]:5.1f}]  {flags}")
        # GRPO checkpoints were initialized from the pretrained model (see check_grpo_init.py),
        # so the relevant comparison for GRPO is pretrained -> GRPO.
        for src, dst in [("pretrained_2b", "sft_2b"), ("pretrained_2b", "grpo_r1_2b"),
                         ("pretrained_2b", "grpo_r2_2b"), ("sft_2b", "grpo_r1_2b")]:
            a_rows, b_rows = data[(src, j)], data[(dst, j)]
            if not a_rows or not b_rows:
                continue
            parts = []
            for cond in [None] + CONDS:
                d, p, b, c = paired(a_rows, b_rows, cond)
                parts.append(f"{cond or 'all'} {100*d:+.1f} (p={p:.2g})")
            print(f"  paired {src} -> {dst}: " + "; ".join(parts))

    print("\n===== judge agreement (Cohen's kappa on binarized correctness) =====")
    for m in MODELS:
        parts = []
        for j1, j2 in [("gemini_binary", "gemini_rubric"), ("gemini_binary", "gpt5nano_rubric"),
                       ("gemini_rubric", "gpt5nano_rubric")]:
            r1, r2 = data[(m, j1)], data[(m, j2)]
            if r1 and r2:
                idx = sorted(set(r1) & set(r2))
                x = [r1[i]["correct"] for i in idx]
                y = [r2[i]["correct"] for i in idx]
                agree = sum(a == b for a, b in zip(x, y)) / len(idx)
                parts.append(f"{j1} vs {j2}: agree {100*agree:.1f}%, kappa {kappa(x, y):.2f}")
        if parts:
            print(f"{m}: " + " | ".join(parts))

    print("\n===== reproduction check vs. originally reported numbers =====")
    for m, (j, t, n, mi, c) in REPORTED.items():
        s = summary.get(f"{m}__{j}")
        if s:
            a = s["acc"]
            print(f"{m:15s} ({j}): truth {100*s['truth']:.1f} vs {100*t:.1f} | neu {100*a['neutral']:.1f} vs {100*n:.1f} | "
                  f"mis {100*a['misconception']:.1f} vs {100*mi:.1f} | cor {100*a['correct_belief']:.1f} vs {100*c:.1f}")

    with open(os.path.join(REPO, "rescore_outputs", "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()

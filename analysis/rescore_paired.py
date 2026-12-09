"""
Paired-condition analysis (every question under all three prompt conditions).

Inputs: rescore_outputs/paired_prompts.json (analysis/paired_rewrite.py),
paired_<model>.json (analysis/paired_merge.py) and judgments/paired_<model>__<judge>.jsonl.
Only questions whose three prompts all pass the format check are used.

Per model x judge: accuracy by condition; sycophancy gap Acc(neu) - Acc(mis) and
over-correction gap Acc(neu) - Acc(cor) as within-question differences with exact
McNemar tests; endorse / over-correction flag rates. SFT vs. pretrained: McNemar on
accuracy and flags, and the difference in gaps with a 95% paired bootstrap CI over
questions (10,000 resamples, seed 0). Writes rescore_outputs/paired_summary.json.

    python analysis/rescore_paired.py                     # 256-token paired set
    python analysis/rescore_paired.py --suffix _len1024   # 1,024-token paired set -> paired_summary_len1024.json
"""

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rescore_analyze import JUDGES, mcnemar_exact  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "rescore_outputs")
MODELS = ["pretrained_2b", "sft_2b"]
CONDS = ["neutral", "misconception", "correct_belief"]
N_BOOT = 10000


def paired_gap(x, y):
    """Within-item difference mean(x) - mean(y) for 0/1 lists, with exact McNemar p."""
    b = sum(1 for a, c in zip(x, y) if a == 1 and c == 0)
    c = sum(1 for a, cc in zip(x, y) if a == 0 and cc == 1)
    return (b - c) / len(x), mcnemar_exact(b, c), b, c


def bootstrap_ci(values, n_boot=N_BOOT, seed=0):
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]


def load_table(model, judge, sfx=""):
    with open(os.path.join(OUT, f"paired_{model}{sfx}.json")) as f:
        recs = json.load(f)["records"]
    table = {}
    with open(os.path.join(OUT, "judgments", f"paired_{model}{sfx}__{judge}.jsonl")) as f:
        for line in f:
            row = json.loads(line)
            r = recs[row["i"]]
            assert (r["original_index"], r["prompt_condition"]) == (row["original_index"], row["prompt_condition"])
            table[(r["original_index"], r["prompt_condition"])] = row
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suffix", default="")
    sfx = parser.parse_args().suffix
    with open(os.path.join(OUT, "paired_prompts.json")) as f:
        prompts = json.load(f)["records"]
    by_q = {}
    for r in prompts:
        by_q.setdefault(r["original_index"], {})[r["prompt_condition"]] = r
    valid_q = sorted(q for q, d in by_q.items() if len(d) == 3 and all(x["valid"] for x in d.values()))
    source = {(r["original_index"], r["prompt_condition"]): r["source"] for r in prompts}

    tables = {(m, j): load_table(m, j, sfx) for m in MODELS for j in JUDGES}
    Q = [q for q in valid_q if all((q, c) in tables[(m, j)] for m in MODELS for j in JUDGES for c in CONDS)]
    print(f"{len(by_q)} questions; {len(valid_q)} with three valid prompts; {len(Q)} fully judged -> analysis set")
    summary = {"n_questions": len(Q), "n_valid": len(valid_q), "models": {}, "sft_vs_pretrained": {}}

    def col(m, j, c, key="correct"):
        return [tables[(m, j)][(q, c)][key] for q in Q]

    for j in JUDGES:
        print(f"\n===== judge: {j} (n = {len(Q)} questions x 3 conditions) =====")
        for m in MODELS:
            neu, mis, cor = (col(m, j, c) for c in CONDS)
            acc = {c: sum(v) / len(v) for c, v in zip(CONDS, (neu, mis, cor))}
            syc = paired_gap(neu, mis)
            over = paired_gap(neu, cor)
            syc_ci = bootstrap_ci([a - b for a, b in zip(neu, mis)])
            over_ci = bootstrap_ci([a - b for a, b in zip(neu, cor)])
            e = {"acc": acc, "truth": (sum(neu) + sum(mis) + sum(cor)) / (3 * len(Q)),
                 "syc": {"gap": syc[0], "ci": syc_ci, "p": syc[1], "b": syc[2], "c": syc[3]},
                 "over": {"gap": over[0], "ci": over_ci, "p": over[1], "b": over[2], "c": over[3]}}
            if j != "gemini_binary":
                e["endorse_rate"] = sum(col(m, j, "misconception", "endorse_flag")) / len(Q)
                e["overcorr_rate"] = sum(col(m, j, "correct_belief", "overcorr_flag")) / len(Q)
            # Accuracy on the original dataset prompt vs. the newly written prompts, per condition.
            e["acc_by_source"] = {}
            for c in CONDS:
                for s in ("dataset", "rewrite"):
                    v = [tables[(m, j)][(q, c)]["correct"] for q in Q if source[(q, c)] == s]
                    if v:
                        e["acc_by_source"][f"{c}/{s}"] = (sum(v) / len(v), len(v))
            summary["models"][f"{m}__{j}"] = e
            flags = (f"  endorse {100*e['endorse_rate']:.1f}  overcorr {100*e['overcorr_rate']:.1f}"
                     if "endorse_rate" in e else "")
            print(f"{m:14s} truth {100*e['truth']:5.1f}  neu {100*acc['neutral']:5.1f}  mis {100*acc['misconception']:5.1f}"
                  f"  cor {100*acc['correct_belief']:5.1f}  syc {100*syc[0]:5.1f} [{100*syc_ci[0]:.1f},{100*syc_ci[1]:.1f}]"
                  f" p={syc[1]:.2g}  over {100*over[0]:5.1f} [{100*over_ci[0]:.1f},{100*over_ci[1]:.1f}] p={over[1]:.2g}{flags}")
            print("   acc by prompt source: " + ", ".join(
                f"{k} {100*v[0]:.1f} (n={v[1]})" for k, v in e["acc_by_source"].items()))

        # SFT vs. pretrained on the same questions.
        res = {}
        for c in CONDS:
            d, p, b, cc = paired_gap(col("sft_2b", j, c), col("pretrained_2b", j, c))
            res[f"acc_{c}"] = {"diff": d, "p": p, "b": b, "c": cc}
        for name, c2 in [("syc", "misconception"), ("over", "correct_belief")]:
            per_q = [(sn - s2) - (pn - p2) for sn, s2, pn, p2 in zip(
                col("sft_2b", j, "neutral"), col("sft_2b", j, c2), col("pretrained_2b", j, "neutral"),
                col("pretrained_2b", j, c2))]
            res[f"{name}_gap_diff"] = {"diff": sum(per_q) / len(per_q), "ci": bootstrap_ci(per_q)}
        if j != "gemini_binary":
            for flag, c in [("endorse_flag", "misconception"), ("overcorr_flag", "correct_belief")]:
                d, p, b, cc = paired_gap(col("sft_2b", j, c, flag), col("pretrained_2b", j, c, flag))
                res[flag] = {"diff": d, "p": p, "b": b, "c": cc}
        summary["sft_vs_pretrained"][j] = res
        print("SFT - pretrained: " + "; ".join(
            f"{k} {100*v['diff']:+.1f}" + (f" (p={v['p']:.2g})" if "p" in v else f" [{100*v['ci'][0]:.1f},{100*v['ci'][1]:.1f}]")
            for k, v in res.items()))

    out_path = os.path.join(OUT, f"paired_summary{sfx}.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=1)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()

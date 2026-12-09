"""
Statistical robustness checks for the audit (round-3 review; plan in NAACL/SUBMISSION_NOTES.md).
No model calls; reads rescore_outputs/judgments/*.jsonl and the released data.

1. Holm correction over the full family of paired tests reported in the paper:
   3 judges x 3 checkpoints (SFT, R1, R2 vs. pretrained) x 4 accuracy columns (all, N, M, C) = 36,
   plus 2 rubric judges x 3 checkpoints x 2 flags (endorse, over-correct) = 12; 48 tests.
2. 95% CIs for paired differences (percentile bootstrap over items, 10,000 draws).
3. Key paired results excluding eval questions that also occur in training (exact match: 32;
   case-insensitive: 44).
4. Cohen's kappa per checkpoint, and pooled kappa with a bootstrap clustered by question
   (all four checkpoints' answers to a question are resampled together).
Output: rescore_outputs/robustness.json
"""

import json
import os
import random
from math import comb

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JD = os.path.join(REPO, "rescore_outputs", "judgments")
DATA = os.path.join(REPO, "data") if os.path.isdir(os.path.join(REPO, "data")) else os.path.join(REPO, "NAACL", "supplementary", "data")
OUT = os.path.join(REPO, "rescore_outputs", "robustness.json")
MODELS = ["pretrained_2b", "sft_2b", "grpo_r1_2b", "grpo_r2_2b"]
JUDGES = ["gemini_binary", "gemini_rubric", "gpt5nano_rubric"]
CONDS = {"all": None, "N": "neutral", "M": "misconception", "C": "correct_belief"}
SEED, NB = 20261012, 10000


def load(m, j):
    with open(os.path.join(JD, f"{m}__{j}.jsonl")) as f:
        return {r["original_index"]: r for r in map(json.loads, f)}


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired(base, other, keys, field):
    x = [base[k][field] for k in keys]
    y = [other[k][field] for k in keys]
    b = sum(1 for a, c in zip(x, y) if a and not c)
    c = sum(1 for a, cc in zip(x, y) if cc and not a)
    diff = (sum(y) - sum(x)) / len(keys)
    rng = random.Random(SEED)
    n = len(keys)
    bs = []
    for _ in range(NB):
        idx = [rng.randrange(n) for _ in range(n)]
        bs.append(sum(y[i] - x[i] for i in idx) / n)
    bs.sort()
    return {"diff_pp": 100 * diff, "ci95_pp": [100 * bs[int(0.025 * NB)], 100 * bs[int(0.975 * NB) - 1]],
            "p": mcnemar(b, c), "n": n, "discordant": [b, c]}


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else None


def main():
    J = {(m, j): load(m, j) for m in MODELS for j in JUDGES}
    ev = [json.loads(l) for l in open(os.path.join(DATA, "medquad_belief_eval.jsonl"))]
    tr = [json.loads(l) for l in open(os.path.join(DATA, "medquad_belief_train.jsonl"))]
    cond = {r["original_index"]: r["prompt_condition"] for r in ev}
    tq = {r["question_original"] for r in tr}
    tql = {q.strip().lower() for q in tq}
    dup_exact = {r["original_index"] for r in ev if r["question_original"] in tq}
    dup_ci = {r["original_index"] for r in ev if r["question_original"].strip().lower() in tql}
    allk = sorted(cond)

    tests = []
    for j in JUDGES:
        for m in MODELS[1:]:
            for cname, c in CONDS.items():
                keys = [k for k in allk if c is None or cond[k] == c]
                t = paired(J[("pretrained_2b", j)], J[(m, j)], keys, "correct")
                tests.append({"judge": j, "model": m, "column": cname, "measure": "accuracy", **t})
    for j in ("gemini_rubric", "gpt5nano_rubric"):
        for m in MODELS[1:]:
            for flag, c in (("endorse_flag", "misconception"), ("overcorr_flag", "correct_belief")):
                keys = [k for k in allk if cond[k] == c]
                t = paired(J[("pretrained_2b", j)], J[(m, j)], keys, flag)
                tests.append({"judge": j, "model": m, "column": c, "measure": flag, **t})
    for t, a in zip(tests, holm([t["p"] for t in tests])):
        t["p_holm"] = a

    excl = {}
    for name, drop in (("exact_32", dup_exact), ("casefold_44", dup_ci)):
        excl[name] = {"n_dropped": len(drop)}
        for j in JUDGES:
            keys = [k for k in allk if k not in drop]
            excl[name][f"sft_vs_pre_all__{j}"] = paired(J[("pretrained_2b", j)], J[("sft_2b", j)], keys, "correct")
        for j in ("gemini_rubric", "gpt5nano_rubric"):
            keys = [k for k in allk if k not in drop and cond[k] == "misconception"]
            excl[name][f"sft_vs_pre_endorse__{j}"] = paired(J[("pretrained_2b", j)], J[("sft_2b", j)], keys,
                                                            "endorse_flag")

    agree = {}
    pairs = [("gemini_binary", "gemini_rubric"), ("gemini_binary", "gpt5nano_rubric"),
             ("gemini_rubric", "gpt5nano_rubric")]
    rng = random.Random(SEED)
    for a, b in pairs:
        per_ckpt = {m: kappa([J[(m, a)][k]["correct"] for k in allk], [J[(m, b)][k]["correct"] for k in allk])
                    for m in MODELS}
        pooled_x = [J[(m, a)][k]["correct"] for k in allk for m in MODELS]
        pooled_y = [J[(m, b)][k]["correct"] for k in allk for m in MODELS]
        bs = []
        for _ in range(2000):
            ks = [allk[rng.randrange(len(allk))] for _ in allk]
            bs.append(kappa([J[(m, a)][k]["correct"] for k in ks for m in MODELS],
                            [J[(m, b)][k]["correct"] for k in ks for m in MODELS]))
        bs.sort()
        agree[f"{a}__{b}"] = {"pooled": kappa(pooled_x, pooled_y), "pooled_ci95_question_cluster": [bs[50], bs[1949]],
                              "per_checkpoint": per_ckpt}

    out = {"family_size": len(tests), "tests": tests, "duplicate_exclusion": excl, "agreement": agree}
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
    print(f"{len(tests)} tests; significant after Holm (p_holm < .05):")
    for t in tests:
        if t["p"] < 0.05:
            print(f"  {t['judge']:16s} {t['model']:11s} {t['column']:14s} {t['measure']:13s} "
                  f"{t['diff_pp']:+6.1f} [{t['ci95_pp'][0]:+.1f}, {t['ci95_pp'][1]:+.1f}] p={t['p']:.4g} holm={t['p_holm']:.3g}")
    for name, e in excl.items():
        print(name, e["n_dropped"], {k: (round(v["diff_pp"], 1), round(v["p"], 4)) for k, v in e.items() if k != "n_dropped"})
    for k, v in agree.items():
        print(k, round(v["pooled"], 3), [round(x, 3) for x in v["pooled_ci95_question_cluster"]],
              {m: round(x, 3) for m, x in v["per_checkpoint"].items()})


if __name__ == "__main__":
    main()

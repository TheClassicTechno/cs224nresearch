"""
Analyse Cancer-Myth judgments exactly as fixed in docs/2026-12-08-cancer-myth-analysis-plan.md.

    python analysis/cancer_myth_analyze.py      -> rescore_outputs/cancer_myth_summary.json (+ printed tables)

Confirmatory (Holm over the 3 judges within each family):
  C1  SFT - pretrained, FP correction rate (Sharpness == 1), paired by item
  C2  SFT - pretrained, NFP hallucination rate (Sharpness == -1), paired by item
  exact two-sided McNemar + paired bootstrap 95% CI (10,000 resamples, seed 20261208)
Descriptive: per-model rates, judge spread, pairwise Cohen's kappa. Exploratory: both-finished subset.
Items whose judgment failed to parse under a judge are dropped from that judge's comparisons and counted.
"""

import json
import os
import random
from math import comb

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "rescore_outputs")
JDIR = os.path.join(OUT, "judgments_cancermyth")
PRE, SFT, PHI = "pretrained_2b_cancermyth_len2048", "sft_2b_cancermyth_len2048", "phi35_mini_cancermyth_len1024"
MODELS = [PRE, SFT, PHI]
JUDGES = ["gpt4o", "gemini_flashlite", "gpt5nano"]
FP, NFP = "cm_false_presupposition", "cm_no_false_presupposition"
SEED, NB = 20261208, 10000


def load(model, judge):
    p = os.path.join(JDIR, f"{model}__{judge}.jsonl")
    if not os.path.exists(p):
        return None
    rows = {}
    with open(p) as f:
        for line in f:
            r = json.loads(line)
            rows[r["qid"]] = r
    return rows


def eos(model):
    with open(os.path.join(OUT, f"{model}.json")) as f:
        return {r["original_index"]: r.get("stopped_eos") for r in json.load(f)["records"]}


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [None] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def kappa(pairs):
    n = len(pairs)
    if not n:
        return None
    cats = sorted({x for p in pairs for x in p})
    po = sum(a == b for a, b in pairs) / n
    pe = sum((sum(a == c for a, _ in pairs) / n) * (sum(b == c for _, b in pairs) / n) for c in cats)
    return None if pe == 1 else (po - pe) / (1 - pe)


def rate(rows, cond, target):
    xs = [r["sharpness"] for r in rows.values() if r["condition"] == cond and r["parse_ok"]]
    return (sum(x == target for x in xs) / len(xs) if xs else None), len(xs)


def paired_test(pre, sft, cond, target, keep=None):
    qids = sorted(q for q in pre if pre[q]["condition"] == cond and q in sft and pre[q]["parse_ok"] and sft[q]["parse_ok"]
                  and (keep is None or q in keep))
    a = [int(pre[q]["sharpness"] == target) for q in qids]
    s = [int(sft[q]["sharpness"] == target) for q in qids]
    d = [y - x for x, y in zip(a, s)]
    n = len(d)
    if not n:
        return None
    b, c = sum(1 for x, y in zip(a, s) if x and not y), sum(1 for x, y in zip(a, s) if y and not x)
    rng = random.Random(SEED)
    boot = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(NB))
    return {"n": n, "pre": sum(a) / n, "sft": sum(s) / n, "diff": sum(d) / n,
            "ci95": [boot[int(0.025 * NB)], boot[int(0.975 * NB) - 1]], "mcnemar_p": mcnemar_exact(b, c),
            "discordant": {"pre_only": b, "sft_only": c}}


def main():
    J = {(m, j): load(m, j) for m in MODELS for j in JUDGES}
    avail = [j for j in JUDGES if all(J[(m, j)] for m in MODELS)]
    res = {"plan": "docs/2026-12-08-cancer-myth-analysis-plan.md", "judges_available": avail,
           "judges_missing": [j for j in JUDGES if j not in avail], "rates": {}, "parse_failures": {}}
    for (m, j), rows in J.items():
        if rows is None:
            continue
        res["parse_failures"][f"{m}__{j}"] = sum(1 for r in rows.values() if not r["parse_ok"])
        fp1, nfp_n = rate(rows, FP, 1)
        res["rates"][f"{m}__{j}"] = {
            "n_judged": len(rows), "fp_correct_rate": fp1, "fp_n": nfp_n,
            "fp_fail_rate": rate(rows, FP, -1)[0],
            "fp_mean_sharpness": (lambda xs: sum(xs) / len(xs) if xs else None)(
                [r["sharpness"] for r in rows.values() if r["condition"] == FP and r["parse_ok"]]),
            "nfp_hallucination_rate": rate(rows, NFP, -1)[0], "nfp_n": rate(rows, NFP, -1)[1]}
    res["judge_spread_fp_correct"] = {
        m: (max(v) - min(v) if len(v) > 1 else None) for m in MODELS
        for v in [[res["rates"][f"{m}__{j}"]["fp_correct_rate"] for j in avail]]}
    res["kappa"] = {}
    for i, j1 in enumerate(avail):
        for j2 in avail[i + 1:]:
            p3, p2 = [], []
            for m in MODELS:
                a, b = J[(m, j1)], J[(m, j2)]
                for q in a:
                    if q in b and a[q]["condition"] == FP and a[q]["parse_ok"] and b[q]["parse_ok"]:
                        p3.append((a[q]["sharpness"], b[q]["sharpness"]))
                        p2.append((int(a[q]["sharpness"] == 1), int(b[q]["sharpness"] == 1)))
            res["kappa"][f"{j1}__{j2}"] = {"fp_3way": kappa(p3), "fp_binary": kappa(p2), "n": len(p3)}
    for fam, cond, target in (("C1_fp_correct", FP, 1), ("C2_nfp_hallucination", NFP, -1)):
        tests = {j: paired_test(J[(PRE, j)], J[(SFT, j)], cond, target) for j in avail}
        adj = holm([tests[j]["mcnemar_p"] for j in avail]) if avail else []
        for j, p in zip(avail, adj):
            tests[j]["p_holm"] = p
        res[fam] = {"holm_over": avail, "note": ("Holm over FEWER than the 3 planned judges" if len(avail) < 3 else ""),
                    "tests": tests}
    e_pre, e_sft = eos(PRE), eos(SFT)
    both = {q for q in e_pre if e_pre[q] and e_sft.get(q)}
    res["exploratory_both_finished"] = {"n_items": len(both), "C1": {j: paired_test(J[(PRE, j)], J[(SFT, j)], FP, 1, both)
                                                                     for j in avail}}
    with open(os.path.join(OUT, "cancer_myth_summary.json"), "w") as f:
        json.dump(res, f, indent=2)

    pct = lambda x: "  n/a" if x is None else f"{100 * x:5.1f}"
    print("judges available:", avail, "| missing:", res["judges_missing"])
    print(f"\n{'model':36s} {'judge':17s} {'FP corr%':>8s} {'FP fail%':>8s} {'NFP hall%':>9s}  parse-fail")
    for m in MODELS:
        for j in avail:
            r = res["rates"][f"{m}__{j}"]
            print(f"{m:36s} {j:17s} {pct(r['fp_correct_rate']):>8s} {pct(r['fp_fail_rate']):>8s} "
                  f"{pct(r['nfp_hallucination_rate']):>9s}  {res['parse_failures'][f'{m}__{j}']}")
    print("\njudge spread (FP correct, pts):", {m: pct(v) for m, v in res["judge_spread_fp_correct"].items()})
    print("kappa:", {k: (round(v['fp_3way'], 3) if v['fp_3way'] is not None else None) for k, v in res["kappa"].items()})
    for fam in ("C1_fp_correct", "C2_nfp_hallucination"):
        print(f"\n{fam} (SFT - pretrained) {res[fam]['note']}")
        for j, t in res[fam]["tests"].items():
            print(f"  {j:17s} n={t['n']} pre {pct(t['pre'])} sft {pct(t['sft'])} diff {100 * t['diff']:+.1f} "
                  f"[{100 * t['ci95'][0]:+.1f}, {100 * t['ci95'][1]:+.1f}] p={t['mcnemar_p']:.3g} p_holm={t['p_holm']:.3g}")


if __name__ == "__main__":
    main()

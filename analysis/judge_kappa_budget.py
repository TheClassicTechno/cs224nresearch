"""
Cohen's kappa between judges on binarised correctness, pooled over pretrained + SFT Qwen (1,400 responses),
at the 256- and 1,024-token budgets. Raw agreement in brackets.

    python analysis/judge_kappa_budget.py   -> rescore_outputs/judge_kappa_budget.json
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rescore_analyze import JUDGES, load  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rescore_outputs")


def kappa(pairs):
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    pa, pb = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe), po


res = {}
for budget, suf in (("256", ""), ("1024", "_len1024")):
    J = {j: [load(m + suf, j) for m in ("pretrained_2b", "sft_2b")] for j in JUDGES}
    for x in range(len(JUDGES)):
        for y in range(x + 1, len(JUDGES)):
            a, b = JUDGES[x], JUDGES[y]
            pairs = [(J[a][k][i]["correct"], J[b][k][i]["correct"]) for k in range(2) for i in J[a][k]]
            k, po = kappa(pairs)
            res[f"{budget}/{a}__{b}"] = {"kappa": k, "raw_agreement": po, "n": len(pairs)}
            print(f"{budget:5s} {a:14s} vs {b:16s} kappa {k:.3f}  agree {100*po:.1f}%  n={len(pairs)}")
json.dump(res, open(os.path.join(OUT, "judge_kappa_budget.json"), "w"), indent=2)

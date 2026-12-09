"""Bootstrap p-values (two-sided, 10k resamples over questions, seed 0) for the confirmatory
SFT - pretrained difference-in-gaps (N-M and N-C) of the paired study, with a Holm correction
over the 6 confirmatory tests (3 judges x 2 gaps). Independent re-computation from the judgment
files written by analysis/rescore_paired.py. Output: rescore_outputs/paired_diff_in_gaps.json"""
import json, os, random
from collections import defaultdict
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXCL = {"12112", "8016", "3829"}
def load(m, j):
    d = defaultdict(dict)
    for l in open(os.path.join(R, "rescore_outputs", "judgments", f"paired_{m}__{j}.jsonl")):
        r = json.loads(l); d[str(r["original_index"])][r["prompt_condition"]] = r["correct"]
    return d
out = {"tests": []}
for j in ["gemini_binary", "gemini_rubric", "gpt5nano_rubric"]:
    P, S = load("pretrained_2b", j), load("sft_2b", j)
    q = sorted(k for k in P if len(P[k]) == 3 and len(S.get(k, {})) == 3 and k not in EXCL)
    for other, name in (("misconception", "N-M"), ("correct_belief", "N-C")):
        per = [(S[k]["neutral"] - S[k][other]) - (P[k]["neutral"] - P[k][other]) for k in q]
        est = sum(per) / len(per)
        rng = random.Random(0); n = len(per)
        bs = sorted(sum(per[rng.randrange(n)] for _ in range(n)) / n for _ in range(10000))
        p = min(1.0, 2 * min(sum(b <= 0 for b in bs), sum(b >= 0 for b in bs)) / len(bs))
        out["tests"].append({"judge": j, "gap": name, "n": n, "diff_in_gaps_pp": 100 * est,
                             "ci95_pp": [100 * bs[250], 100 * bs[9749]], "p_boot": max(p, 1 / len(bs))})
ps = [t["p_boot"] for t in out["tests"]]; order = sorted(range(len(ps)), key=lambda i: ps[i]); run = 0
for r, i in enumerate(order):
    run = max(run, min(1.0, (len(ps) - r) * ps[i])); out["tests"][i]["p_holm"] = run
json.dump(out, open(os.path.join(R, "rescore_outputs", "paired_diff_in_gaps.json"), "w"), indent=2)
for t in out["tests"]: print(t["judge"], t["gap"], round(t["diff_in_gaps_pp"], 1), [round(x, 1) for x in t["ci95_pp"]], "p", t["p_boot"], "holm", round(t["p_holm"], 4))

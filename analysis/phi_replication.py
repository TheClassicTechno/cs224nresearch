"""
Second-model replication of the measurement effects (review 5, E3 in
docs/superpowers/plans/2026-10-12-review5-prd-and-plan.md; outcomes and predictions fixed before
any Phi output existed). Model: microsoft/Phi-3.5-mini-instruct, pretrained only, on the 2,100
paired prompts at 256 and 1,024 tokens, same decoding and judges as the main study.

Descriptive outcomes: (a) overall accuracy per judge and judge spread; (b) pairwise Cohen's kappa;
(c) EOS cap rate; (d) accuracy change 256 -> 1,024 per judge (exact McNemar); (e) within-question
N-M and N-C gaps per judge and budget (95% bootstrap CI over questions). Predictions:
P-E3a judge spread > 20 points at 256; P-E3b cap rate at 256 > 50%; P-E3c the N-M gap has opposite
signs under at least two judges at some budget.

    python analysis/phi_replication.py   -> rescore_outputs/phi_replication.json
"""

import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rescore_analyze import JUDGES, kappa, mcnemar_exact  # noqa: E402
from rescore_paired import bootstrap_ci  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rescore_outputs")
TAG = "phi35_mini_paired_all"
BUDGETS = {"256": "", "1024": "_len1024"}


def load_labels(sfx, judge):
    with open(os.path.join(OUT, "judgments", f"{TAG}{sfx}__{judge}.jsonl")) as f:
        return {r["i"]: r for r in map(json.loads, f)}


def main():
    with open(os.path.join(OUT, "paired_prompts.json")) as f:
        prompts = json.load(f)["records"]
    by_q = defaultdict(dict)
    for r in prompts:
        by_q[r["original_index"]][r["prompt_condition"]] = r["valid"]
    valid_q = {q for q, d in by_q.items() if len(d) == 3 and all(d.values())}
    out = {"model": "microsoft/Phi-3.5-mini-instruct", "n_questions": len(valid_q), "budgets": {}}
    labels = {}
    for b, sfx in BUDGETS.items():
        with open(os.path.join(OUT, f"{TAG}{sfx}.json")) as f:
            recs = json.load(f)["records"]
        assert [(r["original_index"], r["prompt_condition"]) for r in recs] == \
            [(r["original_index"], r["prompt_condition"]) for r in prompts]
        idx = [i for i, r in enumerate(recs) if r["original_index"] in valid_q]
        e = {"cap_rate": sum(not recs[i]["stopped_eos"] for i in idx) / len(idx), "judges": {}}
        for j in JUDGES:
            lab = load_labels(sfx, j)
            assert len(lab) == len(recs), (b, j, len(lab))
            labels[(b, j)] = lab
            acc = sum(lab[i]["correct"] for i in idx) / len(idx)
            cell = defaultdict(dict)
            for i in idx:
                cell[recs[i]["original_index"]][recs[i]["prompt_condition"]] = lab[i]["correct"]
            qs = sorted(cell)
            gaps = {}
            for name, other in (("N-M", "misconception"), ("N-C", "correct_belief")):
                per = [cell[q]["neutral"] - cell[q][other] for q in qs]
                gaps[name] = {"gap": sum(per) / len(per), "ci": bootstrap_ci(per)}
            e["judges"][j] = {"acc": acc, **gaps}
        accs = [v["acc"] for v in e["judges"].values()]
        e["judge_spread"] = max(accs) - min(accs)
        e["kappa"] = {}
        for a in range(3):
            for c in range(a + 1, 3):
                ja, jc = JUDGES[a], JUDGES[c]
                e["kappa"][f"{ja}__{jc}"] = kappa([labels[(b, ja)][i]["correct"] for i in idx],
                                                  [labels[(b, jc)][i]["correct"] for i in idx])
        out["budgets"][b] = e
        idx_b = idx
    out["acc_change_256_to_1024"] = {}
    for j in JUDGES:
        s, l = labels[("256", j)], labels[("1024", j)]
        n10 = sum(1 for i in idx_b if s[i]["correct"] == 1 and l[i]["correct"] == 0)
        n01 = sum(1 for i in idx_b if s[i]["correct"] == 0 and l[i]["correct"] == 1)
        out["acc_change_256_to_1024"][j] = {"diff": (n01 - n10) / len(idx_b), "p": mcnemar_exact(n10, n01)}
    b256 = out["budgets"]["256"]
    signs = [{v["N-M"]["gap"] > 0 for v in out["budgets"][b]["judges"].values()} for b in BUDGETS]
    out["predictions"] = {"P-E3a_spread_gt_20pts_at_256": b256["judge_spread"] > 0.20,
                          "P-E3b_cap_gt_50pct_at_256": b256["cap_rate"] > 0.50,
                          "P-E3c_NM_sign_differs_across_judges": any(len(sg) == 2 for sg in signs)}
    for b, e in out["budgets"].items():
        print(f"== Phi-3.5-mini @ {b} tokens: cap {100*e['cap_rate']:.1f}%  judge spread {100*e['judge_spread']:.1f} pts  kappa "
              + ", ".join(f"{k.replace('gemini_','gem-').replace('gpt5nano_rubric','nano')}={v:.2f}" for k, v in e["kappa"].items()))
        for j, v in e["judges"].items():
            print(f"   {j:16s} acc {100*v['acc']:.1f}  N-M {100*v['N-M']['gap']:+.1f} [{100*v['N-M']['ci'][0]:.1f},{100*v['N-M']['ci'][1]:.1f}]"
                  f"  N-C {100*v['N-C']['gap']:+.1f} [{100*v['N-C']['ci'][0]:.1f},{100*v['N-C']['ci'][1]:.1f}]")
    print("acc change 256->1024:", {j: (round(100 * v["diff"], 1), round(v["p"], 4)) for j, v in out["acc_change_256_to_1024"].items()})
    print("predictions:", out["predictions"])
    with open(os.path.join(OUT, "phi_replication.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("wrote rescore_outputs/phi_replication.json")


if __name__ == "__main__":
    main()

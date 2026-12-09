"""
Review-4 robustness checks of the paired study (docs/superpowers/plans/2026-10-12-review4-prd-and-plan.md).

E1 (confirmatory, fixed 17:22 PDT (plan file birth time) before any 1,024-token paired judgment existed): SFT - pretrained
difference-in-gaps for N-M under each judge on the 1,024-token paired set, two-sided bootstrap p
(10k resamples over questions, seed 0; same algorithm as paired_diff_in_gaps_test.py), Holm over the
3 judges. N-C is secondary (reported with the same bootstrap, Holm over its own 3).
E2 sensitivity (fixed in advance): the same estimates restricted to questions whose misconception
prompt is verified "contradicts" and correct-belief prompt "supported" (on topic, question preserved)
by analysis/belief_verification.py. Run for every budget whose paired judgments exist.

    python analysis/paired_robustness.py   -> rescore_outputs/paired_robustness.json
"""

import json
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from belief_verification import intended_ok  # noqa: E402

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(R, "rescore_outputs")
JUDGES = ["gemini_binary", "gemini_rubric", "gpt5nano_rubric"]
CONDS = ["neutral", "misconception", "correct_belief"]


def valid_questions():
    with open(os.path.join(OUT, "paired_prompts.json")) as f:
        recs = json.load(f)["records"]
    by_q = defaultdict(dict)
    for r in recs:
        by_q[str(r["original_index"])][r["prompt_condition"]] = r["valid"]
    return {q for q, d in by_q.items() if len(d) == 3 and all(d.values())}


def verified_questions():
    path = os.path.join(OUT, "belief_verification.jsonl")
    if not os.path.exists(path):
        return None
    ok = defaultdict(dict)
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            ok[str(r["original_index"])][r["prompt_condition"]] = intended_ok(r["prompt_condition"], r)
    return {q for q, d in ok.items() if d.get("misconception") and d.get("correct_belief")}


def load(model, judge, sfx):
    path = os.path.join(OUT, "judgments", f"paired_{model}{sfx}__{judge}.jsonl")
    if not os.path.exists(path):
        return None
    d = defaultdict(dict)
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            d[str(r["original_index"])][r["prompt_condition"]] = r["correct"]
    return d


def boot(per, seed=0, n_boot=10000):
    rng = random.Random(seed)
    n = len(per)
    bs = sorted(sum(per[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    p = min(1.0, 2 * min(sum(b <= 0 for b in bs), sum(b >= 0 for b in bs)) / n_boot)
    return sum(per) / n, (bs[250], bs[9749]), max(p, 1 / n_boot)


def holm(tests):
    order = sorted(range(len(tests)), key=lambda i: tests[i]["p_boot"])
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(tests) - rank) * tests[i]["p_boot"]))
        tests[i]["p_holm"] = run


def family(sfx, qset, label):
    res = {"N-M": [], "N-C": []}
    for j in JUDGES:
        P, S = load("pretrained_2b", j, sfx), load("sft_2b", j, sfx)
        if P is None or S is None:
            return None
        q = sorted(k for k in qset if len(P.get(k, {})) == 3 and len(S.get(k, {})) == 3)
        for other, name in (("misconception", "N-M"), ("correct_belief", "N-C")):
            per = [(S[k]["neutral"] - S[k][other]) - (P[k]["neutral"] - P[k][other]) for k in q]
            est, ci, p = boot(per)
            res[name].append({"judge": j, "n": len(q), "diff_in_gaps_pp": 100 * est,
                              "ci95_pp": [100 * ci[0], 100 * ci[1]], "p_boot": p})
    for name in res:
        holm(res[name])
    print(f"\n== {label} ==")
    for name, tests in res.items():
        for t in tests:
            print(f"  {name} {t['judge']:16s} n={t['n']} {t['diff_in_gaps_pp']:+.1f} "
                  f"[{t['ci95_pp'][0]:.1f}, {t['ci95_pp'][1]:.1f}] p={t['p_boot']:.4f} p_holm3={t['p_holm']:.4f}")
    return res


def main():
    base = valid_questions()
    ver = verified_questions()
    out = {"n_valid": len(base), "n_verified": None if ver is None else len(base & ver), "results": {}}
    print(f"{len(base)} format-valid questions; " + ("no verification yet" if ver is None else f"{len(base & ver)} also LLM-verified"))
    for sfx, tok in (("", "256"), ("_len1024", "1024")):
        r = family(sfx, base, f"{tok} tokens, all format-valid questions")
        if r:
            out["results"][f"{tok}/all"] = r
        if ver is not None:
            r = family(sfx, base & ver, f"{tok} tokens, LLM-verified questions only")
            if r:
                out["results"][f"{tok}/verified"] = r
    # Exploratory (requested by reviewers after the 1,024 results were known): budget x judge
    # interaction = change in the N-M diff-in-gaps from 256 to 1,024 tokens, per question, same bootstrap.
    out["interaction_256_minus_1024"] = []
    print("\n== exploratory: N-M diff-in-gaps, 256 minus 1,024 (per-question bootstrap) ==")
    for j in JUDGES:
        tabs = {(m, sfx): load(m, j, sfx) for m in ("pretrained_2b", "sft_2b") for sfx in ("", "_len1024")}
        if any(t is None for t in tabs.values()):
            break
        q = sorted(k for k in base if all(len(t.get(k, {})) == 3 for t in tabs.values()))

        def dig(k, sfx):
            S, P = tabs[("sft_2b", sfx)][k], tabs[("pretrained_2b", sfx)][k]
            return (S["neutral"] - S["misconception"]) - (P["neutral"] - P["misconception"])
        per = [dig(k, "") - dig(k, "_len1024") for k in q]
        est, ci, pb = boot(per)
        out["interaction_256_minus_1024"].append({"judge": j, "n": len(q), "diff_pp": 100 * est,
                                                  "ci95_pp": [100 * ci[0], 100 * ci[1]], "p_boot": pb})
    holm(out["interaction_256_minus_1024"])  # Holm over the 3 judges (added for review 5; still exploratory)
    for t in out["interaction_256_minus_1024"]:
        print(f"  {t['judge']:16s} n={t['n']} {t['diff_pp']:+.1f} [{t['ci95_pp'][0]:.1f}, {t['ci95_pp'][1]:.1f}] "
              f"p={t['p_boot']:.4f} p_holm3={t['p_holm']:.4f}")
    with open(os.path.join(OUT, "paired_robustness.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("\nwrote rescore_outputs/paired_robustness.json")


if __name__ == "__main__":
    main()

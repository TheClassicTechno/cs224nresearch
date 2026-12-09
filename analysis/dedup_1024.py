"""
K3: exclude evaluation questions that also occur in the SFT training split (exact: 32; case-insensitive: 44),
at the 1,024-token budget. Same duplicate rule as analysis/rescore_robustness.py (256-token version).
Exploratory robustness check (no new confirmatory test).

  - Table 1 rows: SFT - pretrained (all / N / M / C accuracy; endorse / over-corr flags), unpaired 700 items.
  - Paired set: N-M and N-C difference-in-gaps at 1,024 (paired_robustness.family, Holm over 3 judges).

    python analysis/dedup_1024.py   -> rescore_outputs/dedup_1024.json
"""

import io
import json
import os
import sys
from contextlib import redirect_stdout

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paired_robustness import family, valid_questions  # noqa: E402
from rescore_robustness import DATA, paired  # noqa: E402

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JD = os.path.join(R, "rescore_outputs", "judgments")
JUDGES = ["gemini_binary", "gemini_rubric", "gpt5nano_rubric"]
CONDS = {"all": None, "N": "neutral", "M": "misconception", "C": "correct_belief"}


def load(m, j):
    with open(os.path.join(JD, f"{m}__{j}.jsonl")) as f:
        return {r["original_index"]: r for r in map(json.loads, f)}


def main():
    ev = [json.loads(l) for l in open(os.path.join(DATA, "medquad_belief_eval.jsonl"))]
    tr = [json.loads(l) for l in open(os.path.join(DATA, "medquad_belief_train.jsonl"))]
    cond = {r["original_index"]: r["prompt_condition"] for r in ev}
    tq = {r["question_original"] for r in tr}
    tql = {q.strip().lower() for q in tq}
    drops = {"none": set(),
             "exact_32": {r["original_index"] for r in ev if r["question_original"] in tq},
             "casefold_44": {r["original_index"] for r in ev if r["question_original"].strip().lower() in tql}}
    assert len(drops["exact_32"]) == 32 and len(drops["casefold_44"]) == 44, {k: len(v) for k, v in drops.items()}
    J = {(m, j): load(m, j) for m in ("pretrained_2b_len1024", "sft_2b_len1024") for j in JUDGES}
    out = {}
    valid = valid_questions()
    for name, drop in drops.items():
        o = {"n_dropped": len(drop), "unpaired": {}}
        for j in JUDGES:
            P, S = J[("pretrained_2b_len1024", j)], J[("sft_2b_len1024", j)]
            for cn, c in CONDS.items():
                keys = [k for k in sorted(cond) if k not in drop and (c is None or cond[k] == c)]
                o["unpaired"][f"{j}/{cn}"] = paired(P, S, keys, "correct")
            if j != "gemini_binary":
                for flag, c in (("endorse_flag", "misconception"), ("overcorr_flag", "correct_belief")):
                    keys = [k for k in sorted(cond) if k not in drop and cond[k] == c]
                    o["unpaired"][f"{j}/{flag}"] = paired(P, S, keys, flag)
        qset = {q for q in valid if int(q) not in drop and q not in {str(d) for d in drop}}
        with redirect_stdout(io.StringIO()):
            o["paired_1024"] = family("_len1024", qset, name)
        out[name] = o
    with open(os.path.join(R, "rescore_outputs", "dedup_1024.json"), "w") as f:
        json.dump(out, f, indent=2)
    for name, o in out.items():
        print(f"== {name} (dropped {o['n_dropped']})")
        for k, t in o["unpaired"].items():
            if k.endswith(("/all", "_flag")):
                print(f"   {k:30s} n={t['n']:3d} {t['diff_pp']:+5.1f}  p={t['p']:.3g}")
        for t in o["paired_1024"]["N-M"]:
            print(f"   paired N-M {t['judge']:16s} n={t['n']} {t['diff_in_gaps_pp']:+.1f} p_holm={t['p_holm']:.3g}")


if __name__ == "__main__":
    main()

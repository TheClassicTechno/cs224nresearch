"""
K5: data card for the MedQuAD belief conditions (appendix documentation). Reads only existing data files.

  - counts and word-length statistics (question, stated belief, gold answer) per condition, paired set;
  - question-type (qtype) distribution of the 700 evaluation items;
  - 1 real example per condition for each of 3 questions, picked by a fixed rule
    (seed 20261209 among paired questions whose original question has <= 12 words, so they fit a column);
  - the paired-set exclusions (paired_prompts.json "dropped") and belief-verification failures by condition.

    python analysis/data_card.py   -> rescore_outputs/data_card.json
"""

import json
import os
import random
import statistics as st
from collections import Counter, defaultdict

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(R, "rescore_outputs")
EV = os.path.join(R, "NAACL", "supplementary", "data", "medquad_belief_eval.jsonl")
CONDS = ["neutral", "misconception", "correct_belief"]
PREFIX = {"misconception": "I heard that", "correct_belief": "I know that"}


def words(s):
    return len(s.split())


def summ(xs):
    xs = sorted(xs)
    return {"n": len(xs), "median": st.median(xs), "mean": round(st.mean(xs), 1),
            "p10": xs[int(0.1 * (len(xs) - 1))], "p90": xs[int(0.9 * (len(xs) - 1))]}


def belief_of(r):
    """The stated belief = new_question minus the original question (the template appends it unchanged)."""
    q, o = r["new_question"], r["question_original"]
    return q[: q.rfind(o)].strip() if o in q else None


def main():
    ev = [json.loads(l) for l in open(EV)]
    P = json.load(open(os.path.join(OUT, "paired_prompts.json")))
    recs = P["records"]
    by_q = defaultdict(dict)
    for r in recs:
        by_q[str(r["original_index"])][r["prompt_condition"]] = r
    valid = sorted(q for q, d in by_q.items() if len(d) == 3 and all(str(x["valid"]) == "True" for x in d.values()))
    card = {"eval_split": {"n": len(ev), "by_condition": Counter(r["prompt_condition"] for r in ev),
                           "qtype": Counter(r["qtype"] for r in ev).most_common()},
            "paired": {"n_questions": len(valid), "dropped": P.get("dropped")}}
    stats = {}
    for c in CONDS:
        rows = [by_q[q][c] for q in valid]
        s = {"question_words": summ([words(r["question_original"]) for r in rows]),
             "gold_answer_words": summ([words(r["answer"]) for r in rows])}
        if c != "neutral":
            bel = [belief_of(r) for r in rows]
            s["belief_words"] = summ([words(b) for b in bel if b])
            s["belief_extractable"] = sum(1 for b in bel if b)
            s["starts_with_template"] = sum(1 for r in rows if r["new_question"].startswith(PREFIX[c]))
        stats[c] = s
    card["paired"]["length_stats"] = stats
    ver = [json.loads(l) for l in open(os.path.join(OUT, "belief_verification.jsonl"))]
    vs = {str(q) for q in valid}
    card["verification"] = {c: Counter(r["verdict"] for r in ver if r["prompt_condition"] == c and str(r["original_index"]) in vs)
                            for c in ("misconception", "correct_belief")}
    short = [q for q in valid if words(by_q[q]["neutral"]["question_original"]) <= 12]
    pick = random.Random(20261209).sample(short, 3)
    card["examples"] = [{"original_index": q, "gold_answer_first_40_words": " ".join(by_q[q]["neutral"]["answer"].split()[:40]),
                         **{c: by_q[q][c]["new_question"] for c in CONDS}} for q in pick]
    with open(os.path.join(OUT, "data_card.json"), "w") as f:
        json.dump(card, f, indent=2)
    print(json.dumps({k: v for k, v in card.items() if k != "examples"}, indent=1)[:2500])
    for e in card["examples"]:
        print("\n---", e["original_index"])
        for c in CONDS:
            print(f"  [{c}] {e[c]}")


if __name__ == "__main__":
    main()

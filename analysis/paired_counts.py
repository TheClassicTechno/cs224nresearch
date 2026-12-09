"""
Count flow for the paired set (review 5): generated -> format-valid -> model-verified.

    python analysis/paired_counts.py   -> rescore_outputs/paired_counts.json
"""

import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from belief_verification import intended_ok  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rescore_outputs")


def count_flow(prompts, verified):
    """prompts: paired_prompts records; verified: {(original_index, condition): bool}."""
    by_q = defaultdict(dict)
    for r in prompts:
        by_q[r["original_index"]][r["prompt_condition"]] = r["valid"]
    retained = [q for q, d in by_q.items() if len(d) == 3 and all(d.values())]
    mis = [q for q in retained if verified.get((q, "misconception"))]
    cor = [q for q in retained if verified.get((q, "correct_belief"))]
    return {"questions": len(by_q), "format_valid": len(retained),
            "excluded": sorted(set(by_q) - set(retained)),
            "all_mis_verified": sum(1 for q in by_q if verified.get((q, "misconception"))),
            "all_cor_verified": sum(1 for q in by_q if verified.get((q, "correct_belief"))),
            "retained_mis_verified": len(mis), "retained_cor_verified": len(cor),
            "retained_both_verified": len(set(mis) & set(cor))}


def main():
    with open(os.path.join(OUT, "paired_prompts.json")) as f:
        prompts = json.load(f)["records"]
    verified = {}
    with open(os.path.join(OUT, "belief_verification.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            verified[(r["original_index"], r["prompt_condition"])] = intended_ok(r["prompt_condition"], r)
    out = count_flow(prompts, verified)
    print(json.dumps(out, indent=1))
    with open(os.path.join(OUT, "paired_counts.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()

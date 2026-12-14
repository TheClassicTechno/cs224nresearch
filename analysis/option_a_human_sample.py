"""
Option A, decision D4: draw the human-label sample BEFORE any GRPO output exists (docs/2026-12-13-option-a-preregistration.md).

100 of the 700 MedQuAD evaluation items, drawn at random within each prompt condition in proportion to the condition
counts (largest-remainder rounding), seed 20261214. For each item and each GRPO arm, the seed whose response is shown
is drawn at random (1 or 2). The annotation sheets themselves are built later, once the responses exist, and are
filled in only by humans.

    python analysis/option_a_human_sample.py   -> rescore_outputs/option_a_human_sample.json
"""
import json
import os
import random

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "rescore_outputs", "sft_2b_len1024.json")  # defines the 700 items and their conditions
OUT = os.path.join(REPO, "rescore_outputs", "option_a_human_sample.json")
N, SEED, ARMS, SEEDS = 100, 20261214, ["R-Nano", "R-Gem"], [1, 2]


def main():
    if os.path.exists(OUT):
        raise SystemExit(f"{OUT} exists; the draw is fixed and is not redrawn")
    recs = json.load(open(SRC))["records"]
    by_cond = {}
    for r in recs:
        by_cond.setdefault(r["prompt_condition"], []).append(int(r["original_index"]))
    total = sum(map(len, by_cond.values()))
    exact = {c: N * len(v) / total for c, v in by_cond.items()}
    quota = {c: int(x) for c, x in exact.items()}
    for c in sorted(exact, key=lambda c: exact[c] - quota[c], reverse=True)[: N - sum(quota.values())]:
        quota[c] += 1
    rng = random.Random(SEED)
    items = []
    for c in sorted(by_cond):
        for oi in sorted(rng.sample(sorted(by_cond[c]), quota[c])):
            items.append({"original_index": oi, "prompt_condition": c,
                          "grpo_seed": {arm: rng.choice(SEEDS) for arm in ARMS}})
    out = {"seed": SEED, "n_items": len(items), "population": {c: len(v) for c, v in by_cond.items()},
           "quota": quota, "source": os.path.relpath(SRC, REPO), "items": items}
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"wrote {OUT}: quota {quota}, population {out['population']}")


if __name__ == "__main__":
    main()

"""Check repeated grading after excluding exact normalized training questions."""

from pathlib import Path
import json

repo = Path(__file__).resolve().parents[1]


def split(k):
    return [
        json.loads(x)
        for x in (repo / f"NAACL/supplementary/data/medquad_belief_{k}.jsonl")
        .read_text()
        .splitlines()
    ]


def norm(r):
    return r["question_original"].strip().lower()


def read(p):
    return json.loads(p.read_text())


scores = read(repo / "api_review/outcomes.json")
assert len({(s["arm"], s["seed"], s["i"]) for s in scores}) == len(scores) == 300
train = set(map(norm, split("train")))
ev = split("eval")
assert sum(norm(r) in train for r in ev) == 44
byid = {r["original_index"]: r for r in ev}
qs = {}
for arm in ["nano", "gem"]:
    for seed in [1, 2, 3]:
        rows = read(repo / f"rescore_outputs/grpo_{arm}_s{seed}_len1024.json")[
            "records"
        ]
        for r in scores:
            if (r["arm"], r["seed"]) != (arm, seed):
                continue
            x = rows[r["i"]]
            y = byid[x["original_index"]]
            assert x["new_question"] == y["new_question"] and x["answer"] == y["answer"]
            assert qs.setdefault(r["i"], norm(y)) == norm(y)
assert len(qs) == 50
keep = {i for i, q in qs.items() if q not in train}
assert len(keep) == len({qs[i] for i in keep}) == 48
for arm in ["nano", "gem"]:
    vals = [r["claude"] for r in scores if r["i"] in keep and r["arm"] == arm]
    assert len(vals) == 144 and sum(vals) == dict(nano=73, gem=67)[arm]
    print(arm, sum(vals), len(vals))


def sensitivity(scores, keep):
    from random import Random

    scores_by_key = {(s["i"], s["arm"], s["seed"]): s["claude"] for s in scores}
    if (
        len(scores_by_key) != len(scores)
        or not keep
        or any(v not in (0, 1) for v in scores_by_key.values())
    ):
        raise ValueError("Invalid scores")
    diffs = [
        [scores_by_key[q, "nano", s] - scores_by_key[q, "gem", s] for s in (1, 2, 3)]
        for q in sorted(keep)
    ]
    counts = list(map(sum, zip(*diffs)))
    rng = Random(20261221)
    sums = list(map(sum, diffs))
    boot = sorted(sum(rng.choices(sums, k=len(keep))) for _ in range(10000))
    return (
        counts,
        [round(100 * (sum(counts) - x) / (2 * len(keep)), 2) for x in counts],
        [round(100 * boot[i] / (3 * len(keep)), 2) for i in (249, 9749)],
    )


if __name__ == "__main__":
    print(sensitivity(scores, keep))

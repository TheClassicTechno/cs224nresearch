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

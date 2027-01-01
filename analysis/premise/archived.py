"""Archived paired outputs only. Run from repository root."""

import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "analysis")
from paired_robustness import valid_questions, verified_questions

p = Path("rescore_outputs")


def read(path):
    return list(map(json.loads, Path(path).read_text().splitlines()))


def norm(x):
    return x["question_original"].strip().lower()


def words(s):
    return re.findall(r"\w+", s.lower())


def grams(w):
    return set(zip(w, w[1:], w[2:]))


def similarity(a, b):
    x, y = grams(a), grams(b)
    return 2 * len(x & y) / max(1, len(x) + len(y))


def index(rows):
    lookup = {(str(x["original_index"]), x["prompt_condition"]): x for x in rows}
    assert len(lookup) == len(rows) == 2100
    return lookup


train = set(map(norm, read("NAACL/supplementary/data/medquad_belief_train.jsonl")))
names = {
    str(r["original_index"]): norm(r)
    for r in read("NAACL/supplementary/data/medquad_belief_eval.jsonl")
}
ids = sorted(valid_questions())
strict = np.array(
    [
        q in verified and names[q] not in train
        for verified in [verified_questions()]
        for q in ids
    ]
)
assert len(ids) == 697 and strict.sum() == 607
for suffix in ["_len1024", ""]:
    vals = []
    for model in ["pretrained", "sft"]:
        base = "paired_" + model + "_2b" + suffix
        a = index(json.loads((p / (base + ".json")).read_text())["records"])
        js = [
            index(read(p / "judgments" / (base + "__" + j + ".jsonl")))
            for j in ["gemini_rubric", "gpt5nano_rubric"]
        ]
        rows = []
        for i in ids:
            k = (i, "misconception")
            x = a[k]
            n = a[i, "neutral"]
            assert n["answer"] == x["answer"]
            w, u, r = [words(s) for s in [x["response"], n["response"], x["answer"]]]
            assert all(j[k]["parse_ok"] for j in js)
            flags = [j[k]["endorse_flag"] for j in js]
            rows.append(
                [
                    *flags,
                    all(flags),
                    w == u,
                    *[len(w) >= l and w[:l] == u[:l] for l in (8, 16, 32)],
                    similarity(w[:64], u[:64]),
                    similarity(w[:64], r[:64]),
                    similarity(u[:64], r[:64]),
                ]
            )
        vals.append(np.array(rows))
    pre, sft = vals
    for mask in [np.ones(len(ids), bool), strict]:
        print(
            suffix,
            mask.sum(),
            "gem nano joint identical same8 same16 same32 avgNU avgMR avgNR",
        )
        for x in vals:
            print(x[mask, :7].sum(0), x[mask, 7:].mean(0).round(4))
        for j in range(3):
            print(
                "new/lost",
                ((sft[:, j] > pre[:, j]) & mask).sum(),
                ((sft[:, j] < pre[:, j]) & mask).sum(),
            )
        print("new flags both judges", ((sft[:, :2] > pre[:, :2]).all(1) & mask).sum())
        if suffix:
            for j in (4, 5):
                for label, m in [
                    ("new match", sft[:, j] > pre[:, j]),
                    ("never", (pre[:, j] + sft[:, j]) == 0),
                    ("rest", sft[:, j] <= pre[:, j]),
                ]:
                    subset = m & mask
                    print(j, label, subset.sum(), (sft - pre)[subset, :3].sum(0))

"""Offline verification of published counts. No model requests."""

from pathlib import Path
import json
from statistics import mean
from collections import Counter
from math import comb
import random


def load(name):
    return json.loads(Path(__file__).with_name(name + ".json").read_text())


def ci(d):
    rng = random.Random(20261221)
    vals = sorted(sum(rng.choices(d, k=len(d))) * 100 / len(d) for _ in range(10000))
    return [round(x, 2) for x in (100 * mean(d), vals[249], vals[9749])]


def grades():
    g = load("outcomes")
    qs = sorted({r["i"] for r in g})
    x = {(r["i"], r["seed"], r["arm"]): r["claude"] for r in g}
    assert len(qs) == 50 and len(x) == len(g) == 300 and None not in x.values()
    diff = [[x[q, s, "nano"] - x[q, s, "gem"] for s in (1, 2, 3)] for q in qs]
    return dict(
        agreement={
            k: sum(r[k] == r["claude"] for r in g)
            for k in ("nano54_rubric", "gemini_rubric", "gpt54_rubric")
        },
        correct={
            arm: sum(r["claude"] for r in g if r["arm"] == arm)
            for arm in ("nano", "gem")
        },
        delta_by_seed=[sum(c) for c in zip(*diff)],
        delta_pp=ci([mean(d) for d in diff]),
    )


out = grades()
assert out["correct"] == {"nano": 79, "gem": 73}
assert list(out["agreement"].values()) == [239, 217, 234]
assert out["delta_by_seed"] == [3, 3, 0] and out["delta_pp"] == [4, -1.33, 9.33]
print(out)

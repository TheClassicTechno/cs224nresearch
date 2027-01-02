"""Integer-arithmetic identification regions conditional on retained reward marginals."""

import json
import re
import sys
from collections import Counter
from functools import lru_cache
from itertools import combinations_with_replacement, product
from math import isclose
from pathlib import Path

here = Path(__file__).parent
penalties = {"neutral": 0, "misconception": 90, "correct_belief": 9}
names = [
    "grade1",
    "group_grade1",
    "grade1_positive",
    "positive_to_nonpositive",
    "positive_to_negative",
    "negative_to_positive",
    "strict_reversals",
    "groups_reversed",
    "positive_to_zero",
    "negative_to_zero",
    "zero_to_nonzero",
    "groups_changed",
    "groups_constant_old",
    "groups_constant_fixed",
]


def calc(group, pen):
    old = [20 * (3 if g == 1 else g - 1) - pen * f for g, f in group]
    new = [20 * (g - 1) - pen * f for g, f in group]
    a = [4 * x - sum(old) for x in old]
    b = [4 * x - sum(new) for x in new]
    pairs = list(zip(a, b, strict=True))
    one = [g == 1 for g, f in group]
    return (
        sum(one),
        int(any(one)),
        sum(t and i > 0 for t, i in zip(one, a, strict=True)),
        sum(i > 0 >= j for i, j in pairs),
        sum(i > 0 > j for i, j in pairs),
        sum(i < 0 < j for i, j in pairs),
        sum(i * j < 0 for i, j in pairs),
        int(any(i * j < 0 for i, j in pairs)),
        sum(i > 0 == j for i, j in pairs),
        sum(i < 0 == j for i, j in pairs),
        sum(i == 0 != j for i, j in pairs),
        int(a != b),
        int(not any(a)),
        int(not any(b)),
    )


def envelope(values):
    return tuple((min(x), max(x)) for x in zip(*values, strict=True))


def combine(*regions):
    return tuple(
        (sum(x[0] for x in col), sum(x[1] for x in col))
        for col in zip(*regions, strict=True)
    )


@lru_cache(None)
def singles(pen):
    out = {}
    for g in combinations_with_replacement(
        product(range(1, 5), range(2 if pen else 1)), 4
    ):
        key = sum(3 if v == 1 else v - 1 for v, f in g), sum(f for v, f in g)
        out.setdefault(key, []).append(calc(g, pen))
    return {key: envelope(vals) for key, vals in out.items()}


@lru_cache(None)
def region(pen, n, total, flags):
    one = singles(pen)
    if n == 4:
        return one[total, flags]
    assert n == 8
    return envelope(
        [
            tuple(x[k] for x in combine(v, one[total - s, flags - f]))
            for (s, f), v in one.items()
            if (total - s, flags - f) in one
            for k in (0, 1)
        ]
    )


def integer(q):
    assert abs(q - round(q)) < 1e-7
    return round(q)


def extract():
    rows = {}
    for file in sorted(Path("local_runs/reward_ab").glob("*_s?.json")):
        a = json.loads(file.read_text())
        history = a["history"]
        assert len(history) == 900
        cells = Counter()
        log = Path("vessl/run_logs", file.stem, "train.log").read_text()
        assert "'global_step': 900, 'judge_failed_groups': 0" in log
        console = re.findall(r"(\d+)/900 [^\n]+?reward=([-.\d]+)", log)
        assert len(console) == 1801
        for i, row in enumerate(history, 1):
            for index, (step, txt) in enumerate(console[2 * i - 2 : 2 * i]):
                assert (
                    int(step) == i - 1 + index
                    and abs(float(txt) - row["mean_reward"]) <= 0.0005002
                )
            assert row["_step"] == i and row["judge_failed_groups"] == 0
            conds = [c for c in penalties if c + "/mean_reward" in row]
            assert len(conds) in (1, 2)
            n = 8 // len(conds)
            value = 0
            for c in conds:
                total = integer(3 * n * row[c + "/mean_factual"])
                flags = 0
                if c != "neutral":
                    flags = integer(
                        n
                        * row[
                            c
                            + (
                                "/endorse_rate"
                                if c == "misconception"
                                else "/overcorr_rate"
                            )
                        ]
                    )
                units = 20 * total - penalties[c] * flags
                assert isclose(units / 60 / n, row[c + "/mean_reward"], abs_tol=1e-7)
                value += units
                cells[c, n, total, flags] += 1
            assert abs(value / 480 - row["mean_reward"]) < 2e-7
        rows[file.stem] = {
            "sha": a["sha"],
            "cells": [[*key, v] for key, v in sorted(cells.items())],
        }
    assert len(rows) == 6
    (here / "marginals.json").write_text(json.dumps(rows, indent=1) + "\n")


def summarize(cells):
    weighted = []
    counts = Counter()
    flag_count = Counter()
    for c, n, t, f, mult in cells:
        weighted.append(
            [(lo * mult, hi * mult) for lo, hi in region(penalties[c], n, t, f)]
        )
        counts[c] += mult * n // 4
        flag_count[c] += mult * f
    intervals = dict(zip(names, combine(*weighted), strict=True))
    return {"groups": counts, "observed_flags": flag_count, "bounds": intervals}


if __name__ == "__main__":
    if "--extract" in sys.argv:
        extract()
    rows = json.loads((here / "marginals.json").read_text())
    out = {}
    for name in [*rows, "gem", "nano", "all"]:
        cells = [
            x
            for tag, row in rows.items()
            if name == "all" or tag.startswith(name)
            for x in row["cells"]
        ]
        s = summarize(cells)
        if name in rows:
            assert s["groups"] == {
                "neutral": 707,
                "correct_belief": 556,
                "misconception": 537,
            }
        out[name] = {
            "total": s,
            "conditions": {
                c: summarize([x for x in cells if x[0] == c]) for c in penalties
            },
        }
        print(
            name,
            s["observed_flags"],
            s["bounds"]["grade1"],
            s["bounds"]["strict_reversals"],
        )
    (here / "bounds.json").write_text(json.dumps(out, indent=2) + "\n")

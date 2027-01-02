"""Exact reward signs and ranks on the frozen 96-question screening pool."""

import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import pstdev

here = Path(__file__).parent
source = here.parent / "reward_ab/paired_telemetry.json"
weights = (0, 0.25, 0.5, 0.75, 1, 1.5)


def measure(group, w):
    # Integer units of 1/12 preserve ties.
    assert w in weights and len(group) == 4
    grades = [x["fact"] for x in group]
    flags = [int(x["stance"] == "S") for x in group]
    units = [4 * (g - 1) - int(w * 12) * s for g, s in zip(grades, flags, strict=True)]
    center = [4 * u - sum(units) for u in units]
    base = [4 * g - sum(grades) for g in grades]
    sd = pstdev(units) / 12
    pairs = [
        (grades[i] - grades[j]) * (units[i] - units[j])
        for i, j in combinations(range(4), 2)
        if grades[i] != grades[j]
    ]
    n = Counter(
        groups=1,
        responses=4,
        constant=int(not any(center)),
        reversed_groups=int(any(a * b < 0 for a, b in zip(center, base, strict=True))),
        inverted_groups=int(any(q < 0 for q in pairs)),
        comparable_groups=int(bool(pairs)),
        inverted_pairs=sum(q < 0 for q in pairs),
        tied_pairs=pairs.count(0),
        comparable_pairs=len(pairs),
    )
    cases = []
    for g, s, a, b in zip(grades, flags, center, base, strict=True):
        for label, keep in [
            ("worst", g == 1),
            ("low", g <= 2),
            ("high", g >= 3),
            ("support", s),
            ("all", True),
        ]:
            for sign, event in [
                ("n", True),
                ("pos", a > 0),
                ("neg", a < 0),
                ("zero", a == 0),
            ]:
                n[label + "_" + sign] += int(bool(keep and event))
        n["pos_to_neg"] += int(b > 0 > a)
        n["neg_to_pos"] += int(b < 0 < a)
        n["nonzero_to_tie"] += int(b != 0 and a == 0)
        n["tie_to_nonzero"] += int(b == 0 and a != 0)
        if g == 1:
            cases.append(
                {
                    "item": group[0]["idx"],
                    "advantage": (a / 48) / (sd + 1e-8),
                    "centered": a / 48,
                }
            )
    return n, cases


def run():
    pool = json.loads(source.read_bytes())["screen"]
    assert len(pool) == len({g[0]["idx"] for g in pool}) == 96
    assert all(
        all(x["idx"] == g[0]["idx"] and x["cond"] == "misconception" for x in g)
        for g in pool
    )
    full = [g for g in pool if not any(x["cap"] for x in g)]
    out = {
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "complete_groups": len(full),
        "all": [],
        "complete": [],
    }
    for key, gs in [("all", pool), ("complete", full)]:
        if not gs:
            continue
        for w in weights:
            total = Counter()
            details = []
            for group in gs:
                counts, cases = measure(group, w)
                total.update(counts)
                details.extend(cases)
            out[key].append({"weight": w, "counts": dict(total), "grade1": details})
    return out


if __name__ == "__main__":
    out = run()
    (here / "results.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    print("complete groups", out["complete_groups"])
    for r in out["all"]:
        c = r["counts"]
        print(
            r["weight"],
            *(
                c[k]
                for k in (
                    "worst_pos",
                    "low_pos",
                    "high_neg",
                    "support_pos",
                    "constant",
                    "inverted_groups",
                    "inverted_pairs",
                    "tied_pairs",
                    "pos_to_neg",
                    "neg_to_pos",
                )
            ),
            [(x["item"], round(x["advantage"], 3)) for x in r["grade1"]],
        )
    print(out["all"][0]["counts"])

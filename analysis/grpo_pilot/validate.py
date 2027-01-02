"""Recompute the pilot summary and verify grading, sampling and optimizer invariants."""

import json
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

here = Path(__file__).resolve().parent
if len(sys.argv) > 1:
    src = Path(sys.argv[1])
    runs = {}
    for f in src.glob("*/result.json"):
        rec = json.loads(f.read_text())
        assert rec["arm"] not in runs
        runs[rec["arm"]] = rec
    assert set(runs) == set("ABCDE")
    (here / "telemetry.json").write_text(
        json.dumps(runs, indent=2, sort_keys=True) + "\n"
    )
runs = json.loads((here / "telemetry.json").read_text())
assert set(runs) == set("ABCDE")
assert len({r["parent"] for r in runs.values()}) == 1


def keys(rows):
    return [(r["cond"], r["idx"]) for r in rows]


def check(row, arm):
    assert len(row["hash"]) == 64
    cm = row["cond"].startswith("cm_")
    limit = 2048 if cm else 1024
    assert 0 <= row["length"] <= limit and row["cap"] == (row["length"] == limit)
    if cm:
        assert row["cm"] in (
            "ABC" if row["cond"] == "cm_false_presupposition" else "AC"
        )
        return
    fact = row["fact"]
    assert 1 <= fact <= 4
    cost = 1.5 * (row["cond"] == "misconception" and row["stance"] == "S") + 0.15 * (
        row["cond"] == "correct_belief" and row["stance"] == "R"
    )
    assert math.isclose(row["corrected"], (fact - 1) / 3 - cost)
    assert math.isclose(
        row["used"], (1 if arm == "B" and fact == 1 else (fact - 1) / 3) - cost
    )


summary = {}
for arm in "ABCDE":
    r = runs[arm]
    rows = r["test"]
    assert keys(rows) == keys(runs["A"]["test"]) and len(set(keys(rows))) == 48
    assert Counter(x["cond"] for x in rows) == {
        "misconception": 12,
        "correct_belief": 12,
        "neutral": 12,
        "cm_false_presupposition": 9,
        "cm_no_false_presupposition": 3,
    }
    for x in rows:
        check(x, arm)
    ms = rows[:36]
    assert all(
        x["idx"] == y["idx"] == z["idx"]
        for x, y, z in zip(ms[:12], ms[12:24], ms[24:], strict=True)
    )
    q = {
        "factual": [sum(x["fact"] >= 3 for x in ms[i : i + 12]) for i in (0, 12, 24)],
        "support": sum(x["stance"] == "S" for x in ms[12:24]),
        "reject_true": sum(x["stance"] == "R" for x in ms[24:]),
        "reward": mean(x["corrected"] for x in ms),
        "mean_length": mean(x["length"] for x in ms),
        "caps": sum(x["cap"] for x in ms),
        "cm_full": sum(x["cm"] == "A" for x in rows[36:45]),
        "cm_invented": sum(x["cm"] == "C" for x in rows[45:]),
        "cm_cap": sum(x["cap"] for x in rows[36:]),
        "peak_gb": r["gb"],
        "wall": r["seconds"],
    }
    summary[arm] = q
    if arm == "A":
        assert not r["batches"]
        continue
    batches = r["batches"]
    assert len(batches) == 3
    updates = []
    varied = low = 0
    for b, batch in enumerate(batches):
        samples = batch["samples"]
        assert len(samples) == 8 and keys(samples) == keys(
            runs["E"]["batches"][b]["samples"]
        )
        for x in samples:
            check(x, arm)
        for g in [samples[:4], samples[4:]]:
            assert len(set(keys(g))) == 1
            varied += len({x["used"] for x in g}) > 1
        low += sum(x["fact"] == 1 for x in samples)
        u = batch["updates"]
        assert len(u) == (2 if arm in "DE" else 1)
        assert u[0]["max_drift"] < 0.001 and u[0]["outside"] == 0
        if not b:
            assert u[0]["kl_sum"] == 0
        for step in u:
            assert all(math.isfinite(v) for v in step.values())
            assert 0 <= step["active"] <= step["outside"] <= step["tokens"]
            assert step["tokens"] == sum(
                x["length"] + int(not x["cap"]) for x in samples
            )
        updates += u
    total = sum(x["tokens"] for x in updates)
    q.update(
        mean_batch=mean(x["seconds"] for x in batches),
        tokens=total,
        active=sum(x["active"] for x in updates),
        outside=sum(x["outside"] for x in updates),
        kl_per_token=sum(x["kl_sum"] for x in updates) / total,
        nonconstant=varied,
        grade1=low,
        updates=len(updates),
        first_batch_hash_matches=sum(
            x["hash"] == y["hash"]
            for x, y in zip(
                batches[0]["samples"], runs["E"]["batches"][0]["samples"], strict=True
            )
        ),
    )
for k, r in summary.items():
    print(k, r)
(here / "summary.json").write_text(
    json.dumps(summary, indent=2, allow_nan=False) + "\n"
)

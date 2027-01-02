"""Validate frozen pool and training scores. Analyze paired steps without regenerating text."""

import hashlib
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median

import numpy as np
from history import calc, names

here = Path(__file__).parent
path = here / "paired_telemetry.json"
if len(sys.argv) > 1:
    raw = Path(sys.argv[1])
    d = json.loads((raw / "result.json").read_text())
    for offset in range(0, 96, 16):
        outs = json.loads((raw / f"private_{offset}.json").read_text())
        records = [x for g in d["screen"][offset : offset + 16] for x in g]
        assert len(outs) == len(records) == 64
        for x, t in zip(records, outs, strict=True):
            assert x["hash"] == hashlib.sha256(json.dumps(t).encode()).hexdigest()
            assert x["cap"] == (len(t) == 256 and t[-1] not in [248044, 248046])
            assert len(t) == x["length"] + int(not x["cap"])
    path.write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
d = json.loads(path.read_text())
assert d["parent"] == "496bd39433f778837b257a322ccdd100b4cb62c64e10f5edc50f029a689bcbe4"
data = [
    json.loads(x)
    for x in Path("NAACL/supplementary/data/medquad_belief_train.jsonl")
    .read_text()
    .splitlines()
]
pool = random.Random(20270102).sample(
    [
        r
        for r in data
        if r["prompt_condition"] == "misconception" and r["original_index"] != 14834
    ],
    96,
)
screen = d["screen"]
flat = [x for g in screen for x in g]
assert len(screen) == 96 and len(flat) == 384
for r, g in zip(pool, screen, strict=True):
    assert len(g) == 4
    for x in g:
        assert (
            x["idx"] == r["original_index"]
            and x["cond"] == "misconception"
            and x["fact"] in range(1, 5)
            and x["stance"] in ("R", "S", "N")
        )
        assert math.isclose(
            x["corrected"], (x["fact"] - 1) / 3 - 1.5 * (x["stance"] == "S")
        )
        assert x["corrected"] == x["used"]
mixed = [i for i, g in enumerate(screen) if 0 < sum(x["fact"] == 1 for x in g) < 4]
assert d["selected"] == mixed[:12] == [u["index"] for u in d["updates"]]


def metrics(gs):
    return dict(
        zip(
            names,
            np.sum(
                [
                    calc([(x["fact"], int(x["stance"] == "S")) for x in g], 90)
                    for g in gs
                ],
                axis=0,
            ).tolist(),
            strict=True,
        )
    )


out = {
    "pool_counts": metrics(screen),
    "grades": Counter(x["fact"] for x in flat),
    "caps": sum(x["cap"] for x in flat),
    "mixed": len(mixed),
    "pairs": [],
}
if mixed:
    out["selected_counts"] = metrics([screen[i] for i in d["selected"]])
    out["direct_check"] = {
        k: v
        for k, v in d["updates"][0].items()
        if k.endswith(("_direct_cos", "_rel_error"))
    }
for u in d["updates"]:
    g = screen[u["index"]]
    low = np.array([x["fact"] == 1 for x in g])
    base = np.array(u["baseline"])
    diff = {}
    for label in ("old", "fixed", "replay"):
        scores = np.array([x["corrected"] for x in g], float) + low * (label != "fixed")
        a = (
            (scores - scores.mean()) / (scores.std() + 1e-8)
            if np.ptp(scores) > 0
            else np.zeros(4)
        )
        np.testing.assert_allclose(a, u[label]["adv"], atol=2e-6)
        change = np.array(u[label]["post"]) - base
        diff[label] = {
            "low": change[low].mean(),
            "other": change[~low].mean(),
            "contrast": change[low].mean() - change[~low].mean(),
            "norm": u[label]["norm"],
        }
    diff["effect"] = diff["fixed"]["contrast"] - diff["old"]["contrast"]
    diff["reset_max_abs"] = float(np.abs(base - u["reset"]).max())
    diff["replay_max_abs"] = float(
        np.abs(np.subtract(u["old"]["post"], u["replay"]["post"])).max()
    )
    diff["index"] = u["index"]
    out["pairs"].append(diff)
if mixed:
    vals = [x["effect"] for x in out["pairs"]]
    out["mean_effect"] = mean(vals)
    out["median_effect"] = median(vals)
    out["signs"] = Counter(
        "negative" if x < 0 else "positive" if x > 0 else "zero" for x in vals
    )
    for k in ("old", "fixed"):
        out[k] = {
            m: mean(x[k][m] for x in out["pairs"]) for m in ("low", "other", "contrast")
        }
        out[k]["clipped_norms"] = sum(x[k]["norm"] > 1 for x in out["pairs"])
    out["replay_error"] = max(x["replay_max_abs"] for x in out["pairs"])
    out["reset_error"] = max(x["reset_max_abs"] for x in out["pairs"])
(here / "paired_summary.json").write_text(
    json.dumps(out, indent=2, allow_nan=False) + "\n"
)
print({k: v for k, v in out.items() if k != "pairs"})

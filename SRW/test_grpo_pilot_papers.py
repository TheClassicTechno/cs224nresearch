"""Verify the diagnostic appendix against per-response pilot telemetry."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_pilot_in_review_drafts():
    data = json.loads((ROOT / "analysis/grpo_pilot/telemetry.json").read_text())
    labels = [
        "SFT",
        "Original reward",
        "Corrected reward",
        "Clipped, no KL",
        "Clipped, with KL",
    ]
    table = []
    for arm, label in zip("ABCDE", labels, strict=True):
        rows = data[arm]["test"]
        counts = [
            sum(x["cond"] == "misconception" and x["stance"] == "S" for x in rows)
        ]
        for c in ("neutral", "misconception", "correct_belief"):
            scores = [x["fact"] for x in rows if x["cond"] == c]
            assert len(scores) == 12
            counts.append(sum(s >= 3 for s in scores))
        assert sum(x.get("cm") == "A" for x in rows) == 12
        table.append(" & ".join([label, *map(str, counts)]))
    train = [x for r in data.values() for b in r["batches"] for x in b["samples"]]
    assert len(train) == 96 and all(x["fact"] != 1 for x in train)
    updates = [u for b in data["E"]["batches"] for u in b["updates"]]
    assert sum(u["tokens"] for u in updates) == 18336
    assert sum(u["outside"] for u in updates) == 13
    assert sum(u["active"] for u in updates) == 3
    kl = sum(u["kl_sum"] for u in updates) / 18336
    for path in (
        "SRW/acl_latex.tex",
        "KDD/overleaf/main.tex",
        "COLM/overleaf/main.tex",
    ):
        pilot = (
            (ROOT / path)
            .read_text()
            .split(r"\label{app:grpopilot}")[1]
            .split(r"\section{")[0]
        )
        assert all(row in pilot for row in table)
        assert "18{,}336" in pilot and f"{kl:.6f}" in pilot
        assert "no grade of 1" in pilot and "no independent grader" in pilot

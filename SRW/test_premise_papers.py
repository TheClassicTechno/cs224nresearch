"""Reconcile the three review manuscripts with the paired SFT experiment."""

import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_target_experiment():
    results = json.loads((ROOT / "analysis/premise/results.json").read_text())[
        "results"
    ]
    full = results["all"]
    for src in ("SRW/acl_latex.tex", "KDD/overleaf/main.tex", "COLM/overleaf/main.tex"):
        paper = (ROOT / src).read_text()
        appendix = paper.split(r"\label{app:premise}")[1]
        for tag, counts in full["counts"].items():
            if tag == "pre":
                target, seed = "Pretrained", "--"
            else:
                target = {"b": "Reference", "c": "Rejection", "d": "Control"}[tag[0]]
                seed = tag[1:]
            cells = [
                counts["misconception." + k] for k in ("same8", "stanceS", "stanceR")
            ]
            assert all(c["n"] == 697 for c in cells)
            assert (
                " & ".join([target, seed, *[str(c["total"]) for c in cells]])
                in appendix
            )
        for subset, contrast, metric in [
            ("all", "c-d", "misconception.same8"),
            ("all", "c-d", "misconception.stanceS"),
            ("all", "c-b", "misconception.stanceS"),
            ("strict", "c-d", "misconception.stanceS"),
            ("all", "c-d", "correct_belief.stanceR"),
            ("all", "c-d", "misconception.fact34"),
            ("all", "c-d", "correct_belief.fact34"),
            ("all", "c-d", "neutral.fact34"),
        ]:
            item = results[subset]["paired"][contrast][metric]
            low, high = [
                Decimal(str(x)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                for x in item["ci95"]
            ]
            assert f"{abs(item['pp']):.2f}" in appendix
            assert f"[{low:.2f},{high:.2f}]" in appendix
            if metric.endswith("fact34"):
                assert f"n={item['n']}" in appendix
        assert "73 of 80 prompts" in appendix
        assert "Neither rejection run reproduced" in appendix

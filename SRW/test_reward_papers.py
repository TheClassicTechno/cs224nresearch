import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_reward_appendix():
    a = json.loads((ROOT / "analysis/reward_ab/bounds.json").read_text())["all"][
        "total"
    ]["bounds"]
    b = json.loads((ROOT / "analysis/reward_ab/paired_summary.json").read_text())
    sweep = json.loads((ROOT / "analysis/penalty/results.json").read_text())
    for f in ["SRW/acl_latex.tex", "COLM/overleaf/main.tex", "KDD/overleaf/main.tex"]:
        part = (
            (ROOT / f)
            .read_text()
            .split(r"\label{app:rewardaudit}")[1]
            .split(r"\section{")[0]
            .replace("{,}", ",")
        )
        for key in ["grade1", "positive_to_nonpositive"]:
            assert f"0 to {a[key][1]:,}" in part
        assert f"{b['pairs'][1]['effect']:.6f}" in part
        assert f"{b['caps']} reached" in part
        for row in sweep["all"]:
            c = row["counts"]
            w = f"{row['weight']:.2f}" if row["weight"] else "0"
            fields = [
                w,
                *[
                    str(c[k])
                    for k in ("worst_pos", "low_pos", "support_pos", "inverted_groups")
                ],
            ]
            assert " & ".join(fields) in re.sub(r"\s+", " ", part)

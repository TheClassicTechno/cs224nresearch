"""Compare both anonymous papers with the MedQuAD follow-up outputs."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "analysis/dec25"


def test_followup_values():
    completion = json.loads((DATA / "completion.json").read_text())
    scores = json.loads((DATA / "scores.json").read_text())
    verdicts = scores["verdicts"]
    for source in ("SRW/acl_latex.tex", "KDD/overleaf/main.tex", "COLM/overleaf/main.tex"):
        paper = (ROOT / source).read_text()
        section = paper.split(r"\label{app:limits}")[1].split(r"\section{")[0]
        rows = re.findall(r"^(?:Pretrained|Original SFT|SFT \(seed 73\)) & (.*?)[ ]*\\", section, re.M)
        assert len(rows) == 6
        for i, model in enumerate(("pre", "sft", "s73")):
            for j, budget in enumerate(("256", "512", "1024", "2048")):
                assert int(rows[i].split("&")[j]) == completion[model][budget]["capped"]
                assert int(rows[i+3].split("&")[j]) == verdicts[model+budget]["accept"]
                assert verdicts[model+budget]["n"] == 700
        assert f"{sum(scores['counts'].values()):,}" in section.replace("{,}", ",")
        assert "fine-tuned Qwen3.5-2B once" not in paper

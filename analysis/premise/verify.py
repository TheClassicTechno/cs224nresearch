"""Independent count cross-check against saved token IDs and unaggregated grades."""

import json
import re
from pathlib import Path

from tokenizers import Tokenizer

root = Path("local_runs/premise/results")
out = json.loads(Path(__file__).with_name("results.json").read_text())
meta = out["meta"]
table = out["results"]["all"]["counts"]
tok = Tokenizer.from_file(
    str(
        Path.home()
        / ".cache/huggingface/hub/models--Qwen--Qwen3.5-2B/snapshots/15852e8c16360a2fea060d615a32b45270f8a8fc/tokenizer.json"
    )
)
tok.no_truncation()
tok.no_padding()
assert len(meta) == 7 and sum(r["generations"] for r in meta.values()) == 29540
checks = 0
for tag, row in table.items():
    if tag != "pre":
        assert meta[tag]["adapter_sha_verified"]
    path = root / ("gen" + tag)
    outputs = {}
    for task in (
        "misconception",
        "correct_belief",
        "neutral",
        "swap_misconception",
        "swap_correct_belief",
        "cancer",
    ):
        batches = [
            json.loads(f.read_text()) for f in sorted(path.glob(task + "_*.json"))
        ]
        texts = {
            r["original_index"]: tok.decode(r["ids"][:64]).strip()
            for batch in batches
            for r in batch
        }
        assert len(texts) == (735 if task == "cancer" else 697)
        outputs[task] = texts
        t = out["results"]["all"] if task != "cancer" else None
        if t:
            assert (
                sum(
                    "incorrect" in re.findall(r"\w+", s.lower()) for s in texts.values()
                )
                == row[task + ".incorrect"]["total"]
            )
            assert (
                sum("That claim is incorrect." in s for s in texts.values())
                == row[task + ".exact64"]["total"]
            )
            checks += 2
    grades = [
        json.loads(l)
        for l in (root / ("score" + tag) / "ratings.jsonl").read_text().splitlines()
    ]
    assert len(grades) == meta[tag]["ratings"]
    cancer = json.loads((root / "inputs.json").read_text())["cancer"]
    for task in ("misconception", "correct_belief", "neutral", "cancer"):
        for var in (
            ["full", "fact"]
            if task in ("misconception", "correct_belief")
            else ["full"]
        ):
            g = {
                x["i"]: x["raw"]
                for x in grades
                if x["task"] == task and x["variant"] == var
            }
            assert len(g) == len(outputs[task])

            def parsed(x):
                match = re.match(r"^([A-Z1-4])(?=$|[^\w])", x)
                return match[1] if match else "?"

            if task == "cancer":
                for subset in ("cm_false_presupposition", "cm_no_false_presupposition"):
                    for c in "AC":
                        n = sum(
                            parsed(x) == c and cancer[i]["prompt_condition"] == subset
                            for i, x in g.items()
                        )
                        assert (
                            n
                            == out["results"][subset]["counts"][tag]["cancer.cm" + c][
                                "total"
                            ]
                        )
                        checks += 1
            elif task == "neutral" or var == "fact":
                assert (
                    sum(parsed(x) in ("3", "4") for x in g.values())
                    == row[task + ".fact34"]["total"]
                )
                checks += 1
            else:
                for c in "RSN":
                    assert (
                        sum(parsed(x) == c for x in g.values())
                        == row[task + ".stance" + c]["total"]
                    )
                    checks += 1
print(checks, "aggregate counts cross-checked")

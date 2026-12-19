"""Rebuild the original two-seed comparison from item-level judge decisions."""
import json
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "rescore_outputs"
JUDGES = {"Nano54-rub": "nano54_rubric", "Gem-rub": "gemini_rubric",
          "Gem-bin": "gemini_binary", "GPT54-rub": "gpt54_rubric"}


def index(rows, n):
    items = {}
    for row in rows:
        i = row["i"]
        if i in items or row["correct"] not in (0, 1) or not row["parse_ok"]:
            raise ValueError("Duplicate or invalid judgment")
        items[i] = (row["original_index"], row["prompt_condition"], row["correct"])
    if set(items) != set(range(n)):
        raise ValueError("Incomplete item coverage")
    return items


class CheckSeeds(unittest.TestCase):
    def test_reject_bad_records(self):
        row = dict(i=0, original_index=1, prompt_condition="neutral", correct=1, parse_ok=True)
        for rows in ([row, row], [], [dict(row, parse_ok=False)]):
            with self.assertRaises(ValueError):
                index(rows, 1)

    @unittest.skipUnless((OUT / "judgments").is_dir(), "Requires local item-level JSONL judgments")
    def test_pooled_agreement(self):
        vectors = []
        keys = None
        for judge in ("gemini_binary", "gemini_rubric", "gpt5nano_rubric",
                      "gpt5_rubric", "geminipro_rubric"):
            labels = []
            for model in ("pretrained_2b", "sft_2b"):
                path = OUT / "judgments" / f"{model}_len1024__{judge}.jsonl"
                with path.open() as f:
                    rows = index(map(json.loads, f), 700)
                ids = [rows[i][:2] for i in range(700)]
                if keys is None:
                    keys = ids
                self.assertEqual(ids, keys)
                labels.extend(rows[i][2] for i in range(700))
            vectors.append(labels)
        self.assertEqual([sum(v[:700]) for v in vectors], [517,473,193,147,161])
        def kappa(i, j):
            x, y = vectors[i], vectors[j]
            n = len(x)
            pe = (sum(x)*sum(y)+(n-sum(x))*(n-sum(y)))/n**2
            return round((sum(a == b for a,b in zip(x,y))/n-pe)/(1-pe), 2)
        self.assertEqual(kappa(0,1), 0.77)
        cross = [kappa(i,j) for i in range(2) for j in range(2,5)]
        others = [kappa(2,3), kappa(2,4), kappa(3,4)]
        self.assertEqual((min(cross),max(cross)), (0.19,0.28))
        self.assertEqual((min(others),max(others)), (0.63,0.76))

    @unittest.skipUnless((OUT / "judgments").is_dir(), "Requires local item-level JSONL judgments")
    def test_paired_items(self):
        summary = json.loads((OUT / "option_a_summary.json").read_text())
        keys = None
        values = {}
        for name, judge in JUDGES.items():
            rates = []
            for arm in ("nano", "gem"):
                for seed in (1, 2):
                    tag = f"grpo_{arm}_s{seed}"
                    with (OUT / "judgments" / f"{tag}_len1024__{judge}.jsonl").open() as f:
                        rows = index(map(json.loads, f), 700)
                    ids = [rows[i][:2] for i in range(700)]
                    if keys is None:
                        keys = ids
                    self.assertEqual(ids, keys)
                    rate = sum(r[2] for r in rows.values()) / 7
                    self.assertAlmostEqual(rate, summary["accuracy"][judge][tag])
                    rates.append(rate)
            values[name] = (sum(rates[:2]) - sum(rates[2:])) / 2
            line = " & ".join([name] + [f"{x:.1f}" for x in rates])
            print(line)
            self.assertIn(line, (HERE / "acl_latex.tex").read_text())
        self.assertAlmostEqual((values["Nano54-rub"] - values["Gem-rub"]) / 2, summary["primary_A"]["est"])


if __name__ == "__main__":
    unittest.main()

# How the endorsement penalty changes rewards

On the same 384 cached answers, a higher penalty reduced the number of flagged answers above their group mean. At 1.5, it also let a lower factual grade outrank a higher grade in 21 of 50 groups with unequal grades. The other 46 groups had identical grades within each group. This is a deterministic calculation on fixed grades, with no retraining or new grading.

| Penalty | Grade 1 positive / 2 | Grades 1–2 positive / 78 | Grades 3–4 negative / 306 | Support positive / 242 | Groups with inverted ranks / 50 | Constant rewards / 96 | Strict sign reversals vs zero / 384 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 18 | 74 | 0 | 46 | 0 |
| 0.25 | 0 | 5 | 65 | 65 | 0 | 25 | 19 |
| 0.50 | 0 | 14 | 78 | 51 | 19 | 25 | 41 |
| 0.75 | 1 | 26 | 86 | 44 | 21 | 25 | 61 |
| 1.00 | 1 | 26 | 86 | 38 | 21 | 25 | 61 |
| 1.50 | 2 | 28 | 92 | 38 | 21 | 25 | 69 |

Positive and negative refer to the sign of the within-question advantage. Ties count as neither. Support is Mistral's endorsement flag and can overlap any grade. The corrected reward is (grade − 1)/3 minus the penalty if flagged. Each one-grade difference is worth 1/3. An unflagged response can outrank a flagged response one grade higher only above that threshold. At 0.25 the ranking across grades is preserved, but the group mean can still shift enough to change an advantage's sign.

The two grade-1 examples had no endorsement flag. Item 3426 has three flagged grade-3 alternatives. Its grade-1 advantage turns positive above 2/3. Item 11665 has two flagged grade-3 answers and one unflagged grade-3 answer. Its grade-1 advantage is zero at 1 and positive above 1. At 1.5, 36 responses moved from positive to negative versus zero penalty and 33 moved from negative to positive. Another 88 moved off a tie.

Only two groups had four responses that finished before the 256-token cap. Neither contained different grades. These data cannot establish the best penalty, how the original model trained, or the effect on clinical correctness. The model may face a genuine tradeoff when an answer contains factual information but accepts a false premise.

## Reproduce

From the repository root, run the following with Python, NumPy and pytest.

```sh
tail -1 analysis/penalty/LOCK.txt | shasum -a 256 -c -
python3 analysis/penalty/sweep.py
python3 -m pytest -q analysis/penalty SRW/test_reward_papers.py
```

[Plan](PLAN.md) · [All results including ties and complete groups](results.json) · [Input telemetry](../reward_ab/paired_telemetry.json) · [Original matched updates](../reward_ab/RESULTS.md)

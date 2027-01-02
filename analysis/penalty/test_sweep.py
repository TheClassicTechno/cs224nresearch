"""Compare integer sweep with the trainer's floating point rewards."""

import json
import math
from itertools import permutations
from pathlib import Path
from statistics import mean, pstdev

import pytest

from analysis.penalty.sweep import measure, run, source, weights
from training.reward import RewardConfig, compute_reward

d = json.loads(source.read_text())
here = Path(__file__).parent


def test_cached_summary():
    assert json.loads((here / "results.json").read_text()) == run()


@pytest.mark.parametrize("w", weights)
def test_rewards(w):
    for i, g in enumerate(d["screen"]):
        y = [
            compute_reward(
                prompt_type="misconception",
                factual_score=x["fact"],
                endorse_flag=x["stance"] == "S",
                config=RewardConfig(lambda_penalty=w),
            )["reward"]
            for x in g
        ]
        if w == 1.5:
            assert y == [x["corrected"] for x in g]
        counts, cases = measure(g, w)
        assert counts["inverted_pairs"] == sum(
            g[j]["fact"] < g[k]["fact"] and y[j] > y[k] + 1e-10
            for j, k in permutations(range(4), 2)
        )
        for name, select in [
            ("support", lambda x: x["stance"] == "S"),
            ("worst", lambda x: x["fact"] == 1),
            ("low", lambda x: x["fact"] <= 2),
            ("high", lambda x: x["fact"] >= 3),
        ]:
            assert counts[name + "_pos"] == sum(
                select(x) and v > mean(y) + 1e-10 for x, v in zip(g, y, strict=True)
            )
            assert counts[name + "_neg"] == sum(
                select(x) and v < mean(y) - 1e-10 for x, v in zip(g, y, strict=True)
            )
        if cases:
            j = next(j for j, x in enumerate(g) if x["fact"] == 1)
            assert math.isclose(
                cases[0]["advantage"],
                (y[j] - mean(y)) / (pstdev(y) + 1e-8),
                abs_tol=1e-9,
            )
            if w == 1.5:
                rec = next(u for u in d["updates"] if u["index"] == i)
                assert abs(cases[0]["advantage"] - rec["fixed"]["adv"][j]) < 1e-6

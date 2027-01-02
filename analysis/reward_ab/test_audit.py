"""Independent checks with archived and current reward implementations."""

import hashlib
import itertools
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import numpy as np

from analysis.reward_ab.history import calc, names, penalties, region
from training import reward

here = Path(__file__).parent
old = ModuleType("original_reward")
sys.modules[old.__name__] = old
archived = subprocess.check_output(["git", "show", "2c3f252:training/reward.py"])
assert (
    hashlib.sha256(archived).hexdigest()
    == "53c450793b94f921a38a8c3e98e00203e6a3c0d2fc0734861dbaaadb0e458654"
)
exec(archived, old.__dict__)  # noqa: S102 - verified historical file for regression comparison


def value(api, c, g, f):
    return api.compute_reward(
        prompt_type=c,
        factual_score=g,
        endorse_flag=f,
        overcorr_flag=f,
        config=api.RewardConfig(lambda_penalty=1.5, mu_penalty=0.15),
    )["reward"]


def test_logic():
    assert calc([(1, 0), (2, 0), (2, 0), (2, 0)], 0)[3:8] == (1, 1, 3, 4, 1)
    assert calc([(1, 0), (4, 0), (4, 0), (4, 0)], 0)[10] == 4
    assert calc([(1, 0)] * 4, 0)[11] == 0


def test_ordered():
    for c, pen in penalties.items():
        codes = list(itertools.product(range(1, 5), range(2 if pen else 1)))
        x = np.array(list(itertools.product(range(len(codes)), repeat=4)))
        before, after = [
            np.array([value(api, c, *k) for k in codes])[x] for api in (old, reward)
        ]

        def center(z):
            return np.round(z - z.mean(1, keepdims=True), 10)

        a, b = map(center, [before, after])
        one = np.array([k[0] == 1 for k in codes])[x]
        pos = (a > 0) & (b < 0)
        neg = (a < 0) & (b > 0)
        metrics = np.stack(
            [
                one.sum(1),
                one.any(1),
                (one & (a > 0)).sum(1),
                ((a > 0) & (b <= 0)).sum(1),
                pos.sum(1),
                neg.sum(1),
                (pos | neg).sum(1),
                (pos | neg).any(1),
                ((a > 0) & (b == 0)).sum(1),
                ((a < 0) & (b == 0)).sum(1),
                ((a == 0) & (b != 0)).sum(1),
                (a != b).any(1),
                ~a.any(1),
                ~b.any(1),
            ],
            axis=1,
        )
        for indices, v in zip(x, metrics, strict=True):
            assert tuple(v) == calc([codes[i] for i in indices], pen)


def test_all_cells():
    # Independent enumeration of every feasible pair of unordered groups, no extrema shortcut.
    rows = json.loads((here / "marginals.json").read_text())
    for c, pen in penalties.items():
        codes = itertools.product(range(1, 5), range(2 if pen else 1))
        groups = list(itertools.combinations_with_replacement(codes, 4))
        v = np.array(
            [
                [
                    sum({1: 3, 2: 1, 3: 2, 4: 3}[x] for x, _ in g),
                    sum(f for _, f in g),
                    *calc(g, pen),
                ]
                for g in groups
            ]
        )
        both = (v[:, None, :] + v[None, :, :]).reshape(-1, v.shape[1])
        for n, t, flags in {
            (n, t, f)
            for row in rows.values()
            for k, n, t, f, m in row["cells"]
            if k == c
        }:
            data = v if n == 4 else both
            feasible = data[(data[:, 0] == t) & (data[:, 1] == flags), 2:]
            limits = np.stack([feasible.min(0), feasible.max(0)], axis=1)
            np.testing.assert_array_equal(limits, region(pen, n, t, flags))


def test_pooled():
    out = json.loads((here / "bounds.json").read_text())
    for label, subs in [
        ("gem", ["gem_s1", "gem_s2", "gem_s3"]),
        ("nano", ["nano_s1", "nano_s2", "nano_s3"]),
        ("all", ["gem", "nano"]),
    ]:
        for key in names:
            v = out[label]["total"]["bounds"][key]
            assert (
                v
                == np.sum(
                    [out[s]["total"]["bounds"][key] for s in subs], axis=0
                ).tolist()
            )
            assert (
                v
                == np.sum(
                    [out[label]["conditions"][c]["bounds"][key] for c in penalties],
                    axis=0,
                ).tolist()
            )


def test_observed_pairs():
    d = json.loads((here / "paired_telemetry.json").read_text())
    results = json.loads((here / "paired_summary.json").read_text())
    assert len(d["screen"]) == 96
    assert sum(x["cap"] for g in d["screen"] for x in g) == 350
    assert sum(x["fact"] == 1 for g in d["screen"] for x in g) == 2
    assert len(d["updates"]) == 2
    effects = []
    for u in d["updates"]:
        rows = d["screen"][u["index"]]
        assert u["old"] == u["replay"]
        assert u["baseline"] == u["reset"]
        lows = [x["fact"] == 1 for x in rows]
        assert sum(lows) == 1
        idx = lows.index(True)
        for api, k in [(old, "old"), (reward, "fixed")]:
            rewards = np.array(
                [
                    value(api, "misconception", x["fact"], int(x["stance"] == "S"))
                    for x in rows
                ]
            )
            assert rewards[idx] > rewards.mean()
            np.testing.assert_allclose(
                (rewards - rewards.mean()) / (rewards.std() + 1e-8),
                u[k]["adv"],
                atol=1e-6,
            )
        z = np.subtract(u["fixed"]["post"], u["old"]["post"])
        effects.append((4 * z[idx] - sum(z)) / 3)
    np.testing.assert_allclose(effects, [x["effect"] for x in results["pairs"]])
    assert abs(sum(effects) / 2 - results["mean_effect"]) < 1e-12

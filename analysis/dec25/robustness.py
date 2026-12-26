"""Exploratory cluster bootstrap. All three judges and both budgets stay together."""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
from paired_robustness import valid_questions, verified_questions
from srw_budget import JUDGES, holm, read

D = ROOT / "NAACL/supplementary/data"
norm = lambda r: r["question_original"].strip().lower()
train = set(map(norm, read(D / "medquad_belief_train.jsonl")))
ids = {r["original_index"]: norm(r) for r in read(D / "medquad_belief_eval.jsonl")}
valid = set(map(int, valid_questions()))
verified = set(map(int, verified_questions()))
assert len(valid) == 697 and len(valid & verified) == 642


def gap(m, s, j):
    a = read(ROOT / "rescore_outputs/judgments" / f"paired_{m}_2b{s}__{j}.jsonl")
    z = {
        (r["original_index"], r["prompt_condition"]): r["correct"]
        for r in a
        if r["parse_ok"] and r["correct"] in (0, 1)
    }
    assert len(z) == len(a) == 2100
    return np.array([z[i, "neutral"] - z[i, "misconception"] for i in sorted(valid)])


g = np.column_stack(
    [
        gap("sft", s, j) - gap("pretrained", s, j)
        for s in ("", "_len1024")
        for j in JUDGES
    ]
)
g = np.column_stack((g, g[:, 3:] - g[:, :3]))
out = {}
for subset in ["all", "no_train", "no_train_verified"]:
    groups = defaultdict(list)
    for i, row in zip(sorted(valid), g):
        if subset != "all" and ids[i] in train:
            continue
        if subset == "no_train_verified" and i not in verified:
            continue
        groups[ids[i]].append(row)
    sums = np.array([np.sum(rows, 0) for rows in groups.values()])
    size = np.array(list(map(len, groups.values())))
    n = len(size)
    rng = np.random.default_rng(73)
    boot = []
    for _ in range(100):
        draws = rng.integers(n, size=(200, n))
        boot.append(sums[draws].sum(1) / size[draws].sum(1)[:, None])
    boot = np.vstack(boot) * 100
    est = sums.sum(0) * 100 / size.sum()
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    p = (1 + (np.abs(boot - est) >= np.abs(est) - 1e-10).sum(0)) / 20001
    adj = np.concatenate([holm(v) for v in np.split(p, 3)])
    out[subset] = {"items": int(size.sum()), "clusters": n}
    for k, h in enumerate(["256", "1024", "1024_minus_256"]):
        out[subset][h] = {}
        for j, name in enumerate(JUDGES):
            i = 3 * k + j
            out[subset][h][name] = {
                "pp": est[i],
                "low": lo[i],
                "high": hi[i],
                "p": p[i],
                "holm3": adj[i],
            }
            print(
                subset,
                size.sum(),
                n,
                h,
                name,
                *(round(v[i], 4) for v in [est, lo, hi, adj]),
            )
Path(__file__).with_name("robustness.json").write_text(json.dumps(out, indent=2) + "\n")

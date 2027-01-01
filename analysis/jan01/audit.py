"""Post hoc audit of 256 vs 1024 historical Qwen generations; no API calls."""

import json
import re
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[2]
data = root / "NAACL/supplementary/data"
out = root / "rescore_outputs"


def read(path):
    return list(map(json.loads, path.read_text().splitlines()))


def norm(r):
    return r["question_original"].strip().lower()


def key(r):
    return r["original_index"], r["prompt_condition"]


def records(f):
    return json.loads((out / (f + ".json")).read_text())["records"]


ev = read(data / "medquad_belief_eval.jsonl")
train = set(map(norm, read(data / "medquad_belief_train.jsonl")))
clean = np.array([norm(r) not in train for r in ev])
assert len(ev) == 700 and clean.sum() == 656
judges = ["gemini_binary", "gemini_rubric", "gpt5nano_rubric"]


def align(rows):
    lookup = {key(r): r for r in rows}
    assert len(rows) == len(lookup) == len(ev)
    return [lookup[key(r)] for r in ev]


def load(m):
    short, long = map(
        align, [records("budget/" + m + "__256"), records(m + "_len1024")]
    )
    assert [r["response"] for r in short] == [r["response"] for r in align(records(m))]
    assert all(
        q[k] == a[k] == b[k]
        for q, a, b in zip(ev, short, long)
        for k in ["new_question", "answer"]
    )
    meta = np.array(
        [
            [
                a["hit_budget"],
                b["stopped_eos"],
                b["response"].strip().startswith(a["response"].strip()),
                a["response"] == b["response"],
                b["n_new_tokens"],
            ]
            for a, b in zip(short, long)
        ]
    )
    grades = []
    for j in judges:
        g = []
        for suffix in ["", "_len1024"]:
            rows = align(read(out / "judgments" / f"{m}{suffix}__{j}.jsonl"))
            assert all(r["parse_ok"] and r["correct"] in (0, 1) for r in rows)
            if j != "gemini_binary":
                assert all(
                    1 <= r["factual_score"] <= 4
                    and int(r["factual_score"] >= 3) == r["correct"]
                    for r in rows
                )
            g.append([r.get("factual_score", r["correct"]) for r in rows])
        grades.append(g)
    return meta, np.array(grades)


meta, g = map(np.array, zip(*(load(m) for m in ["pretrained_2b", "sft_2b"])))
hit, finish, prefix, same = meta[:, :, :4].astype(bool).transpose(2, 0, 1)


def delta(cut):
    return np.diff(
        (g >= np.array([1, cut, cut])[None, :, None, None]).astype(int), axis=2
    )[:, :, 0, :]


d = delta(3)


def stats(x):
    return {
        "n": int(x.size),
        "up": int((x > 0).sum()),
        "down": int((x < 0).sum()),
        "net": int(x.sum()),
    }


report = {}
for i, tag in enumerate(["pre", "sft"]):
    groups = {
        "all": np.ones(700, bool),
        "unchanged": same[i],
        "prefix_added": prefix[i] & ~same[i],
        "changed_earlier": ~prefix[i],
        "hit_then_finished": hit[i] & finish[i],
        "no_short_cap": ~hit[i],
        "both_capped": hit[i] & ~finish[i],
        "long_over_256": meta[i, :, 4] > 256,
    }
    report[tag] = {
        name: [stats(x[mask]) for x in d[i]] for name, mask in groups.items()
    }
    report[tag]["score_matrices"] = [
        np.bincount(4 * (a - 1) + b - 1, minlength=16).reshape(4, 4).tolist()
        for a, b in g[i, 1:]
    ]
    for k, v in report[tag].items():
        if k == "score_matrices":
            print(tag, k, v)
            continue
        print(tag, k, v[0]["n"], [(u["up"], u["down"], u["net"]) for u in v])
assert np.array_equal(~hit, same) and prefix.all()


def contrast(z):
    return z[1, 2] - z[0, 2] - z[1, 1] + z[0, 1]


masks = {
    "all": np.ones(700, bool),
    "clean": clean,
    "both_finish": finish.all(0),
    "both_extend_finish": (hit & finish).all(0),
    "both_extend_finish_clean": (hit & finish).all(0) & clean,
    "pre_only_capped": ~finish[0] & finish[1],
    "sft_only_capped": finish[0] & ~finish[1],
    "both_still_capped": ~finish.any(0),
    "one_unchanged": ~hit.all(0),
}
for c in ["neutral", "misconception", "correct_belief"]:
    masks[c] = np.array([r["prompt_condition"] == c for r in ev])
groups = np.unique(list(map(norm, ev)), return_inverse=True)[1]


def ci(mask, values):
    grp = np.unique(groups[mask], return_inverse=True)[1]
    n = np.bincount(grp)
    s = np.bincount(grp, weights=values[mask])
    rng = np.random.default_rng(20270101)
    boot = []
    for _ in range(100):
        draws = rng.integers(len(s), size=(100, len(s)))
        boot.extend(100 * s[draws].sum(1) / n[draws].sum(1))
    return [round(float(v), 3) for v in np.percentile(boot, [2.5, 97.5])]


report["contrasts"] = {}
for cut in (2, 3, 4):
    z = delta(cut)
    for name, mask in masks.items():
        if cut != 3 and name not in ["all", "clean"]:
            continue
        vals = contrast(z)
        changes = z[:, :, mask].sum(-1)
        estimate = {
            "n": int(mask.sum()),
            "net": changes.tolist(),
            "contrast_count": int(vals[mask].sum()),
            "pp": round(float(vals[mask].mean() * 100), 3),
            "ci": ci(mask, vals),
        }
        print(cut, name, estimate)
        report["contrasts"][f"{cut}_{name}"] = estimate


def words(x):
    return set(re.findall("[a-z]{4,}", x.lower()))


report["joint"] = {}
for i, m in enumerate(["pretrained_2b", "sft_2b"]):
    a, b = map(align, [records(m), records(m + "_len1024")])
    new = np.array(
        [
            len(words(y["answer"]) & (words(y["response"]) - words(x["response"])))
            for x, y in zip(a, b)
        ]
    )
    masks = {"0 new": new == 0, "1+ new": new > 0}
    for label, mask in [("finished", hit[i] & finish[i]), ("capped", ~finish[i])]:
        for number, band in [("0", new == 0), ("1+", new > 0)]:
            masks[label + number] = mask & band
    for start in [0, 1]:
        for label, mask in [
            ("all", hit[i]),
            ("finish", hit[i] & finish[i]),
            ("capped", ~finish[i]),
        ]:
            masks[label + " initial " + str(start)] = mask & (
                (g[i, 1:, 0] >= 3) == start
            ).all(0)
    for name, mask in masks.items():
        vals = [stats(x[mask]) for x in d[i, 1:]]
        print(m, name, vals[0]["n"], [r["net"] for r in vals])
        report["joint"][m + name] = vals

original = json.loads((out / "srw_budget_summary.json").read_text())
for k, name in [("all", "all"), ("excluded", "clean")]:
    assert (
        abs(
            original[k]["tests"]["Nano minus Gem-rub"]["pp"]
            - report["contrasts"]["3_" + name]["pp"]
        )
        < 0.00051
    )
report["judges"] = judges
report["models"] = ["pretrained", "sft"]
Path(__file__).with_name("results.json").write_text(
    json.dumps(report, indent=2) + "\n"
)

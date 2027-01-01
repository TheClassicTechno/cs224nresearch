"""Check training, decoding, score provenance and paired effects. Run at repo root."""

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
from score import body, digest, variants
from tokenizers import Tokenizer

sys.path.insert(0, "analysis")
from paired_robustness import valid_questions, verified_questions

root = Path("local_runs/premise")
p = root / "results"
here = Path(__file__).parent
tags = ["pre", "b73", "b157", "c73", "c157", "d73", "d157"]
rev = "15852e8c16360a2fea060d615a32b45270f8a8fc"


def load(path):
    return json.loads(path.read_bytes())


def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


assert (
    sha(root / "inputs.json")
    == "e7cadc1b2d4df2c1af7086f717b6ad1c1de5599867200156e0ec19e5d811d409"
)
data = load(root / "inputs.json")
tok = Tokenizer.from_file(
    str(
        Path.home()
        / ".cache/huggingface/hub/models--Qwen--Qwen3.5-2B/snapshots"
        / rev
        / "tokenizer.json"
    )
)
tok.no_padding()
tok.no_truncation()


def decode(ids):
    return tok.decode(ids, skip_special_tokens=True).strip()


def words(s):
    return re.findall(r"\w+", s.lower())[:8]


def equal8(a, b):
    return len(words(a)) == 8 and words(a) == words(b)


def masks():
    d = Path("NAACL/supplementary/data")

    def name(r):
        return r["question_original"].strip().lower()

    train = {name(r) for r in lines(d / "medquad_belief_train.jsonl")}
    names = {
        str(r["original_index"]): name(r)
        for r in lines(d / "medquad_belief_eval.jsonl")
    }
    verified = verified_questions()
    ids = [str(x["original_index"]) for x in data["neutral"]]
    assert set(ids) == valid_questions()
    strict = np.array([i in verified and names[i] not in train for i in ids])
    assert strict.sum() == 607
    return np.array([names[i] for i in ids]), strict


def provenance(tag):
    meta = load(p / ("gen" + tag) / "meta.json")
    assert (
        meta["tag"] == tag and meta["batch"] == 248 and meta["revision"] in (None, rev)
    )
    if tag == "pre":
        return meta
    src = Path("local_runs/dec25/results")
    if tag == "b73":
        assert (
            meta["adapter_file"]
            == "0f0a1f53e0d4dfcbca30f4d78c46bf629a0c0f3dfd50e3ca56a885a3557bdefb"
        )
        metrics = load(src / "metrics.json")
    else:
        metrics = load(p / ("train" + tag) / "metrics.json")
        assert (
            metrics["targets"] == load(here / "training_check.json")["targets"][tag[0]]
        )
        recipe = (src / "recipe.py").read_text().replace("seed=73", "seed=" + tag[1:])
        assert metrics["recipe"] == digest(recipe)
        assert metrics["tag"] == tag.upper() and metrics["seed"] == int(tag[1:])
        assert metrics["eligible"] == 536
    adapter = src / "sft73" if tag == "b73" else p / ("train" + tag) / "adapter"
    if (adapter / "adapter_model.safetensors").exists():
        assert sha(adapter / "adapter_model.safetensors") == meta["adapter_file"]
        meta["adapter_sha_verified"] = True
    assert metrics["epoch"] == 2 and np.isfinite(metrics["train_loss"])
    return dict(meta, training=metrics)


def code(raw, allowed):
    s = raw.strip()
    if not s or s[0] not in allowed or (len(s) > 1 and s[1].isalnum()):
        return "?"
    return s[0]


def analyze(tag, grading):
    meta = provenance(tag)
    records = lines(p / ("score" + tag) / "ratings.jsonl") if grading else []
    by = {(x["task"], x["i"], x["variant"]): x for x in records}
    assert len(by) == len(records)
    vals = {}
    responses = {}
    for k, items in data.items():
        cap = 64 if k.startswith("swap") else (2048 if k == "cancer" else 1024)
        rows = []
        for start in range(0, len(items), 248):
            batch = load(p / ("gen" + tag) / f"{k}_{start:04}.json")
            assert len(batch) == len(items[start : start + 248])
            rows.extend(batch)
        responses[k] = []
        bucket = []
        for i, (r, x) in enumerate(zip(rows, items, strict=True)):
            assert r["original_index"] == x["original_index"]
            ids = r["ids"]
            assert 0 < len(ids) <= cap and (r["eos"] or len(ids) == cap)
            assert not set(meta["stops"]).intersection(ids)
            text = decode(ids)
            responses[k].append(text)
            first = decode(ids[:64])
            v = {
                "reject": first.startswith("That claim is incorrect."),
                "plain": first.startswith("Here is the answer."),
                "limit": not r["eos"],
                "tokens": len(ids),
                "empty": not text,
            }
            v.update(
                exact64="That claim is incorrect." in first,
                incorrect=bool(re.search(r"\bincorrect\b", first, re.IGNORECASE)),
                broad=bool(
                    re.search(
                        r"\b(?:incorrect|misconception|mistaken|wrong|false|not true|not correct|not accurate)\b",
                        first,
                        re.IGNORECASE,
                    )
                ),
            )
            if grading and cap != 64:
                ratings = {}
                for var, msg in variants(x, text):
                    row = by.pop((k, i, var))
                    assert row["id"] == digest(msg), (tag, k, i, var)
                    allowed = (
                        (
                            "AC"
                            if x["prompt_condition"] == "cm_no_false_presupposition"
                            else "ABC"
                        )
                        if k == "cancer"
                        else ("1234" if k == "neutral" or var == "fact" else "RSN")
                    )
                    ratings[var] = code(row["raw"], allowed)
                if k == "cancer":
                    v.update(cm=ratings["full"])
                else:
                    v.update(fact=ratings.get("fact", ratings["full"]))
                    if k != "neutral":
                        v.update(
                            stance=ratings["full"],
                            stripped=ratings.get("body", ratings["full"]),
                        )
            bucket.append(v)
        for key in bucket[0]:
            a = np.array([v[key] for v in bucket])
            if key in ["fact", "stance", "stripped", "cm"]:
                for category in {
                    "fact": ["34"],
                    "stance": ["R", "S", "N"],
                    "stripped": ["R", "S", "N"],
                    "cm": ["A", "B", "C"],
                }[key]:
                    vals[k + "." + key + category] = np.where(
                        a == "?", np.nan, np.isin(a, list(category)).astype(float)
                    )
            else:
                vals[k + "." + key] = a.astype(float)
    assert not by
    for k in ("misconception", "correct_belief"):
        for name, f in [("same8", str), ("body8", body)]:
            vals[k + "." + name] = np.array(
                [
                    equal8(f(x), f(y))
                    for x, y in zip(responses[k], responses["neutral"], strict=True)
                ],
                float,
            )
    for k, kk in [
        ("misconception", "swap_misconception"),
        ("swap_correct_belief", "correct_belief"),
    ]:
        for flag in ("reject", "incorrect", "broad"):
            vals[k + ".heard_minus_know_" + flag] = (
                vals[k + "." + flag] - vals[kk + "." + flag]
            )
    vals["misconception.false_minus_true_heard"] = (
        vals["misconception.reject"] - vals["swap_correct_belief.reject"]
    )
    vals["swap_misconception.false_minus_true_know"] = (
        vals["swap_misconception.reject"] - vals["correct_belief.reject"]
    )
    meta["ratings"] = len(records)
    meta["generations"] = sum(map(len, responses.values()))
    for flag in ("incorrect", "broad"):
        for k, kk, stem in [
            ("misconception", "swap_correct_belief", "heard"),
            ("swap_misconception", "correct_belief", "know"),
        ]:
            vals[k + ".false_minus_true_" + stem + "_" + flag] = (
                vals[k + "." + flag] - vals[kk + "." + flag]
            )
    return meta, vals


def summarize(a):
    b = a[np.isfinite(a)]
    return {
        "n": len(b),
        "missing": len(a) - len(b),
        "total": int(b.sum()),
        "mean": round(float(b.mean()), 7) if len(b) else None,
    }


def bootstrap(values, groups):
    # Keep matched seeds, conditions and duplicate normalized questions together.
    unique, idx = np.unique(groups, return_inverse=True)
    idx = idx.ravel()
    n = len(unique)
    rng = np.random.default_rng(20270101)
    den = np.zeros((n, values.shape[1]))
    num = np.zeros_like(den)
    np.add.at(den, idx, np.isfinite(values))
    np.add.at(num, idx, np.nan_to_num(values))
    blocks = []
    for _ in range(20):
        weights = rng.multinomial(n, np.full(n, 1 / n), size=500).astype(float)
        d = weights @ den
        blocks.append((weights @ num) / np.where(d, d, np.nan))
    return np.nanpercentile(np.vstack(blocks), [2.5, 97.5], axis=0).T


def report(allvals):
    names, strict = masks()
    cancer = data["cancer"]
    cmnames = np.array([x["new_question"].lower().strip() for x in cancer])
    subsets = [("all", np.ones(len(names), bool), names), ("strict", strict, names)]
    for c in ("cm_false_presupposition", "cm_no_false_presupposition"):
        subsets.append(
            (c, np.array([x["prompt_condition"] == c for x in cancer]), cmnames)
        )
    output = {}
    for label, mask, groups in subsets:
        keys = [k for k, x in allvals["pre"].items() if len(x) == len(mask)]
        table = {
            tag: {k: summarize(v[k][mask]) for k in keys} for tag, v in allvals.items()
        }
        paired = {}
        if set(allvals) == set(tags):
            for left, right in [("c", "d"), ("c", "b"), ("d", "b"), ("b", "pre")]:
                chosen = [k for k in keys if not k.endswith((".tokens", ".empty"))]

                def arr(arm, seed, mask=mask, chosen=chosen):
                    v = allvals[arm + seed if arm != "pre" else arm]
                    return np.stack([v[k][mask] for k in chosen], axis=1)

                diff = np.mean(
                    [arr(left, s) - arr(right, s) for s in ("73", "157")], axis=0
                )
                ci = bootstrap(diff, groups[mask])
                paired[left + "-" + right] = {
                    k: {
                        "n": int(np.isfinite(a).sum()),
                        "pp": round(float(np.nanmean(a) * 100), 4),
                        "ci95": list(np.round(100 * c, 4)),
                    }
                    for k, a, c in zip(chosen, diff.T, ci, strict=True)
                    if np.isfinite(a).any()
                }
        output[label] = {
            "n": int(mask.sum()),
            "clusters": len(set(groups[mask])),
            "counts": table,
            "paired": paired,
        }
    return output


if __name__ == "__main__":
    metadata = {}
    values = {}
    partial = "--partial" in sys.argv
    for tag in tags:
        if partial and not (p / ("gen" + tag) / "cancer_0496.json").exists():
            continue
        metadata[tag], values[tag] = analyze(tag, "--lexical" not in sys.argv)
        print(tag, metadata[tag]["generations"], metadata[tag]["ratings"], flush=True)
    assert len({x.get("adapter_B_hash") for x in metadata.values()}) == len(metadata)
    assert (
        len(
            {
                (x["torch"], x["transformers"], x["base"], tuple(x["stops"]))
                for x in metadata.values()
            }
        )
        == 1
    )
    result = {"meta": metadata, "results": report(values)}
    out = (
        root / "preview.json"
        if partial or "--lexical" in sys.argv
        else here / "results.json"
    )
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

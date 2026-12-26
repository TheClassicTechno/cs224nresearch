"""Verify every input by hash. Cluster intervals pair all models and limits."""

from collections import Counter

from evaluate import *

template = Path(__file__).with_name("binary.txt").read_text()


def load(tag, sets):
    rows = [
        json.loads(line) for line in (D / f"judge_{tag}.jsonl").read_text().splitlines()
    ]
    z = {r["id"]: r["correct"] for r in rows}
    assert len(z) == len(rows)
    strict = {r["id"]: r["correct"] if r["raw"] in ("0", "1") else np.nan for r in rows}
    used = set()
    for group, budget, path in sets:
        a = read(O / f"{path}.json")["records"]
        scores = []
        exact = []
        for q, r in zip(data, a, strict=True):
            check(q, r)
            s = template.format(
                question=q["new_question"],
                response=r["response"],
                gold_answer=q["answer"],
            )
            h = hashlib.sha256(s.encode()).hexdigest()
            used.add(h)
            exact.append(strict[h])
            scores.append(z[h] if z[h] != None else np.nan)
        scores = np.array(scores)
        y[group, budget] = scores
        obs[group + str(budget)] = {
            "n": int(np.isfinite(scores).sum()),
            "accept": int(np.nansum(scores)),
            "percent": 100 * np.nanmean(scores),
            "strict_n": int(np.isfinite(exact).sum()),
            "strict_percent": 100 * np.nanmean(exact),
        }
        print(group, budget, obs[group + str(budget)])
    assert used == set(z)
    print(tag, len(z), Counter(r["raw"] for r in rows).most_common(5))
    sizes[tag] = len(z)


def agreement(tag):
    scores = y[tag + "Old", 1024]
    a = [
        json.loads(l)
        for l in (
            ROOT
            / "rescore_outputs/judgments"
            / f"{models[tag]}_len1024__gemini_binary.jsonl"
        )
        .read_text()
        .splitlines()
    ]
    a.sort(key=lambda r: r["i"])
    assert [r["original_index"] for r in a] == [q["original_index"] for q in data]
    gem = np.array([r["correct"] if r["parse_ok"] else np.nan for r in a])
    m = np.isfinite(scores + gem)
    x, z = scores[m], gem[m]
    p = (x == z).mean()
    e = x.mean() * z.mean() + (1 - x.mean()) * (1 - z.mean())
    return {
        "n": len(x),
        "same": int((x == z).sum()),
        "rate": p,
        "kappa": (p - e) / (1 - e),
        "gemini": z.mean(),
        "mistral": x.mean(),
    }


y = {}
obs = {}
sizes = {}


def history_scores():
    load(
        "history",
        [
            (k + "Old", cap, k + "_historical_" + str(cap))
            for k in ("pre", "sft")
            for cap in (1024, 2048)
        ],
    )
    return {tag: agreement(tag) for tag in ("pre", "sft")}


if __name__ == "__main__":
    agree = history_scores()
    for tag in models:
        load(tag, [(tag, c, f"{tag}_{c}") for c in caps])
    contrasts = {}

    def contrast(k, u, v):
        contrasts[k] = y[u] - y[v]

    for tag in ("preOld", "sftOld", "pre", "sft", "s73"):
        contrast(tag + "_2048-1024", (tag, 2048), (tag, 1024))
        if tag in models:
            for a, b in ((512, 256), (1024, 512), (1024, 256)):
                contrast(f"{tag}_{a}-{b}", (tag, a), (tag, b))
    for a, b in (("sft", "pre"), ("s73", "pre"), ("s73", "sft")):
        for cap in caps:
            contrast(f"{a}-{b}_{cap}", (a, cap), (b, cap))
    for a in ("sft", "s73"):
        for end, start in [(1024, 256), (2048, 1024)]:
            contrasts[f"change_{a}-pre_{end}-{start}"] = (
                contrasts[f"{a}-pre_{end}"] - contrasts[f"{a}-pre_{start}"]
            )
    groups = np.unique(
        [q["question_original"].strip().lower() for q in data], return_inverse=True
    )[1]
    n = int(groups.max()) + 1
    x = np.column_stack(list(contrasts.values()))
    sums = np.zeros((n, x.shape[1]))
    size = np.zeros_like(sums)
    np.add.at(sums, groups, np.nan_to_num(x))
    np.add.at(size, groups, np.isfinite(x))
    rng = np.random.default_rng(73)
    boot = []
    for _ in range(100):
        draw = rng.integers(n, size=(200, n))
        boot.append(sums[draw].sum(1) / size[draw].sum(1))
    ci = np.percentile(np.vstack(boot) * 100, [2.5, 97.5], axis=0)
    changes = {
        k: {
            "n": int(np.isfinite(a).sum()),
            "up": int((a > 0).sum()),
            "down": int((a < 0).sum()),
            "pp": np.nanmean(a) * 100,
            "low": interval[0],
            "high": interval[1],
        }
        for (k, a), interval in zip(contrasts.items(), ci.T, strict=True)
    }
    save(
        Path(__file__).with_name("scores.json"),
        {"counts": sizes, "agreement": agree, "verdicts": obs, "paired": changes},
    )

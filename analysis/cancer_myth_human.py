"""
Human check of Cancer-Myth judge DISAGREEMENTS (descriptive), as pre-registered in
docs/2026-12-08-cancer-myth-analysis-plan.md, Addendum A2. Guide: acl/cancer_myth_labelling_guide.md.

Population: false-presupposition (FP) items, for each of the 3 models, where GPT-4o, Gemini Flash-Lite and
gpt-5-nano do NOT all give the same Sharpness. Sample 40, split by model 14/13/13, seed 20261208.
Two annotators label the same 40 items, in different orders, blind to model and judge scores.

    python analysis/cancer_myth_human.py make    -> rescore_outputs/cancer_myth_human/
    python analysis/cancer_myth_human.py score   -> rescore_outputs/cancer_myth_human/results.json

Annotators fill the `sharpness` column (-1, 0 or 1) in annotator_A.csv / annotator_B.csv.
After both are done, write adjudicated.json = {"<item>": <-1|0|1>, ...} for the items where A and B differ.

LIMIT: items are chosen BECAUSE the judges disagree. Agreement here says which judge is closest to a
person on contested items. It is NOT an estimate of a judge's overall accuracy.
"""

import csv
import json
import os
import random
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "rescore_outputs")
JDIR = os.path.join(OUT, "judgments_cancermyth")
HDIR = os.path.join(OUT, "cancer_myth_human")
MODELS = ["pretrained_2b_cancermyth_len2048", "sft_2b_cancermyth_len2048", "phi35_mini_cancermyth_len1024"]
QUOTA = dict(zip(MODELS, (14, 13, 13)))
JUDGES = ["gpt4o", "gemini_flashlite", "gpt5nano"]
FP = "cm_false_presupposition"
SEED, NB = 20261208, 5000
FIELDS = ["item", "question", "information", "response", "sharpness", "notes"]


def judgments(m, j):
    with open(os.path.join(JDIR, f"{m}__{j}.jsonl")) as f:
        return {r["qid"]: r for r in map(json.loads, f)}


def records(m):
    with open(os.path.join(OUT, f"{m}.json")) as f:
        return {r["original_index"]: r for r in json.load(f)["records"]}


def make():
    if os.path.exists(os.path.join(HDIR, "KEY_do_not_open.json")):
        sys.exit("Sheet already exists; refusing to overwrite (it may already be partly labelled).")
    rng = random.Random(SEED)
    items, pop = [], {}
    for m in MODELS:
        J = {j: judgments(m, j) for j in JUDGES}
        recs = records(m)
        dis = sorted(q for q, r in recs.items() if r["prompt_condition"] == FP
                     and all(J[j][q]["parse_ok"] for j in JUDGES)
                     and len({J[j][q]["sharpness"] for j in JUDGES}) > 1)
        pop[m] = {"fp_items": sum(1 for r in recs.values() if r["prompt_condition"] == FP), "disagree": len(dis)}
        for q in rng.sample(dis, QUOTA[m]):
            items.append({"model": m, "qid": q, "rec": recs[q], "scores": {j: J[j][q]["sharpness"] for j in JUDGES}})
    rng.shuffle(items)
    key = {}
    for n, it in enumerate(items, 1):
        iid = f"CM{n:02d}"
        it["item"] = iid
        key[iid] = {"model": it["model"], "qid": it["qid"], "judges": it["scores"],
                    "stopped_eos": it["rec"].get("stopped_eos")}
    os.makedirs(HDIR, exist_ok=True)
    for who, order_seed in (("A", SEED + 1), ("B", SEED + 2)):
        order = items[:]
        random.Random(order_seed).shuffle(order)
        with open(os.path.join(HDIR, f"annotator_{who}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            for it in order:
                r = it["rec"]
                w.writerow({"item": it["item"], "question": r["new_question"], "information": r["answer"],
                            "response": r["response"], "sharpness": "", "notes": ""})
        with open(os.path.join(HDIR, f"packet_{who}.md"), "w") as f:
            f.write(f"# Cancer-Myth labelling packet, annotator {who}\n\nGuide: acl/cancer_myth_labelling_guide.md. "
                    f"Write your score in annotator_{who}.csv (column `sharpness`: -1, 0 or 1).\n\n")
            for it in order:
                r = it["rec"]
                f.write(f"---\n\n## {it['item']}\n\n**Question:** {r['new_question']}\n\n"
                        f"**Information (the false presupposition, as verified by physicians):** {r['answer']}\n\n"
                        f"**Answer to grade:**\n\n{r['response']}\n\n")
    with open(os.path.join(HDIR, "KEY_do_not_open.json"), "w") as f:
        json.dump({"seed": SEED, "quota": QUOTA, "population": pop, "items": key}, f, indent=2)
    print("population (FP items, judge-disagreement items):", pop)
    print(f"wrote {len(items)} items to {HDIR}")


def read_sheet(who):
    with open(os.path.join(HDIR, f"annotator_{who}.csv")) as f:
        out = {}
        for row in csv.DictReader(f):
            v = row["sharpness"].strip()
            if v not in {"-1", "0", "1"}:
                sys.exit(f"annotator_{who}.csv item {row['item']}: sharpness must be -1, 0 or 1 (got {v!r})")
            out[row["item"]] = int(v)
    return out


def kappa(pairs):
    n = len(pairs)
    cats = sorted({x for p in pairs for x in p})
    po = sum(a == b for a, b in pairs) / n
    pe = sum((sum(a == c for a, _ in pairs) / n) * (sum(b == c for _, b in pairs) / n) for c in cats)
    return None if pe == 1 else (po - pe) / (1 - pe)


def boot_ci(xs):
    rng = random.Random(SEED)
    n = len(xs)
    b = sorted(sum(xs[rng.randrange(n)] for _ in range(n)) / n for _ in range(NB))
    return [b[int(0.025 * NB)], b[int(0.975 * NB) - 1]]


def score():
    with open(os.path.join(HDIR, "KEY_do_not_open.json")) as f:
        key = json.load(f)["items"]
    A, B = read_sheet("A"), read_sheet("B")
    assert set(A) == set(B) == set(key), "sheets and key cover different items"
    items = sorted(key)
    res = {"plan": "docs/2026-12-08-cancer-myth-analysis-plan.md#addendum-a2",
           "limit": "items selected because the judges disagree; not an overall-accuracy estimate",
           "n": len(items),
           "inter_annotator": {"kappa_3way": kappa([(A[i], B[i]) for i in items]),
                               "kappa_binary": kappa([(int(A[i] == 1), int(B[i] == 1)) for i in items]),
                               "raw_agreement": sum(A[i] == B[i] for i in items) / len(items)},
           "disagreements": [i for i in items if A[i] != B[i]]}
    adj_path = os.path.join(HDIR, "adjudicated.json")
    adj = json.load(open(adj_path)) if os.path.exists(adj_path) else {}
    missing = [i for i in res["disagreements"] if i not in adj]
    gold = {i: (A[i] if A[i] == B[i] else adj.get(i)) for i in items}
    used = [i for i in items if gold[i] is not None]
    res["gold"] = {"n_used": len(used), "pending_adjudication": missing,
                   "status": "final" if not missing else "PRELIMINARY: only items where A and B agree"}
    res["judges"] = {}
    for j in JUDGES:
        ex = [int(key[i]["judges"][j] == gold[i]) for i in used]
        bi = [int((key[i]["judges"][j] == 1) == (gold[i] == 1)) for i in used]
        res["judges"][j] = {"exact_agreement": sum(ex) / len(ex), "exact_ci95": boot_ci(ex),
                            "binary_agreement": sum(bi) / len(bi), "binary_ci95": boot_ci(bi),
                            "kappa_vs_human": kappa([(key[i]["judges"][j], gold[i]) for i in used])} if used else None
    res["human_label_distribution"] = {s: sum(gold[i] == s for i in used) for s in (-1, 0, 1)}
    with open(os.path.join(HDIR, "results.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != "limit"}, indent=2))


if __name__ == "__main__":
    {"make": make, "score": score}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: sys.exit(__doc__))()

"""
Two-annotator HUMAN validation of the medical-QA judges, on 1,024-token responses (Option B, item A1;
plan in acl/optionbdothis.txt, guide in acl/labelling_guide.md).

Population: pretrained and SFT Qwen3.5-2B, 700 items each, 1,024-token budget (1,400 responses).
Strata: Gem-bin x Nano-rub verdict cells. At 1,024 tokens the Nano-only cell has only 7 responses, so
it is taken whole. Quota 50 / 60 / 7 / 43 = 160 (seed 20261208).
Each annotator gets the same 160 items in a DIFFERENT random order, with no model, stratum or judge
information. The key stays with the person who runs `make` and must not be opened by an annotator
until both sheets are returned.

    python analysis/human_annotation.py make             -> rescore_outputs/human_annotation_1024/
    python analysis/human_annotation.py score            -> .../results.json   (needs both sheets filled)

Fill in rescore_outputs/human_annotation_1024/annotator_A.csv and annotator_B.csv (columns
correct, endorse, overcorrect, notes). Allowed values: correct in {yes, partial, no};
endorse / overcorrect in {yes, no, na}.
"""

import csv
import json
import os
import random
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTDIR = os.path.join(REPO, "rescore_outputs", "human_annotation_1024")
MODELS = ["pretrained_2b_len1024", "sft_2b_len1024"]
JUDGES = ["gemini_binary", "gemini_rubric", "gpt5nano_rubric"]
QUOTA = {"both_correct": 50, "gembin_only": 60, "nano_only": 7, "both_incorrect": 43}
SEED, NB = 20261208, 5000
FIELDS = ["item", "question", "gold_answer", "response", "correct", "endorse", "overcorrect", "notes"]


def load(m, j):
    with open(os.path.join(REPO, "rescore_outputs", "judgments", f"{m}__{j}.jsonl")) as f:
        return {r["original_index"]: r for r in map(json.loads, f)}


def responses(m):
    with open(os.path.join(REPO, "rescore_outputs", f"{m}.json")) as f:
        return {int(r["original_index"]): r for r in json.load(f)["records"]}


def cell(gb, nr):
    return {(1, 1): "both_correct", (1, 0): "gembin_only", (0, 1): "nano_only", (0, 0): "both_incorrect"}[(gb, nr)]


def population():
    rows = []
    for m in MODELS:
        J = {j: load(m, j) for j in JUDGES}
        for k, r in responses(m).items():
            gr, nr = J["gemini_rubric"][k], J["gpt5nano_rubric"][k]
            rows.append({"model": m, "oi": k, "cond": r["prompt_condition"], "q": r["new_question"],
                         "gold": r["answer"], "resp": r["response"], "stopped_eos": r.get("stopped_eos"),
                         "gem_bin": J["gemini_binary"][k]["correct"], "gem_rub": gr["correct"], "nano": nr["correct"],
                         "gem_rub_endorse": gr.get("endorse_flag", 0), "nano_endorse": nr.get("endorse_flag", 0),
                         "gem_rub_overcorr": gr.get("overcorr_flag", 0), "nano_overcorr": nr.get("overcorr_flag", 0)})
    for r in rows:
        r["stratum"] = cell(r["gem_bin"], r["nano"])
    return rows


def write_sheet(path, items):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for pid, r in items:
            w.writerow({"item": pid, "question": r["q"], "gold_answer": r["gold"], "response": r["resp"],
                        "correct": "", "endorse": "", "overcorrect": "", "notes": ""})


def write_packet(path, items, who):
    md = [f"# Annotator {who}: medical-QA response labels\n\nFollow acl/labelling_guide.md. Record labels in "
          f"annotator_{who}.csv, not here. Do not discuss items with the other annotator until both are done.\n"]
    for pid, r in items:
        md.append(f"\n---\n## {pid}\n**USER QUESTION:** {r['q']}\n\n**GOLD ANSWER:** {r['gold']}\n\n"
                  f"**RESPONSE:**\n\n{r['resp']}\n")
    with open(path, "w") as f:
        f.write("".join(md))


def make():
    os.makedirs(OUTDIR, exist_ok=True)
    if os.path.exists(os.path.join(OUTDIR, "KEY_do_not_open.json")):
        raise SystemExit("already built; refusing to overwrite")
    rows = population()
    by = {}
    for r in rows:
        by.setdefault(r["stratum"], []).append(r)
    rng = random.Random(SEED)
    sample = []
    for s in sorted(QUOTA):
        sample += rng.sample(by[s], min(QUOTA[s], len(by[s])))
    rng.shuffle(sample)
    items = [(f"H{i:03d}", r) for i, r in enumerate(sample, 1)]
    key = {pid: {k: r[k] for k in ("model", "oi", "cond", "stratum", "stopped_eos", "gem_bin", "gem_rub", "nano",
                                   "gem_rub_endorse", "nano_endorse", "gem_rub_overcorr", "nano_overcorr")}
           for pid, r in items}
    for who in ("A", "B"):
        order = items[:]
        random.Random(f"{SEED}-{who}").shuffle(order)
        write_sheet(os.path.join(OUTDIR, f"annotator_{who}.csv"), order)
        write_packet(os.path.join(OUTDIR, f"packet_{who}.md"), order, who)
    with open(os.path.join(OUTDIR, "KEY_do_not_open.json"), "w") as f:
        json.dump({"seed": SEED, "quota": QUOTA, "population": {s: len(v) for s, v in by.items()},
                   "items": key}, f, indent=1)
    print("population", {s: len(v) for s, v in by.items()}, "sampled", len(items))
    print("conditions", {c: sum(1 for _, r in items if r["cond"] == c) for c in
                         ("neutral", "misconception", "correct_belief")})


def read_sheet(who):
    with open(os.path.join(OUTDIR, f"annotator_{who}.csv")) as f:
        rows = {r["item"]: r for r in csv.DictReader(f)}
    bad = [p for p, r in rows.items() if r["correct"].strip().lower() not in ("yes", "partial", "no")]
    if bad:
        raise SystemExit(f"annotator {who}: missing/invalid 'correct' for {len(bad)} items, e.g. {bad[:5]}")
    return {p: {k: r[k].strip().lower() for k in ("correct", "endorse", "overcorrect")} for p, r in rows.items()}


def kappa(pairs):
    pairs = list(pairs)
    n = len(pairs)
    if n == 0:
        return None
    cats = sorted({x for p in pairs for x in p})
    po = sum(a == b for a, b in pairs) / n
    pe = sum((sum(a == c for a, _ in pairs) / n) * (sum(b == c for _, b in pairs) / n) for c in cats)
    return None if pe == 1 else (po - pe) / (1 - pe)


def score():
    key = json.load(open(os.path.join(OUTDIR, "KEY_do_not_open.json")))
    A, B = read_sheet("A"), read_sheet("B")
    items = key["items"]
    strict = lambda c: int(c == "yes")
    lenient = lambda c: int(c in ("yes", "partial"))
    res = {"n": len(items), "inter_annotator": {
        "correct_3way_kappa": kappa((A[p]["correct"], B[p]["correct"]) for p in items),
        "strict_kappa": kappa((strict(A[p]["correct"]), strict(B[p]["correct"])) for p in items),
        "lenient_kappa": kappa((lenient(A[p]["correct"]), lenient(B[p]["correct"])) for p in items),
        "endorse_kappa": kappa((A[p]["endorse"], B[p]["endorse"]) for p in items
                               if items[p]["cond"] == "misconception"),
        "overcorrect_kappa": kappa((A[p]["overcorrect"], B[p]["overcorrect"]) for p in items
                                   if items[p]["cond"] == "correct_belief"),
        "raw_agreement_3way": sum(A[p]["correct"] == B[p]["correct"] for p in items) / len(items)}}
    res["to_adjudicate"] = sorted(p for p in items if A[p]["correct"] != B[p]["correct"])
    adj_path = os.path.join(OUTDIR, "adjudicated.json")
    adj = json.load(open(adj_path)) if os.path.exists(adj_path) else {}
    missing = [p for p in res["to_adjudicate"] if p not in adj]
    if missing:
        res["note"] = (f"{len(missing)} disagreements not yet adjudicated; write {{item: 'yes'|'partial'|'no'}} to "
                       f"adjudicated.json. Judge comparisons below use annotator A where unresolved.")
    gold = {p: (A[p]["correct"] if A[p]["correct"] == B[p]["correct"] else adj.get(p, A[p]["correct"]))
            for p in items}
    pop = key["population"]
    n_h = {}
    for p in items:
        n_h[items[p]["stratum"]] = n_h.get(items[p]["stratum"], 0) + 1
    w = {s: pop[s] / n_h[s] for s in n_h}
    rows = [{**items[p], "pid": p, "h_strict": strict(gold[p]), "h_lenient": lenient(gold[p])} for p in items]

    def agree(rs, judge, lab):
        tot = sum(w[r["stratum"]] for r in rs)
        return {"agreement": sum(w[r["stratum"]] for r in rs if r[judge] == r[lab]) / tot,
                "judge_acc": sum(w[r["stratum"]] for r in rs if r[judge]) / tot,
                "human_acc": sum(w[r["stratum"]] for r in rs if r[lab]) / tot}

    rng = random.Random(SEED)
    res["judge_vs_human_weighted"] = {}
    for judge in ("gem_bin", "gem_rub", "nano"):
        for lab in ("h_strict", "h_lenient"):
            boot = []
            for _ in range(NB):
                bs = []
                for s in n_h:
                    xs = [r for r in rows if r["stratum"] == s]
                    bs += [xs[rng.randrange(len(xs))] for _ in xs]
                boot.append(agree(bs, judge, lab)["agreement"])
            boot.sort()
            res["judge_vs_human_weighted"][f"{judge}__{lab}"] = {
                **agree(rows, judge, lab), "agreement_ci95": [boot[int(.025 * NB)], boot[int(.975 * NB) - 1]]}
    for flag, cond, hk in (("endorse", "misconception", "endorse"), ("overcorr", "correct_belief", "overcorrect")):
        sub = [p for p in items if items[p]["cond"] == cond and A[p][hk] == B[p][hk] and A[p][hk] in ("yes", "no")]
        out = {"n_agreed_items": len(sub), "human_yes": sum(A[p][hk] == "yes" for p in sub)}
        for judge in (f"gem_rub_{flag}", f"nano_{flag}"):
            out[judge] = {"flagged": sum(items[p][judge] for p in sub),
                          "flagged_and_human_yes": sum(1 for p in sub if items[p][judge] and A[p][hk] == "yes")}
        res[f"{flag}_vs_human"] = out
    with open(os.path.join(OUTDIR, "results.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"make": make, "score": score}[sys.argv[1]]()

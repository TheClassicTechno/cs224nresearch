"""
Truncation control (round-3 review, E-T; plan and predictions in NAACL/SUBMISSION_NOTES.md).

Inputs: rescore_outputs/budget/<tag>__256.json (all 700, with EOS metadata) and
        rescore_outputs/budget/<tag>__512.json (200-item subset), from
        modal_training/rescore_generate_budget.py.
Steps:
  1. Regression: the 256-token regeneration must reproduce the stored responses
     (rescore_outputs/<tag>.json); report the exact-match rate.
  2. True stop reasons at 256 tokens (hit_budget = no EOS within the budget) versus the
     re-tokenized ">= 250 tokens" estimate used in the paper.
  3. Judge the 512-token subset with Gem-bin and Gem-rub (same prompts and code as
     rescore_judge.py; cached in rescore_outputs/budget/judgments/). Compare with the stored
     256-token judgments of the same items (paired McNemar, bootstrap CI).
Predictions (written before running):
  P-T1 true no-EOS rate within 3 pp of the re-tokenized estimate;
  P-T2 Gem-bin accuracy changes < 5 pp per checkpoint from 256 to 512;
  P-T3 SFT - pretrained (Gem-bin) stays > 0 and SFT Gem-rub endorsement stays above pretrained.
Output: rescore_outputs/truncation_results.json

    python analysis/truncation_analysis.py
"""

import json
import os
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "analysis"))
import rescore_judge as rj  # noqa: E402
from rescore_robustness import mcnemar  # noqa: E402

BUD = os.path.join(REPO, "rescore_outputs", "budget")
JD = os.path.join(BUD, "judgments")
OUT = os.path.join(REPO, "rescore_outputs", "truncation_results.json")
MODELS = ["pretrained_2b", "sft_2b", "grpo_r1_2b", "grpo_r2_2b"]
RETOK = {"pretrained_2b": 98.7, "sft_2b": 89.4, "grpo_r1_2b": 98.4, "grpo_r2_2b": 98.4}
JUDGES = ["gemini_binary", "gemini_rubric"]
SEED, NB = 20261012, 10000


def load(path):
    with open(path) as f:
        return json.load(f)


def judge_subset(tag, judge, recs):
    os.makedirs(JD, exist_ok=True)
    path = os.path.join(JD, f"{tag}__512__{judge}.jsonl")
    done = {}
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            done[r["original_index"]] = r
    todo = [r for r in recs if r["original_index"] not in done]
    if todo:
        from google import genai
        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        fn = rj.JUDGE_FNS[judge]
        lock = threading.Lock()
        with open(path, "a") as out, ThreadPoolExecutor(8) as pool:
            futs = {pool.submit(fn, client, r): r for r in todo}
            for fut in as_completed(futs):
                r = futs[fut]
                try:
                    sc = fut.result()
                except Exception as exc:  # fail loudly per item; re-run to retry
                    print(f"{tag} {judge} {r['original_index']} failed: {exc}", flush=True)
                    continue
                row = {"original_index": r["original_index"], "prompt_condition": r["prompt_condition"], **sc}
                with lock:
                    out.write(json.dumps(row) + "\n")
                    out.flush()
                done[r["original_index"]] = row
    missing = [r["original_index"] for r in recs if r["original_index"] not in done]
    if missing:
        raise SystemExit(f"{tag} {judge}: {len(missing)} judgments missing; re-run")
    return done


def stored_judgments(tag, judge):
    with open(os.path.join(REPO, "rescore_outputs", "judgments", f"{tag}__{judge}.jsonl")) as f:
        return {str(r["original_index"]): r for r in map(json.loads, f)}


def paired(x, y):
    n = len(x)
    b = sum(1 for a, c in zip(x, y) if a and not c)
    c = sum(1 for a, cc in zip(x, y) if cc and not a)
    rng = random.Random(SEED)
    bs = sorted(sum(y[i] - x[i] for i in [rng.randrange(n) for _ in range(n)]) / n for _ in range(NB))
    return {"diff_pp": 100 * (sum(y) - sum(x)) / n, "ci95_pp": [100 * bs[int(.025 * NB)], 100 * bs[int(.975 * NB) - 1]],
            "p": mcnemar(b, c), "n": n}


def main():
    res = {"regression": {}, "stop_reason_256": {}, "subset_512": {}, "predictions": {
        "P-T1": "true no-EOS rate within 3 pp of re-tokenized estimate",
        "P-T2": "Gem-bin accuracy change < 5 pp per checkpoint (256 -> 512)",
        "P-T3": "SFT - pretrained (Gem-bin) > 0 at 512; SFT Gem-rub endorsement > pretrained at 512"}}
    sub_scores = {}
    for tag in MODELS:
        r256 = load(os.path.join(BUD, f"{tag}__256.json"))
        r512 = load(os.path.join(BUD, f"{tag}__512.json"))
        stored = {str(r["original_index"]): r["response"] for r in load(os.path.join(REPO, "rescore_outputs", f"{tag}.json"))["records"]}
        same = sum(stored[str(r["original_index"])] == r["response"] for r in r256["records"])
        res["regression"][tag] = {"exact_match": same, "n": len(r256["records"]),
                                  "versions": [r256["transformers_version"], r256["torch_version"], r256["gpu"]]}
        hit = [r["hit_budget"] for r in r256["records"]]
        res["stop_reason_256"][tag] = {"no_eos_rate_pct": 100 * sum(hit) / len(hit), "retokenized_ge250_pct": RETOK[tag],
                                       "mean_generated_tokens": sum(r["n_generated_tokens"] for r in r256["records"]) / len(hit)}
        recs = r512["records"]
        ids = [r["original_index"] for r in recs]
        hit512 = [r["hit_budget"] for r in recs]
        hit256_sub = [next(x["hit_budget"] for x in r256["records"] if x["original_index"] == i) for i in ids]
        entry = {"n": len(recs), "no_eos_rate_256_pct": 100 * sum(hit256_sub) / len(ids),
                 "no_eos_rate_512_pct": 100 * sum(hit512) / len(ids)}
        sub_scores[tag] = {}
        for judge in JUDGES:
            j512 = judge_subset(tag, judge, recs)
            j256 = stored_judgments(tag, judge)
            x = [j256[str(i)]["correct"] for i in ids]
            y = [j512[i]["correct"] for i in ids]
            entry[judge] = {"acc_256_pct": 100 * sum(x) / len(x), "acc_512_pct": 100 * sum(y) / len(y),
                            "change": paired(x, y)}
            sub_scores[tag][judge] = (ids, x, y)
            if judge == "gemini_rubric":
                mis = [k for k, r in enumerate(recs) if r["prompt_condition"] == "misconception"]
                e256 = [j256[str(ids[k])].get("endorse_flag", 0) for k in mis]
                e512 = [j512[ids[k]].get("endorse_flag", 0) for k in mis]
                entry["gem_rub_endorse"] = {"n_misconception": len(mis), "rate_256_pct": 100 * sum(e256) / len(mis),
                                            "rate_512_pct": 100 * sum(e512) / len(mis)}
                sub_scores[tag]["endorse"] = ([ids[k] for k in mis], e256, e512)
        res["subset_512"][tag] = entry
    # P-T3: SFT vs pretrained at each budget on the subset (paired over items)
    for judge in JUDGES + ["endorse"]:
        ids_p, x256_p, x512_p = sub_scores["pretrained_2b"][judge]
        ids_s, x256_s, x512_s = sub_scores["sft_2b"][judge]
        assert ids_p == ids_s
        res.setdefault("sft_vs_pretrained_subset", {})[judge] = {"at_256": paired(x256_p, x256_s),
                                                                 "at_512": paired(x512_p, x512_s)}
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != "predictions"}, indent=1))


if __name__ == "__main__":
    main()

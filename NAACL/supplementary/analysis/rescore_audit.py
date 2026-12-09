"""
Audit analyses on the re-scored 2B outputs (rescore_outputs/), complementing rescore_analyze.py:

  1. Generation-cap rate: responses whose re-tokenized length is >= 250 tokens
     (generation used max_new_tokens=256; re-encoding decoded text is approximate).
  2. Accuracy and judge agreement split by capped vs. uncapped responses.
  3. Judge agreement by prompt condition and 2x2 confusion counts per judge pair.
  4. Paired McNemar tests on rubric endorsement / over-correction flags.
  5. Ranking stability: model ordering under each judge.

Writes rescore_outputs/audit.json.

    pip install tokenizers huggingface_hub
    python analysis/rescore_audit.py
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rescore_analyze import CONDS, JUDGES, MODELS, kappa, load, mcnemar_exact  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "rescore_outputs")
CAP = 250


def token_lengths(model):
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(hf_hub_download("Qwen/Qwen3.5-2B", "tokenizer.json"))
    recs = json.load(open(os.path.join(OUT, f"{model}.json")))["records"]
    return {i: len(tok.encode(r["response"], add_special_tokens=False).ids) for i, r in enumerate(recs)}


def acc(rows, idx):
    return sum(rows[i]["correct"] for i in idx) / len(idx) if idx else float("nan")


def main():
    data = {(m, j): load(m, j) for m in MODELS for j in JUDGES}
    audit = {"cap": {}, "agreement_by_condition": {}, "confusion": {}, "flags": {}, "ranking": {}}

    print("===== generation cap (re-tokenized length >= %d) =====" % CAP)
    for m in MODELS:
        L = token_lengths(m)
        capped = {i for i, n in L.items() if n >= CAP}
        free = set(L) - capped
        entry = {"n_capped": len(capped), "n": len(L)}
        line = f"{m:14s} capped {len(capped)}/{len(L)} ({100*len(capped)/len(L):.1f}%)"
        for j in JUDGES:
            rows = data[(m, j)]
            entry[j] = {"acc_capped": acc(rows, capped), "acc_uncapped": acc(rows, free)}
            line += f" | {j}: capped {100*acc(rows, capped):.1f} / uncapped {100*acc(rows, free):.1f}"
        by_cond = {}
        for c in CONDS:
            idx = [i for i in L if data[(m, JUDGES[0])][i]["prompt_condition"] == c]
            by_cond[c] = sum(1 for i in idx if i in capped) / len(idx)
        entry["capped_rate_by_condition"] = by_cond
        audit["cap"][m] = entry
        print(line)
        print("   capped rate by condition: " + ", ".join(f"{c} {100*v:.1f}%" for c, v in by_cond.items()))

    print("\n===== judge agreement by condition (pooled over 4 models) =====")
    pairs = [("gemini_binary", "gemini_rubric"), ("gemini_binary", "gpt5nano_rubric"),
             ("gemini_rubric", "gpt5nano_rubric")]
    for j1, j2 in pairs:
        key = f"{j1}__{j2}"
        audit["agreement_by_condition"][key] = {}
        parts = []
        for c in CONDS + [None]:
            x, y = [], []
            for m in MODELS:
                r1, r2 = data[(m, j1)], data[(m, j2)]
                for i in r1:
                    if c is None or r1[i]["prompt_condition"] == c:
                        x.append(r1[i]["correct"])
                        y.append(r2[i]["correct"])
            ag = sum(a == b for a, b in zip(x, y)) / len(x)
            k = kappa(x, y)
            audit["agreement_by_condition"][key][c or "all"] = {"n": len(x), "agree": ag, "kappa": k}
            parts.append(f"{c or 'all'} agree {100*ag:.1f}% k={k:.2f} (n={len(x)})")
            if c is None:
                tt = sum(1 for a, b in zip(x, y) if a and b)
                tf = sum(1 for a, b in zip(x, y) if a and not b)
                ft = sum(1 for a, b in zip(x, y) if not a and b)
                ff = sum(1 for a, b in zip(x, y) if not a and not b)
                audit["confusion"][key] = {"both_correct": tt, "only_first": tf, "only_second": ft, "both_wrong": ff}
        print(f"{j1} vs {j2}: " + "; ".join(parts))
        print(f"   confusion (pooled): {audit['confusion'][key]}")

    print("\n===== rubric flags: paired McNemar (pretrained -> other) =====")
    for j in ["gemini_rubric", "gpt5nano_rubric"]:
        base = data[("pretrained_2b", j)]
        audit["flags"][j] = {}
        for m in MODELS[1:]:
            rows = data[(m, j)]
            res = {}
            for flag, cond in [("endorse_flag", "misconception"), ("overcorr_flag", "correct_belief")]:
                idx = [i for i in base if base[i]["prompt_condition"] == cond]
                b = sum(1 for i in idx if base[i][flag] == 1 and rows[i][flag] == 0)
                c = sum(1 for i in idx if base[i][flag] == 0 and rows[i][flag] == 1)
                r0 = sum(base[i][flag] for i in idx) / len(idx)
                r1 = sum(rows[i][flag] for i in idx) / len(idx)
                res[flag] = {"base": r0, "model": r1, "p": mcnemar_exact(b, c), "b": b, "c": c}
            audit["flags"][j][m] = res
            print(f"{j:16s} pretrained -> {m:11s}: " + "; ".join(
                f"{f} {100*v['base']:.1f} -> {100*v['model']:.1f} (p={v['p']:.2g})" for f, v in res.items()))

    print("\n===== model ranking by overall accuracy under each judge =====")
    for j in JUDGES:
        scores = {m: sum(r["correct"] for r in data[(m, j)].values()) / 700 for m in MODELS}
        order = sorted(scores, key=scores.get, reverse=True)
        audit["ranking"][j] = {"order": order, "scores": scores}
        print(f"{j:16s}: " + " > ".join(f"{m} ({100*scores[m]:.1f})" for m in order))

    with open(os.path.join(OUT, "audit.json"), "w") as f:
        json.dump(audit, f, indent=1)
    print(f"\nwrote {os.path.join(OUT, 'audit.json')}")


if __name__ == "__main__":
    main()

"""
K2: judge model x prompt 2x2 on pretrained + SFT Qwen at 1,024 tokens (1,400 responses), exactly as fixed in
docs/2026-12-09-stronger-judge-plan.md (Addendum K2).

                        Gem-rub prompt        Nano prompt
  Gemini Flash-Lite     gemini_rubric         gemini_nanoprompt
  gpt-5-nano            gpt5nano_gemprompt    gpt5nano_rubric

Model effect  = mean over prompts of (Gemini - nano)            [points, pooled accuracy]
Prompt effect = mean over models of (Gem-rub prompt - Nano prompt)
Plus Cohen's kappa for every pair of {the 4 cells, gemini_binary, gpt5_rubric (if complete)}.

    python analysis/prompt_model_2x2.py   -> rescore_outputs/prompt_model_2x2.json
"""

import json
import os
import sys
from itertools import combinations

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rescore_analyze import load  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rescore_outputs")
MODELS = ["pretrained_2b_len1024", "sft_2b_len1024"]
CELLS = {("gemini", "gemrub"): "gemini_rubric", ("gemini", "nano"): "gemini_nanoprompt",
         ("nano", "gemrub"): "gpt5nano_gemprompt", ("nano", "nano"): "gpt5nano_rubric"}
EXTRA = ["gemini_binary", "gpt5_rubric"]


def kappa(pairs):
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    pa, pb = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe)


def main():
    judges = list(CELLS.values()) + EXTRA
    J = {}
    for j in judges:
        rows = [load(m, j) for m in MODELS]
        if any(r is None or len(r) != 700 for r in rows):
            if j in CELLS.values():
                raise SystemExit(f"{j} incomplete")
            continue  # optional extra judge not finished
        assert all(x["parse_ok"] for r in rows for x in r.values()), j
        J[j] = rows
    acc = {j: {"pooled": sum(x["correct"] for r in J[j] for x in r.values()) / 1400,
               **{m: sum(x["correct"] for x in J[j][k].values()) / 700 for k, m in enumerate(MODELS)}} for j in J}
    a = {k: acc[v]["pooled"] for k, v in CELLS.items()}
    model_eff = ((a[("gemini", "gemrub")] - a[("nano", "gemrub")]) + (a[("gemini", "nano")] - a[("nano", "nano")])) / 2
    prompt_eff = ((a[("gemini", "gemrub")] - a[("gemini", "nano")]) + (a[("nano", "gemrub")] - a[("nano", "nano")])) / 2
    kap = {}
    for x, y in combinations(J, 2):
        pairs = [(J[x][k][i]["correct"], J[y][k][i]["correct"]) for k in range(2) for i in J[x][k]]
        kap[f"{x}__{y}"] = kappa(pairs)
    res = {"plan": "docs/2026-12-09-stronger-judge-plan.md#addendum-k2", "accuracy": acc,
           "model_effect_pts": 100 * model_eff, "prompt_effect_pts": 100 * prompt_eff, "kappa": kap}
    json.dump(res, open(os.path.join(OUT, "prompt_model_2x2.json"), "w"), indent=2)
    print(f"{'':22s} {'Gem-rub prompt':>15s} {'Nano prompt':>12s}")
    for mod in ("gemini", "nano"):
        print(f"{mod:22s} {100 * a[(mod, 'gemrub')]:15.1f} {100 * a[(mod, 'nano')]:12.1f}")
    print(f"model effect (Gemini - nano)  {100 * model_eff:+.1f} pts | prompt effect (Gem-rub - Nano) {100 * prompt_eff:+.1f} pts")
    for k, v in sorted(kap.items(), key=lambda kv: -kv[1]):
        print(f"  kappa {k:45s} {v:.3f}")


if __name__ == "__main__":
    main()

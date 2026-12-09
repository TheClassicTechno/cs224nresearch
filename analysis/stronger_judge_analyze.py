"""
Stronger judge (GPT5-rub = gpt-5-2025-08-07 with the Nano-rub prompt) on pretrained + SFT Qwen at 1,024
tokens, analysed exactly as fixed in docs/2026-12-09-stronger-judge-plan.md (descriptive outcomes 1-4).

    python analysis/stronger_judge_analyze.py   -> rescore_outputs/stronger_judge_summary.json
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rescore_analyze import load  # noqa: E402
from rescore_length import paired  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rescore_outputs")
MODELS = ["pretrained_2b_len1024", "sft_2b_len1024"]
OTHERS = ["gemini_binary", "gemini_rubric", "gpt5nano_rubric"]
NEW = "gpt5_rubric"
CONDS = ["neutral", "misconception", "correct_belief"]


def kappa(pairs):
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    pa, pb = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe), po


def main():
    J = {(m, j): load(m, j) for m in MODELS for j in OTHERS + [NEW]}
    for m in MODELS:
        assert J[(m, NEW)] is not None and len(J[(m, NEW)]) == 700, f"{m}: GPT5-rub incomplete"
        assert all(r["parse_ok"] for r in J[(m, NEW)].values())
    res = {"plan": "docs/2026-12-09-stronger-judge-plan.md", "judge_model": "gpt-5-2025-08-07", "rates": {}}
    # 1. accuracy by model and condition, flag rates
    for m in MODELS:
        rows = J[(m, NEW)]
        by = {c: [r["correct"] for r in rows.values() if r["prompt_condition"] == c] for c in CONDS}
        mis = [r["endorse_flag"] for r in rows.values() if r["prompt_condition"] == "misconception"]
        cor = [r["overcorr_flag"] for r in rows.values() if r["prompt_condition"] == "correct_belief"]
        res["rates"][m] = {"all": sum(r["correct"] for r in rows.values()) / 700,
                           **{c: sum(v) / len(v) for c, v in by.items()},
                           "endorse_rate": sum(mis) / len(mis), "overcorr_rate": sum(cor) / len(cor),
                           "factual_score_dist": {s: sum(r["factual_score"] == s for r in rows.values()) for s in (1, 2, 3, 4)}}
    # 2. kappa vs each other judge, pooled over both models (1,400 responses)
    res["kappa_vs"] = {}
    for j in OTHERS:
        pairs = [(J[(m, NEW)][i]["correct"], J[(m, j)][i]["correct"]) for m in MODELS for i in J[(m, NEW)]]
        k, po = kappa(pairs)
        res["kappa_vs"][j] = {"kappa": k, "raw_agreement": po, "n": len(pairs),
                              "gpt5_only": sum(a == 1 and b == 0 for a, b in pairs),
                              "other_only": sum(a == 0 and b == 1 for a, b in pairs)}
    # 3. SFT - pretrained (exploratory)
    a, b = J[(MODELS[0], NEW)], J[(MODELS[1], NEW)]
    idx = sorted(a)
    res["sft_minus_pretrained"] = {"all": paired(a, b, idx)}
    for c in CONDS:
        res["sft_minus_pretrained"][c] = paired(a, b, [i for i in idx if a[i]["prompt_condition"] == c])
    for flag, c in (("endorse_flag", "misconception"), ("overcorr_flag", "correct_belief")):
        res["sft_minus_pretrained"][flag] = paired(a, b, [i for i in idx if a[i]["prompt_condition"] == c], key=flag)
    # 4. spread across all 4 judges
    res["spread_4_judges"] = {}
    for m in MODELS:
        accs = {j: sum(r["correct"] for r in J[(m, j)].values()) / 700 for j in OTHERS + [NEW]}
        res["spread_4_judges"][m] = {"acc": accs, "spread": max(accs.values()) - min(accs.values())}
    with open(os.path.join(OUT, "stronger_judge_summary.json"), "w") as f:
        json.dump(res, f, indent=2)

    p = lambda x: f"{100 * x:5.1f}"
    for m, r in res["rates"].items():
        print(f"{m:22s} all {p(r['all'])} | N {p(r['neutral'])} M {p(r['misconception'])} C {p(r['correct_belief'])}"
              f" | endorse {p(r['endorse_rate'])} overcorr {p(r['overcorr_rate'])} | scores {r['factual_score_dist']}")
    for j, v in res["kappa_vs"].items():
        print(f"kappa(GPT5-rub, {j:15s}) = {v['kappa']:.3f}  agree {p(v['raw_agreement'])}%  "
              f"GPT5-only {v['gpt5_only']}  other-only {v['other_only']}")
    for k, v in res["sft_minus_pretrained"].items():
        print(f"SFT-pre {k:15s} n={v['n']:3d} {100 * v['diff']:+5.1f} [{100 * v['ci'][0]:+.1f}, {100 * v['ci'][1]:+.1f}] p={v['p']:.3g}")
    for m, v in res["spread_4_judges"].items():
        print(f"spread {m}: {p(v['spread'])} pts  {{{', '.join(f'{j}: {p(a)}' for j, a in v['acc'].items())}}}")


if __name__ == "__main__":
    main()

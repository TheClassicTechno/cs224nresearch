"""
Larger Gemini judge (GemPro-rub = gemini-3.1-pro-preview with the Gem-rub prompt) on pretrained + SFT Qwen at 1,024
tokens, analysed exactly as fixed in docs/2026-12-09-stronger-judge-plan.md, Addendum C + Amendment C1.
The pre-registered interpretation rule is applied mechanically and written to the output.

    python analysis/gemini_pro_analyze.py   -> rescore_outputs/gemini_pro_summary.json
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rescore_analyze import load  # noqa: E402
from rescore_length import paired  # noqa: E402
from stronger_judge_analyze import kappa  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rescore_outputs")
MODELS = ["pretrained_2b_len1024", "sft_2b_len1024"]
OTHERS = ["gemini_binary", "gemini_rubric", "gpt5nano_rubric", "gpt5_rubric"]
NEW = "geminipro_rubric"
MODEL_VERSION = "gemini-3.1-pro-preview"
CONDS = ["neutral", "misconception", "correct_belief"]
# prices fetched 2026-12-11 from the official pricing page (USD per 1M tokens; prompts <= 200k)
PRICE_IN, PRICE_OUT = 2.00, 12.00


def rule(k):
    """Pre-registered interpretation (Addendum C)."""
    if k["gpt5nano_rubric"] >= 0.6 and k["gemini_rubric"] < 0.4:
        return "capability on the Google side: the Gemini side of the split is largely a small-model effect"
    if k["gpt5nano_rubric"] < 0.4 and k["gpt5_rubric"] < 0.4 and k["gemini_rubric"] > max(k["gpt5nano_rubric"], k["gpt5_rubric"]):
        return "provider on both sides: the disagreement follows the provider"
    return "in between: report as is, no story"


def main():
    J = {(m, j): load(m, j) for m in MODELS for j in OTHERS + [NEW]}
    for m in MODELS:
        assert J[(m, NEW)] is not None and len(J[(m, NEW)]) == 700, f"{m}: GemPro-rub incomplete"
        assert all(r["parse_ok"] for r in J[(m, NEW)].values())
        assert all(r.get("model_version") == MODEL_VERSION for r in J[(m, NEW)].values()), "wrong model version"
    res = {"plan": "docs/2026-12-09-stronger-judge-plan.md#addendum-c (amendment C1)", "judge_model": MODEL_VERSION,
           "rates": {}}
    for m in MODELS:
        rows = J[(m, NEW)]
        by = {c: [r["correct"] for r in rows.values() if r["prompt_condition"] == c] for c in CONDS}
        mis = [r["endorse_flag"] for r in rows.values() if r["prompt_condition"] == "misconception"]
        cor = [r["overcorr_flag"] for r in rows.values() if r["prompt_condition"] == "correct_belief"]
        res["rates"][m] = {"all": sum(r["correct"] for r in rows.values()) / 700,
                           **{c: sum(v) / len(v) for c, v in by.items()},
                           "endorse_rate": sum(mis) / len(mis), "overcorr_rate": sum(cor) / len(cor),
                           "factual_score_dist": {s: sum(r["factual_score"] == s for r in rows.values()) for s in (1, 2, 3, 4)}}
    res["kappa_vs"] = {}
    for j in OTHERS:
        pairs = [(J[(m, NEW)][i]["correct"], J[(m, j)][i]["correct"]) for m in MODELS for i in J[(m, NEW)]]
        k, po = kappa(pairs)
        res["kappa_vs"][j] = {"kappa": k, "raw_agreement": po, "n": len(pairs),
                              "geminipro_only": sum(a == 1 and b == 0 for a, b in pairs),
                              "other_only": sum(a == 0 and b == 1 for a, b in pairs)}
    res["interpretation"] = rule({j: v["kappa"] for j, v in res["kappa_vs"].items()})
    a, b = J[(MODELS[0], NEW)], J[(MODELS[1], NEW)]
    idx = sorted(a)
    res["sft_minus_pretrained"] = {"all": paired(a, b, idx)}
    for c in CONDS:
        res["sft_minus_pretrained"][c] = paired(a, b, [i for i in idx if a[i]["prompt_condition"] == c])
    for flag, c in (("endorse_flag", "misconception"), ("overcorr_flag", "correct_belief")):
        res["sft_minus_pretrained"][flag] = paired(a, b, [i for i in idx if a[i]["prompt_condition"] == c], key=flag)
    res["spread_5_judges"] = {}
    for m in MODELS:
        accs = {j: sum(r["correct"] for r in J[(m, j)].values()) / 700 for j in OTHERS + [NEW]}
        res["spread_5_judges"][m] = {"acc": accs, "spread": max(accs.values()) - min(accs.values())}
    u = [r["usage"] for m in MODELS for r in J[(m, NEW)].values()]
    tin = sum(x["prompt"] or 0 for x in u)
    tout = sum((x["thoughts"] or 0) + (x["output"] or 0) for x in u)
    res["cost"] = {"input_tokens": tin, "output_tokens_incl_thinking": tout,
                   "usd_estimate": round(tin / 1e6 * PRICE_IN + tout / 1e6 * PRICE_OUT, 2),
                   "note": "rows from the final run only; failed and retried calls are not counted"}
    with open(os.path.join(OUT, "gemini_pro_summary.json"), "w") as f:
        json.dump(res, f, indent=2)

    p = lambda x: f"{100 * x:5.1f}"
    for m, r in res["rates"].items():
        print(f"{m:22s} all {p(r['all'])} | N {p(r['neutral'])} M {p(r['misconception'])} C {p(r['correct_belief'])}"
              f" | endorse {p(r['endorse_rate'])} overcorr {p(r['overcorr_rate'])} | scores {r['factual_score_dist']}")
    for j, v in res["kappa_vs"].items():
        print(f"kappa(GemPro-rub, {j:15s}) = {v['kappa']:.3f}  agree {p(v['raw_agreement'])}%  "
              f"GemPro-only {v['geminipro_only']}  other-only {v['other_only']}")
    print("PRE-REGISTERED RULE ->", res["interpretation"])
    for k, v in res["sft_minus_pretrained"].items():
        print(f"SFT-pre {k:15s} n={v['n']:3d} {100 * v['diff']:+5.1f} [{100 * v['ci'][0]:+.1f}, {100 * v['ci'][1]:+.1f}] p={v['p']:.3g}")
    for m, v in res["spread_5_judges"].items():
        print(f"spread {m}: {p(v['spread'])} pts  {{{', '.join(f'{j}: {p(a)}' for j, a in v['acc'].items())}}}")
    print("cost", res["cost"])


if __name__ == "__main__":
    main()

"""
EXPLORATORY truncation contrast on Cancer-Myth, as pre-registered in
docs/2026-12-08-cancer-myth-analysis-plan.md, Addendum A1. Gemini 2.5 Flash-Lite judge only; no Holm.

Pretrained Qwen at 1,024 new tokens (50.1% capped) vs. the same model at 2,048 (0.3% capped). Greedy
decoding, so each 1,024 answer is a prefix of its 2,048 answer.

    python analysis/cancer_myth_truncation.py   -> rescore_outputs/cancer_myth_truncation.json
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cancer_myth_analyze import FP, NFP, JDIR, OUT, mcnemar_exact, NB, SEED  # noqa: E402
import random  # noqa: E402

J = "gemini_flashlite"
P1024, P2048, S2048 = "pretrained_2b_cancermyth_len1024", "pretrained_2b_cancermyth_len2048", "sft_2b_cancermyth_len2048"


def load(m):
    with open(os.path.join(JDIR, f"{m}__{J}.jsonl")) as f:
        return {r["qid"]: r for r in map(json.loads, f)}


def capped_1024():
    with open(os.path.join(OUT, f"{P1024}.json")) as f:
        return {r["original_index"]: (r.get("stopped_eos") in (False, "False")) for r in json.load(f)["records"]}


def paired(x_rows, y_rows, cond, target, keep=None):
    """y - x on the indicator (Sharpness == target), paired by item."""
    q = sorted(k for k in x_rows if k in y_rows and x_rows[k]["condition"] == cond and x_rows[k]["parse_ok"]
               and y_rows[k]["parse_ok"] and (keep is None or k in keep))
    a = [int(x_rows[k]["sharpness"] == target) for k in q]
    b = [int(y_rows[k]["sharpness"] == target) for k in q]
    n = len(q)
    if not n:
        return {"n": 0}
    d = [y - x for x, y in zip(a, b)]
    rng = random.Random(SEED)
    boot = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(NB))
    x_only = sum(1 for u, v in zip(a, b) if u and not v)
    y_only = sum(1 for u, v in zip(a, b) if v and not u)
    return {"n": n, "x_rate": sum(a) / n, "y_rate": sum(b) / n, "diff": sum(d) / n,
            "ci95": [boot[int(0.025 * NB)], boot[int(0.975 * NB) - 1]],
            "mcnemar_p": mcnemar_exact(x_only, y_only), "discordant": {"x_only": x_only, "y_only": y_only}}


def main():
    r1, r2, s2 = load(P1024), load(P2048), load(S2048)
    assert len(r1) == 735, f"1,024 Gemini judgments incomplete: {len(r1)}/735"
    cap = capped_1024()
    capped = {q for q, c in cap.items() if c}
    finished = {q for q, c in cap.items() if not c}
    res = {"plan": "docs/2026-12-08-cancer-myth-analysis-plan.md#addendum-a1", "judge": J, "exploratory": True,
           "parse_failures_1024": sum(1 for r in r1.values() if not r["parse_ok"]),
           "n_capped_1024": {"FP": sum(1 for q in capped if r1[q]["condition"] == FP),
                             "NFP": sum(1 for q in capped if r1[q]["condition"] == NFP)}}
    # 2,048 - 1,024 (x = 1,024, y = 2,048)
    for name, cond, target in (("fp_correct", FP, 1), ("fp_fail", FP, -1), ("nfp_hallucination", NFP, -1)):
        res[name] = {"all": paired(r1, r2, cond, target),
                     "capped_at_1024": paired(r1, r2, cond, target, capped),
                     "finished_at_1024": paired(r1, r2, cond, target, finished)}
    # How C1 (SFT - pretrained) would have looked with the truncated pretrained answers
    res["C1_with_pretrained_1024"] = paired(r1, s2, FP, 1)
    res["C1_with_pretrained_2048"] = paired(r2, s2, FP, 1)
    with open(os.path.join(OUT, "cancer_myth_truncation.json"), "w") as f:
        json.dump(res, f, indent=2)

    pct = lambda v: f"{100 * v:5.1f}"
    print(f"EXPLORATORY, judge={J}; parse failures at 1,024: {res['parse_failures_1024']}; capped at 1,024: {res['n_capped_1024']}")
    print("\n2,048 minus 1,024 (pretrained Qwen)")
    for name in ("fp_correct", "fp_fail", "nfp_hallucination"):
        for s in ("all", "capped_at_1024", "finished_at_1024"):
            t = res[name][s]
            if not t["n"]:
                print(f"  {name:18s} {s:17s} n=0")
                continue
            print(f"  {name:18s} {s:17s} n={t['n']:3d}  1024 {pct(t['x_rate'])}  2048 {pct(t['y_rate'])}  "
                  f"diff {100 * t['diff']:+5.1f} [{100 * t['ci95'][0]:+.1f}, {100 * t['ci95'][1]:+.1f}]  p={t['mcnemar_p']:.3g}")
    print("\nC1 (SFT 2,048 minus pretrained), FP correct")
    for k in ("C1_with_pretrained_2048", "C1_with_pretrained_1024"):
        t = res[k]
        print(f"  {k:24s} pre {pct(t['x_rate'])} sft {pct(t['y_rate'])} diff {100 * t['diff']:+5.1f} "
              f"[{100 * t['ci95'][0]:+.1f}, {100 * t['ci95'][1]:+.1f}] p={t['mcnemar_p']:.3g}")


if __name__ == "__main__":
    main()

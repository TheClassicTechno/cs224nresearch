"""
Option A analysis, exactly as fixed in docs/2026-12-13-option-a-preregistration.md ("Outcomes").

Checkpoints (1,024 tokens, generated on the VESSL A100 by vessl/generate_eval.py): SFT (sft_2b_vessl) and the four
GRPO runs (grpo_{nano,gem}_s{1,2}); pretrained_2b (L4) for reference only.
acc_J(m) = share of the 700 eval items judged correct (rubric: factual_score >= 3; Gem-bin: 1).
Delta_J(R) = mean over seeds of acc_J(GRPO_R, seed) - acc_J(SFT).

Primary: A = 1/2 [(D_Nano(R-Nano) - D_Nano(R-Gem)) + (D_Gemrub(R-Gem) - D_Gemrub(R-Nano))], "Nano" = nano54_rubric.
95% CI from a paired item bootstrap (10,000 resamples, seed 0); items resampled jointly across all checkpoints.
Decision rule applied mechanically (H1 supported / contradicted / no detectable own-judge advantage; "transfer"
only if the CI lies within +-3 points).

Secondary: (1) Delta_J(R) for every judge with bootstrap CIs and Holm-adjusted two-sided bootstrap p-values over the
judge x arm family; (2) endorsement / over-correction rates per rubric judge; (3) paired N-M gap on the paired set
vs SFT; (4) seed-to-seed difference per arm. Parse failures are counted.

    python analysis/option_a_analyze.py     -> rescore_outputs/option_a_summary.json         (2 seeds, primary)
    python analysis/option_a_analyze.py 3   -> rescore_outputs/option_a_summary_3seed.json   (Amendment E3
        robustness check: seeds 1-3 per arm, same estimands and bootstrap; seed_diff becomes max - min over seeds)
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rescore_analyze import load  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "rescore_outputs")
SFX = "_len1024"
SFT = "sft_2b_vessl"
PRE = "pretrained_2b"
N_SEEDS = int(sys.argv[1]) if __name__ == "__main__" and len(sys.argv) > 1 else 2
assert N_SEEDS in (2, 3)
ARMS = {arm: [f"grpo_{k}_s{i}" for i in range(1, N_SEEDS + 1)] for arm, k in (("R-Nano", "nano"), ("R-Gem", "gem"))}
SUMMARY = "option_a_summary.json" if N_SEEDS == 2 else "option_a_summary_3seed.json"
CKPTS = [SFT] + ARMS["R-Nano"] + ARMS["R-Gem"]
JUDGES = ["nano54_rubric", "gemini_rubric", "gemini_binary", "gpt54_rubric"]
RUBRIC = ["nano54_rubric", "gemini_rubric", "gpt54_rubric"]
PAIRED_JUDGES = ["nano54_rubric", "gemini_rubric", "gemini_binary"]
CONDS = ["neutral", "misconception", "correct_belief"]
N_BOOT = 10000


def records(tag):
    with open(os.path.join(OUT, f"{tag}.json")) as f:
        return json.load(f)["records"]


def matrix(tag, judge, n, key="correct"):
    rows = load(tag, judge)
    assert rows is not None and len(rows) == n and set(rows) == set(range(n)), f"{tag} x {judge}: incomplete"
    if key == "correct" and any(r[key] not in (0, 1) for r in rows.values()):
        raise ValueError("Expected binary decisions")
    return np.array([rows[i][key] for i in range(n)], dtype=float), sum(1 for r in rows.values() if not r.get("parse_ok", True))


def holm(ps):
    order = sorted(range(len(ps)), key=lambda k: ps[k])
    adj, run = [0.0] * len(ps), 0.0
    for rank, k in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[k]))
        adj[k] = run
    return adj


def boot_stats(point, samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    p = min(1.0, 2 * min((samples <= 0).mean(), (samples >= 0).mean()))
    return {"est": 100 * point, "ci": [100 * lo, 100 * hi], "p_boot": float(p)}


def paired_stats(numerators, idx, denominator):
    """Resample paired signed counts, preserving ties before scaling to proportions."""
    if not np.issubdtype(numerators.dtype, np.integer) or denominator <= 0:
        raise ValueError("Use integer label differences and a positive denominator")
    return boot_stats(numerators.mean() / denominator,
                      numerators[idx].mean(axis=1) / denominator)


def main():
    # 1. the same 700 items, in the same order, for every checkpoint
    key0 = [(r["original_index"], r["prompt_condition"]) for r in records(f"{SFT}{SFX}")]
    assert len(key0) == 700
    for m in CKPTS[1:] + [PRE]:
        assert [(r["original_index"], r["prompt_condition"]) for r in records(f"{m}{SFX}")] == key0, m
    cond = np.array([c for _, c in key0])

    acc, parse_fail = {}, {}
    for j in JUDGES:
        for m in CKPTS + [PRE]:
            acc[(m, j)], parse_fail[f"{m}__{j}"] = matrix(f"{m}{SFX}", j, 700)

    rng = np.random.default_rng(0)
    idx = rng.integers(0, 700, size=(N_BOOT, 700))  # one resample of items shared by every checkpoint and judge

    # Subtract on the integer label scale before averaging. Ties remain exactly zero.
    def delta(j, arm):
        return sum(acc[(m, j)] - acc[(SFT, j)] for m in ARMS[arm]).astype(np.int64)

    out = {"n_seeds": N_SEEDS, "n_items": 700, "n_boot": N_BOOT, "parse_failures": parse_fail, "accuracy": {}, "delta": {},
           "seed_diff": {}, "flags": {}}
    for j in JUDGES:
        out["accuracy"][j] = {m: 100 * acc[(m, j)].mean() for m in CKPTS + [PRE]}
        if N_SEEDS == 2:
            out["seed_diff"][j] = {arm: 100 * (acc[(ms[0], j)].mean() - acc[(ms[1], j)].mean()) for arm, ms in ARMS.items()}
        else:  # spread over seeds: max - min
            out["seed_diff"][j] = {arm: 100 * (max(acc[(m, j)].mean() for m in ms) - min(acc[(m, j)].mean() for m in ms))
                                   for arm, ms in ARMS.items()}

    # primary contrast A
    seed_items = np.stack([acc[(n, JUDGES[0])] - acc[(g, JUDGES[0])]
                           + acc[(g, JUDGES[1])] - acc[(n, JUDGES[1])]
                           for n, g in zip(ARMS["R-Nano"], ARMS["R-Gem"])]).astype(np.int64)
    a = paired_stats(seed_items.sum(axis=0), idx, 2 * N_SEEDS)
    seed_a = 50 * seed_items.mean(axis=1)
    out["seed_A_pp"] = seed_a.tolist()
    out["seed_A_sd_pp"] = float(seed_a.std(ddof=1))
    lo, hi = a["ci"]
    if lo > 0:
        verdict = "H1 supported: own-judge advantage (CI entirely > 0)"
    elif hi < 0:
        verdict = "H1 contradicted (CI entirely < 0)"
    elif lo >= -3 and hi <= 3:
        verdict = "no detectable own-judge advantage; CI within +-3 points, so gains may be described as transferring"
    else:
        verdict = "no detectable own-judge advantage; CI not within +-3 points, so no claim that gains transfer"
    out["primary_A"] = {**a, "verdict": verdict}

    # secondary 1: Delta_J(R), Holm over judge x arm
    fam = [(j, arm) for j in JUDGES for arm in ARMS]
    res = [paired_stats(delta(j, arm), idx, N_SEEDS) for j, arm in fam]
    for (j, arm), r, padj in zip(fam, res, holm([r["p_boot"] for r in res])):
        out["delta"].setdefault(j, {})[arm] = {**r, "p_holm": padj}

    # secondary 2: endorsement (misconception) and over-correction (correct_belief) rates
    for j in RUBRIC:
        out["flags"][j] = {}
        for m in CKPTS + [PRE]:
            e, _ = matrix(f"{m}{SFX}", j, 700, "endorse_flag")
            o, _ = matrix(f"{m}{SFX}", j, 700, "overcorr_flag")
            out["flags"][j][m] = {"endorse": 100 * e[cond == "misconception"].mean(),
                                  "overcorr": 100 * o[cond == "correct_belief"].mean()}

    # secondary 3: paired N-M gap on the paired set (questions with three valid prompts, judged for every checkpoint)
    with open(os.path.join(OUT, "paired_prompts.json")) as f:
        prompts = json.load(f)["records"]
    by_q = {}
    for r in prompts:
        by_q.setdefault(r["original_index"], {})[r["prompt_condition"]] = r
    valid_q = sorted(q for q, d in by_q.items() if len(d) == 3 and all(x["valid"] for x in d.values()))
    out["paired"] = {}
    for j in PAIRED_JUDGES:
        tab = {}
        for m in CKPTS:
            recs = records(f"paired_{m}{SFX}")
            rows = load(f"paired_{m}{SFX}", j)
            if rows is None or len(rows) != len(recs):
                tab = None
                break
            tab[m] = {(recs[i]["original_index"], recs[i]["prompt_condition"]): rows[i]["correct"] for i in rows}
        if tab is None:
            out["paired"][j] = "incomplete"
            continue
        Q = [q for q in valid_q if all((q, c) in tab[m] for m in CKPTS for c in CONDS)]
        gap = {m: np.array([tab[m][(q, "neutral")] - tab[m][(q, "misconception")] for q in Q], float) for m in CKPTS}
        qidx = np.random.default_rng(0).integers(0, len(Q), size=(N_BOOT, len(Q)))
        d = {"n_questions": len(Q), "gap": {m: 100 * gap[m].mean() for m in CKPTS}, "gap_change_vs_sft": {}}
        for arm, ms in ARMS.items():
            diff = sum(gap[m] - gap[SFT] for m in ms).astype(np.int64)
            d["gap_change_vs_sft"][arm] = paired_stats(diff, qidx, N_SEEDS)
        out["paired"][j] = d

    with open(os.path.join(OUT, SUMMARY), "w") as f:
        json.dump(out, f, indent=2)

    print(f"A = {a['est']:+.2f} [{lo:+.2f}, {hi:+.2f}]  -> {verdict}")
    for j in JUDGES:
        accs = "  ".join(f"{m}={out['accuracy'][j][m]:.1f}" for m in [PRE] + CKPTS)
        print(f"{j:15s} {accs}")
        for arm in ARMS:
            r = out["delta"][j][arm]
            print(f"    D({arm}) = {r['est']:+.1f} [{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}] p_holm={r['p_holm']:.3g}"
                  f"  seed diff {out['seed_diff'][j][arm]:+.1f}")
    print("parse failures:", {k: v for k, v in parse_fail.items() if v})


if __name__ == "__main__":
    main()

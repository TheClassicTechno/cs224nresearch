# SRW evidence revision plan

1. Check the current training export for oncology and train/evaluation overlap. Narrow transfer claims to cross-benchmark evidence.
2. Verify methodology sources for grouped policy gradients, judge dependence and repeated comparisons. Document the actual loss and sampling procedure.
3. Reconstruct all three paired training seeds, correct bootstrap tie counting with integer contrasts, and regression-test the amendment separately from the primary result.
4. Compare budget effects directly with a paired bootstrap clustered by normalized question, Holm-adjusted contrasts, duplicate exclusion and a sensitivity scale for detectable changes.
5. Add aggregate artifacts and reproduction commands without exporting raw judgments. Revise the active paper and submission text, rebuild and inspect the PDF, then rerun offline tests.
6. Keep human labeling, additional model training and GPU/API trials outside this retrospective analysis.

## Outcome and replay

Steps 1–5 completed offline. The local 1,800-row training export has 55 original questions containing the standalone word "cancer". Its original indices, new questions and answers matched the corresponding fields of the cached MedQuAD rl_train split. This check does not rule out topic overlap or undocumented prior exposure. The manuscript now describes a separate benchmark, with no domain-exclusion claim.

The reward issue affects the secondary experiment only. The historical base reward for a raw factual grade of 1 equalled the base reward for 4. The prospective mapping now requires callers with pre-normalized scores to pass normalized=True. Recreate historical runs using commit 2c3f252, never by silently combining the new scale with existing runs. The fixed model comparison requires new training and a separately dated analysis plan.

From the repository root, run these commands with Python, NumPy and pytest.

    python analysis/srw_budget.py
    python -m pytest -q SRW/test_seed_table.py SRW/test_dec21.py

The first command reproduces all exploratory budget results from an anonymous histogram. Each row stores an overlap indicator, cluster size, three signed totals (Gem-bin, Gem-rub, Nano-rub) and frequency. A signed total sums the change in SFT advantage from 256 to 1,024 over all rows of a normalized question. Sampling the cluster histogram with multinomial weights reproduces whole-cluster sampling. Keep row weights in the denominator. All six contrasts share each draw. Families are separate for the full and overlap-excluded sets. Neither family is confirmatory. Detectable differences use plug-in standard errors and conservative Bonferroni thresholds for planning.

With the local MedQuAD split exports and saved judgment JSONLs, also run

    python analysis/srw_budget.py --export
    python analysis/option_a_analyze.py 2
    python analysis/option_a_analyze.py 3

The full local tests use the optional training dependencies. Run them with

    python -m pytest -q tests SRW/test_seed_table.py SRW/test_dec21.py
    cd SRW && latexmk -pdf -interaction=nonstopmode -halt-on-error acl_latex.tex

### Sources

- [Shao et al., DeepSeekMath](https://arxiv.org/abs/2402.03300) gives the GRPO reference objective. The study used an unclipped, no-KL update.
- [Holm, 1979](https://www.jstor.org/stable/4615733) gives the sequential family correction.
- [Cameron and Miller, 2015](https://doi.org/10.3368/jhr.50.2.317) discusses cluster resampling and dependence.
- [Explaining Length Bias in LLM-Based Preference Evaluations](https://aclanthology.org/2025.findings-emnlp.358/) motivates a future fixed-prefix control. The new interactions compare configured graders and budgets, without isolating a causal preference for length.

Pending independent human labels, additional SFT seeds, capability retention tests and corrected-reward retraining. No API use or accelerator jobs in this revision.

## Cross-version replay

The multinomial draws differed slightly between NumPy 2.4.1 and 2.5.3. The release includes the original 10,000 cluster multiplicities per analysis. Regenerate them only with NumPy 2.5.3 using python analysis/freeze_srw_draws.py. The replay script checks the histogram before using these draws. The separate Claude check is documented in api_review.

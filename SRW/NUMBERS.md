# Where every number in `SRW/acl_latex.tex` comes from

Checked 2026-12-08. Re-run the script in the right-hand column to regenerate any number.

| Paper location | Numbers | Source file | Script |
|---|---|---|---|
| Table 1, §4.1 (1,024 accuracies, flags, Δ, p) | 73.9 / 27.6 …; Δ +1.9 / +2.9 / +4.9 | `rescore_outputs/length_summary.json` (`summary`, `sft_vs_pretrained.*@1024`) | `analysis/rescore_length.py` |
| §4.1 κ at 256 and 1,024 | 0.74 / 0.24 / 0.28 → 0.77 / 0.24 / 0.28 | `rescore_outputs/judge_kappa_budget.json` | `analysis/judge_kappa_budget.py` |
| §4.1 asymmetry (634 vs. 7) | 1,024, pretrained + SFT pooled | computed in session from `rescore_outputs/judgments/*_len1024__*.jsonl`; reproduce with `rescore_analyze.load` | — |
| Table 2, §4.2 (256 vs. 1,024, gains, cap rates, medians) | +5.1 / +8.1 / +1.6; 98.1 / 88.4 → 11.1 / 4.9 | `length_summary.json` (`cap`, `short_vs_long`) | `analysis/rescore_length.py` |
| Table 2 "both finished" | n = 599; +2.8 / +4.2 / +2.5 | `rescore_outputs/completed_only.json` | `analysis/completed_only.py` |
| Table 3, §4.3 (paired 1,024 accuracies, gaps, flags) | 72.0 / 70.7 / 76.8 …; flags 41.3 → 50.6 … | `rescore_outputs/paired_summary_len1024.json` | `analysis/rescore_paired.py` |
| Table 3 Δ, p_Holm, verified subset | +5.9 / +3.6 / +0.4; 0.022 / 0.25 / 0.91 | `rescore_outputs/paired_robustness.json` | `analysis/paired_robustness.py` |
| §4.3 flags at 256 | 47.3 → 59.1; 12.1 → 17.5 | `rescore_outputs/paired_summary.json` | `analysis/rescore_paired.py` |
| Table 4, §4.4 Cancer-Myth | all rates, C1 / C2, κ, spreads, 577 | `rescore_outputs/cancer_myth_summary.json` | `analysis/cancer_myth_analyze.py` |
| §4.4 "same score on 750 of 1,755" | 1,005 disagree | printed by `analysis/cancer_myth_human.py make` (population) | — |
| §4.4 Cancer-Myth truncation | 0.0; +3.5; −5.8 vs. −7.5 | `rescore_outputs/cancer_myth_truncation.json` | `analysis/cancer_myth_truncation.py` |
| Appendix C Phi | 80.5 … 24.5, 96.9 %, κ | `rescore_outputs/phi_replication.json` | `analysis/phi_replication.py` |
| Appendix B paired-set flow | 697 / 647 / 684 / 642 | `rescore_outputs/belief_verification_summary.json`, `paired_counts.json` | `analysis/belief_verification.py` |
| Appendix D lineage cosine | mean < 1e-3 over 186 matrices | `rescore_outputs/grpo_init_check.json` | `modal_training/check_grpo_init.py` |
| **All `\pending{}`** | human labels | `rescore_outputs/human_annotation_1024/results.json`, `rescore_outputs/cancer_myth_human/results.json` | `analysis/human_annotation.py score`, `analysis/cancer_myth_human.py score` |

## Changed from the desk-rejected ARR 9744 version
- New title and abstract; 1,024 tokens is now the main setting.
- Removed: GRPO checkpoints and all GRPO numbers, reward equations, provenance story, "how the false result arose", the unresolved-discrepancy paragraph, the 48-test Holm family, the Claude "third-model audit". The lineage check is kept as a one-paragraph method (Appendix D).
- Added: Cancer-Myth (3 judges, pre-registered), the completed-answers check, κ at both budgets, the Cancer-Myth truncation contrast, the human-label protocol, and 8 verified 2025–26 references.

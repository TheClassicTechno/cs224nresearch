# Where every number in `SRW/acl_latex.tex` comes from

Updated December 23, 2026. Results files are under `rescore_outputs/` unless otherwise specified. Use the exact record-level median for lengths. The historical length summary records the upper middle value for even samples.

| Paper location | Numbers | Source file | Script |
|---|---|---|---|
| Abstract and results | 21.0–73.9%, 52.9 points, 98.1% and 88.4% capped; +5.1→+1.9, +8.1→+2.9, +1.6→+4.9; −4.3…−8.5 | rows below (stronger_judge_summary, prompt_model_2x2, length_summary, cancer_myth_summary) | — |
| §1 gap, Table 1 (survey), §2/§3 provider counts | 6/8 LLM judge, 5/6 single judge, 3/8 no budget, 0/8 cap rate, 4/6 OpenAI/Google; κ .84/.87/.96/.94, 71 %, 98 % | `SRW/related_work_survey.csv` → `rescore_outputs/survey_counts.json` | `analysis/survey_counts.py` |
| Figure 1 | all points | `summary.json` (256), `length_summary.json` (1,024), `judgments/*_len1024__{gpt5,geminipro}_rubric.jsonl` | `analysis/make_fig_judges.py` |
| Table 2 (judges), App. A prompt differences | model IDs, five differences, 8,192 tokens | `analysis/rescore_judge.py`, `training/response_scorer.py` | — (code) |
| §3 Models | r 8, α 16, LR 2e-5, batch 2×2, 2 epochs | `modal_training/2bmodelSFT.py` | — (code) |
| §3 Statistics | 10,000 resamples | `analysis/rescore_paired.py` (N_BOOT), `paired_robustness.py`, `cancer_myth_analyze.py` | — (code) |
| Table 3, §4.1 (1,024 accuracies, flags, Δ, p; Gem-bin/Gem-rub/Nano-rub) | 73.9 / 27.6 …; Δ +1.9 / +2.9 / +4.9 | `rescore_outputs/length_summary.json` | `analysis/rescore_length.py` |
| Table 3 GPT5-rub, §4.1 K1 | 21.0 / 27.6; Δ +6.6 [3.0, 10.1]; κ 0.19 / 0.24 / 0.63; spread 52.9 / 48.1 | `rescore_outputs/stronger_judge_summary.json` | `analysis/stronger_judge_analyze.py` |
| Table 4, §4.1 K2 | 69.0 / 62.0 / 24.7 / 30.0; +38.1 / +0.9; κ 0.78 / 0.65 / 0.23–0.30 | `rescore_outputs/prompt_model_2x2.json` | `analysis/prompt_model_2x2.py` |
| §4.1 κ at 256 and 1,024 | 0.74 / 0.24 / 0.28 → 0.77 / 0.24 / 0.28; 90.6 / 54.2 / 58.6 % | `rescore_outputs/judge_kappa_budget.json` | `analysis/judge_kappa_budget.py` |
| §4.1 asymmetry | 634 vs. 7 of 641 | `rescore_outputs/agreement_counts.json` | `analysis/agreement_counts.py` |
| Table 5, §4.2 (budget, gains with stars, cap rates, medians) | +5.1 / +8.1 / +1.6; +7.4 … +3.6; 98.1 / 88.4 → 11.1 / 4.9; 751.5 / 440 | Raw lengths from `*_2b_len1024.json` and `length_summary.json` (`cap`, `sft_vs_pretrained`, `short_vs_long`) | `analysis/rescore_length.py` |
| Table 5 "both finished" | n = 599; +2.8 / +4.2 / +2.5 | `rescore_outputs/completed_only.json` | `analysis/completed_only.py` |
| Table 6, §4.3 (paired 1,024 accuracies, gaps, flags) | 72.0 / 70.7 / 76.8 …; flags 41.3 → 50.6, 9.5 → 0.9 … | `rescore_outputs/paired_summary_len1024.json` | `analysis/rescore_paired.py` |
| Table 6 Δ, p_Holm, verified subset (N−M ≤ 0.19 / 0.89) | +5.9 / +3.6 / +0.4; 0.022 / 0.25 / 0.91 | `rescore_outputs/paired_robustness.json` | `analysis/paired_robustness.py` |
| §4.3 duplicates excluded | n = 666; +6.5 (.017) / +4.1 (.17) / −0.5 (.88) | `rescore_outputs/dedup_1024.json` (`exact_32`) | `analysis/dedup_1024.py` |
| §4.3 flags at 256; endorsement ratio 2.7–3.9 | 47.3 → 59.1; 12.1 → 17.5 | `rescore_outputs/paired_summary.json` (+ `_len1024`) | `analysis/rescore_paired.py` |
| Figure 3, §4.4, Table 7 (App. C) Cancer-Myth | all rates, C1 / C2, κ, spreads, 577 | `rescore_outputs/cancer_myth_summary.json` | `analysis/cancer_myth_analyze.py`, `make_fig_cancermyth.py` |
| §4.4 "same score on 750 of 1,755" | 750 / 1,755 (42.7 %) | `rescore_outputs/agreement_counts.json` | `analysis/agreement_counts.py` |
| §4.4 Cancer-Myth budget contrast | 0.0; +3.5 [1.1, 6.4]; −5.8 vs. −7.5 | `rescore_outputs/cancer_myth_truncation.json` | `analysis/cancer_myth_truncation.py` |
| §4.5, App. F Phi | 96.9 / 0.2 %; +5.4–17.8; spread 37.0 / 24.5; κ 0.73 / 0.36–0.39 | `rescore_outputs/phi_replication.json` | `analysis/phi_replication.py` |
| App. B data card | 261/214/225; 8 / 145 / 13 / 16 words; 648/43/4/2; examples 1702, 3835, 4667 | `rescore_outputs/data_card.json` | `analysis/data_card.py` |
| App. B / D excluded questions; paired-set flow | 12112, 8016, 3829; 697 / 647 / 684 / 642 | `rescore_outputs/paired_prompts.json`, `belief_verification_summary.json` | `analysis/belief_verification.py` |
| App. G lineage cosine | mean < 1e-3 over 186 matrices | `rescore_outputs/grpo_init_check.json` | `modal_training/check_grpo_init.py` |
| Table 3, GemPro-rub | 23.0% and 28.9%, +5.9 points | `gemini_pro_summary.json` | `analysis/gemini_pro_analyze.py` |
| Budget interaction, Appendix E | 8.57 (adjusted p=.015) and 7.62 (.057) | `srw_budget_summary.json` | `analysis/srw_budget.py` |
| Historical reward experiment, Appendix H | two seeds +1.64, three seeds +1.02 | `option_a_summary.json`, `option_a_summary_3seed.json` | `analysis/option_a_analyze.py` with 2 or 3 |
| Reward error | 160 of 256 ordered neutral groups | historical mapping and corrected scoring function | `analysis/reward_transition_audit.py` |
| Additional grader | 79 vs. 73 accepted, 73 vs. 67 after exclusions | `api_review/outcomes.json` | `api_review/verify.py` and `api_review/overlap.py` |
| Human ratings | 160 MedQuAD and 40 Cancer-Myth answers selected, no completed ratings | annotation sheets | `analysis/human_annotation.py`, `analysis/cancer_myth_human.py` |

The original reward-training claim was withdrawn. Appendix H reports a separate experiment with a disclosed reward error. The corrected training objective requires new runs.

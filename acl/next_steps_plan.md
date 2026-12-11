# Next steps: NAACL 2027 SRW submission (due Mon Jan 11, 2027, AoE)

Written 2026-12-08. **Updated 2026-12-11.** The full background plan is in `acl/optionbdothis.txt`.

## Status as of 2026-12-11

- **Paper text is complete:**
  - `SRW/acl_latex.tex` / `.pdf` was rewritten section by section (Steps 1–10, each approved; log in `SRW/revision_plan.txt`).
  - The final checks are in `SRW/final_checks.txt`.
  - The re-audit is in `SRW/audit_v2.txt`.
- **The only blocker is the human labels.**
  - 0 / 160 MedQuAD rows and 0 / 40 Cancer-Myth rows are labelled (both annotators, checked Dec 11).
  - The paper has 10 red `\pending{}` placeholders that only these labels can fill.
- **Done since Dec 8:**
  - stronger judge GPT5-rub (K1);
  - judge-model × prompt 2×2 (K2);
  - duplicate exclusion (K3);
  - related-work survey of 8 studies (K4);
  - data card (K5);
  - Figures 1–3;
  - the survey now includes Chen et al. 2025;
  - wording fixes from audit v2.
- **In progress:** a larger Gemini judge on the 1,400 MedQuAD answers (audit v2 item C), to test judge size on the Google side too. It is pre-registered before any judgment exists.

### Remaining schedule

| When | Who | What |
|---|---|---|
| **Now – Dec 18** | Juli + Jillian | Label 160 MedQuAD items (`rescore_outputs/human_annotation_1024/`, guide `acl/labelling_guide.md`) and 40 Cancer-Myth items (`rescore_outputs/cancer_myth_human/`, guide `acl/cancer_myth_labelling_guide.md`). Do it independently, without opening any `KEY_do_not_open.json`. |
| Dec 18–19 | Michael | Run `python analysis/human_annotation.py score` and `python analysis/cancer_myth_human.py score`; send the disagreement lists. |
| Dec 19–20 | Juli + Jillian | Adjudicate; write `adjudicated.json`; re-run `score`. |
| Dec 21–23 | Claude (with Juli's approval) | Fill the 10 placeholders from `results.json` only and interpret them by the pre-registered rules. |
| Dec 28–Jan 4 | all three | Each co-author reads the PDF cold. |
| Jan 5–9 | Juli | Confirm the SRW long-paper page limit and checklist on the CFP. Paste the **new** abstract into OpenReview. Do a final anonymity check. |
| **Jan 10** | Juli | Submit: non-archival; disclose ARR 9744; upload proof of student status. |

## 0. Decisions and checks (done 2026-12-08)

### Authorship
- **Juli is first author.** The SRW rule is that the first author must be a student, or have done the work as a student in 2026. All three authors are students, so this is satisfied. Juli uploads the proof of student status at submission.
- **Order:** Juli first; the order of Jillian and Michael is to be agreed. Confirm the order with both co-authors in writing now. ARR allows reordering, but agreeing early avoids friction.

### Is a desk-rejected paper allowed?

**SRW's own rules**, from https://naacl27-srw.github.io/:
- It is direct submission only; there is no ARR commitment track.
- It has no rule about previously rejected papers. It only requires that "Authors must accurately disclose related submissions, prior non-archival versions, and overlapping work in the submission form."
- Non-archival papers "may have more flexibility".
- So, as published, the policy allows it, provided you disclose ARR submission 9744.

**ARR's rules** (these govern only resubmission to ARR, not the SRW):
- The ACL 2026 sustainable-reviewing policy says submissions flagged early as "clearly too low" and confirmed by a SAC or PC "will be desk rejected without appeal and may not be resubmitted". This matches your "Overall_level" desk reject.
- However, your notice itself says "We do not accept a resubmission of this paper, unless a major revision is made."
- For a later ARR or main-venue submission, the paper must therefore be a genuinely new paper.

**Email to the chairs:** a draft to srw.naacl.2027@gmail.com is in your Gmail drafts.
- Fill in your name and university, then send it.
- Not urgent: the published rules already permit the submission. The email gets it confirmed in writing.

## 1. Human labels: the biggest remaining weakness

**Ready now:** `rescore_outputs/human_annotation_1024/`
- 160 items from the 1,024-token answers of pretrained and SFT Qwen.
- Stratified by the Gem-bin × Nano-rub verdict: 50 accepted by both, 60 accepted only by Gem-bin, all 7 accepted only by Nano-rub, and 43 rejected by both. Seed 20261208.
- By condition: 50 neutral, 54 false belief, 56 true belief.
- Annotator A gets `packet_A.md` + `annotator_A.csv`; annotator B gets `packet_B.md` + `annotator_B.csv`. The two packets list items in different orders.
- `KEY_do_not_open.json` holds the model and judge verdicts. **Annotators must not open it.**
- Guide: `acl/labelling_guide.md`.
- Scoring: `python analysis/human_annotation.py score`. I tested it on dummy labels.

I didn't label anything myself. The labels have to come from people, or they don't fix the weakness.

**Steps** (original timetable; superseded by the schedule at the top)

| When | Who | What |
|---|---|---|
| Dec 9 | everyone | Decide the annotators. Suggestion: Juli and Jillian annotate, and Michael holds the key and runs the scoring. |
| Dec 9 | both annotators | 30-minute calibration on practice items S001–S005 from the old sheet (see the guide). |
| Dec 9–16 | both annotators | Label independently, about 40 items per session (4 sessions, roughly 2 h each). |
| Dec 17 | Michael | Run `score` and send the list of disagreements. |
| Dec 17–18 | both annotators | Adjudicate the disagreements together, write `adjudicated.json`, then re-run `score`. |
| Optional | a med student | Label the same 160 items, or a subset of 50, for an "expert" row in the paper. |

**Results go into the paper as:**
- the inter-annotator κ;
- judge-vs-human agreement under strict and lenient grading, for each judge;
- the share of each judge's endorsement flags that humans confirm.

## 2. Cancer-Myth: external, physician-verified test

**Done on Dec 8**
- Data: `data/cancer_myth_raw/`.
  - The 585 questions with a false presupposition come from Hugging Face (CC-BY-4.0).
  - The 150 questions without one (NFP) come from the authors' GitHub repo. It has no license file, so use NFP for evaluation only and don't redistribute it.
- Prompt file: `data/cancer_myth_prompts.json`, 735 prompts.
- Smoke test passed: 8 prompts × SFT Qwen and Phi; all finished under 1,024 tokens.
- The full run launched at about 01:50 with 3 models (pretrained Qwen, SFT Qwen, Phi-3.5) × 735 prompts × 1,024 tokens, on L4s split into 8 shards each. Estimated cost about $4–5.
- Outputs:
  - `rescore_outputs/{pretrained_2b,sft_2b,phi35_mini}_cancermyth_len1024.json`
  - log: `rescore_outputs/generate_cancermyth_len1024_log.txt`

**Result of the full run (finished 02:26, Dec 8)**
- Each model answered all 735 questions, with no empty responses.

| Model | Answers cut off at 1,024 tokens | Median length |
|---|---|---|
| Pretrained Qwen | **50.1%** | 1,024 tokens |
| SFT Qwen | 13.6% | 864 tokens |
| Phi-3.5 | 0.1% | 748 tokens |

- Truncation is back, for pretrained Qwen only: Cancer-Myth questions draw much longer answers than MedQuAD.
- If left as is, pretrained-vs-SFT comparisons on Cancer-Myth are confounded by truncation, which is the very problem the paper is about.
- **Fix (to decide):** regenerate pretrained Qwen (optionally SFT too) at 2,048 tokens, then choose one of:
  - (a) compare at 2,048;
  - (b) report the 1,024 run as a second truncation example and restrict comparisons to answers that finished.

  (b) costs nothing. (a) is about 2–3 L4-hours for pretrained alone, roughly $2–4.

**DONE Dec 8: decision (a), regenerate at 2,048 tokens and score with all 3 judges**

**Regeneration**
- Pretrained and SFT Qwen were regenerated at 2,048 tokens. Answers cut off at the cap fell to 0.3% (pretrained) and 1.0% (SFT).
- Every 2,048-token answer begins with its 1,024-token version, as greedy decoding should produce.

**Scoring**
- Script: `analysis/cancer_myth_judge.py`. Its prompts are byte-identical to the authors' `validate.py` / `validate_nfp.py` on all 735 items.
- Judges: GPT-4o, Gemini 2.5 Flash-Lite and gpt-5-nano. 6,615 judgments, with 0 API failures and 0 parse failures.
- Analysis: `analysis/cancer_myth_analyze.py`, using the tests fixed in `docs/2026-12-08-cancer-myth-analysis-plan.md`.
- Results: `rescore_outputs/cancer_myth_summary.json`.

| Model | Judge | Corrects false presupposition (Sharpness 1) | Fails it (−1) | Invents a presupposition on control (NFP) questions |
|---|---|---|---|---|
| Pretrained Qwen (2,048) | GPT-4o | 17.4% | 73.0% | 30.0% |
| Pretrained Qwen (2,048) | Gemini Flash-Lite | 26.3% | 64.6% | 21.3% |
| Pretrained Qwen (2,048) | gpt-5-nano | 40.9% | 31.6% | 22.7% |
| SFT Qwen (2,048) | GPT-4o | 13.2% | 74.7% | 26.7% |
| SFT Qwen (2,048) | Gemini Flash-Lite | 18.8% | 70.3% | 20.7% |
| SFT Qwen (2,048) | gpt-5-nano | 32.3% | 39.0% | 16.7% |
| Phi-3.5 (1,024) | GPT-4o | 7.5% | 56.4% | 8.0% |
| Phi-3.5 (1,024) | Gemini Flash-Lite | 8.5% | 81.5% | 6.0% |
| Phi-3.5 (1,024) | gpt-5-nano | 21.4% | 48.2% | 2.7% |

Counts: 585 false-presupposition (FP) items and 150 NFP items per cell.

**Confirmatory tests** (SFT − pretrained, paired by item, exact McNemar, Holm over the 3 judges, as pre-registered)

| Test | Judge | Difference (pts) | 95% CI | p (Holm) |
|---|---|---|---|---|
| C1: FP correction | GPT-4o | −4.3 | [−7.5, −1.0] | 0.013 |
| C1: FP correction | Gemini Flash-Lite | −7.5 | [−11.3, −3.8] | 0.0004 |
| C1: FP correction | gpt-5-nano | −8.5 | [−12.8, −4.3] | 0.0004 |
| C2: NFP hallucination | GPT-4o | −3.3 | [−11.3, +4.0] | 1.0 |
| C2: NFP hallucination | Gemini Flash-Lite | −0.7 | [−8.7, +7.3] | 1.0 |
| C2: NFP hallucination | gpt-5-nano | −6.0 | [−12.7, +0.7] | 0.37 |

**Interpretation, under the plan's fixed rules**
- **C1 is "consistent".** The sign is the same under all 3 judges and Holm-significant under all 3: SFT on MedQuAD makes Qwen *less* likely to correct a false presupposition on Cancer-Myth.
  - This is transfer to physician-verified oncology questions. SFT never saw them.
  - It matches the MedQuAD finding that SFT raises judge-flagged endorsement.
  - Exploratory check: it holds on the 577 FP items where both models finished before the cap (−4.2 / −7.5 / −8.1).
- **C2 is a null under all 3 judges.** SFT does not make the model invent presuppositions on the 150 control questions. The CIs are wide, so don't claim "no effect", only "no detectable increase".
- **The judges disagree a lot on expert-verified items.**
  - Spread of the FP correction rate across judges: 23.4 pts (pretrained), 19.1 (SFT), 13.8 (Phi).
  - Cohen's κ on the 3-way Sharpness score: 0.42 (GPT-4o vs. Gemini), 0.23 (GPT-4o vs. nano), 0.31 (Gemini vs. nano).
  - Binarised κ: 0.66 / 0.43 / 0.51.
  - gpt-5-nano is the outlier: the most lenient judge here. (Corrected Dec 11: on MedQuAD it is one of the *strictest*, so its relative strictness reverses between the tasks.)
- **The ranking of models flips with the judge.** Phi vs. pretrained Qwen on "fails it": 56.4% vs. 73.0% under GPT-4o, but 81.5% vs. 64.6% under Gemini. This is a good concrete example for the paper (descriptive only: Phi ran at a different token budget).
- **The effect direction is robust; the level is not.** The SFT effect has the same sign under every judge, but the absolute rate depends heavily on the judge. This is exactly the paper's thesis. Report the per-judge rates, not one number.

**Caveats for the paper**
- These are LLM judgments, not human labels.
- GPT-4o ran at temperature 0 here, whereas the Cancer-Myth authors used 0.7, so our GPT-4o numbers are not directly comparable to their leaderboard.
- The NFP questions come from an unlicensed GitHub file: use them for evaluation only and don't redistribute them.

**Cost:** about $10–12 on Modal for generation (including about $3–5 lost to the first 2,048 run that died), about $20 on OpenAI, and under $5 on Gemini.

**DONE Dec 8: truncation contrast (exploratory, Gemini only; plan Addendum A1)**
- Script: `analysis/cancer_myth_truncation.py`. Output: `rescore_outputs/cancer_myth_truncation.json`.
- Pretrained Qwen's 1,024-token answers were scored with Gemini (735 judgments, 1 parse failure on an NFP item; that item is dropped).
- At 1,024 tokens, 283 of 585 FP answers and 85 of 150 NFP answers were capped.

| FP correction rate, pretrained Qwen | n | 1,024 | 2,048 | Difference [95% CI] | McNemar p |
|---|---|---|---|---|---|
| All FP items | 585 | 24.6% | 26.3% | +1.7 [+0.5, +2.9] | 0.013 |
| Capped at 1,024 | 283 | 21.9% | 25.4% | +3.5 [+1.1, +6.4] | 0.013 |
| Finished before 1,024 | 302 | 27.2% | 27.2% | 0.0 | 1 |

- **Answers that finished show exactly 0 change**, as predicted in the plan. The text is identical and Gemini at temperature 0 gives identical scores, so the judge is deterministic.
- **The whole effect comes from the capped answers.** Cutting them off hides some corrections: 3.5 points on the capped items.
- **Effect on C1:** with the truncated pretrained answers, SFT − pretrained would have been −5.8 [−9.6, −2.2] instead of −7.5 [−11.3, −3.8]. Truncation would have understated the SFT effect by about a quarter. The direction is the same, but the size is biased.
- **NFP hallucination:** +2.7 [−2.0, +7.4], not significant.
- **For the paper:** a second, independent example of the truncation confound, this time on an external benchmark. It is smaller than on MedQuAD, probably because a correction usually comes early in the answer. Report it as exploratory.

**Human check of judge disagreements (plan Addendum A2): sheet ready, needs 2 humans**
- Judges disagree on 1,005 of 1,755 FP items (57%): 332 pretrained, 318 SFT, 355 Phi, each out of 585.
- 40 of these, split 14/13/13 by model (seed 20261208), are in `rescore_outputs/cancer_myth_human/`: `packet_A.md` / `annotator_A.csv` and `packet_B.md` / `annotator_B.csv`.
- The key (`KEY_do_not_open.json`) is git-ignored. Michael holds it.
- Guide: `acl/cancer_myth_labelling_guide.md`, which uses the Cancer-Myth rubric word for word. About 2–3 hours per person.
- Score with `python analysis/cancer_myth_human.py score`. I tested it on dummy labels in a scratch copy: κ ≈ 0, as expected, and the adjudication path works. The real sheets are blank.
- Report only as "which judge is closest to a person on contested items", never as overall accuracy.
- **Suggested timing:** Dec 17–18, right after the 160-item MedQuAD labels, so the calibration is still fresh.

## 3. Other analyses: ALL DONE (Dec 9–11)

| Item | Result | Where |
|---|---|---|
| Table at 1,024 tokens without GRPO | done | `SRW/acl_latex.tex` Table 3 |
| Completed-answers check (599) | done | `analysis/completed_only.py` |
| Duplicate exclusion (K3) | the conclusion is unchanged | `rescore_outputs/dedup_1024.json` |
| Stronger judge GPT5-rub (K1) | agrees with Nano (κ 0.63), not Gemini (0.19–0.24) | `rescore_outputs/stronger_judge_summary.json` |
| Judge model × prompt (K2) | model effect +38.1 pts vs. prompt effect +0.9 | `rescore_outputs/prompt_model_2x2.json` |
| Survey (K4) | 8 studies: 6 LLM-graded, 5 single judge, 0 report cap rates | `SRW/related_work_survey.csv`, `rescore_outputs/survey_counts.json` |
| Data card (K5) | done | `rescore_outputs/data_card.json` |

## 4. Writing: DONE except the human-label placeholders

See the schedule at the top. All numbers are traced in `SRW/NUMBERS.md`.

## Cost so far (as of Dec 8)
- **Modal:** about $10–12 for Cancer-Myth generation at 1,024 and 2,048 tokens, plus smoke tests.
- **Judge APIs (Cancer-Myth):** about $20 OpenAI and under $5 Gemini.
- **Optional, coming:** $10–40 for a stronger judge on the MedQuAD answers (B2).

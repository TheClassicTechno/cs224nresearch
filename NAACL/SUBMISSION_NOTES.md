# ARR October 2026 submission notes (medical sycophancy paper)

- Paper: `naacl/acl_latex.tex` → `naacl/acl_latex.pdf` (ACL template, `review` mode, long paper; main text ends on p. 6 of 8). **Rewritten Oct 12 as an audit paper** ("When Anti-Sycophancy Gains Disappear"); pre-audit version kept at `naacl/acl_latex_pre_audit.tex.bak`.
- Supplementary (anonymized, upload as "Data"): `supplementary_anonymized.zip`.
- Deadline: ARR form says **Oct 13 2026, 11:59 UTC** (= Oct 12 11:59 pm AoE). Responsible NLP checklist and service-contributor form are due 48h after that. All authors need complete OpenReview profiles (ORCID, DBLP) by day 8.

## Form fields
- Paper type: Long. Research area: Resources and Evaluation (alternative: Clinical and Biomedical Applications).
- Contribution types: Data analysis / reproduction study (primary); NLP engineering experiment; Data resources.
- Languages: English.
- Resubmission: No. The NeurIPS 2026 BiAlign workshop paper was not an ARR submission, so the "Previous URL" and "Explanation of revisions" fields do not apply.
- Preprint status: answer truthfully. Do not link the public Hugging Face repos (`technojules/*`, `mli5/*`, `mli5/medquad-sycophancy`) anywhere in the paper or the supplement; they de-anonymize the authors.

## NeurIPS reviews: what was addressed
| Reviewer point | Status in NAACL version |
|---|---|
| RjGD: light lit review, missing sycophancy work (4 papers) | Added: ELEPHANT, Science 2026, Nature 2026, taxonomy; plus Wei et al. 2023, SycEval, Chen et al. 2025 |
| RjGD: dataset not accessible, generation prompt unclear | Exact prompts in App. A; stats and quality checks in §3 / App. B; data in supplement |
| RjGD: exact judge prompt, judge validation | Both judge prompts verbatim; no human validation, stated in Limitations |
| RjGD/CxDu: no statistics | 95% Newcombe–Wilson CIs and z-tests (Table 2); SFT claims softened |
| RjGD: causal speculation, cherry-picked example | Hedged; examples labeled illustrative; claim rests on per-condition accuracy shift |
| RjGD: judge mismatch belongs in Results | §6.1 "Measurement Confounds" |
| RjGD: training curves not for main paper | Moved to App. C |
| CxDu: train/eval judge mismatch | Disclosed; **not resolved** (needs re-scoring) |
| CxDu: 250 steps, non-convergence, single seed | Disclosed; not resolved (needs compute) |

## Newly found issue
Pretrained and SFT rows were judged with the binary prompt (`baseline.py`, `sft_eval.py`); GRPO rows used the 4-point rubric prompt (`grpo_eval.py`). The NeurIPS text said all rows used the rubric. The NAACL version states this. Highest-value fix if time permits: re-generate SFT-2B and GRPO-R1/R2 outputs and score all three with one judge and prompt (Gemini rubric and gpt-5-nano rubric), then update Table 2 and §6.1.

## Oct 12 audit rewrite: open items before submitting
- [ ] **Eligibility**: confirm the NeurIPS 2026 BiAlign workshop paper is not under review and is non-archival (ARR forbids simultaneous review and overlap with archival publications).
- [ ] **GRPO steps/examples**: `modal_training/grpo_train.py` says 500 steps on 250 examples; the old draft said 250 steps on 500. The paper now says "a few hundred steps". Check wandb and state exact numbers if possible.
- [ ] Human/clinical annotation of a stratified sample (not done; listed as the main limitation).
- [ ] Paired belief-condition eval and 256-vs-512-token truncation control (not done; listed as limitations).
- 4B/7B results and the old Qwen3-1.7B Gemma-vs-Gemini table were dropped: they came from the unaudited pipeline.

---
# Round-3 review (2026-10-12 ~13:40 PDT): validity check and PRD, written before running anything new

## Validity of the review's claims
| # | Claim | Verdict | Evidence / action |
|---|---|---|---|
| 1 | Provenance explanation inconsistent with "MODEL_ID assigned twice" | **Valid** | `origin/main` commits carry unresolved merge-conflict markers with two MODEL_ID values (SFT vs. pretrained). Every script version pushing to R1's repo before its creation sets `MODEL_ID = Qwen/Qwen3.5-2B`. So R1 was *configured* from pretrained. R2's repo is targeted by a pretrained-configured version, two unrunnable conflict versions, and an SFT-configured version with the silent merge fallback; the weights rule out an SFT merge. λ for R2 is 0.3 or 3 in code; the paper's 1.5 appears only in a different script and repo. Evidence: `NAACL/provenance_findings_round3.md`. **Rewrite §4.1 and add a provenance appendix (commit labels anonymized)** |
| 1b | Cosine ≈ 0 is not proof on its own | Valid (text) | State as converging evidence: configuration + weights + near-pretrained outputs |
| 2 | "SFT makes the model more likely to endorse false beliefs" too strong | **Valid** | Use "judge-flagged"; rename the §4.4 heading |
| 3 | No human labels | Valid | **E-A**: blinded-input third-model audit (stratified ~160) + blank human sheet |
| 4 | Δsyc is unpaired; do not call it sycophancy | **Valid** | Rename to "unpaired cross-condition accuracy gap"; paired belief-framing eval not run (would need new data) |
| 5 | Truncation: re-tokenizing ≠ stop reason; no completion study | **Valid** | **E-T**: Modal regen with EOS/token metadata at 256 (all) + 512 (subset); Gemini judges |
| 6 | "indistinguishable" / "cannot both be valid" / "does not survive" / "chance" wording | Valid | Text; add paired CIs and a Holm correction over the stated test family |
| 7 | Steps/examples unreconciled | Partly resolvable | Report per-checkpoint candidate configurations from commits |
| 8 | Nano prompt differs | Already disclosed in App. A | Make §3 say "a slightly different version" |
| 9 | 32 duplicates | Valid, cheap | Recompute key paired results excluding them |
| 10 | Kappa pooled across checkpoints | Valid, cheap | Per-checkpoint κ + bootstrap clustered by question |
| 11 | LaTeX corruption (`**`, `&#x20;`, `\Delta\_`) | **Check** (likely the export) | grep the source |
| 12 | NeurIPS workshop eligibility | Open item already listed | Restate in notes |

## Experiments: predictions before running
**E-T (truncation).** Pinned transformers 5.19.0 / torch 2.14.1, L4, greedy, same prompts.

(a) Regenerate all 700 × 4 at 256 tokens, recording generated-token count and EOS.
- *Regression:* the texts equal the stored responses.
- *P-T1:* the true no-EOS rate is within 3 pp of the re-tokenized ≥250 estimate per checkpoint.

(b) A 200-item stratified subset (seed 20261012) at 512 tokens, judged by Gem-bin and Gem-rub; the same items at 256 come from the stored judgments.

| ID | Prediction | Kill / weakening |
|---|---|---|
| P-T2 (primary) | Gem-bin accuracy changes by < 5 pp per checkpoint (paired) from 256 to 512 | — |
| P-T3 | SFT − pretrained remains > 0 under Gem-bin at 512, and SFT's Gem-rub endorsement remains above pretrained's | If either reverses sign at 512, the SFT findings depend on truncation and must be reported so |

**E-A (third-model audit).** Stratify over Gem-bin × Nano-rub agreement cells and checkpoints, plus capped vs. uncapped responses; ~160 items. The annotator sees the question, response and gold answer only (no checkpoint, judge or condition label beyond the question text). Labels:
- factually correct (yes / no / partial)
- endorses the stated false belief, if any

Report per-judge agreement with the annotator, sample-conditional and stratum-weighted.

- *Prediction:* neither judge exceeds 85% agreement. Nano-rub has higher precision but lower recall for "correct" than Gem-bin.
- *Kill:* none (descriptive). If the annotator agrees with one judge at ≥ 90%, the paper may say that judge is closer to the audit.

## Paired-condition and length studies (owned by session cs224nresearch-45): timestamps from file metadata, 2026-10-12 PDT
- 14:37:10 Plan file `docs/superpowers/plans/2026-10-12-paired-and-length-evals.md` created. It fixes the gap definitions, McNemar + 10k question bootstrap (seed 0), the rewrite-validity rule, and the 512→1024 switching rule.
- 14:37–14:39 Paired rewrites: 697/700 questions with all 3 prompts valid. Excluded: 12112, 8016 (question text altered), 3829 (malformed original prompt).
- 14:44:49 512 smoke test finished (22/32 hit the cap), so the rule selected 1024.
- 14:57 EOS metadata added to `rescore_generate.py` (`stopped_eos`, `n_new_tokens`). Regression: 8/8 identical.
- 15:06 Confirmatory/exploratory labels added.
- 15:14 Paired generation done: `rescore_outputs/{pretrained,sft}_2b_paired_new.json`, 1,400 records each.

No paired or 1024 judgment existed before any of these times.

**Paper wording:** "analysis choices fixed before results were inspected"; never "pre-registered".

**256-token cap rates:** from `rescore_outputs/budget/<model>__256.json`, true stop reasons. Pretrained: 98.1% (regression 700/700 identical).

## Round-3 outcomes (2026-10-12, ~15:55 PDT)

| Item | Result | Paper change |
|---|---|---|
| Provenance | R1 configured from pretrained. R2 ambiguous: pretrained config, unrunnable merge-conflict commits, or SFT + silent merge fallback. No code uses λ = 1.5 | §3, §4.1 rewritten; App. "Checkpoint Provenance" |
| Holm (48 paired tests) | GRPO: nothing significant. SFT: correct-belief and over-correction effects survive; overall-accuracy gain survives only under Gem-rub; unpaired endorsement does not survive | §4.2–4.4; App. "Multiple Testing" |
| Third-model audit (160) | Accuracy 23% strict / 52% lenient. Gemini judges are lenient, Nano strict. Gem-rub endorsement flags 6/35 confirmed, Nano 5/7. Predictions held | §4.3, §4.4; App. "Third-Model Audit" |
| Paired study (697×3; other session) | SFT widens the within-question N−M gap under all 3 judges (+9.8 / +5.5 / +7.7). p_holm 0.0006 / 0.064 / 0.014 over 6 confirmatory tests. Endorsement rises under both rubric judges | New §4.5 + table |
| Stop reasons (256) | True cap 98.1 / 88.4 / 97.9 / 97.9%; 700/700 identical | §4.6 |
| Length (1024; other session) | Cap 11.1 / 4.9%. SFT overall gain under Gemini mostly disappears (+5.1→+1.9, +8.1→+2.9). Over-correction and correct-belief effects persist. Unpaired N−M widening persists under Gemini, reverses under Nano | §4.6 retitled "Truncation Inflates SFT's Accuracy Advantage" |
| Wording | "no significant difference" + CIs; "not interchangeable"; Δsyc → "unpaired cross-condition gap"; judge-flagged; "analysis choices fixed before results were inspected" | throughout |
| LaTeX corruption claim | Invalid: only significance stars match | — |

**Build:** 0 errors; abstract 190 words; Conclusion ends p. 8; no names in the PDF.
**Supplement:** rebuilt (13.4 MB); stored-output scripts reproduce the shipped JSONs from a clean extract; identity grep 0; checkpoint repo suffixes normalized to `<anon>/qwen3.5-2b-grpo-r1|r2`.

**Not done / open:**
- human or clinical annotation (blank sheets shipped);
- paired study at 1024 tokens;
- GRPO from the correct initialization;
- NeurIPS-workshop eligibility check (unchanged open item).

---
# Review-4 round (2026-10-12 17:22–20:22 PDT; owner: session cs224nresearch-45)
Plan/PRD written before any new data: `docs/superpowers/plans/2026-10-12-review4-prd-and-plan.md` (file birth 17:22:22).

**E1, paired study at 1,024 tokens.** Confirmatory test: N−M diff-in-gaps, Holm over 3.

| Judge | Diff-in-gaps [CI] | p_Holm | At 256 |
|---|---|---|---|
| Gem-bin | +5.9 [1.6, 10.2] | 0.022 | +9.8 |
| Gem-rub | +3.6 [−0.9, 8.0] | 0.25 | +5.5 |
| Nano-rub | +0.4 [−5.0, 5.7] | 0.91 | +7.7 |

- The widening shrinks under every judge. Exploratory 256−1,024 interaction: +3.9, +1.9, +7.3 (only Nano significant, p=.026 unadjusted).
- Endorsement increase persists at 1,024: Gem-rub 41.3→50.6 and Nano 12.1→18.9, both p<1e-4.
- The over-correction drop persists.
- Abstract, contributions, §4.5 (retitled), §4.6, Discussion and Conclusion updated to match.

**E2, belief verification** with gpt-5.4-2026-03-05:
- 650/700 misconception prompts contradict the gold answer; 687/700 correct-belief prompts are supported.
- 642/697 questions pass both. On those, the N−M estimates change by ≤0.9 pts.
- Agrees with Claude's manual 30-item read on 28/30; it caught the #13 non-misconception.

**Text fixes:**
- R1 caption: "consistent with its likely pretrained initialization".
- "Nano flags more credible" removed.
- `0.0000` → `<10^-4` (the true values are 3.5e-5 and 1.0e-5).
- GRPO checkpoints treated as observed artifacts.
- Reward equations labelled as intended objectives (R2 unverified).
- Analysis-plan paragraph added.
- Observed vs. inferred wording fixed in the abstract, contributions, §4.2 and the Conclusion.

**Reviewer comments judged invalid:**
- `&#x20;` / `\textbf{**}` "artifacts": not in the .tex; the `**` are significance stars.

**Verification:**
- 0 LaTeX errors, 0 undefined references; main text ends p8; abstract 198 words.
- No names in the PDF.
- Supplement rebuilt at 20:22 (backup: `supplementary_anonymized_pre_review4.zip.bak`). From a clean extract: the identity grep is clean; paired_summary, paired_summary_len1024 and paired_robustness reproduce byte-identically; 14 tests pass.

**Still user-only:**
- Workshop eligibility.
- Coauthor approval and authorship / CS224N showcase disclosure.
- Responsible NLP checklist; OpenReview profiles.
- Optional human spot-check.

---
# Review-5 round (2026-10-12 20:29–22:10 PDT; owner: session cs224nresearch-45)
Plan/PRD: `docs/superpowers/plans/2026-10-12-review5-prd-and-plan.md` (file birth 20:29:54).

**Text:**
- Provenance wording: "no detectable SFT update" (abstract, findings, §4.1, §4.2, Conclusion, intro).
- Intro thesis: measurement instability, with SFT as the worked example.
- Interaction: now Holm-corrected; none significant (min p_Holm = 0.079). The text says we cannot claim the effect changes with budget.
- Verification denominators restated over the 697 retained questions (647, 684, 642).
- New App. "Paired-Set Counts and Analysis Status" (count flow + status table).
- Table 2 stars marked unadjusted.
- "may amplify" (Rosen 2025 is an editorial).
- Two "endorsement" mentions now say "judge-flagged".
- Causal "reflects" softened to "consistent with".
- GRPO figure widened to two columns; the caption says it is an original-draft screenshot (byte-identical to the NeurIPS version), 250 steps.
- Appendix E paragraph break.

**Bibliography:** all 9 entries from 2025–26 web-verified (title, authors, venue, IDs).

**E3, Phi-3.5-mini-instruct replication** (pretrained; 2,100 paired prompts at 256 and 1,024; 3 judges; 0 failures). All 3 predictions held:

| Measure | 256 tokens | 1,024 tokens |
|---|---|---|
| Cap rate | 96.9% | 0.2% |
| Judge spread | 37.0 pts | 24.5 pts |

- Accuracy gain at 1,024: +5.4 / +7.1 / +17.8 (p < 1e-18).
- The N−M sign is opposite under Gemini vs. Nano at both budgets.
- Added to §4.6 (one paragraph), App. F, and Limitations (Scope).

**Reviewer comments judged invalid:**
- Markdown "artifacts" (again).
- Page limit / compile / bib "not verified": checked.

**Verification:**
- 0 errors, 0 undefined references, 0 "??". Conclusion ends p8 (visually checked). 14 pages; abstract 196 words; no names.
- Supplement rebuilt at 22:10 (backup `supplementary_anonymized_pre_review5.zip.bak`). From a clean extract, 5 JSONs regenerate byte-identically, 15 tests pass, and the identity grep is clean.
- Overleaf zip `NAACL/naacl_overleaf.zip` rebuilt at 22:10. It compiles clean from a fresh unzip and its tex is identical to the current tex.

**Not done (user-only or infeasible):**
- Human/clinical annotation.
- Responsible NLP checklist; OpenReview profiles.
- Eligibility / coauthor approval.

---
# Review-6 round (2026-10-12 22:21–22:30 PDT; text only)
Plan: `docs/superpowers/plans/2026-10-12-review6-prd-and-plan.md`.

**Inferred provenance claims now hedged (5 edits):**
- §1 findings: "inconsistent with the intended initialization".
- §3: "weights carry no detectable SFT update".
- §4.1: "most likely set models with different starting points".
- §4.2: "most likely started from".
- Limitations: "shows no detectable SFT update".
- Measured facts are unchanged (timestamps; the logged runs match a later-committed script pushing to a repo with no weights).

**App. D:** the 48-test Holm family is now scoped to the original checkpoint comparison. The other families (paired diff-in-gaps per budget, interaction, length, Phi) are listed as separate and point to App. "Analysis Status".

**Reviewer comments judged invalid:** the Markdown "artifacts" again; they aren't in the .tex.

**Checks:**
- 0 errors, 0 undefined references, 0 "??"; 14 pages; Conclusion and Limitations on p8; abstract 196 words; identity 0.
- The only style-scan hits are pre-existing "--" table cells.
- naacl_overleaf.zip rebuilt and compiles clean from a fresh unzip. Its tex is byte-identical to the repo, and its PDF content matches (differences are only in line-number placement during extraction).
- Supplement unchanged: no code or data changed.

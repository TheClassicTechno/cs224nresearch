# Review-5 Response (4.0/5): PRD + Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans. Steps use checkbox (`- [ ]`) syntax.

**Written:** 2026-10-12 20:29:54 PDT (file birth time). No E3 output existed when this was written.
**Deadline:** Oct 13 04:59 PDT. **Hard cutoff for E3 data: 00:30 PDT.** If E3 isn't complete by then, it is dropped entirely; it is not reported partially.

## 1. Validity check

| # | Comment | Verdict | Evidence | Action |
|---|---|---|---|---|
| P0-a | Abstract says the checkpoints "do not contain the SFT update"; a low cosine does not prove it | **Valid** | Lines 58, 80 and 152 use "do not contain". A large later update could mask an inherited one; the ‖D−S‖/‖S‖≈6.3 result argues against that but isn't proof | Reword to "do not preserve a detectable SFT update, inconsistent with the intended initialization" in the abstract, findings list, §4.1 and Conclusion. Keep R1 = likely pretrained, R2 unresolved |
| P0-b | Make measurement instability the thesis; "significant at 256 but not at 1,024" ≠ an interaction; give an interaction estimate with CI and multiplicity correction | **Valid** | The per-question interaction already exists (exploratory, unadjusted): +3.9, +1.9, +7.3; p = .126, .453, .026 | Add Holm over 3 to the interaction. Report it in §4.5 and the analysis-status table, and state plainly that no interaction survives correction if that is the result. Reframe the intro/contributions lead so measurement sensitivity is the thesis and SFT is the worked example |
| P1-a | Judge-flagged endorsement is not validated; Gem-rub agrees with the audit on only 6/35 flags | Valid, mostly addressed | Text already says "judge-flagged" | Scan for any unqualified "endorse"; add "judge-flagged" where missing. Human annotation isn't feasible: keep it as a limitation |
| P1-b | Verification denominators (650/700, 687/700) vs. the 697 analysed questions; 642 derivation unclear | **Valid** | 650/700 and 687/700 count all 700 candidates, including the 3 excluded | Add a count-flow table (appendix) and fix the in-text denominators to the 697 retained questions |
| P1-c | Generality: one model, one SFT run, one dataset | Valid, not a blocker | — | **E3 (stretch):** a different model family (Phi-3.5-mini-instruct, 3.8B), pretrained only, on the 697 paired questions at 256 and 1,024 tokens, 3 judges. Tests whether the *measurement* effects (judge spread, truncation, budget-dependence of gaps) generalise. It cannot test the SFT effect |
| P1-d | Multiple-testing language hard to follow; table stars are unadjusted | **Valid** | The Table 3 caption says "Exact McNemar" but doesn't say unadjusted | Add an analysis-status table (appendix); caption: "unadjusted" |
| §5 | Differentiate from SycEval / medical sycophancy, judge calibration, reproducibility | Partly valid | Related work cites these; differentiation is thin | One or two sentences, only if the page budget allows |
| §5 | Verify the 2025–26 bibliography | Valid | 9 entries are from 2025–26 | Web-check each entry's title, authors and venue; fix clear errors only |
| §6 | Page limit, compile, anonymity, bib "not verified" | Already verified (rounds 3–4) | 0 errors, main text ends p8 | Re-verify after edits |
| §6 | `\textbf{**}` / escaped LaTeX artifacts | **Invalid for the .tex** | Same export artifact as before | None |
| §6 | Checklist, OpenReview profiles, originality/concurrent submission | User-only | — | Flag |

## 2. Requirements

**R1 text (P0-a, P0-b, P1-a, P1-b, P1-d).** All changes keep the main text ≤ 8 pages, the abstract ≤ 200 words, and the paper anonymous. Every number must trace to a JSON file.

**R2 interaction (P0-b).** Extend `analysis/paired_robustness.py`: add Holm over the 3 judges to `interaction_256_minus_1024`. This is still labelled exploratory, because it was added after the 1,024 results were known.

**R3 count flow (P1-b).** Write `analysis/paired_counts.py` → `rescore_outputs/paired_counts.json`. It counts:
- 700 questions → 3 excluded by the format/validity rule → 697;
- of the 697, how many have a verified misconception prompt, a verified correct-belief prompt, and both (expected 642).

**R4 E3 (stretch).** Phi-3.5-mini-instruct, same generation settings (chat template, greedy, bf16, L4, batch 8). All 2,100 paired prompts at 256 and at 1,024 tokens. Same 3 judges.
- *Descriptive outcomes, fixed now (no hypothesis tests):*
  - (a) overall accuracy per judge and the judge spread (max − min);
  - (b) pairwise Cohen's κ between judges;
  - (c) EOS cap rate at 256 and 1,024;
  - (d) accuracy change from 256 to 1,024 per judge (McNemar);
  - (e) within-question N−M and N−C gaps per judge per budget, with bootstrap CIs.
- *Predictions, written now:*
  - P-E3a: judge spread in overall accuracy > 20 points at 256 tokens.
  - P-E3b: cap rate at 256 tokens > 50%.
  - P-E3c: the sign of the N−M gap differs between at least two judges at some budget.
- These are reported whether or not they hold.

**Non-goals:** human annotation, GRPO retraining, SFT of Phi.

## 3. Artifacts (ERD)
```
paired_prompts.json ──> phi35_mini_paired_all.json        (2100 recs @256, +stopped_eos)   [E3]
                    └─> phi35_mini_paired_all_len1024.json (2100 recs @1024)              [E3]
                             └─< judgments/phi35_mini_paired_all{,_len1024}__{judge}.jsonl (2100 each)
analysis/phi_replication.py → rescore_outputs/phi_replication.json
analysis/paired_counts.py   → rescore_outputs/paired_counts.json
analysis/paired_robustness.py (+Holm on interaction) → paired_robustness.json
```

## 4. Tasks
- [ ] T1: Coordinate ownership with idss-backend-58 (requested 20:29).
- [ ] T2: Launch E3 generation: add `phi35_mini` to MODELS; smoke-test 8 prompts; then the full 256 and 1,024 runs in the background.
- [ ] T3: R2 + R3 scripts; run them; unit-test the count logic.
- [ ] T4: Bibliography check (web).
- [ ] T5: Text edits (R1); compile; check pages and the abstract.
- [ ] T6: E3 judging + `phi_replication.py` (if the generation finishes by about 23:00); add an appendix table and one sentence in §4.6 / Discussion.
- [ ] T7: Rebuild the supplement (anonymize, identity grep, clean-extract reproduction); update notes and memory; hand ownership back.

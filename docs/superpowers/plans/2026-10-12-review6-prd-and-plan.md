# Review-6 Response (4.0/5, "ready after technical checks"): PRD + Plan

**Written:** 2026-10-12 ~22:22 PDT. Text-only round; no new experiments, as the review recommends.

## 1. Validity check
| # | Comment | Verdict | Evidence | Action |
|---|---|---|---|---|
| 1 | Markdown export has `\textbf{**}`, `&#x20;`, escaped underscores | **Invalid for the submission source** | A grep of acl_latex.tex finds only legitimate `$^{**}$` stars. The actual .tex compiles cleanly and the PDF was rendered and inspected. The reviewer saw a lossy export | Re-verify the compiled PDF and the Overleaf zip |
| 2 | Some sentences still say the GRPO runs definitely started from the wrong initialization | **Valid** | Line 80: "runs from the wrong initialization". Line 125: "§4.1 shows that they did not". Line 152: "different starting points". Line 188: "the pretrained model that GRPO actually started from". Line 344: "neither GRPO checkpoint contains the SFT update". (Line 321 already says "most likely"; line 152's first sentence is a hypothetical, so it's fine) | Reword to "no detectable SFT update" / "likely" / "inconsistent with the intended initialization" |
| 3 | The 48-test family is said to contain "every paired test reported in this paper", but there are also separate paired studies | **Valid** | Line 469 | "The family contains every paired test of the original checkpoint comparison (700 unpaired-condition items) …"; also point to App. "Analysis Status" for the other families |
| 4 | No human/clinical validation | Valid, already disclosed, not a blocker | Limitations | None |
| — | "Stop adding experiments" | Agreed | — | — |

## 2. Requirements
- R1: edits 2 and 3 only. The main text stays ≤ 8 pages and the abstract unchanged. Anonymous.
- R2: recompile (0 errors, 0 undefined references, Conclusion on p8); rebuild `naacl_overleaf.zip` and verify it from a fresh unzip; no supplement change needed (no data or code change).
- R3: update notes; hand ownership back.

## 3. Tasks
- [ ] T1 ownership (requested 22:21)
- [ ] T2 apply the 6 edits; grep that no definite phrasing remains
- [ ] T3 compile, check pages, render p8; rebuild and verify the Overleaf zip
- [ ] T4 notes + handback

# December 23 verification

The revised preprint and both anonymous formats share the same abstract and scientific text. NAACL SRW and EMNLP share an ACL review edition. KDD uses the ACM review class. The KDD bibliography renders conference records without documented page ranges as named venue citations. Each edition has the same 23 citation keys.

## What changed

- Corrected the survey description of MedPRESS, the budget exceptions and the source bylines. The diagram distinguishes five grading configurations across four models, plus two controls.
- Corrected the two rounded probability bounds. The largest adjusted p for the Cancer-Myth correction comparison is 0.0133787. The smallest for the controls is 0.3662344.
- Used the median of the two middle response lengths, 751.5 tokens, and distinguished signed gap changes from increases in gap magnitude.
- Kept the sensitivity analysis excluding normalized training matches in the main text. Preserved the withdrawal of the original reward claim and the separate historical coding error.
- Removed repeated research questions and hypothetical rebuttals. Technical lists, bold table labels, quotations, and the original prompt spelling marked “sic” remain for reproducibility. The human checks are planned. No grading outcome has been presented as clinical validation.

## Checks

The initial audit regenerated 21 summaries from cached records. After editing, 256 numerical comparisons and 13 regression tests passed. All four ZIPs compiled in clean directories with TeX Live 2025. For each package the extracted PDF text matched the delivered edition. The final logs had no unresolved references or overfull boxes. Fonts were embedded and no Type 3 fonts appeared. The author and institution scan passed on both review versions. All pages were inspected at overview scale. The ACL and arXiv editions start references on page 7 of 12 and KDD on page 6 of 10.

Run from the repository root with the private analysis inputs available.

    python3 review/dec23/check_tables.py
    python3 -m pytest -q SRW api_review
    python3 review/dec23/build.py
    python3 review/dec23/validate.py

The confirmed arXiv author order is Juli Huang, Michael Li, Jillian Chang. Obtain all authors’ consent before submission. No external submission, human labeling, new model grading or retraining took place.

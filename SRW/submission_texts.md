# NAACL 2027 SRW: text to paste into OpenReview (drafted 2026-12-17)

Deadline: 2027-01-11 23:59 AoE. Long paper, non-archival, research paper track.

## Abstract (plain text of the paper's abstract; FINAL SENTENCE STILL PENDING the human labels)

Studies of sycophancy in medical question answering usually grade answers with a single LLM judge and generate them under a fixed token budget. We ask whether these two choices can change the conclusion. We fine-tune Qwen3.5-2B on medical questions that state true or false beliefs and re-score the same answers with five judges from two providers, at two budgets. The judges disagree by up to 53 points on identical answers. A 2x2 control shows that the judge model matters far more than the wording of the two prompts we tested. The split is not between providers: the small Gemini 2.5 Flash-Lite judges accept far more answers than the others and agree weakly with them (kappa <= 0.30), while the larger judges from both providers, gpt-5 and Gemini 3.1 Pro, agree with the stricter gpt-5-nano and with each other (kappa 0.63-0.76). The token budget matters as much: at 256 tokens most answers are cut off, and whether fine-tuning appears to improve accuracy depends on the judge. Some effects are robust nonetheless. Fine-tuning reduces over-correction of true beliefs and, on the physician-verified Cancer-Myth benchmark, lowers the correction of false presuppositions under every judge. [ONE SENTENCE ON WHAT THE HUMAN LABELS SHOW - add after labelling] We recommend that sycophancy studies report several judges, not only small low-cost ones, a human-labelled sample of their disagreements, and stop reasons.

Keep this identical to the abstract in SRW/acl_latex.tex. If the Gemini Pro result (Addendum C) changes the
"sides with its own provider" or Limitations wording, update both.

## Disclosure of related / prior submissions (submission form field)

An earlier version of this work was submitted to ACL Rolling Review (October 2026 cycle) and was desk rejected
without reviews. The present paper is a substantial revision: the earlier version's central claim about GRPO
training has been withdrawn, and the paper has been rewritten as a study of how the choice of LLM judge and the
generation budget affect conclusions about medical sycophancy, with new experiments (additional judges, a
prompt-swap control, a 1,024-token budget, paired belief conditions, the Cancer-Myth benchmark, and human labels).
It is not under review at any other venue.

(Edit the last sentence if you send it anywhere else while it is under review.)

## Checklist for you (Claude cannot do these)
- [ ] Proof of student status for the first author (student ID or enrolment letter) uploaded on OpenReview
- [ ] All authors have OpenReview profiles
- [ ] Choose: long paper, non-archival
- [ ] Human labels done (both annotators, then adjudication) -> Claude fills the 12 \pending placeholders from the results

## Anonymity check (Claude, 2026-12-17, on SRW/acl_latex.pdf built 2026-12-11)
- Author field "Anonymous submission"; PDF metadata Title/Author/Subject/Keywords empty.
- No author names, usernames (technojules, TheClassicTechno), institution, course name, URLs, model repo links,
  or acknowledgements in the PDF text or the .tex source. ("Huang" appears only in a cited reference.)
- Re-run this check on the final PDF after the last edits.

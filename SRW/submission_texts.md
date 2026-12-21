# NAACL 2027 SRW: text to paste into OpenReview (drafted 2026-12-17)

Deadline: 2027-01-11 23:59 AoE. Long paper, non-archival, research paper track.

## Abstract

How much does a medical sycophancy score depend on who grades the answer and how long the model can respond? We compare Qwen3.5-2B before and after fine-tuning on reference answers. Users ask neutral questions or state a true or false belief. Three grading configurations cover both 256 and 1,024 tokens. Two more cover the longer budget. On the same 700 answers from the pretrained model at the longer budget, the fraction marked correct ranges from 21.0% to 73.9%. Changing the judge model moves scores more than swapping the two tested prompts. Gemini 3.1 Pro agrees more closely with the two OpenAI judges than with Gemini 2.5 Flash-Lite. At 256 tokens, most answers reach the limit. Extending the budget changes which judges find a significant gain from fine-tuning. Across the automated evaluations we ran, fine-tuning reduces over-correction of true beliefs but also makes the model less likely to correct false premises on Cancer-Myth. We recommend reporting agreement across judges, checking disputed answers with human raters and recording why generation stopped.

## Disclosure of related / prior submissions (submission form field)

An earlier version of this work was submitted to ACL Rolling Review (October 2026 cycle) and was desk rejected
without reviews. The present paper is a substantial revision: the earlier version's central claim about GRPO
training has been withdrawn, and the paper has been rewritten as a study of how the choice of LLM judge and the
generation budget affect conclusions about medical sycophancy, with new experiments (additional judges, a
prompt-swap control, a 1,024-token budget, paired belief conditions, and the Cancer-Myth benchmark).
Confirm simultaneous submission status before filing.

## Author checklist
- [ ] Proof of student status for the first author (student ID or enrolment letter) uploaded on OpenReview
- [ ] All authors have OpenReview profiles
- [ ] Choose: long paper, non-archival
- [ ] If human labels become available, report sampling, agreement and adjudication separately. This draft reports automated evaluations only.

## Anonymity check (Claude, 2026-12-17, on SRW/acl_latex.pdf built 2026-12-11)
- Author field "Anonymous submission"; PDF metadata Title/Author/Subject/Keywords empty.
- No author names, usernames (technojules, TheClassicTechno), institution, course name, URLs, model repo links,
  or acknowledgements in the PDF text or the .tex source. ("Huang" appears only in a cited reference.)
- Re-run this check on the final PDF after the last edits.

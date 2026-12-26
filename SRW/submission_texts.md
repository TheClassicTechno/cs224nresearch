# NAACL 2027 SRW: text to paste into OpenReview (updated 2026-12-25)

Deadline: 2027-01-11 23:59 AoE. Long paper, non-archival, research paper track.

## Abstract

How much does a medical sycophancy score depend on who grades the answer and how long the model can respond? We evaluated Qwen3.5-2B before and after supervised fine-tuning on reference answers. We asked medical questions with and without a stated belief. In the main analysis at 1,024 tokens, we graded the same 700 answers from the pretrained model five ways. The share marked correct ranged from 21.0% to 73.9%. Changing the grading model shifted scores more than swapping the two rubrics we tested. At 256 tokens, 98.1% of pretrained answers and 88.4% of fine-tuned answers reached the limit. At 1,024 tokens, the estimated gain from fine-tuning shrank under two graders and grew under a third. Evidence for this difference weakened when we excluded questions shared with training. In a separate experiment, both fine-tuned checkpoints hit the limit less often than the pretrained model at 512 tokens and more often at 2,048. After fine-tuning, graders flagged fewer unwarranted corrections of true beliefs. On Cancer-Myth, all three graders also credited the model with fewer corrections of false premises. Human raters have yet to assess these answers.

## Disclosure of related / prior submissions (submission form field)

An earlier version was desk rejected without reviews in the October 2026 ACL Rolling Review cycle. An earlier workshop submission to NeurIPS BiAlign was also rejected. The revised study focuses on grader choice and response limits. It adds grading configurations, rubric swaps and a Cancer-Myth evaluation. A second fine-tuning run tests how often responses reach four token limits. The original GRPO claim has been withdrawn. The appendix describes a separate reward-training experiment and its implementation error.

## Author checklist
- [ ] Verify current review status and declare the actual preprint status on the submission date.
- [ ] Verify the conference author list, OpenReview profiles and first-author student-status documentation.
- [ ] Select the non-archival long research paper option if pursuing later publication.
- [ ] The study reports automated evaluations only. Update the abstract if human results are added.

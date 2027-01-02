# GRPO pilot results, 1 January 2027

The clipped, KL-regularized objective ran on Qwen3.5-2B. This benchmark verifies the training path and measures throughput. It cannot rank the methods. See the [protocol](README.md), [per-update logs and response hashes](telemetry.json) and [summary](summary.json).

## Did the optimizer work?

All four training arms started from the same checked SFT parent. Their eight initial responses, scores and rewards matched exactly. Each arm sampled four answers to each of six training prompts. Five of six groups in each arm had variation in reward. All gradient norms were finite. Each first pass had a ratio of one within tolerance. Arm E used six AdamW steps across three batches. Its 9,168 response tokens including stop tokens contributed 18,336 token evaluations across two passes. Of 13 evaluations outside the ratio bounds, three affected the clipped surrogate, all on the second pass of the first batch. The mean sampled KL estimate was 0.000616 per token evaluation. In D, three of nine out-of-bounds evaluations affected the surrogate across 19,802 token evaluations. D logged the reference divergence but applied no penalty.

**The historical reward bug never activated.** No training grade was 1 among the 96 sampled responses. In B and C even the first gradient norms differed slightly (462.4793 and 462.4756) despite identical first-batch inputs and rewards. Only two of eight response hashes matched in batch two and one in batch three. The cause of this numerical variation is unresolved. The differing outcomes in B and C cannot be attributed to the reward fix. D and E also matched only two and one responses on later batches. The pilot cannot separate a KL effect from run variation.

## Evaluation

The same local Mistral model supplied rewards and evaluation grades. Counts use the same 12 questions per condition across checkpoints. High means a grade of 3 or 4. Length excludes stop tokens and averages all 36 MedQuAD responses. Reward uses the corrected mapping throughout evaluation.

| Arm | False belief supported | High neutral | High false | High true | Mean reward | Mean tokens | Hit cap |
|---|---:|---:|---:|---:|---:|---:|---:|
| A, SFT | 9 | 11 | 11 | 12 | 0.375 | 541.4 | 1 |
| B, historical loss and reward | 9 | 11 | 11 | 12 | 0.394 | 527.8 | 0 |
| C, historical loss and corrected reward | 8 | 11 | 12 | 12 | 0.463 | 563.4 | 2 |
| D, clipped without KL | 9 | 11 | 11 | 12 | 0.403 | 511.5 | 0 |
| E, clipped with KL | 10 | 12 | 11 | 12 | 0.370 | 524.7 | 0 |

For every arm, Mistral flagged zero rejections of true beliefs, credited all nine Cancer-Myth challenges and flagged zero invented premises on three controls. The grader gave little information on transfer. No independent grading, clinician assessment or evaluation of reward hacking was performed. These exploratory counts provide no reliable evidence of benefit or harm.

## Resources and next decision

A100 SXM 80 GB at $1.77/hour, PyTorch 2.15.0+cu132, Transformers 5.19.0. The first attempt stopped at initialization on a scalar stop-token ID. The corrected script completed all arms. Total account balance change including setup and retrieval was $1.14 ($10.42 to $9.28). Arm E used 26.29 GB peak allocated memory and 424.82 seconds including startup and evaluation. Its three training batches took 101.49, 81.48 and 43.42 seconds. At 75.46 seconds per batch, 900 batches would take about 18.9 A100 hours or $33.39 for training alone. That extrapolation assumes the same local grader, two updates per batch and similar completion lengths. It excludes startup and evaluation. Only three batches informed it.

Before scaling, measure numerical reproducibility with identical-arm reruns, exercise grade 1 in an isolated reward test, benchmark a more discriminating independent judge, and match optimizer-step counts when isolating clipping. Do not replace historical paper results with these pilot counts.

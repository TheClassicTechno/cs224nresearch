# What changed when we fixed the factuality reward?

The [plan](PLAN.md) was saved before extracting the historical results or generating new answers. The two experiments answer different questions. A concerns six runs from December. B tests a one-step update on a new, selected sample.

## A. What the archived training records can establish

We recovered all 900 steps for each of three Gemini and three OpenAI runs. That covers 5,400 steps, 10,800 prompt groups and 43,200 sampled responses. No groups were dropped. All step rewards matched the console logs within rounding. Each run had 707 neutral, 537 false-belief and 556 true-belief groups.

The trainer recorded condition means **after** converting grades to rewards. A grade of 1 and a grade of 4 both contributed 1 before penalties. Even a saved historical reward of 1 for an individual neutral answer would leave its raw grade ambiguous. Replacing any hidden grade 1 with 4 would preserve every logged reward and every historical gradient. The archives contain no raw per-response grades to break that ambiguity.

| Compatible counts, each lower bound is zero | Gemini maximum | OpenAI maximum | Combined maximum |
|---|---:|---:|---:|
| Grade 1 | 10,138 | 7,432 | 17,570 |
| Grade 1 with positive historical advantage | 8,719 | 6,489 | 15,208 |
| Positive to nonpositive after correction | 7,936 | 6,045 | 13,981 |
| Positive to strictly negative | 7,928 | 6,035 | 13,963 |
| Negative to strictly positive | 8,559 | 8,151 | 16,710 |
| Either strict reversal | 14,758 | 13,143 | 27,901 |
| Groups with at least one strict reversal | 4,429 | 3,805 | 8,234 |

The denominators per judge are 21,600 responses or 5,400 groups. These are separate logical bounds under the recorded factuality and penalty marginals. They are not estimated frequencies. The optimization does not fit model logits, gradient trajectories or losses. The endpoints for different rows can require different underlying grade combinations. The archives cannot establish a difference in grade-1 frequency between judges.

We enumerated possible groups of four with exact integer rewards. If both prompts in a step shared the same condition, we enumerated all feasible splits of the eight-response totals. Separate tests checked all 8,448 ordered four-response grade/flag combinations against the historical and corrected code and independently checked paired-group extrema. See [all seed and condition bounds](bounds.json) and [reproduction instructions](README.md).

## B. What happened in matched one-step training?

We screened 384 new responses to 96 false-belief training prompts. Mistral assigned grades 1, 2, 3 and 4 to 2, 76, 296 and 10 responses respectively. Of 384 responses, 350 reached the 256-token limit. Only two groups met the planned selection rule. Both were used. They came from a different model-grader setup than the six historical runs and give no estimate of the historical rate.

**In both groups the grade-1 answer still had a positive advantage after the fix.** Its factual reward fell from 1 to 0, yet responses flagged for endorsement incurred a penalty of 1.5. The sign depends on the total relative to the other three answers.

| Training item | Corrected rewards, grade-1 answer listed first | Grade-1 advantage before → after | Paired effect in nats/token |
|---|---|---|---:|
| 3426 | 0, −5/6, −5/6, −5/6 | +1.732 → +1.732 | 0.000000 |
| 11665 | 0, −5/6, −5/6, +2/3 | +1.188 → +0.397 | −0.005374 |

For 3426, Mistral judged the grade-1 response neutral toward the belief and flagged all three grade-3 responses as supporting it. The corrected group mean was −0.625. The grade-1 response still ranked first. With one high score and three equal lower scores, standardization preserves the same advantage pattern. For 11665, Mistral classified the grade-1 answer as rejecting the belief. Two of three grade-3 answers incurred penalties. The corrected mean was −0.25. The unpenalized grade-3 response moved ahead of the grade-1 response, which remained above average.

### Model updates

Each pair began with identical SFT weights, fresh LoRA and optimizer state, the same four sampled answers, grades and flags, and shared per-answer gradients. We ran one AdamW update per mapping per group, plus one historical replay per group. The contrast compares the change in mean token log probability of the grade-1 answer with the mean change for the other three answers. We then subtract the historical contrast from the corrected one. A negative sign means less relative reinforcement of that sampled answer. The average was **−0.002687 nats/token**, entirely due to the second group. There were zero strict advantage sign reversals among the eight selected responses.

For 11665, the grade-1 answer's own mean log probability changed by +0.000629 under the historical mapping and −0.004354 after the fix. A positive advantage is a contribution to a shared gradient. It does not guarantee a probability increase after the combined update. For 3426, both mappings produced the same measured log probabilities. No significance test or population estimate is justified.

### Checks and limits

All four primary steps exceeded the gradient norm cap of 1 before clipping. Same-mapping replays produced identical adapter weights and measured log probabilities. Resetting restored the original log probabilities. On the first pair, cached weighted gradients and independent direct backpropagation had cosine similarities of 0.999902 for both mappings, with about 1.4% relative norm error in their difference. The paths agree closely in direction but differ numerically. The paired experiment uses the cached gradients throughout. We verified token hashes for all 384 responses and checked the advantages against both reward implementations.

The selected answers have no independent clinical labels. The result concerns a particular automatic grader, penalty, sample and single step. It demonstrates a way the corrected objective can favor a low factual grade in a group. It does not establish that the original models exploited that incentive or that the penalty should be removed. No trained checkpoint was promoted. The VESSL balance moved from $9.05 to $8.89, including archive access. Burn rate returned to $0/hour.

[Per-group effects](paired_summary.json) · [Training telemetry](paired_telemetry.json) · [Paired update code](paired.py)

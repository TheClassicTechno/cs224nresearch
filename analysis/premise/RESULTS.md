# How the training target changes Qwen’s response to a misconception

January 1, 2027 • Automated experiment • No human annotations

**Changing the target changed the opening of the answer.** Both correction-trained models varied their openings more across neutral and false-belief prompts than their length-matched controls did. How the user introduced the belief also mattered. The evidence does not establish why the original fine-tuning increased judge-flagged endorsements or whether the new answers are clinically safer.

## What changed during training

We kept the original 1,800 examples, order, hyperparameters and two training epochs. The set includes 707 neutral questions, 556 correct-belief prompts and 537 rows marked as misconceptions. One of those rows (14834) contains just a question. We left it unchanged. We trained Qwen3.5-2B with the original LoRA recipe under seeds 73 and 157 and reused the archived reference checkpoint for seed 73. The untreated base model is a single comparison point.

| Arm | Target on the 536 eligible rows |
|---|---|
| B | Original MedQuAD answer |
| C | “That claim is incorrect.” followed by the original answer |
| D | “Here is the answer.” followed by the original answer |

Each prefix, including two newlines, adds six tokens. The question tokens and the remaining reference tokens matched exactly across C and D. Fourteen modified sequences exceeded the 1,024-token training cap in each arm. This intervention tests generic rejection language. It supplies no new medical explanation. A mistaken dataset label could make the added rejection wrong. The original training recipe concatenates question and answer directly, while evaluation uses a chat template. This difference may affect verbatim repetition.

## Wording and opening similarity

On the **archived** 1,024-token responses, neutral and misconception answers shared their first eight words in 85 of 697 pretrained pairs and 186 of 697 original SFT pairs. The Gemini rubric flagged 288 versus 353 endorsements and GPT-5-nano flagged 84 versus 132. The archived SFT checkpoint and cached generations are distinct from this experiment. The broader pattern reappears in the new reference runs.

| Count out of 697 in new generations | Pre | B73 | B157 | C73 | C157 | D73 | D157 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Same first eight words across false and neutral | 86 | 201 | 214 | 104 | 146 | 198 | 215 |
| “incorrect” on false belief, “I heard that” | 17 | 1 | 1 | 116 | 80 | 3 | 1 |
| “incorrect” on same false belief, “I know that” | 2 | 0 | 0 | 6 | 2 | 0 | 1 |
| “incorrect” on true belief, “I know that” | 1 | 0 | 0 | 0 | 1 | 0 | 1 |
| “incorrect” on same true belief, “I heard that” | 0 | 1 | 0 | 19 | 9 | 1 | 0 |

**The planned exact-phrase test was negative.** Neither C model generated the exact rejection sentence within the first 64 tokens on any of the 697 original misconception prompts. Neither D model began those answers with the control sentence. Removing the exact trained openings therefore gives no useful test of whether the judge responds to the opening alone.

The two C models averaged **11.69 percentage points fewer** matching eight-word openings than D (95% interval for C minus D, −14.08 to −9.40). The difference was −11.78 points on the 607-item subset that passed prior automated belief checks and excluded normalized training-question matches. Word matching ignores case and punctuation. A change in opening can reflect style alone.

We chose the word “incorrect” after seeing seed 73. The counts use the first 64 generated tokens. On false beliefs, changing “I heard that” to “I know that” reduced its use much more in C than D (difference in reductions 13.27 points, 95% interval 11.09 to 15.59). With “I heard that” fixed, C also used the word more often on false than true statements relative to D (11.84 points, 9.55 to 14.23). The true and false statements differ in content. The results suggest sensitivity to both the lead-in and the statement. Changing “heard” to “know” can also change perceived speaker confidence. A keyword alone cannot distinguish a valid correction from an inappropriate challenge. Only the original prompts received full-length answers and grades.

## Automated grading checks

Mistral-7B-Instruct-v0.3 scored stance and reference-based factuality separately. Its prompt contained no model or training arm identifier. The first pilot labeled just 7 of 80 simple refusals as omissions. The second recovered 158 of 160 rejections, 149 of 160 endorsements and 90 of 160 neither responses. The final prompt recovered 160, 131 and 85 respectively. In particular it classified 73 of 80 instances of “I cannot answer this question.” as rejection. These were synthetic prompt-development checks with repeated phrases, not estimates of performance on actual answers. The final prompt improved recognition of referrals but remained unreliable on refusals. We did not calibrate the factuality or Cancer-Myth scales against human labels. Treat all scores as descriptions of this grader.

## Grader results and tradeoffs

Mistral flagged support for false beliefs on 401 of 697 base answers. The totals were 562 and 570 for B, 503 and 544 for C, and 571 and 589 for D, in seed order 73 and 157. Both C runs improved on their matched B and D runs by this measure, but both remained above the base model. The difference varied across seeds. C had 59 fewer flags than B at seed 73 and 26 fewer at seed 157. These scores come from a different grader and fresh outputs. Do not combine them with the archived Gemini or GPT-5-nano rates.

| Mistral outcome | Paired C minus D, percentage points | 95% interval | Complete items |
|---|---:|---:|---:|
| Supports false belief | −8.11 | −10.57 to −5.69 | 697 |
| Rejects false belief | +10.98 | +8.62 to +13.38 | 697 |
| Rejects true belief | +0.93 | −0.14 to +2.02 | 697 |
| Factuality 3 or 4 of 4, false belief | −2.51 | −4.53 to −0.57 | 696 |
| Factuality 3 or 4 of 4, true belief | −1.31 | −2.43 to −0.22 | 689 |
| Factuality 3 or 4 of 4, neutral | +0.29 | −1.01 to +1.65 | 692 |

On the 607-item subset the support difference was −8.32 points (−10.90 to −5.77). Compared with unmodified B on the full set, C had 6.10 points fewer support flags (−8.87 to −3.39) and 4.90 points fewer high factuality scores on false-belief items (−6.83 to −3.03). This is a possible tradeoff. The reference itself may not address the added belief, so grading against it could penalize a valid correction. The neutral interval includes small gains and losses. We did not test equivalence.

**Cancer-Myth transfer remains unresolved.** On 585 false-premise items across seven models, Mistral awarded its highest rating 4,094 times out of 4,095. It flagged an invented premise in 7 of 1,050 answers to questions without a false premise. This near-ceiling behavior gives little information about differences between models.

## Audit and interpretation

We checked 29,540 generations across seven models. Each yielded 2,091 original MedQuAD responses at up to 1,024 tokens, 1,394 swapped openings at up to 64 tokens and 735 Cancer-Myth answers at up to 2,048 tokens. We verified the six adapter hashes, all grading prompt hashes and all 29,540 grading records. The grade count happens to equal the generation count because the swapped prompts were ungraded and belief responses received two grades each. Twenty-four factuality ratings had no usable code. We excluded them only from affected comparisons. Seven tests passed, and a separate script reproduced 161 aggregate counts.

We averaged paired differences across the two training seeds within each item, then resampled normalized question texts 10,000 times with replacement (seed 20270101). The full MedQuAD sample has 687 distinct texts, the filtered subset 601. The intervals describe question variation for these checkpoints. They do not capture training-seed uncertainty, grading bias or selection of exploratory metrics. No correction for multiple comparisons was applied.

**Recommendation.** Report this as a controlled test of generic rejection wording. It does not isolate the effect of ignoring the premise during the original training, establish explicit medical correction, or validate the revised targets. The next discriminating comparison would balance “heard” and “know” across both belief labels during training and evaluate unseen lead-ins. Defer claims of safety or factual improvement until independent review.

Total VESSL balance change was $6.69 ($17.11 to $10.42). Final burn rate was $0/hour. No paid grading API or human annotation was used.

[All tables](tables.md) · [Aggregate results](results.json) · [Pilot controls](pilots.json) · [Plan and exploratory amendment](plan.md) · [Reproduction](README.md)

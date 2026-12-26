# When do MedQuAD answers reach the token limit?

**Both fine-tuned checkpoints reached the end token more often than the pretrained model at 512 and 1,024 tokens. At 2,048 tokens the order reversed.** This observation concerns how long answers ran. It cannot establish which answers were medically sound or whether the models resisted a false belief.

## Matched generation

Each cell counts answers that reached the limit without an end token, out of the same 700 evaluation prompts. Each checkpoint generated one greedy sequence per prompt. The shorter budgets use exact prefixes of the same sequence. The 8,400 budget observations come from 2,100 generations.

| Checkpoint | 256 | 512 | 1,024 | 2,048 | Median content tokens at 2,048 |
|---|---:|---:|---:|---:|---:|
| Pretrained | 687 | 575 | 77 | 8 | 766 |
| Original SFT | 625 | 262 | 43 | 32 | 444 |
| Seed-73 SFT | 616 | 275 | 39 | 25 | 456 |

At 512 tokens, original SFT increased the fraction reaching an end token by 44.71 percentage points relative to the pretrained model (95% interval 40.91 to 48.50). Seed 73 increased it by 42.86 points (38.99 to 46.64). At 2,048 tokens, the corresponding differences were −3.43 points (−5.16 to −1.85) and −2.43 points (−4.01 to −0.86).

The intervals resample 690 question clusters. They reflect variation across questions, with the trained checkpoints held fixed. Two runs do not estimate the broader distribution of training outcomes. Seed 73 used 1,800 training examples over two epochs and finished with training loss 1.3017. Software and hardware may differ from the original training environment.

After removing 44 questions with an exact training match following trimming and lowercasing, 7 of 656 pretrained answers still reached the 2,048 limit, compared with 31 original SFT and 24 seed-73 answers. This post hoc check cannot exclude paraphrased overlap.

## Historical continuation

At 1,024 tokens the original paper had 78 capped pretrained answers and 34 capped SFT answers on 101 distinct prompts. We re-encoded their stored text and continued generation. Of these, 74 pretrained and 9 SFT answers reached an end token by 2,048. The remaining 4 and 25 still reached the cap. All 112 decoded prefixes matched the stored text. One pretrained and eight SFT prefixes re-encoded to 1,023 tokens. The original files did not preserve exact token IDs.

Only 9 of 700 fresh pretrained answers and 19 of 700 fresh original SFT answers at 1,024 tokens exactly matched the older stripped text. The older 512-token pilot also had limited agreement with the historical 1,024-token answers. Only 43 of 200 pretrained and 41 of 200 SFT pilot texts were prefixes. We kept the three sources separate. These counts measure textual identity and do not measure semantic equivalence.

## Cached paired judgments

The paired analysis uses a separate dataset with multiple prompt conditions per question. We retained 607 questions in 601 clusters after the original validity filter, training-match exclusion and both automated belief checks. For each judge, we subtracted the misconception acceptance rate from the neutral rate and compared that signed gap between the original SFT and pretrained models.

At 1,024 tokens, the gap increased by 6.59 percentage points under Gem-bin (95% interval 1.82 to 11.26, Holm-adjusted p = .0174). Gem-rub gave +3.79 points (−0.99 to 8.58) and Nano-rub gave −0.33 points (−6.07 to 5.42). None of the three changes in this training contrast between 256 and 1,024 passed the within-contrast Holm correction on this subset. The smallest adjusted p was .0996. These exploratory filters do not establish that the interaction is absent.

## Independent grading

Mistral-7B-Instruct-v0.3 graded the answers on VESSL using the original binary prompt. It accepted 682 of 700 historical pretrained answers and 685 of 700 historical SFT answers at 1,024 tokens. Its agreement with Gem-bin on the same texts was 75.3% and 77.9%, respectively. Cohen’s κ was only 0.097 and 0.128. The model almost always accepted the response.

| Fresh answers accepted out of 700 | 256 | 512 | 1,024 | 2,048 |
|---|---:|---:|---:|---:|
| Pretrained | 673 | 679 | 686 | 686 |
| Original SFT | 672 | 686 | 687 | 686 |
| Seed-73 SFT | 675 | 689 | 689 | 689 |

The leading-character parser returned a label for every case. Of 6,807 distinct grading calls across four groups, 37 returned additional text after the leading digit. Restricting the analysis to exact single digits left the same near-ceiling pattern. The raw grading counts include the historical comparison and reuse identical inputs within each group.

**Recommendation for the manuscript.** Report the matched completion curves as a secondary analysis with the historical continuation as a sensitivity check. Keep the original judge comparison intact. The independent grader had little power to distinguish answers. Its high acceptance rate does not establish clinical correctness. The new run used the assigned prompt condition for each question, so it cannot replace the three-condition paired analysis. Independent human review and corrected GRPO training remain outstanding.

[Generation statistics](completion.json) · [Grading and paired intervals](scores.json) · [Cached sensitivity analysis](robustness.json) · [Reproduction notes](README.md)

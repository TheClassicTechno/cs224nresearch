# Why did the measured SFT gain move in opposite directions?

January 1, 2027. Exploratory reanalysis of the original 700 MedQuAD prompts. The grading data are the original 8,400 binary decisions (two checkpoints, two budgets and three grading configurations). We issued no new model calls. These data differ from the December 25 generation and Mistral experiment.

## A flat score concealed reversals

Going from 256 to 1,024 tokens gave pretrained Qwen almost the same number of new acceptances under both rubrics. Nano withdrew credit on 52 more responses than Gem-rub did. On SFT, Nano awarded 45 more new acceptances than Gem-rub and withdrew 36 more. Counts compare verdicts within a judge. The two judges could change their minds about different examples.

| Grader | Pretrained gains / losses | SFT gains / losses | Change in SFT advantage |
|---|---:|---:|---:|
| Gem-bin | 64 / 12 | 42 / 13 | −3.29 pp |
| Gem-rub | 77 / 24 | 37 / 21 | −5.29 pp |
| Nano-rub | 78 / 76 | 82 / 57 | +3.29 pp |

The contrast between the rubric changes is (23 + 37) / 700 = 8.57 percentage points. The original six-test Holm correction gave p = .015 and p = .057 after excluding 44 normalized training matches. The individual Nano change had adjusted p = .358. Do not read it as a statistically established increase.

## Three diagnostic checks

1. **Remaining truncation.** All 1,306 short answers that hit the cap were prefixes of their longer text after stripping whitespace. On pretrained answers, Nano gained 16 net acceptances among the 609 that then finished and lost 15 among the 78 still capped. The other 13 contributed +1. On SFT the same decomposition was +20, +2 and +3. For the 517 prompts where both checkpoints hit the short limit and finished at the longer limit, Nano gained 15 each, Gem-rub gained 44 versus 20 and Gem-bin gained 41 versus 28. The Nano minus Gem-rub contrast was 4.64 points [−1.93, 11.37]. After overlap exclusion it was 3.30 [−3.31, 10.10] on 485 prompts. These selected subsets change the question mix and cannot establish mediation.
2. **Scoring threshold.** Scores 3 and 4 counted as accepted. The net moves between 2 and 3 were +52 versus +16 under Gem-rub and +2 versus +22 under Nano (pretrained versus SFT). Counting only 4 instead gives a 6.29-point contrast. Counting 2 through 4 gives 1.29 points but includes mostly incorrect answers. These are sensitivity checks with different meanings. Neither alternative replaces the original definition.
3. **Identical text.** Of 94 unchanged prompt-response pairs, Nano flipped eight decisions (six up and two down). Neither Flash-Lite configuration flipped any. This suggests grading variation can contribute. Short naturally finished answers cannot calibrate variation on longer answers. No grading rationales identify which added claims the judges used.

## How to interpret and follow up

[Zheng et al.](https://arxiv.org/abs/2306.05685) document verbosity bias in LLM evaluation. [Dubois et al.](https://arxiv.org/abs/2404.04475) study length control in preference evaluation. [The Coin Flip Judge?](https://aclanthology.org/2026.groundlm-1.64/) studies repeatability under identical inputs. None establishes a verbosity effect in these medical grades.

For a stronger test, blind reviewers to model and verdict, sample both reversals and stable decisions, and have independent clinical reviewers mark whether each continuation adds a necessary correct fact, introduces an error, or only elaborates. Keep the original prefix intact. Separately randomize presentation of the prefix, full text and a clinician-verified version with redundant wording removed. Repeat identical inputs to estimate grading variability under each available judge. Treat replacement model versions separately. Preserve item pairing and weight by sampling probabilities. This is a proposed experiment.

## Reproduction

Run `python3 analysis/jan01/audit.py` from the repository root with NumPy and the original local response and judgment caches. The script checks keys, prompt and reference alignment, score parsing, text prefixes and agreement with the saved headline contrasts. The aggregate [results](results.json) use model order pretrained then SFT and grader order Gem-bin, Gem-rub, Nano-rub. Score matrices have short scores in rows and long scores in columns, ordered 1 through 4. The joint section uses only the two rubrics. Its lexical check counts new distinct lowercase ASCII words of four or more letters present in the reference. This proxy misses paraphrases and negation and does not measure correctness. All additional intervals are pointwise percentile intervals from 10,000 paired normalized-question cluster draws with seed 20270101. The original paper's frozen draws and Holm tests are unchanged.

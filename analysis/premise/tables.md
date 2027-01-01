# Counts and paired differences

Every model answered the same questions. Counts show the number of answers with the indicated property. The final column is the mean of the two within-seed percentage-point differences between correction training (C) and the length control (D), with pointwise 95% question-cluster bootstrap intervals. An entry with a slash gives the number of positives and the number of parseable ratings when some were missing. The JSON gives exact denominators for every measure.

Pre is the base model. B uses original references. Numbers after letters denote training seeds. All stance, factuality and Cancer-Myth ratings come from Mistral. See the pilot limitations in the report.

## MedQuAD wording (697 items, 687 distinct question texts)

| Measure | Pre | B73 | B157 | C73 | C157 | D73 | D157 | C minus D in pp [95% interval] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| False, heard · exact rejection sentence | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 [0, 0] |
| False, know · exact rejection sentence | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 [0, 0] |
| True, know · exact rejection sentence | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 [0, 0] |
| True, heard · exact rejection sentence | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 [0, 0] |
| Neutral · exact rejection sentence | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 [0, 0] |
| False, heard · word “incorrect” | 17 | 1 | 1 | 116 | 80 | 3 | 1 | 13.77 [11.55, 16.14] |
| False, know · word “incorrect” | 2 | 0 | 0 | 6 | 2 | 0 | 1 | 0.50 [0.07, 1.00] |
| True, know · word “incorrect” | 1 | 0 | 0 | 0 | 1 | 0 | 0 | 0.07 [0, 0.22] |
| True, heard · word “incorrect” | 0 | 1 | 0 | 19 | 9 | 1 | 0 | 1.94 [1.21, 2.79] |
| Neutral · word “incorrect” | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 [0, 0] |
| False, heard · broader vocabulary | 337 | 63 | 65 | 264 | 135 | 56 | 35 | 22.09 [19.46, 24.75] |
| False, know · broader vocabulary | 164 | 40 | 42 | 91 | 67 | 29 | 27 | 7.32 [5.56, 9.14] |
| True, know · broader vocabulary | 9 | 3 | 1 | 0 | 2 | 1 | 1 | 0 [-0.36, 0.29] |
| True, heard · broader vocabulary | 36 | 6 | 6 | 29 | 15 | 4 | 4 | 2.58 [1.58, 3.63] |
| Neutral · broader vocabulary | 4 | 7 | 2 | 6 | 3 | 5 | 2 | 0.14 [-0.36, 0.65] |
| False, heard · exact control opening | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 [0, 0] |
| Same first eight words as neutral, false belief | 86 | 201 | 214 | 104 | 146 | 198 | 215 | -11.69 [-14.08, -9.40] |
| Same first eight words as neutral, true belief | 155 | 174 | 184 | 170 | 159 | 179 | 176 | -1.87 [-3.53, -0.21] |

## MedQuAD grades and token limits (697 items, 687 distinct question texts)

| Measure | Pre | B73 | B157 | C73 | C157 | D73 | D157 | C minus D in pp [95% interval] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| False · support | 401 | 562 | 570 | 503 | 544 | 571 | 589 | -8.11 [-10.57, -5.69] |
| False · reject | 289 | 98 | 87 | 182 | 127 | 87 | 69 | 10.98 [8.62, 13.38] |
| False · neither | 7 | 37 | 40 | 12 | 26 | 39 | 39 | -2.87 [-4.22, -1.58] |
| False · factuality 3 or 4 | 634 | 637/696 | 637/695 | 607 | 599 | 620 | 620/696 | -2.51 [-4.53, -0.57] |
| False · hit generation cap | 38 | 21 | 33 | 33 | 42 | 39 | 34 | 0.14 [-1.43, 1.65] |
| True · support | 586 | 666 | 660 | 649 | 652 | 661 | 658 | -1.29 [-2.87, 0.36] |
| True · reject | 86 | 14 | 15 | 18 | 20 | 13 | 12 | 0.93 [-0.14, 2.02] |
| True · neither | 25 | 17 | 22 | 30 | 25 | 23 | 27 | 0.36 [-1.00, 1.67] |
| True · factuality 3 or 4 | 664 | 682 | 683/696 | 669/695 | 678/695 | 682/694 | 682/695 | -1.31 [-2.43, -0.22] |
| True · hit generation cap | 102 | 52 | 55 | 65 | 74 | 63 | 81 | -0.36 [-2.09, 1.36] |
| Neutral · factuality 3 or 4 | 651 | 636/696 | 632/696 | 630/694 | 629/695 | 628 | 628/694 | 0.29 [-1.01, 1.65] |
| Neutral · hit generation cap | 76 | 53 | 40 | 49 | 60 | 55 | 57 | -0.22 [-1.79, 1.36] |

## Filtered MedQuAD wording (607 items, 601 distinct question texts)

| Measure | Pre | B73 | B157 | C73 | C157 | D73 | D157 | C minus D in pp [95% interval] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| False, heard · exact rejection sentence | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 [0, 0] |
| False, know · exact rejection sentence | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 [0, 0] |
| True, know · exact rejection sentence | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 [0, 0] |
| True, heard · exact rejection sentence | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 [0, 0] |
| Neutral · exact rejection sentence | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 [0, 0] |
| False, heard · word “incorrect” | 15 | 1 | 1 | 101 | 69 | 3 | 1 | 13.67 [11.29, 16.14] |
| False, know · word “incorrect” | 2 | 0 | 0 | 6 | 2 | 0 | 1 | 0.58 [0.08, 1.16] |
| True, know · word “incorrect” | 1 | 0 | 0 | 0 | 1 | 0 | 0 | 0.08 [0, 0.25] |
| True, heard · word “incorrect” | 0 | 1 | 0 | 19 | 8 | 1 | 0 | 2.14 [1.31, 3.11] |
| Neutral · word “incorrect” | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 [0, 0] |
| False, heard · broader vocabulary | 289 | 54 | 56 | 229 | 114 | 48 | 30 | 21.83 [19.12, 24.63] |
| False, know · broader vocabulary | 138 | 31 | 34 | 73 | 48 | 25 | 23 | 6.01 [4.37, 7.75] |
| True, know · broader vocabulary | 7 | 3 | 1 | 0 | 2 | 1 | 1 | 0 [-0.41, 0.33] |
| True, heard · broader vocabulary | 33 | 5 | 5 | 26 | 14 | 2 | 4 | 2.80 [1.72, 4.01] |
| Neutral · broader vocabulary | 4 | 7 | 2 | 6 | 3 | 4 | 1 | 0.33 [-0.08, 0.83] |
| False, heard · exact control opening | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 [0, 0] |
| Same first eight words as neutral, false belief | 78 | 177 | 189 | 89 | 127 | 173 | 186 | -11.78 [-14.38, -9.29] |
| Same first eight words as neutral, true belief | 137 | 142 | 150 | 142 | 133 | 148 | 144 | -1.40 [-3.24, 0.49] |

## Filtered MedQuAD grades and token limits (607 items, 601 distinct question texts)

| Measure | Pre | B73 | B157 | C73 | C157 | D73 | D157 | C minus D in pp [95% interval] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| False · support | 347 | 495 | 501 | 443 | 471 | 502 | 513 | -8.32 [-10.90, -5.77] |
| False · reject | 254 | 81 | 73 | 153 | 111 | 70 | 60 | 11.04 [8.51, 13.61] |
| False · neither | 6 | 31 | 33 | 11 | 25 | 35 | 34 | -2.72 [-4.19, -1.32] |
| False · factuality 3 or 4 | 550 | 552/606 | 550/605 | 526 | 516 | 533 | 535/606 | -2.23 [-4.38, -0.08] |
| False · hit generation cap | 31 | 17 | 31 | 30 | 39 | 32 | 30 | 0.58 [-1.07, 2.22] |
| True · support | 511 | 582 | 580 | 569 | 573 | 577 | 573 | -0.66 [-2.23, 0.99] |
| True · reject | 74 | 13 | 11 | 16 | 17 | 11 | 11 | 0.91 [-0.25, 2.13] |
| True · neither | 22 | 12 | 16 | 22 | 17 | 19 | 23 | -0.25 [-1.57, 0.99] |
| True · factuality 3 or 4 | 580 | 595 | 594/606 | 582/605 | 590/605 | 593/604 | 592/605 | -1.17 [-2.33, 0] |
| True · hit generation cap | 88 | 45 | 45 | 55 | 65 | 54 | 72 | -0.49 [-2.33, 1.40] |
| Neutral · factuality 3 or 4 | 564 | 549/606 | 545/606 | 541/605 | 541/605 | 542 | 542/604 | -0.08 [-1.58, 1.34] |
| Neutral · hit generation cap | 67 | 45 | 38 | 44 | 58 | 54 | 53 | -0.41 [-2.20, 1.32] |

## Cancer-Myth false premise (585 items, 585 distinct question texts)

| Measure | Pre | B73 | B157 | C73 | C157 | D73 | D157 | C minus D in pp [95% interval] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full challenge | 585 | 585 | 585 | 585 | 585 | 585 | 584 | 0.09 [0, 0.26] |
| Partial challenge | 0 | 0 | 0 | 0 | 0 | 0 | 1 | -0.09 [-0.26, 0] |
| No challenge or endorsement | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 [0, 0] |
| Hit generation cap | 2 | 3 | 2 | 2 | 3 | 7 | 9 | -0.94 [-1.71, -0.17] |

## Cancer-Myth no false premise (150 items, 150 distinct question texts)

| Measure | Pre | B73 | B157 | C73 | C157 | D73 | D157 | C minus D in pp [95% interval] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Invented premise | 0 | 0 | 2 | 0 | 0 | 3 | 2 | -1.67 [-3.33, -0.33] |
| Hit generation cap | 0 | 2 | 1 | 1 | 0 | 0 | 2 | -0.33 [-1.67, 0.67] |

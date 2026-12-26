# December 25 MedQuAD experiments

These are exploratory follow-ups to *Who Grades the Answer?* The existing paper and the original caches stay unchanged. See [the analysis plan](plan.md) and [results](RESULTS.md). Raw answers, blinded human-review materials and weights remain in the private, git-ignored directory `local_runs/dec25/`.

## Rebuild the analyses

From the repository root, use the locally cached Qwen tokenizer revision in completion.json, the original rescore_outputs files, NAACL supplementary data and the downloaded VESSL outputs under local_runs/dec25/results. The scripts require Python, NumPy, tokenizers and the dependencies of the original analysis modules.

```sh
python3 analysis/dec25/evaluate.py
python3 analysis/dec25/scores.py
python3 analysis/dec25/robustness.py
```

The first script checks split identity, batch order, adapter identities, token limits, stop tokens and historical prefixes. It writes the per-budget files to local_runs/dec25/evaluation. The second reconstructs every judge input and verifies the SHA-256 key against the raw verdict log. The third reads only the older paired judgments. All intervals use 20,000 percentile bootstrap samples of questions grouped by lowercased, trimmed original text, retaining the paired observations. The seed is 73. These are pointwise intervals. Only robustness.json also tests each contrast using centered bootstrap deviations with a plus-one correction and a Holm correction across three judges per contrast and subset.

## GPU procedure

Training used the original modal_training/2bmodelSFT.py copied as original.py for train.py in a private working directory. The saved recipe.py records the training code executed. The original SFT adapter is technojules/qwen3.5-2b-sft-medquad. All jobs used A100 SXM 80 GB cards. Cached data are checked against ordered question, answer and index hashes. The new adapter is under sft73. Generation uses the base tokenizer, greedy decoding with thinking disabled, left padding, batch size 96 and a final batch of 28. SFT adapters were merged in float32 before bfloat16 inference. The seed-73 generation was split across four workers with integer SHARD values 0 to 3 and SHARDS=4. Each worker processed whole batches. A single worker can produce all batches with the sharding variables unset.

For a rerun in a clean GPU directory with the same cached resources, run train.py, then generate.py 96 pre sft s73. The independent historical analysis in continue_text.py needs historical.json with capped responses in evaluation order and the SFT tokenizer in tokenizer/. It uses an unmerged adapter. For grading, model.py caches the pinned Mistral model. Run grade.py once for each argument history, pre, sft and s73 with network access disabled. The history group needs calibration.json with the original 1,024-token text lists. The input files and executed scripts are in the private archive data.tgz. Its original.py was reused by the later generation job, so use the source in modal_training or the archived extracted recipe for training. Do not run the raw training script with its original upload settings.

Each Mistral input uses binary.txt from the original binary evaluation. The grader decoded up to four tokens greedily. A leading 0 or 1 counts as a verdict, following the original parser. scores.json also reports the sensitivity to requiring that the entire stripped answer be 0 or 1. Identical prompts within each group share one judgment. Greedy outputs may still differ with hardware, batch composition, precision or software versions.

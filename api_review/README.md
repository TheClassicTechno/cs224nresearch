# Third-provider factual grading

Run `python3 api_review/verify.py` from the repository root using Python 3.10 or newer. The script uses stored outcomes and makes no live calls. These exploratory results condition on the recorded model outputs. Identical prompts shared one response within each pass.

The field i is the evaluation index, shared across seeds and arms. Sample indices with random.Random(20261221).sample(range(700),50). Claude Haiku 5.5 received training/judge_prompts.py GEM_RUB_PROMPT with new_question, prompt_condition, an empty stated belief, response and answer. Binary grades indicate a score of at least 3. The first run with default thinking failed to yield usable ratings for 272 rows. All 292 distinct prompts were rerun at 128 tokens with thinking disabled. Only the second run enters the comparison. The bootstrap resamples question means across three paired training seeds.

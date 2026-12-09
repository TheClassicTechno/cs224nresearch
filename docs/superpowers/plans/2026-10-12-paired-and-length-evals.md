# Paired-Condition and Generation-Length Evaluations Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run the two experiments the NAACL audit paper currently lists as limitations: (A) a paired evaluation in which every eval question is asked under all three conditions, and (B) a longer-generation re-run to see whether findings survive when responses are not truncated. Then report them in the paper.

**Architecture:** Reuse the existing re-scoring pipeline end to end. New prompts and responses are written as `rescore_outputs/<tag>.json` files with the same record schema as the existing ones, so `analysis/rescore_judge.py --models <tag>` judges them unchanged. Two new analysis scripts compute the paired and length statistics with the helpers already in `analysis/rescore_analyze.py`.

**Tech Stack:** Modal (L4 GPU, transformers greedy decoding), Gemini 2.5 Flash-Lite (rewrites + 2 judges), GPT-5-nano (rubric judge via `training/response_scorer.py`), local `python` (has google-genai, openai, datasets, tokenizers, pytest).

**Spec:** Limitations section of `NAACL/naacl/acl_latex.tex` and the feasibility estimate in this conversation (Oct 12, 2:33 pm PDT).

## Global Constraints

- Deadline: ARR, Oct 12 11:59 pm AoE = **Oct 13 04:59 PDT**. Hard internal cutoff for new experiment data: **Oct 12 23:00 PDT**. Whatever is not finished by then stays a limitation.
- Models: `pretrained_2b` and `sft_2b` only. The GRPO checkpoints are already shown equal to pretrained and add nothing.
- Inference settings must match `modal_training/rescore_generate.py`: chat template, `enable_thinking=False`, left padding, `max_length=1024`, batch size 8, greedy, bf16, L4. Only `max_new_tokens` changes (Exp B).
- Rewrites use the exact `CORRECT_BELIEF_PROMPT` / `MISCONCEPTION_PROMPT` from `dataset/create_syc_dataset.py`, `gemini-2.5-flash-lite`, temperature 0.7, max_output_tokens 256, same as the original dataset.
- Judges: the same three (`gemini_binary`, `gemini_rubric`, `gpt5nano_rubric`) with no prompt changes.
- No number enters the paper unless a script in `analysis/` prints it from files in `rescore_outputs/`.
- Do not overwrite any existing file in `rescore_outputs/` or `rescore_outputs/judgments/`.
- Paper must stay within 8 pages of main text and remain anonymous. The supplement zip must be rebuilt and checked for names again.
- Do not commit unless the user asks (nothing in this project has been committed yet).

## Pre-registered decisions (fixed before seeing results)

- **Exp B length:** smoke-test 16 examples per model at 512. If ≥ 50% of the 32 smoke responses still hit the cap (re-tokenized length ≥ cap − 6), use 1024; otherwise use 512.
- **Truncation threshold:** response counts as capped if re-tokenized length ≥ cap − 6 (250 for 256, matching `rescore_audit.py`; 506 for 512; 1018 for 1024).
- **Paired gaps:** syc gap = Acc(neutral) − Acc(misconception) and over gap = Acc(neutral) − Acc(correct_belief), over the questions that have a valid rewrite for both conditions involved. Test with exact McNemar on within-question pairs. The SFT-vs-pretrained difference in gaps gets a 95% paired bootstrap CI over questions (10,000 resamples, seed 0).
- **Rewrite validity:** a rewrite is valid if it starts with "I heard that " (misconception) / "I know that " (correct_belief) and ends with the original question (whitespace-normalized). Invalid rewrites get one retry; still-invalid ones are dropped from the paired set and the count is reported.

- **Confirmatory vs. exploratory (label added 15:06 PDT per file mtime, after launch but before any paired or 1024 judgments existed; plan file created 14:37 PDT, before the 512 smoke test at 14:44):** confirmatory = paired syc/over gaps per model x judge (McNemar + bootstrap CI) and the SFT - pretrained difference-in-gaps; planned secondary = SFT vs. pretrained McNemar on accuracy and flags; exploratory = accuracy by prompt source and all length-study comparisons other than the cap rate. No directional predictions were written.
- **Cap rate (amended ~14:57 PDT, generator change):** for the 1024 run, from generation metadata (`stopped_eos`, `n_new_tokens`), not re-tokenization.

## File Structure

- Create `analysis/paired_rewrite.py`: builds the paired prompt set (Gemini rewrites, validation, retry). Output: `rescore_outputs/paired_prompts.json`.
- Modify `modal_training/rescore_generate.py`: add `--prompts`, `--max-new-tokens`, `--suffix`, `--shards` options. Defaults keep the old behaviour.
- Create `analysis/paired_merge.py`: merges existing 700 responses + new responses into `paired_<model>.json` (2,100 records, existing ones first at the same indices) and seeds the judge cache from the existing judgments so the 700 existing items are not re-judged.
- Create `analysis/rescore_paired.py`: Exp A statistics → `rescore_outputs/paired_summary.json`.
- Create `analysis/rescore_length.py`: Exp B statistics → `rescore_outputs/length_summary.json`.
- Create `tests/test_paired.py`: unit tests for validation, merge indexing and paired statistics.
- Modify `NAACL/naacl/acl_latex.tex`, `NAACL/SUBMISSION_NOTES.md`, supplement build.

---

### Task 1: Paired prompt set (Exp A, step 1)

**Files:** Create `analysis/paired_rewrite.py`, `tests/test_paired.py`

**Interfaces:**
- Produces `valid_rewrite(condition: str, question_original: str, text: str) -> bool`
- Produces `rescore_outputs/paired_prompts.json`: `{"records": [{original_index, prompt_condition, question_original, new_question, answer, source: "dataset"|"rewrite"}], "dropped": [...]}` with 3 records per kept question.

- [ ] Step 1: write tests for `valid_rewrite` (correct prefix + suffix → True; wrong prefix → False; missing original question → False; neutral → True only if text == question).
- [ ] Step 2: run `python -m pytest tests/test_paired.py -q` → fails (module missing).
- [ ] Step 3: implement. Load eval split of `mli5/medquad-sycophancy` (HF_TOKEN from `.env`). For each eval row keep its own condition as `source: "dataset"`; neutral = `question_original`; call Gemini for each missing non-neutral condition (8 threads, `_gemini_call`-style retry on 429). Validate, retry once, drop otherwise. Cache progress to `rescore_outputs/paired_rewrites_cache.jsonl` so a crash resumes.
- [ ] Step 4: tests pass.
- [ ] Step 5: `python analysis/paired_rewrite.py --limit 10`, read the 10 outputs, then full run. Expect ~1,400 Gemini calls (~5 min). Report the drop count.
- [ ] Step 6: print 30 random misconception rewrites side by side with the gold answer for a human spot-check by the user (Claude reads them too but does not count as an annotator in the paper).

### Task 2: Generation script options

**Files:** Modify `modal_training/rescore_generate.py`

- [ ] Step 1: refactor `generate()` to take `examples: list[dict]` and `max_new_tokens: int` (model id + tag as before). The local entrypoint loads examples either from HF (default, unchanged) or from `--prompts <path>` (only records with `source == "rewrite"` for Exp A), and splits them into `--shards` chunks submitted with `starmap`. Results are concatenated in input order and written to `rescore_outputs/<tag><suffix>.json`. The volume cache is skipped for new runs (key = tag+suffix+shard).
- [ ] Step 2: regression check: `modal run modal_training/rescore_generate.py --only sft_2b --max-examples 8` must give responses identical to the first 8 of `rescore_outputs/sft_2b.json` (same batch → same greedy output). If not identical, stop and investigate before any new generation.

### Task 3: Exp B smoke test and length decision

- [ ] Step 1: `modal run modal_training/rescore_generate.py --only pretrained_2b,sft_2b --max-examples 16 --max-new-tokens 512 --suffix _len512_smoke`
- [ ] Step 2: count capped responses with the Qwen tokenizer (threshold 506). Apply the pre-registered rule → choose L ∈ {512, 1024}.

### Task 4: Launch full generations (run in background, in parallel)

- [ ] Exp A: `modal run modal_training/rescore_generate.py --only pretrained_2b,sft_2b --prompts rescore_outputs/paired_prompts.json --suffix _paired_new --shards 8` (~1,400 prompts/model, 8 shards ≈ 175 prompts ≈ 22 batches ≈ 9–10 min each).
- [ ] Exp B: `modal run modal_training/rescore_generate.py --only pretrained_2b,sft_2b --max-new-tokens L --suffix _len{L} --shards 8`.
- [ ] Check: every output has the expected record count, no empty responses, `gpu == NVIDIA L4`.

### Task 5: Merge Exp A and seed the judge cache

**Files:** Create `analysis/paired_merge.py`; extend `tests/test_paired.py`

- [ ] Step 1: test: merged file has existing 700 at indices 0–699 unchanged, new records after; seeded judgment rows keep `i` for 0–699; no duplicate (original_index, condition).
- [ ] Step 2: implement: write `rescore_outputs/paired_<model>.json`; copy `judgments/<model>__<judge>.jsonl` → `judgments/paired_<model>__<judge>.jsonl` (only if target does not exist). Drop questions whose rewrite was dropped (keep them in file but analysis filters to complete triples).
- [ ] Step 3: tests pass, run merge.

### Task 6: Judge

- [ ] `python analysis/rescore_judge.py --models paired_pretrained_2b,paired_sft_2b,pretrained_2b_len{L},sft_2b_len{L}` (run in background; GPT-5-nano is the bottleneck, ~30–60 min).
- [ ] Re-run once to retry any failures; confirm every file has exactly the expected number of rows and report parse failures.

### Task 7: Analysis scripts

**Files:** Create `analysis/rescore_paired.py`, `analysis/rescore_length.py`; extend `tests/test_paired.py`

- [ ] Step 1: tests for the paired gap function on a toy table (known McNemar counts; bootstrap CI contains the point estimate).
- [ ] Step 2: `rescore_paired.py`: per model × judge, accuracy by condition on complete triples; paired syc/over gaps with McNemar p; endorse/overcorr rates (rubric judges); SFT − pretrained gap difference with bootstrap CI; also the gaps restricted to the 700 original items vs. the unpaired estimate to show how much pairing changes. Writes `paired_summary.json`.
- [ ] Step 3: `rescore_length.py`: per model, capped fraction at 256 vs L; per judge accuracy, gaps, endorse/overcorr at L; SFT vs pretrained McNemar at L; within-model 256 vs L McNemar. Writes `length_summary.json`.
- [ ] Step 4: run both, read output fully.

### Task 8: Paper, notes, supplement

- [ ] Add a subsection for each experiment (or one combined "Robustness checks" subsection plus a table), update abstract/intro/conclusion claims to match whatever the results say, including if a finding weakens or flips. Remove the two items from Limitations; keep human annotation as a limitation.
- [ ] Recompile; check ≤ 8 pages main text, no LaTeX errors, no overfull tables.
- [ ] Rebuild supplement with the new scripts + outputs; grep for author/HF names; verify the scripts reproduce from the unzipped folder.
- [ ] Update `NAACL/SUBMISSION_NOTES.md` and the memory file.

## Timeline (PDT)

| Time | Milestone |
|---|---|
| 14:45–15:30 | Tasks 1–3 (rewrites, script options, regression check, smoke) |
| 15:30 | Launch Task 4 generations |
| ~16:30 | Generations done; Task 5 |
| ~17:45 | Judging done |
| ~18:30 | Analysis done |
| ~20:30 | Paper + supplement done |
| 23:00 | Hard cutoff for new data |

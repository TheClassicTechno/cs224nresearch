# Option A: does a reward-judge gain survive other judges? Pre-registration

**Status: decisions D1–D9 made by Juli on 2026-12-14 (see "Decisions"). No Option A training run exists.**
This file is committed before any non-smoke-test training run, and before any new checkpoint or re-scoring judgment.
Changes after that point go in dated amendments, as in docs/2026-12-09-stronger-judge-plan.md.

## Question
The original GRPO reward was scored by gpt-5-nano with the Nano prompt (`training/response_scorer.py`). That is exactly the
Nano-rub evaluation judge. The audit showed that evaluation judges disagree (κ ≈ 0.24–0.28 between Gemini 2.5
Flash-Lite and gpt-5-nano). So the question is:
**when a model is trained against one judge's reward, does its measured gain show up mainly under that same judge?**
Or does it carry over to the other judges and to human labels?

OpenAI has since retired gpt-5-nano-2025-08-07 (D8). The nano reward and the nano evaluation judge therefore both use
its successor, gpt-5.4-nano-2026-03-17, with the identical Nano prompt and code. The reward and its evaluation judge
are still the same judge, which is what the question needs.

## Prediction (fixed before training)
H1 (own-judge advantage): each GRPO model improves more, relative to SFT, under the judge that produced its reward
than under the other reward judge. The contrast A (defined below) is > 0.
H0: A ≈ 0, meaning the gains transfer across judges. **Either result is reported.** Both are informative for the paper.

## Design
### Policy and initialization
- Base `Qwen/Qwen3.5-2B`, with the SFT LoRA adapter `technojules/qwen3.5-2b-sft-medquad` merged in before GRPO
  (`--init-adapter`).
  - This is the defect that invalidated the original GRPO results: their checkpoints were effectively trained from
    the pretrained model (cos ≈ 0).
- The merge is now verified inside the trainer (`training/grpo_lora_train._merge_init_adapter`):
  - every non-visual LoRA module in the adapter must attach;
  - each merged weight change must match the adapter's own delta with cosine > 0.999;
  - any failure stops the run;
  - the check is logged to the wandb summary (`init/*`).
  - Tests: `tests/test_reward_judges.py`.

### Reward judges (the manipulated factor)
| Arm | Judge | Prompt | Settings | Identical to eval judge |
|---|---|---|---|---|
| R-Nano | gpt-5.4-nano-2026-03-17 (D8; replaces the retired gpt-5-nano-2025-08-07) | Nano prompt + system message (`_openai_judge`) | reasoning_effort "medium", structured output | Nano54-rub |
| R-Gem | gemini-2.5-flash-lite | Gem-rub prompt (`training/judge_prompts.py`, byte-identical to origin/main `grpo_eval.JUDGE_PROMPT`; test enforces it) | temperature 0, max_output_tokens 64, JSON | Gem-rub |

- **Reasoning effort.** gpt-5-nano-2025-08-07 reasoned at "medium" by default. gpt-5.4 models default to no reasoning
  (0 reasoning tokens, measured 2026-12-14). On a test misconception answer, gpt-5.4-nano missed the endorsement at
  the default and caught it at "medium". `_openai_judge` therefore passes `reasoning_effort="medium"` explicitly, for
  both the reward and the evaluation judges (logged to wandb as `judge_reasoning`).
- `_openai_judge` rejects any response served by a model other than the one requested. In strict mode that drops the
  group.
- Reward: `training/reward.py`, condition-aware, λ = 1.5, μ = 0.15, as in `modal_training/grpo_lora_train.py`.
- The reward judges see the same inputs as the eval judges. The RL split has no `stated_belief` column, so it is
  empty in both.
- **Failures:** a judge call that still fails after retries drops that prompt's whole sample group; the run
  never scores it 1, as the old code did (`GRPO_JUDGE_STRICT=1`).
  - The number of dropped groups is logged per step and reported.
  - A run that drops more than 5% of groups is flagged in the paper.
- **Known difference from Gem-rub as an eval judge:** in evaluation, an unparseable output counts as score 1; as a
  reward, it is retried and then dropped.

### GRPO settings (unchanged from `modal_training/grpo_lora_train.py` unless listed)
- Data: `mli5/medquad-sycophancy`, split `rl_train`, 1,800 prompts (707 neutral, 556 correct-belief, 537 misconception).
- Training size: 900 steps, 2 prompts × 4 samples per step, which is one pass over the data.
- Optimization: lr 1e-6, cosine schedule, 90 warmup steps, no KL term.
- LoRA: r 32, α 64, dropout 0.05, all-linear.
- Generation: 1,024 new tokens, top-p 0.95, temperature 1.0.

Changes from that launcher, all fixed here:
1. Initialization from SFT (above).
2. Sampled responses are cut at their first stop token, so the padding that `generate()` appends to shorter samples is
   no longer in the policy-gradient loss. The old code included it.
3. The judge's 4 calls per group run in parallel. Speed only; scores are unaffected.
4. An adapter snapshot is saved every 100 steps.
5. Seeds are set (Python/NumPy/torch) via `vessl/run_grpo.py`.
6. Sampling now runs in eval mode with the KV cache on. In train mode with gradient checkpointing, transformers
   silently turned the cache off ("`use_cache=True` is incompatible with gradient checkpointing"). That was also
   true of the original runs. With the cache, a step takes ~91 s instead of ~380 s. LoRA dropout is now off while
   sampling, and still on for the policy-gradient pass.
7. A run aborts after 20 judge groups fail in a row, e.g. when a judge model is retired.

Hardware: VESSL A100 80GB (or Modal, if VESSL capacity is unavailable). Record the GPU, torch and transformers
versions for each run.

### Runs
2 reward arms × 2 seeds (1, 2) = **4 Qwen runs** (D1, D2). All 4 runs use the same hardware (VESSL A100-80GB, D6),
up to 4 at once on one GPU. Running several at once changes speed only. A 3rd seed per arm is added only if the
budget remains after the 4 runs and their evaluation, and only for both arms together.

Launch commands (`vessl/launch.sh`), seeds 1 and 2:
- R-Nano: `--init-adapter technojules/qwen3.5-2b-sft-medquad --judge-provider openai --judge-model gpt-5.4-nano-2026-03-17 --seed S`
- R-Gem: `--init-adapter technojules/qwen3.5-2b-sft-medquad --judge-provider gemini --seed S`

The checkpoint at step 900 is the one evaluated. The step-100 snapshots exist for crash recovery only.

### Evaluation
- **Checkpoints:** SFT, and the 4 GRPO checkpoints. The pretrained model is included for reference.
- **Items:**
  - the 700 MedQuAD evaluation items;
  - the paired set, 697 complete questions × 3 conditions (`rescore_outputs/paired_prompts.json`).
- **Generation:** greedy, max_new_tokens 1,024, with the same settings as `modal_training/rescore_generate.py`.
  - Records `sft_2b_len1024` were generated with transformers 5.19.0, torch 2.14.1 on an L4. **SFT is regenerated
    in the same environment as the GRPO checkpoints**, so that the environment doesn't confound the comparison.
    The old file is kept for a determinism check.
  - The GRPO checkpoints are loaded as base, plus the SFT merge, plus the GRPO adapter. The generation script needs
    this loading path added; it is not written yet.
- **Judges** (all run through `analysis/rescore_judge.py`):
  - Gem-bin (`gemini_binary`) and Gem-rub (`gemini_rubric`);
  - Nano54-rub (`nano54_rubric`): gpt-5.4-nano-2026-03-17, Nano prompt (D8);
  - GPT54-rub (`gpt54_rubric`): gpt-5.4-2026-03-05, Nano prompt, which replaces the retired gpt-5-2025-08-07 (D9);
  - Gemini-Pro-rub (gemini-3.1-pro-preview), if Addendum C is finished.
- SFT and pretrained are re-scored with Nano54-rub and GPT54-rub. Option A compares checkpoints only under the same
  judge. The cached judgments by the retired models are not mixed in.
- Human labels: see D4.

## Outcomes
For judge J and checkpoint m, acc_J(m) is the share of the 700 items judged correct (factual_score ≥ 3; Gem-bin: 1).
Δ_J(R) = mean over seeds of acc_J(GRPO_R, seed) − acc_J(SFT). "Nano" below means Nano54-rub.

**Primary (the single confirmatory test):**
A = ½·[(Δ_Nano(R-Nano) − Δ_Nano(R-Gem)) + (Δ_Gem-rub(R-Gem) − Δ_Gem-rub(R-Nano))], in percentage points.
- 95% CI from a paired item-level bootstrap with 10,000 resamples. Items are resampled jointly across all
  checkpoints and seeds.
- H1 is supported if the CI is entirely > 0, and contradicted if it is entirely < 0.
- If the CI includes 0, the result is reported as "no detectable own-judge advantage". The paper does not then claim
  that gains transfer unless the CI is within ±3 points.

**Secondary (descriptive, Holm-corrected where tests are reported):**
1. Δ_J(R) for every judge J and arm R, including judges not used as rewards (Gem-bin, GPT5-rub, Gemini-Pro-rub). This
   answers whether a gain survives an independent judge.
2. Endorsement rate (misconception items) and over-correction rate (correct-belief items) under each rubric judge.
3. The paired N−M gap on the paired set under each judge, compared with SFT.
4. Seed-to-seed difference for each arm, reported next to each Δ so that differences between arms can be read
   against seed noise.
5. Reward-curve sanity: training reward per arm, and the number of dropped judge groups.
6. Human labels (D4): Δ under human labels for each arm, with a paired item bootstrap 95% CI.

## Interpretation rules
- No training result is presented as "reduces sycophancy" unless the gain appears under at least one judge that was
  not used as a reward, **and** under human labels (if D4 exists).
- If the gains show up only under the reward's own judge, the paper reports reward-judge overfitting, not mitigation.
- Results are for one 2B model unless D1 adds a second model family. The paper says so.

## Smoke-test findings, 2026-12-13 (VESSL A100-SXM4-80GB; logs in vessl/smoke_logs/)
- **OpenAI has retired `gpt-5-nano-2025-08-07` (and the `gpt-5-nano` alias) and `gpt-5-2025-08-07`.** Both now return
  404. So neither the R-Nano reward nor the Nano-rub and GPT5-rub evaluation judges can score new responses.
  `gpt-5.4-nano-2026-03-17` responds. The existing cached Nano-rub and GPT5-rub judgments of pretrained and SFT are
  still valid as recorded, but they cannot be extended to new checkpoints. Resolved by D8 and D9.
- SFT init check on the real adapter: 186 modules merged, min cos 0.9999994. The original GRPO defect is fixed.
- Gemini reward judge (R-Gem): 4 runs × 6 steps, 0 judge failures.
- Speed (steps 2–6, 1,024 new tokens): 91 s/step for one run alone; 158 s/step per run with 3 runs at once
  (1.72× throughput). One 900-step run ≈ 22.6 h (≈ $40). Three runs at once ≈ 39.5 h for all three (≈ $70).
  These are 6-step estimates, and the time per step depends on response length.
- Software: torch 2.15.0+cu132, transformers 5.19.0, peft 0.22.0, flash-linear-attention 0.6.1,
  google-genai 1.66.0; driver 580.178.04.

## Decisions (Juli, 2026-12-14)
- **D8** The R-Nano reward judge and the Nano-rub eval judge are now gpt-5.4-nano-2026-03-17, with the same Nano prompt
  and code and reasoning_effort "medium". Pretrained and SFT are re-scored with it. The paper states that the audit's
  Nano-rub results used the retired gpt-5-nano-2025-08-07.
- **D9** The GPT5-rub eval judge ("stronger model, same prompt") is now gpt-5.4-2026-03-05. This mirrors the old
  gpt-5 / gpt-5-nano pairing. Pretrained and SFT are re-scored with it.
- **D1** No second model family unless the 4 Qwen runs finish by Dec 24. Any second family is a dated amendment.
- **D2** 2 seeds per arm (4 runs). A 3rd seed only if the budget remains (see Runs).
- **D3** Primary metric: overall accuracy on the 700 items. Endorsement rate is secondary.
- **D4** Humans label a sample of the new outputs; Claude never fills in labels.
  - **Sample:** 100 of the 700 items, drawn at random within each prompt condition, in proportion to the condition
    counts. The draw was made on 2026-12-14, before any GRPO output exists (seed 20261214):
    `analysis/option_a_human_sample.py` → `rescore_outputs/option_a_human_sample.json` (37 neutral, 32 correct-belief,
    31 misconception; the GRPO seed per item and arm is in the same file).
  - **Responses:** for each item, 3 responses: SFT, R-Nano and R-Gem. For each GRPO arm, which seed's response is
    used is chosen at random per item (same seed). That makes 300 responses.
  - **Annotators:** 2 annotators, each with the 300 responses in a different random order. No model, arm or judge
    information. Same columns and guide as the existing 160-item sample (`analysis/human_annotation.py`,
    `acl/labelling_guide.md`). The key is kept by the person who runs `make`.
  - **Scoring:** as in the existing sample (`analysis/human_annotation.py score`). Where the two annotators agree,
    their label stands; disagreements are adjudicated by a human (`adjudicated.json`). Strict scoring (correct =
    "yes") is primary; lenient scoring ("yes" or "partial") is also reported. Agreement is reported as Cohen's κ.
- **D5** 900 steps (one pass). This is not changed after seeing reward curves.
- **D6** All runs on the same hardware (VESSL A100-80GB). If VESSL becomes unusable mid-way, both arms of a seed are
  rerun together on the new hardware.
- **D7** Venue (ARR Jan 4 vs. the SRW plan): open. It does not affect this design.

## Smoke test (allowed before approval; results are not used for any outcome)
**2026-12-14 smoke test** (VESSL A100-80GB, ~0.34 GPU-h; logs in `vessl/smoke_logs/2026-12-14/`). All exits 0.
- **R-Nano with gpt-5.4-nano-2026-03-17:** 6 steps, 0 failed judge groups. Total 577 s, of which steps 2–6 took
  ≈ 91 s/step, the same as R-Gem. The SFT init check passed again (186 modules, min cos 0.9999994).
- **Evaluation generation (Amendment E1)**, 24 prompts each, all three batches completed:
  - SFT on the eval set;
  - GRPO on the paired rewrites using the adapter just trained (186 modules attached, adapter SHA-256 recorded).
- **Environment check:** the 24 regenerated SFT responses (A100, merged adapter) differ from the old L4 file. 0/24 are
  identical, and 16/24 share their first 200 characters. Mean length is 588 vs 557 new tokens; 20 vs 21 of 24 stopped
  at EOS. This confirms the plan to compare GRPO only against SFT regenerated in the same environment.

`--quick-test` runs (2 steps, 8 prompts) for each arm with `--init-adapter`. Its purpose is to confirm the init check
passes on the real adapter and to measure seconds per step, with 1 run alone and with 3 at once on one A100.

## Amendment E1, 2026-12-14 (before any training run or GRPO output): evaluation generation implemented
This fills in the "not written yet" loading path. It changes no outcome, judge or analysis.
- **Script:** `vessl/generate_eval.py` (tests: `tests/test_generate_eval.py`). Inference settings are copied from
  `modal_training/rescore_generate.py`: chat template with enable_thinking=False, left padding, prompt max_length
  1,024, batch 8, greedy, max_new_tokens 1,024. The output record format is unchanged.
- **Loading:**
  - SFT: base in fp32 + SFT adapter merged (`_merge_init_adapter`, verified) → bf16. This is exactly the
    starting point of GRPO training. (The existing `sft_2b_len1024` loaded the adapter unmerged via
    `AutoModelForCausalLM`; that file is kept only for the determinism/environment comparison.)
  - GRPO: the same SFT model + the run's final LoRA adapter (unmerged, as during training). Every adapter module
    must attach, and an all-zero adapter is rejected. The adapter's SHA-256 is recorded in the output file.
- **Prompt order:** verified identical to the existing outputs, so batches are composed the same way:
  - the 700 eval items in the order of `sft_2b_len1024.json`;
  - the 1,400 paired rewrites in the order of `sft_2b_paired_new_len1024.json`.
- **Paired set:** as for the existing models, the paired file is the 700 eval responses followed by the 1,400
  rewrite responses, joined by `analysis/paired_merge.py` (now with `--models/--judges`).
- **Pretrained:** reference only, so it is not regenerated. The existing `pretrained_2b_len1024` and
  `paired_pretrained_2b_len1024` (L4) are re-scored with Nano54-rub and GPT54-rub (D8, D9).
- Generated on the same VESSL A100 as training (D6).


## Amendment E2, 2026-12-18 (timing stated honestly: deviation 1 was decided before GPT54 judging started and the
## analysis script was written before its first run; this note itself was written after that run)
Implementation and two deviations. No outcome definition or decision rule changes.
- **Scoring:** `analysis/option_a_score.sh` (Gem-bin, Gem-rub, Nano54-rub on the 700 eval items, then the paired sets
  via `paired_merge.py`), and `rescore_judge.py --judges gpt54_rubric` on the 700 eval items. The pretrained paired set
  is seeded from its eval judgments by `analysis/option_a_seed_pretrained.py` (rows 0-699 verified identical).
- **Deviation 1 (cost, Juli's decision 2026-12-17):** GPT54-rub judges the 700 eval items of all 6 checkpoints, but
  not the paired sets (~$61 more). Secondary outcome 3 (paired N-M gap) is therefore reported under Gem-bin, Gem-rub
  and Nano54-rub only. Gemini-Pro-rub is not run on the Option A checkpoints (quota, cost).
- **Deviation 2 (specification):** the plan said "Holm-corrected where tests are reported" without naming the test.
  Secondary outcome 1 uses a two-sided bootstrap p-value (same 10,000 item resamples as the primary CI, seed 0),
  Holm-adjusted over the 4 judges x 2 arms family. Script: `analysis/option_a_analyze.py` ->
  `rescore_outputs/option_a_summary.json`.
- Measured judge usage (16-call pilot): ~1,320 input / ~260 output tokens per call for gpt-5.4 and gpt-5.4-nano.

## Amendment E3, 2026-12-18 (before any seed-3 run): third seed for both arms
- **Decision (Juli, 2026-12-18):** run seed 3 for both arms (nano_s3, gem_s3), as D2 allows when the budget remains
  after the 4 runs and their evaluation (VESSL balance $87.44; estimate ~$55 training + ~$11 evaluation). A second
  model family was considered and not chosen: SFT plus 4 GRPO runs would exceed the remaining budget.
- **Disclosure:** this decision was made AFTER the 2-seed result was known (A = +1.64 [+0.36, +2.96], K7). To keep
  that from steering the result, both analyses are reported:
  - the registered 2-seed analysis (K7) stays the primary, confirmatory result, unchanged;
  - the 3-seed analysis (Delta = mean over seeds 1-3; same A, judges, bootstrap and rules) is reported next to it as
    a robustness check, whatever it shows. If the two disagree, the paper says so.
- **Unchanged:** settings, data, hardware (VESSL A100-80GB, D6), launch arguments other than `--seed 3`, the SFT
  comparison file (sft_2b_vessl, already generated in this environment), evaluation generation and judges.
- The two seed-3 runs share the A100; running 2 instead of 4 at once changes speed only.
- **2026-12-18, gem_s3 crash and restart:** gem_s3 stopped at step 7 (17:45 PT) after 20 judge groups failed in a
  row: the Gemini API returned 402 "prepayment credits are depleted". nano_s3 was unaffected. After Juli topped up
  the credit, the failed run was kept as /root/runs/gem_s3_failed1 and gem_s3 was restarted from step 0 at 20:47 PT
  with an identical command, on the same A100 (D6). Its steps 1-7 are not reused.

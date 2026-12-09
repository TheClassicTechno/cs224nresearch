# GRPO checkpoint provenance — evidence gathered 2026-10-12 (round-3 review, in progress)

Status: **paused** to address the PC paper review. Paper text NOT yet changed.

## Facts from git (all branches; local `main` is behind `origin/main`)
| Commit | Date (PDT) | MODEL_ID | HF_REPO_ID | λ passed | Reward form | Notes |
|---|---|---|---|---|---|---|
| 23caa97 → cd133f4 | 03-06 → 03-09 23:43 | `Qwen/Qwen3.5-2B` | (R1 repo) `…-reward-conditioned` | 0.3 | scaled `(1-λ)s − λe` | cd133f4 msg: "used on intial working train"; 500 steps, max_examples 250 |
| c5fae7a / dc12230 (local main) | 03-09 23:47 / 03-10 16:09 | SFT | jillianchang/… or (none) | 0.3 | scaled | what the paper's §4.1 description was based on |
| a58a454 (unreachable, pre-rebase) | 03-10 01:13 | `Qwen/Qwen3.5-2B` | `…-new-reward-conditioned` (R2 repo) | 0.3 (explicit; reward.py default changed to 3 has no effect) | scaled | "rerun for larger misconception penalty" |
| 469b35e, 8655b29 (origin/main) | 03-10 01:13/01:17 | **unresolved merge-conflict markers**: SFT (HEAD) vs `Qwen/Qwen3.5-2B` (a58a454) | both | 0.3 | scaled | file as committed is a Python syntax error; 8655b29: 250 steps, MAX_EXAMPLES 250, warmup 25 |
| d740116, 8e2e98a | 03-10 16:14 / 03-12 | SFT | `…-new-reward-conditioned` (R2 repo) | **3** | **unscaled `s − λe`** | "add 4b model for testing" |
| grpo_lora_train.py (8e2e98a) | 03-12 | `Qwen/Qwen3.5-2B` | `…-grpo-lora-no-kl` | 1.5 | — | different repo; not an audited checkpoint |

## HF repo metadata (api/models)
- R1 `mli5/qwen3.5-2b-grpo-medquad-reward-conditioned`: created 2026-03-10T00:01Z (= 03-09 17:01 PDT), sha 3e04f8f0…
- R2 `mli5/qwen3.5-2b-grpo-medquad-new-reward-conditioned`: created 2026-03-11T02:10Z (= 03-10 19:10 PDT), sha 26d1cb3c…

## Tentative reading (to verify before editing the paper)
- **R1**: every committed script before its creation loads `Qwen/Qwen3.5-2B`. So pretrained initialization was the *configured* behavior, not a load failure.
- **R2**: created after d740116, which configures SFT, λ = 3 and the unscaled reward. But the weights show no SFT component. Either the SFT load/merge fell back (the paper's current mechanism), or R2 was trained from an uncommitted state.
- The paper says λ = 1.5 for R2. No committed `grpo_train.py` has 1.5; only `grpo_lora_train.py` does, and that pushes to a different repo. **λ for R2 is unverified: 0.3, 3 or 1.5.**
- The reviewer's "MODEL_ID assigned twice" corresponds to the committed merge-conflict state in 469b35e/8655b29.

Next: check wandb run configs (if accessible) and the eval_runs JSON in each HF repo for logged config; then rewrite §4.1 and §3 Checkpoints with per-checkpoint provenance.

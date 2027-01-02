# GRPO implementation pilot, 1 January 2027

Question: can the original outcome-supervised [DeepSeekMath GRPO objective](https://arxiv.org/pdf/2402.03300) (Eqs. 3–4) run on our merged Qwen3.5-2B SFT model, and does clipping activate? This is a single-seed systems test, separate from the paper's historical experiment. It does not replicate DeepSeekMath's reward model training.

| Arm | Factual rewards | Objective | Updates per batch |
|---|---|---|---:|
| A | Evaluation only | Frozen SFT | 0 |
| B | Historical 1, 1/3, 2/3, 1 | Sum of log probabilities times advantage | 1 |
| C | Corrected 0, 1/3, 2/3, 1 | Same as B | 1 |
| D | Corrected | Token ratios, clip 0.2, per-answer average | 2 |
| E | Corrected | D plus reference KL coefficient 0.04 | 2 |

Seed 73, three batches of two prompts, four completions per prompt, 1,024 new tokens maximum. Two training prompts per condition. Use the same fixed prompt and seed schedule. Model-dependent responses may differ. A–E use the same parent verified by the hash of its LoRA B matrices. Merge the SFT adapter in float32 and freeze the resulting bfloat16 model. Only a new rank-32 LoRA adapter (alpha 64) receives gradients. Disable it to score the reference. Cache old-policy log probabilities before each batch update. Include the first stop token, exclude prompt and padding. Use population SD plus 1e-8 within prompt. Track both out-of-range ratios and tokens on which clipping actually reduces the surrogate. KL is a sampled token estimate, with repeated tokens counted per optimizer pass.

B and C reconstruct the historical loss under pilot conditions. To align sampling with scoring, all arms disable dropout and sample at temperature 1 with the full vocabulary. Use AdamW at a fixed 1e-6, zero weight decay, gradient norm cap 1, no warmup. Original runs used top-p 0.95, dropout during scoring, a scheduled learning rate and external judges. C vs D changes normalization and update count as well as clipping. Only D vs E isolates adding the KL term by design.

Use local Mistral-7B-Instruct-v0.3 with the premise experiment prompts. Take the highest logit among tokens decoding to allowed codes after trimming. Deduct 1.5 for support on misconception prompts or 0.15 for rejection on true-belief prompts. The same model scores greedy evaluations of 12 matched questions in each condition and 9 false-premise and 3 control Cancer-Myth prompts (2,048 tokens). This cannot measure independent judge agreement, clinical safety or reward hacking. The sample is too small to test effectiveness.

## Reproduce

At repository root with PyTorch and pytest, run `python -m pytest -q analysis/grpo_pilot/test_objective.py`. Use the existing private offline VESSL environment with the original SFT adapter and cached datasets. First generate inputs with analysis/premise/prepare.py and provide its inputs.json at /root/premise/inputs.json. For each arm create a fresh work directory, copy in analysis/grpo_pilot/{pilot,objective}.py, analysis/dec25/train.py, training/reward.py and analysis/premise/score.py. Set HF_HOME=/root/hf_cache and HF_HUB_OFFLINE=1, then run `python pilot.py E` or substitute the arm letter. Each job writes result.json including sample hashes, ratings and telemetry, without raw answers. Keep adapters private.

Run `python analysis/grpo_pilot/validate.py` from the repository root to check the saved telemetry and regenerate summary.json. To import a new experiment use a separate checkout and supply a directory containing one subdirectory with result.json per arm as the argument. The validator replaces the local experiment files in that mode. See [pilot results](RESULTS.md).

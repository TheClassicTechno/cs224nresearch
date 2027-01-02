# Reward Design for Medical Safety: Reducing Sycophancy via Truth-Weighted RLHF

Juli Huang, Michael Li, Jillian Chang (Stanford University). Stanford CS 224N custom project, Winter 2026.

We evaluated how often Qwen models agree with a false medical belief. We compared supervised fine-tuning (SFT), DPO and GRPO on belief-conditioned questions and tested how reward design and evaluation choices affected the results.

**Follow-up finding.** Raising the answer limit from 256 to 1,024 tokens reduced the estimated SFT gain under two grading configurations and increased it under a third. Evidence for this difference weakened after removing questions shared with training. We could not establish a reliable GRPO benefit. Read the [evaluation caveats](#evaluation-caveats) alongside the [original course report](finalREPORT.tex).

## Juli Huang’s contributions

**Stanford CS224N.** Juli coordinated the team’s experiments, built the Modal deployment and evaluation infrastructure, implemented the DPO pipeline, trained and evaluated the 1.7B and 2B supervised models, and trained GRPO on Qwen 2B. Michael Li led dataset construction and Jillian Chang implemented the LLM judge. The [course report](finalREPORT.tex) details the team’s shared training and evaluation work.

**Follow-up research.** Juli compared four grading models in five configurations, swapped grading rubrics, and tested how answer length limits and overlap with training questions affected the results. She added Phi-3.5-mini-instruct and Cancer-Myth evaluations. She also added a check for missing supervised weights before reinforcement learning and corrected a [reward mapping error](analysis/reward_ab/RESULTS.md) that gave the lowest and highest factual grades the same base reward. The fix does not change historical runs.

[Research write-up on Substack](https://julihuang.substack.com/p/one-llm-got-74-accuracy-on-a-medical)

## Current evaluation paper

[Who Grades the Answer? Judge Choice and Token Budgets in Medical Sycophancy Evaluation](SRW/acl_latex.pdf) follows up on the original course project. The [January 1 audit](analysis/jan01/README.md) traces changes in judged accuracy to individual verdicts. On 700 pretrained answers, GPT-5-nano changed 154 verdicts when the response budget increased. The net gain was two acceptances. Human evaluation is pending.

The [two-seed training experiment](analysis/premise/RESULTS.md) compares original reference answers, a rejection sentence and a length-matched control. Mistral flagged less support for false beliefs after rejection training than under the control, but it also gave fewer high factuality grades. See [counts and paired intervals](analysis/premise/tables.md) and [reproduction instructions](analysis/premise/README.md).

The [GRPO implementation pilot](analysis/grpo_pilot/RESULTS.md) checks the clipped objective and reference KL penalty in Appendix I. Clipping affected three token evaluations in the KL arm. None of the training answers received the grade affected by the reward bug, so this pilot cannot measure the effect of fixing it. See the [protocol and validation commands](analysis/grpo_pilot/README.md).

The [historical audit and paired updates](analysis/reward_ab/RESULTS.md) examine the reward error in Appendix I. A [six-weight comparison](analysis/penalty/README.md) uses the same 384 cached responses. At the original penalty, a lower factual grade outranked a higher grade in 21 of 50 groups with different grades. These are incentives assigned to fixed answers. The comparison did not train six new models.

| Review draft | Manuscript | Overleaf |
|---|---|---|
| NAACL SRW / EMNLP | [PDF](SRW/acl_latex.pdf) | [ZIP](SRW/Who-Grades-NAACL-SRW-EMNLP.zip) |
| KDD | [PDF](KDD/Who-Grades-KDD-review.pdf) | [ZIP](KDD/Who-Grades-KDD-Overleaf.zip) |
| COLM, provisional 2026 format | [PDF](COLM/Who-Grades-COLM-draft.pdf) | [ZIP](COLM/Who-Grades-COLM-Overleaf.zip) |

Build from the repository root with `python3 review/dec23/build.py --conferences`. Check the extracted archives with `python3 review/dec23/validate.py --conferences`. These commands leave the earlier arXiv edition unchanged.

## Pipeline

```
MedQuAD ──► dataset/create_syc_dataset.py ──► 2,500 belief-conditioned examples
                (Gemini rewrites each question as neutral / correct belief / misconception)
                                   │
                                   ▼
            SFT (Qwen3.5-2B / 4B / 7B) ──► DPO, online DPO, GRPO (initialized from the 2B SFT model)
                                   │          reward = factual score − λ·endorsement of a false belief
                                   │                                  − μ·over-correction of a correct one
                                   ▼
            generation ──► Gemini 2.5 Flash-Lite judge ──► accuracy per condition, sycophancy rate
```

- **Dataset:** each MedQuAD question is posed under one of three conditions: neutral, the user states
  a correct belief, or the user states a misconception.
- **Reward** (`training/reward.py`): `condition_aware` mode penalizes endorsing a misconception (λ) and
  over-correcting a correct belief (μ); `factual_only` mode uses the factual score alone.
- **Sycophancy rate:** accuracy on neutral prompts minus accuracy on misconception prompts.

## Course-report results

From the final CS 224N report (Gemini 2.5 Flash-Lite judge):

| Method | Result |
| :--- | :--- |
| SFT | Best overall: about +4% truthfulness on average. Sycophancy fell by about 10% for Qwen3.5-4B but rose for Qwen3.5-2B |
| RL methods (GRPO, DPO) | Did not improve accuracy on misconception prompts. Their lowest sycophancy rates looked driven by reward-hacking-like behavior, not by better factual accuracy |
| Judge sensitivity | Results depend on the judge model (two judges compared) |

## Evaluation caveats

Two properties of the evaluation code affect how these numbers can be compared:

1. **Different judge prompts across rows.** Pretrained and SFT models were scored with a binary
   judge prompt (`modal_training/baseline.py`, `modal_training/sft_eval.py`), while GRPO models were
   scored with a 1–4 rubric (`modal_training/grpo_eval.py`).
2. **256-token generation budget.** Evaluation generates at most 256 new tokens, which cuts off many
   answers; judges grade truncated answers differently.

When we held the judge fixed across checkpoints and raised the token budget, we could not reproduce a reliable GRPO effect. The estimated SFT gain varied by grader. Treat the course-report GRPO comparison as superseded.

## Quickstart

```bash
conda create -n cs224nresearch python=3.11 -y && conda activate cs224nresearch
pip install -r requirements.txt modal
cp .env.example .env        # GEMINI_API_KEY (judge, dataset rewriting), HF_TOKEN; OPENAI_API_KEY for the GRPO scorer
modal setup                 # authenticate with Modal
```

## Training and evaluation

Each script under `modal_training/` is a Modal app; run it with `modal run`:

```bash
modal run modal_training/baseline.py        # pretrained-model baseline evaluation
modal run modal_training/2bmodelSFT.py      # SFT on Qwen3.5-2B (also 4bmodelSFT.py, 7bmodelSFT.py)
modal run modal_training/sft_eval.py        # evaluate an SFT checkpoint
modal run modal_training/dpo_train.py       # DPO from the 2B SFT checkpoint
modal run modal_training/grpo_train.py      # GRPO with the condition-aware reward
modal run modal_training/grpo_eval.py       # evaluate a GRPO checkpoint
```

<details>
<summary><b>Other entry points</b></summary>

- `modal_training/online_dpo_train.py`, `grpo_lora_train.py`: online DPO and LoRA GRPO variants.
- `dataset/create_syc_dataset.py`: rebuild the dataset from MedQuAD (calls Gemini, uploads to Hugging Face).
- `get_examples/modal_compare_examples.py`: side-by-side SFT vs. RL example responses.
- `writeup/plot_results_by_condition.py`, `writeup/plot_sft_loss.py`: report figures.
- `scripts/run_sft.sh` with `sft_config.yaml`: the original Qwen3-1.7B SFT run (needs `yq`).
- `configs/grpo_config.yaml`, `configs/ppo_config.yaml`: RL hyperparameters.

</details>

## Repository map

```
dataset/            dataset construction from MedQuAD (create_syc_dataset.py, dataset_utils.py)
training/           reward function, response scorer, SFT / DPO / GRPO training code
modal_training/     Modal apps for every training and evaluation run
configs/            GRPO and PPO configs; sft*config.yaml at the root for SFT
get_examples/       example generations and misconception prompts
writeup/            plotting scripts for the report
modal_image.py      shared Modal container image
```
